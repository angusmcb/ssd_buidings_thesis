"""Small, reproducible OpenStreetMap task catalogues for manual mapping.

The browser interface is intentionally separate from HOT Tasking Manager.  It
uses the same frozen 1,200 m project grid, records the exact reference imagery,
and can expose precomputed quarter-tasks without changing the source geometry.
"""
from __future__ import annotations

import json
import math
import threading
import xml.etree.ElementTree as ET
from collections.abc import Iterable
from pathlib import Path

import geopandas as gpd
from shapely.geometry import Point, box, mapping
from shapely.geometry.base import BaseGeometry

from .config import PATCH_M, X0, Y0, zone_crs

PROJECT_SCHEMA = "ssd-rs-osm-tasking-project-v1"
PROGRESS_SCHEMA = "ssd-rs-osm-tasking-progress-v1"
TASK_STATUSES = frozenset({"todo", "mapping", "mapped", "validated"})
QUADRANTS = (
    ("nw", 0, 1),
    ("ne", 1, 1),
    ("sw", 0, 0),
    ("se", 1, 0),
)


def _aligned_floor(value: float, origin: int, side: int) -> int:
    return origin + math.floor((value - origin) / side) * side


def _task_node(
    task_id: str,
    parent_id: str | None,
    depth: int,
    cell: BaseGeometry,
    mapping_area: BaseGeometry,
    transformer: gpd.GeoSeries,
) -> dict | None:
    geometry = cell.intersection(mapping_area)
    if geometry.is_empty or geometry.area < 1:
        return None
    world = gpd.GeoSeries([geometry], crs=transformer.crs).to_crs("EPSG:4326").iloc[0]
    centroid = world.representative_point()
    return {
        "id": task_id,
        "parent_id": parent_id,
        "depth": depth,
        "children": [],
        "area_km2": round(float(geometry.area) / 1_000_000, 6),
        "center": [round(float(centroid.x), 7), round(float(centroid.y), 7)],
        "geometry": mapping(world),
    }


def _add_descendants(
    tasks: dict[str, dict],
    parent: dict,
    cell: BaseGeometry,
    mapping_area: BaseGeometry,
    crs_template: gpd.GeoSeries,
    max_depth: int,
) -> None:
    if parent["depth"] >= max_depth:
        return
    minx, miny, maxx, maxy = cell.bounds
    midx, midy = (minx + maxx) / 2, (miny + maxy) / 2
    for suffix, east, north in QUADRANTS:
        child_cell = box(
            midx if east else minx,
            midy if north else miny,
            maxx if east else midx,
            maxy if north else midy,
        )
        child_id = f"{parent['id']}-{suffix}"
        child = _task_node(
            child_id,
            parent["id"],
            parent["depth"] + 1,
            child_cell,
            mapping_area,
            crs_template,
        )
        if child is None:
            continue
        tasks[child_id] = child
        parent["children"].append(child_id)
        _add_descendants(
            tasks, child, child_cell, mapping_area, crs_template, max_depth
        )


def build_catalogue(
    capture: gpd.GeoDataFrame,
    *,
    project_id: str,
    title: str,
    centre_longitude: float,
    centre_latitude: float,
    urban_exclusion_m: float = 2_000,
    max_depth: int = 2,
    hashtag: str,
    imagery_tile_url: str,
) -> dict:
    """Build frozen-grid rural tasks within one source/capture footprint."""
    if len(capture) != 1:
        raise ValueError(f"expected exactly one capture footprint, got {len(capture)}")
    if not 0 <= max_depth <= 3:
        raise ValueError("max_depth must be between 0 and 3")

    row = capture.iloc[0]
    if int(row.source_max_map_level) < 18:
        raise ValueError("selected source footprint does not report zoom 18")
    zone = int((centre_longitude + 180) // 6) + 1
    if zone != 36:
        raise ValueError(f"Akobo tasking expects UTM zone 36, got zone {zone}")
    projected = capture.to_crs(zone_crs(zone))
    centre = gpd.GeoSeries(
        [Point(centre_longitude, centre_latitude)], crs="EPSG:4326"
    ).to_crs(projected.crs).iloc[0]
    mapping_area = projected.geometry.iloc[0].difference(
        centre.buffer(urban_exclusion_m)
    )
    if mapping_area.is_empty:
        raise ValueError("urban exclusion removed the complete capture footprint")

    minx, miny, maxx, maxy = mapping_area.bounds
    first_x = _aligned_floor(minx, X0, PATCH_M)
    first_y = _aligned_floor(miny, Y0, PATCH_M)
    last_x = _aligned_floor(maxx, X0, PATCH_M)
    last_y = _aligned_floor(maxy, Y0, PATCH_M)
    roots: list[str] = []
    tasks: dict[str, dict] = {}
    crs_template = gpd.GeoSeries([], crs=projected.crs)
    for y in range(first_y, last_y + PATCH_M, PATCH_M):
        for x in range(first_x, last_x + PATCH_M, PATCH_M):
            cell = box(x, y, x + PATCH_M, y + PATCH_M)
            root_id = f"{zone}N_{x}_{y}_{PATCH_M}"
            node = _task_node(
                root_id, None, 0, cell, mapping_area, crs_template
            )
            if node is None:
                continue
            roots.append(root_id)
            tasks[root_id] = node
            _add_descendants(
                tasks, node, cell, mapping_area, crs_template, max_depth
            )

    capture_date = row.capture_date.date().isoformat()
    release_date = row.wayback_release_date.date().isoformat()
    return {
        "schema": PROJECT_SCHEMA,
        "project": {
            "id": project_id,
            "title": title,
            "description": (
                "Manual building mapping in rural z18 coverage around Akobo, "
                "excluding the two-kilometre town core."
            ),
            "centre": [centre_longitude, centre_latitude],
            "urban_exclusion_m": urban_exclusion_m,
            "root_side_m": PATCH_M,
            "max_split_depth": max_depth,
            "hashtag": hashtag.lstrip("#"),
            "changeset_comment": "Trace visible buildings around Akobo, South Sudan",
            "changeset_source": (
                f"Esri World Imagery ({row.wayback_release_title}); "
                f"{row.source_provider} {row.source_description}; "
                f"captured {capture_date}"
            ),
            "imagery": {
                "tile_url": imagery_tile_url,
                "zoom": 18,
                "capture_id": str(row.capture_id),
                "capture_date": capture_date,
                "release_id": str(row.wayback_release_id),
                "release_date": release_date,
                "release_title": str(row.wayback_release_title),
                "provider": str(row.source_provider),
                "description": str(row.source_description),
                "resolution_m": float(row.source_resolution_m),
                "accuracy_m": float(row.source_accuracy_m),
                "max_map_level": int(row.source_max_map_level),
            },
        },
        "roots": roots,
        "tasks": tasks,
    }


def validate_progress(progress: object, task_ids: Iterable[str], project_id: str) -> dict:
    """Validate and normalize browser progress before it is written to disk."""
    if not isinstance(progress, dict):
        raise TypeError("progress must be a JSON object")
    if progress.get("schema") != PROGRESS_SCHEMA:
        raise ValueError(f"progress schema must be {PROGRESS_SCHEMA!r}")
    if progress.get("project_id") != project_id:
        raise ValueError("progress project_id does not match the served project")
    known = set(task_ids)
    split_tasks = progress.get("split_tasks", [])
    records = progress.get("tasks", {})
    if not isinstance(split_tasks, list) or not set(split_tasks) <= known:
        raise ValueError("split_tasks contains an unknown task")
    if not isinstance(records, dict) or not set(records) <= known:
        raise ValueError("tasks contains an unknown task")
    normalized_records = {}
    for task_id, record in records.items():
        if not isinstance(record, dict) or record.get("status") not in TASK_STATUSES:
            raise ValueError(f"invalid progress record for {task_id}")
        normalized_records[task_id] = {
            "status": record["status"],
            "changeset": str(record.get("changeset", ""))[:300],
            "notes": str(record.get("notes", ""))[:2_000],
            "updated_at": str(record.get("updated_at", ""))[:50],
        }
    return {
        "schema": PROGRESS_SCHEMA,
        "project_id": project_id,
        "split_tasks": sorted(set(split_tasks)),
        "tasks": normalized_records,
    }


def write_json(path: Path, payload: dict) -> None:
    """Write a formatted JSON artifact atomically."""
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".part")
    temporary.write_text(json.dumps(payload, indent=2) + "\n")
    temporary.replace(path)


class TaskStore:
    """Thread-safe access to one task catalogue and its durable progress."""

    def __init__(self, project_path: Path, progress_path: Path):
        self.project_path = project_path.resolve()
        self.progress_path = progress_path.resolve()
        self.project = json.loads(self.project_path.read_text())
        self.project_id = self.project["project"]["id"]
        self.tasks = self.project["tasks"]
        self._lock = threading.Lock()

    def empty_progress(self) -> dict:
        return {
            "schema": PROGRESS_SCHEMA,
            "project_id": self.project_id,
            "split_tasks": [],
            "tasks": {},
        }

    def read_progress(self) -> dict:
        with self._lock:
            if not self.progress_path.is_file():
                return self.empty_progress()
            return validate_progress(
                json.loads(self.progress_path.read_text()), self.tasks, self.project_id
            )

    def write_progress(self, progress: object) -> dict:
        normalized = validate_progress(progress, self.tasks, self.project_id)
        with self._lock:
            write_json(self.progress_path, normalized)
        return normalized

    def gpx(self, task_id: str) -> bytes:
        task = self.tasks.get(task_id)
        if task is None:
            raise KeyError(task_id)
        root = ET.Element("gpx", version="1.1", creator="ssd-rs-osm-tasking")
        track = ET.SubElement(root, "trk")
        ET.SubElement(track, "name").text = task_id
        geometry = task["geometry"]
        polygons = (
            [geometry["coordinates"]]
            if geometry["type"] == "Polygon"
            else geometry["coordinates"]
        )
        for polygon in polygons:
            for ring in polygon:
                segment = ET.SubElement(track, "trkseg")
                for longitude, latitude, *_ in ring:
                    ET.SubElement(
                        segment,
                        "trkpt",
                        lat=f"{latitude:.8f}",
                        lon=f"{longitude:.8f}",
                    )
        return ET.tostring(root, encoding="utf-8", xml_declaration=True)
