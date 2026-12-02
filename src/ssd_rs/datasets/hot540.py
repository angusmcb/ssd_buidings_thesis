"""Canonical 540 m HOT samples and OSM supervision.

The dated sampling manifest produced by :mod:`ssd_rs.hot_sampling` is the
authoritative dataset population.  This module enriches those samples with the
HOT tasks that actually contribute coverage, consolidates task-scoped
historical OSM downloads without treating missing files as empty results,
assigns one spatial split shared by every imagery modality, and writes the
4 m supervision raster.

Sentinel-2 and Esri acquisition are deliberately separate concerns.  Both
join to these records through ``tile_id``.
"""
from __future__ import annotations

import hashlib
import json
import math
import shutil
import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Iterable

import geopandas as gpd
import numpy as np
import pandas as pd
import pyproj
import rasterio
import shapely
from datasets import Dataset, Features, Image, Sequence, Value, load_from_disk
from rasterio.features import rasterize
from rasterio.transform import from_origin
from shapely.geometry import box

from ..config import (
    COUNT_CELL_AREA_FACTOR,
    HOT_S2_PREFIX,
    tiff_creation_options,
)
from ..training import data as training_data
from ..training.data import frame_metadata, select_stack_frames
from . import arrow
from .schema import METADATA_COLUMNS, META_CHANNELS


FORMAT = "ssd-rs-dated-hot-540-arrow"
SCHEMA_VERSION = 1
SIDE_M = 540
S2_SCALE_M = 10
S2_PIXELS = SIDE_M // S2_SCALE_M
LABEL_SCALE_M = 4
LABEL_PIXELS = SIDE_M // LABEL_SCALE_M
LATTICE_M = 60
TARGET_BANDS = ("presence", "count_density", "height", "valid_mask")


@dataclass(frozen=True)
class OsmConsolidation:
    """Historical OSM rows plus an explicit task-completeness audit."""

    buildings: gpd.GeoDataFrame
    completed_tasks: frozenset[tuple[int, int]]
    failures: pd.DataFrame


def _required(frame: pd.DataFrame, columns: Iterable[str], label: str) -> None:
    missing = set(columns) - set(frame.columns)
    if missing:
        raise ValueError(f"{label} is missing columns: {sorted(missing)}")


def tile_geometry(record) -> shapely.Geometry:
    """Reconstruct the exact square in the row's recorded UTM CRS."""
    side = int(record.side_m)
    return box(
        int(record.minx),
        int(record.miny),
        int(record.minx) + side,
        int(record.miny) + side,
    )


def validate_samples(samples: gpd.GeoDataFrame) -> None:
    """Enforce the storage and alignment contract of canonical samples."""
    _required(
        samples,
        {
            "tile_id",
            "project_id",
            "imagery_capture_date",
            "validation_date",
            "osm_snapshot_at",
            "utm_epsg",
            "zone",
            "minx",
            "miny",
            "side_m",
            "geometry",
        },
        "HOT sampling manifest",
    )
    if samples.crs is None:
        raise ValueError("HOT sampling manifest must declare a CRS")
    if samples.empty:
        raise ValueError("HOT sampling manifest contains no samples")
    if not samples.tile_id.is_unique:
        raise ValueError("HOT sampling manifest contains duplicate tile IDs")
    if samples[
        ["imagery_capture_date", "validation_date", "osm_snapshot_at"]
    ].apply(pd.to_datetime, errors="coerce").isna().any().any():
        raise ValueError("HOT samples require capture, validation and OSM dates")
    side = pd.to_numeric(samples.side_m, errors="coerce")
    if side.isna().any() or not side.eq(SIDE_M).all():
        raise ValueError(f"HOT samples must all be {SIDE_M} m squares")
    minx = pd.to_numeric(samples.minx, errors="coerce")
    miny = pd.to_numeric(samples.miny, errors="coerce")
    origin_y = pd.to_numeric(
        samples.get("lattice_origin_y", 0), errors="coerce"
    ).fillna(0)
    if minx.isna().any() or miny.isna().any():
        raise ValueError("HOT sample coordinates must be integers")
    if (minx.astype("int64") % LATTICE_M != 0).any() or (
        (miny.astype("int64") - origin_y.astype("int64")) % LATTICE_M != 0
    ).any():
        raise ValueError("HOT samples are not aligned to the 60 m lattice")

    # Do not trust a reprojected GeoParquet polygon as the pixel-grid source.
    # It may contain floating-point roundoff; minx/miny/side_m are canonical.
    for epsg, group in samples.groupby("utm_epsg", sort=False):
        exact = gpd.GeoSeries(
            [tile_geometry(row) for row in group.itertuples(index=False)],
            index=group.index,
            crs=int(epsg),
        )
        stored = samples.loc[group.index].to_crs(int(epsg)).geometry
        differences = exact.symmetric_difference(stored).area
        if (differences > 1e-4).any():
            example = samples.loc[differences.idxmax(), "tile_id"]
            raise ValueError(
                f"stored geometry disagrees with integer grid for {example}"
            )


def attribute_tasks(
    samples: gpd.GeoDataFrame,
    tasks: gpd.GeoDataFrame,
    *,
    project_column: str = "project_id",
    task_column: str = "task_id",
) -> gpd.GeoDataFrame:
    """Attach contributing task IDs and tile-local activity dates.

    A task contributes when its polygon has positive-area intersection with
    the exact square. Boundary-only contacts are excluded.
    """
    validate_samples(samples)
    _required(
        tasks,
        {project_column, task_column, "geometry"},
        "HOT tasks",
    )
    if tasks.crs is None:
        raise ValueError("HOT tasks must declare a CRS")
    if tasks.duplicated([project_column, task_column]).any():
        raise ValueError("HOT tasks contain duplicate project/task IDs")

    output = samples.copy()
    task_ids: dict[object, list[int]] = {}
    task_counts: dict[object, int] = {}
    local_dates: dict[str, dict[object, pd.Timestamp | pd.NaT]] = {
        "tile_mapping_start": {},
        "tile_mapping_end": {},
        "tile_validation_date": {},
    }
    for (project_id, epsg), group in output.groupby(
        [project_column, "utm_epsg"], sort=True
    ):
        project = tasks[
            tasks[project_column].astype(str) == str(project_id)
        ].to_crs(int(epsg))
        if project.empty:
            raise ValueError(f"project {project_id} has no source tasks")
        for index, sample in group.iterrows():
            exact = box(
                int(sample.minx),
                int(sample.miny),
                int(sample.minx) + int(sample.side_m),
                int(sample.miny) + int(sample.side_m),
            )
            possible = project.iloc[
                list(project.sindex.query(exact, predicate="intersects"))
            ]
            intersections = possible.geometry.intersection(exact)
            contributing = possible.loc[intersections.area > 0]
            if contributing.empty:
                raise ValueError(
                    f"sample {sample.tile_id} has no contributing HOT task"
                )
            if "osm_snapshot_at" in contributing:
                snapshots = set(
                    pd.to_datetime(
                        contributing.osm_snapshot_at, errors="coerce"
                    ).dropna()
                )
                expected_snapshot = pd.Timestamp(sample.osm_snapshot_at)
                if snapshots != {expected_snapshot}:
                    raise ValueError(
                        f"sample {sample.tile_id} has task OSM snapshots "
                        f"{sorted(map(str, snapshots))}, expected "
                        f"{expected_snapshot}"
                    )
            ids = sorted(contributing[task_column].astype(int).unique())
            task_ids[index] = ids
            task_counts[index] = len(ids)
            for source, target, reducer in (
                ("mapping_start", "tile_mapping_start", "min"),
                ("mapping_end", "tile_mapping_end", "max"),
                ("validation_end", "tile_validation_date", "max"),
            ):
                values = (
                    pd.to_datetime(contributing[source], errors="coerce")
                    if source in contributing
                    else pd.Series(dtype="datetime64[ns]")
                )
                values = values.dropna()
                local_dates[target][index] = (
                    pd.NaT
                    if values.empty
                    else values.min() if reducer == "min" else values.max()
                )
    output["task_ids"] = pd.Series(task_ids)
    output["tile_task_count"] = pd.Series(task_counts, dtype="int32")
    for column, values in local_dates.items():
        output[column] = pd.to_datetime(pd.Series(values))
    if "source_task_count" in output and "project_task_count" not in output:
        output = output.rename(columns={"source_task_count": "project_task_count"})
    return output


def _snapshot_token(value) -> str:
    stamp = pd.Timestamp(value)
    if stamp.tzinfo is None:
        stamp = stamp.tz_localize("UTC")
    else:
        stamp = stamp.tz_convert("UTC")
    return stamp.strftime("%Y%m%dT%H%M%SZ")


def consolidate_osm_downloads(
    tasks: gpd.GeoDataFrame,
    osm_root: Path,
    *,
    projects: Iterable[int] | None = None,
) -> OsmConsolidation:
    """Load and deduplicate task-scoped OSM snapshot files.

    Missing or unreadable files are returned as failures. They are never
    represented by an empty GeoDataFrame, because that would turn acquisition
    failure into false negative supervision.
    """
    _required(
        tasks,
        {"project_id", "task_id", "area_id", "osm_snapshot_at", "geometry"},
        "HOT tasks",
    )
    selected = tasks.copy()
    if projects is not None:
        wanted = {int(value) for value in projects}
        selected = selected[selected.project_id.astype(int).isin(wanted)]
    rows: list[gpd.GeoDataFrame] = []
    failures = []
    completed: set[tuple[int, int]] = set()
    for task in selected.itertuples(index=False):
        project_id = int(task.project_id)
        task_id = int(task.task_id)
        path = (
            Path(osm_root)
            / str(task.area_id)
            / f"{_snapshot_token(task.osm_snapshot_at)}.parquet"
        )
        if not path.is_file():
            failures.append(
                {
                    "project_id": project_id,
                    "task_id": task_id,
                    "area_id": str(task.area_id),
                    "osm_snapshot_at": pd.Timestamp(task.osm_snapshot_at),
                    "path": str(path),
                    "error": "missing",
                }
            )
            continue
        try:
            frame = gpd.read_parquet(path)
        except Exception as error:
            failures.append(
                {
                    "project_id": project_id,
                    "task_id": task_id,
                    "area_id": str(task.area_id),
                    "osm_snapshot_at": pd.Timestamp(task.osm_snapshot_at),
                    "path": str(path),
                    "error": f"{type(error).__name__}: {error}",
                }
            )
            continue
        completed.add((project_id, task_id))
        if frame.empty:
            continue
        if frame.crs is None:
            raise ValueError(f"OSM file has no CRS: {path}")
        id_column = "@osmId" if "@osmId" in frame else "osm_id"
        if id_column not in frame:
            raise ValueError(f"OSM file has no stable feature ID: {path}")
        frame = frame.copy()
        frame["osm_id"] = frame[id_column].astype(str)
        frame["project_id"] = project_id
        frame["source_task_id"] = task_id
        frame["osm_snapshot_at"] = pd.Timestamp(task.osm_snapshot_at)
        rows.append(
            frame[
                [
                    "project_id",
                    "source_task_id",
                    "osm_snapshot_at",
                    "osm_id",
                    "geometry",
                ]
            ].to_crs(4326)
        )

    if rows:
        buildings = gpd.GeoDataFrame(
            pd.concat(rows, ignore_index=True),
            geometry="geometry",
            crs=4326,
        )
        # The same complete feature is normally returned for every task it
        # intersects. Keep one geometry and preserve contributing task IDs.
        records = []
        for key, group in buildings.groupby(
            ["project_id", "osm_snapshot_at", "osm_id"], sort=True
        ):
            project_id, snapshot_at, osm_id = key
            records.append(
                {
                    "project_id": int(project_id),
                    "osm_snapshot_at": pd.Timestamp(snapshot_at),
                    "osm_id": str(osm_id),
                    "source_task_ids": sorted(
                        group.source_task_id.astype(int).unique()
                    ),
                    "geometry": shapely.union_all(group.geometry.to_numpy()),
                }
            )
        buildings = gpd.GeoDataFrame(
            records, geometry="geometry", crs=4326
        )
    else:
        buildings = gpd.GeoDataFrame(
            {
                "project_id": pd.Series(dtype="int64"),
                "osm_snapshot_at": pd.Series(dtype="datetime64[ns]"),
                "osm_id": pd.Series(dtype="object"),
                "source_task_ids": pd.Series(dtype="object"),
                "geometry": gpd.GeoSeries([], crs=4326),
            },
            geometry="geometry",
            crs=4326,
        )
    return OsmConsolidation(
        buildings=buildings,
        completed_tasks=frozenset(completed),
        failures=pd.DataFrame(failures),
    )


def require_complete_osm(
    samples: gpd.GeoDataFrame,
    completed_tasks: Iterable[tuple[int, int]],
) -> gpd.GeoDataFrame:
    """Retain only samples whose contributing task downloads all completed."""
    _required(samples, {"project_id", "task_ids"}, "attributed HOT samples")
    completed = {(int(project), int(task)) for project, task in completed_tasks}
    eligible = []
    missing = []
    for row in samples.itertuples(index=False):
        absent = sorted(
            int(task)
            for task in row.task_ids
            if (int(row.project_id), int(task)) not in completed
        )
        eligible.append(not absent)
        missing.append(absent)
    result = samples.copy()
    result["missing_osm_task_ids"] = missing
    result["osm_complete"] = eligible
    return result[result.osm_complete].reset_index(drop=True)


def _block_split(
    epsg: int,
    block_x: int,
    block_y: int,
    val_fraction: float,
    seed: int,
) -> str:
    score = int(
        hashlib.sha256(
            f"{seed}:{epsg}:{block_x}:{block_y}".encode()
        ).hexdigest()[:16],
        16,
    ) / float(1 << 64)
    return "val" if score < val_fraction else "train"


def assign_spatial_splits(
    samples: gpd.GeoDataFrame,
    *,
    val_fraction: float = 0.2,
    block_m: int = 12_000,
    guard_m: int = 1_000,
    seed: int = 12345,
    test_projects: Iterable[int] = (),
    guard_projects: Iterable[int] = (),
) -> gpd.GeoDataFrame:
    """Assign shared spatial splits and optional geographic project guards."""
    validate_samples(samples)
    if not 0 <= val_fraction < 1:
        raise ValueError("val_fraction must be in [0, 1)")
    if block_m <= SIDE_M:
        raise ValueError("split blocks must be larger than a sample")
    if guard_m < 0 or guard_m * 2 >= block_m:
        raise ValueError("guard_m must be non-negative and less than half a block")
    test = {int(value) for value in test_projects}
    guard = {int(value) for value in guard_projects}
    overlap = test & guard
    if overlap:
        raise ValueError(
            "projects cannot be both test and guard: "
            f"{sorted(overlap)}"
        )
    result = samples.copy()
    split = []
    axis = []
    group_ids = []
    for row in result.itertuples(index=False):
        epsg = int(row.utm_epsg)
        center_x = int(row.minx) + int(row.side_m) / 2
        center_y = int(row.miny) + int(row.side_m) / 2
        bx = math.floor(center_x / block_m)
        by = math.floor(center_y / block_m)
        group_ids.append(f"epsg{epsg}-{bx}-{by}")
        if int(row.project_id) in guard:
            split.append("guard")
            axis.append("excluded-geographic-project")
            continue
        if int(row.project_id) in test:
            split.append("test")
            axis.append("geographic-project")
            continue
        own = _block_split(epsg, bx, by, val_fraction, seed)
        distances = {
            (-1, 0): center_x - bx * block_m,
            (1, 0): (bx + 1) * block_m - center_x,
            (0, -1): center_y - by * block_m,
            (0, 1): (by + 1) * block_m - center_y,
        }
        conflicting_boundary = guard_m > 0 and any(
            distance < guard_m + SIDE_M / 2
            and _block_split(
                epsg, bx + dx, by + dy, val_fraction, seed
            ) != own
            for (dx, dy), distance in distances.items()
        )
        if conflicting_boundary:
            split.append("guard")
            axis.append("excluded-spatial-guard")
        else:
            split.append(own)
            axis.append("spatial" if own == "val" else "none")
    result["spatial_group_id"] = group_ids
    result["split"] = split
    result["validation_axis"] = axis
    return result


def _project_buildings(
    buildings: gpd.GeoDataFrame,
    project_id: int,
    snapshot_at,
    epsg: int,
) -> gpd.GeoDataFrame:
    snapshot = pd.Timestamp(snapshot_at)
    selected = buildings[
        buildings.project_id.astype(int).eq(int(project_id))
        & pd.to_datetime(buildings.osm_snapshot_at).eq(snapshot)
    ]
    return selected.to_crs(epsg)


def write_target_tiff(
    sample,
    buildings: gpd.GeoDataFrame,
    destination: Path,
) -> dict:
    """Rasterize one exact 540 m sample into four 4 m target channels."""
    if int(sample.side_m) != SIDE_M:
        raise ValueError(f"expected a {SIDE_M} m sample")
    epsg = int(sample.utm_epsg)
    exact = tile_geometry(sample)
    transform = from_origin(
        int(sample.minx),
        int(sample.miny) + SIDE_M,
        LABEL_SCALE_M,
        LABEL_SCALE_M,
    )
    candidates = _project_buildings(
        buildings,
        int(sample.project_id),
        sample.osm_snapshot_at,
        epsg,
    )
    if not candidates.empty:
        candidates = candidates[
            candidates.geometry.centroid.map(exact.covers)
        ].copy()
    presence = (
        rasterize(
            [(geometry, 1) for geometry in candidates.geometry],
            out_shape=(LABEL_PIXELS, LABEL_PIXELS),
            transform=transform,
            fill=0,
            dtype="uint8",
        )
        if len(candidates)
        else np.zeros((LABEL_PIXELS, LABEL_PIXELS), dtype=np.uint8)
    )
    count = np.zeros((LABEL_PIXELS, LABEL_PIXELS), dtype=np.float32)
    inverse = ~transform
    for centroid in candidates.geometry.centroid:
        col_f, row_f = inverse * (centroid.x, centroid.y)
        row, col = int(math.floor(row_f)), int(math.floor(col_f))
        if 0 <= row < LABEL_PIXELS and 0 <= col < LABEL_PIXELS:
            count[row, col] += 1.0 / COUNT_CELL_AREA_FACTOR
    valid = np.ones((LABEL_PIXELS, LABEL_PIXELS), dtype=np.uint16)
    encoded = np.stack(
        [
            presence.astype(np.uint16) * 10_000,
            np.rint(count * 10_000).clip(0, 65_535).astype(np.uint16),
            np.zeros_like(presence, dtype=np.uint16),
            valid * 10_000,
        ]
    )
    destination = Path(destination)
    destination.parent.mkdir(parents=True, exist_ok=True)
    partial = destination.with_name(destination.name + ".part")
    with rasterio.open(
        partial,
        "w",
        driver="GTiff",
        width=LABEL_PIXELS,
        height=LABEL_PIXELS,
        count=len(TARGET_BANDS),
        dtype="uint16",
        crs=f"EPSG:{epsg}",
        transform=transform,
        nodata=0,
        **tiff_creation_options(LABEL_PIXELS),
    ) as dataset:
        dataset.write(encoded)
        dataset.descriptions = TARGET_BANDS
        dataset.update_tags(
            LABEL_SOURCE="HOT/OSM",
            TILE_ID=str(sample.tile_id),
            PROJECT_ID=str(int(sample.project_id)),
            IMAGERY_CAPTURE_DATE=pd.Timestamp(
                sample.imagery_capture_date
            ).date().isoformat(),
            VALIDATION_DATE=pd.Timestamp(
                sample.validation_date
            ).date().isoformat(),
            OSM_SNAPSHOT_AT=pd.Timestamp(sample.osm_snapshot_at).isoformat(),
            COUNT_CELL_AREA_FACTOR=str(COUNT_CELL_AREA_FACTOR),
        )
    partial.replace(destination)
    return {
        "buildings": int(len(candidates)),
        "valid_pixels": LABEL_PIXELS * LABEL_PIXELS,
        "presence_pixels": int(presence.sum()),
    }


def select_dated_stack_frames(
    frames: Iterable[tuple[pd.Timestamp, str]],
    anchor: pd.Timestamp,
    *,
    mode: str,
    t_frames: int = 32,
    half_window_days: int = 540,
) -> list[tuple[pd.Timestamp, str]]:
    """Select a retrospective or strictly causal stack at capture time."""
    if mode not in {"retrospective", "causal"}:
        raise ValueError("mode must be 'retrospective' or 'causal'")
    anchor = pd.Timestamp(anchor)
    window = [
        (pd.Timestamp(stamp), path)
        for stamp, path in frames
        if abs((pd.Timestamp(stamp) - anchor).days) < half_window_days
    ]
    if mode == "retrospective":
        return select_stack_frames(window, anchor, t_frames)
    past = sorted(
        (frame for frame in window if frame[0] <= anchor),
        key=lambda frame: frame[0],
    )
    return past[-t_frames:]


def frame_listings(bucket, samples: gpd.GeoDataFrame) -> dict[tuple[int, str], list]:
    """List every unique 540 m Sentinel archive folder once."""
    keys = sorted(
        {(int(row.zone), str(row.name)) for row in samples.itertuples()}
    )

    def one(key):
        zone, name = key
        blobs = bucket.list_blobs(
            prefix=f"{HOT_S2_PREFIX}/z{zone}/{name}/"
        )
        return key, [blob for blob in blobs if blob.name.endswith(".tif")]

    with ThreadPoolExecutor(max_workers=24) as pool:
        return dict(pool.map(one, keys))


def _blob_frames(blobs) -> list[tuple[pd.Timestamp, str]]:
    frames = []
    for blob in blobs:
        name = blob.name if hasattr(blob, "name") else str(blob)
        stamp = pd.to_datetime(
            name.rsplit("/", 1)[-1][:15],
            format="%Y%m%dT%H%M%S",
            errors="coerce",
        )
        if not pd.isna(stamp):
            frames.append((pd.Timestamp(stamp), name))
    return sorted(frames)


def resolve_record_frames(
    samples: gpd.GeoDataFrame,
    listings: dict,
    *,
    mode: str,
    t_frames: int,
    half_window_days: int,
    min_frames: int,
) -> tuple[gpd.GeoDataFrame, pd.DataFrame]:
    """Freeze exact Sentinel frame choices and report unusable samples."""
    if min_frames < 1 or min_frames > t_frames:
        raise ValueError("min_frames must be between 1 and t_frames")
    kept = []
    rows = []
    for sample in samples.itertuples():
        blobs = listings.get((int(sample.zone), str(sample.name)), [])
        stack = select_dated_stack_frames(
            _blob_frames(blobs),
            pd.Timestamp(sample.imagery_capture_date),
            mode=mode,
            t_frames=t_frames,
            half_window_days=half_window_days,
        )
        if len(stack) < min_frames:
            continue
        kept.append(sample.Index)
        rows.extend(
            {
                "tile_id": str(sample.tile_id),
                "position": position,
                "timestamp": stamp,
                "blob_name": blob_name,
            }
            for position, (stamp, blob_name) in enumerate(stack)
        )
    return (
        samples.loc[kept].reset_index(drop=True),
        pd.DataFrame(
            rows,
            columns=["tile_id", "position", "timestamp", "blob_name"],
        ),
    )


def download_frames(
    bucket,
    frame_manifest: pd.DataFrame,
    cache_dir: Path,
    *,
    workers: int = 32,
) -> int:
    """Download missing frozen Sentinel frames into a local mirror."""
    names = list(dict.fromkeys(frame_manifest.blob_name.astype(str)))
    missing = [name for name in names if not (Path(cache_dir) / name).is_file()]

    def one(name: str) -> None:
        destination = Path(cache_dir) / name
        destination.parent.mkdir(parents=True, exist_ok=True)
        partial = destination.with_name(destination.name + ".part")
        bucket.blob(name).download_to_filename(partial)
        partial.replace(destination)

    with ThreadPoolExecutor(max_workers=workers) as pool:
        list(pool.map(one, missing))
    return len(missing)


def _features() -> Features:
    return Features(
        {
            "tile_id": Value("string"),
            "name": Value("string"),
            "project_id": Value("int32"),
            "project_name": Value("string"),
            "imagery_capture_date": Value("timestamp[us]"),
            "validation_date": Value("timestamp[us]"),
            "osm_snapshot_at": Value("timestamp[us]"),
            "zone": Value("int16"),
            "utm_epsg": Value("int32"),
            "minx": Value("int32"),
            "miny": Value("int32"),
            "side_m": Value("int16"),
            "split": Value("string"),
            "validation_axis": Value("string"),
            "spatial_group_id": Value("string"),
            "stack_mode": Value("string"),
            "frame_count": Value("int8"),
            "frame_blobs": Sequence(Value("string")),
            "frames": Sequence(Image(decode=False)),
            "label": Image(decode=False),
            "metadata": Sequence(
                Sequence(Value("float32"), length=META_CHANNELS)
            ),
            "task_ids": Sequence(Value("int32")),
            "imagery_release_id": Value("string"),
            "imagery_displayed_at": Value("timestamp[us]"),
            "imagery_release_date": Value("timestamp[us]"),
            "imagery_zoom": Value("int16"),
            "building_count": Value("int32"),
            "valid_pixels": Value("int32"),
        }
    )


def _embedded_image(path: Path) -> dict:
    return {"bytes": Path(path).read_bytes(), "path": Path(path).name}


def _record_metadata(
    sample,
    frame_rows: pd.DataFrame,
    cache_dir: Path,
    incidence: dict[str, tuple[float, float]],
    incidence_fallback: tuple[float, float],
) -> np.ndarray:
    transformer = pyproj.Transformer.from_crs(
        int(sample.utm_epsg), 4326, always_xy=True
    )
    lon, lat = transformer.transform(
        int(sample.minx) + int(sample.side_m) / 2,
        int(sample.miny) + int(sample.side_m) / 2,
    )
    anchor = pd.Timestamp(sample.imagery_capture_date)
    metadata = []
    for frame in frame_rows.sort_values("position").itertuples():
        path = Path(cache_dir) / frame.blob_name
        granules = training_data.frame_granules(path).split(",")
        angles = [incidence[value] for value in granules if value in incidence]
        metadata.append(
            frame_metadata(
                pd.Timestamp(frame.timestamp),
                anchor,
                angles,
                incidence_fallback,
                lon,
                lat,
            )
        )
    return np.asarray(metadata, dtype=np.float32)


def build_local_dataset(
    samples: gpd.GeoDataFrame,
    buildings: gpd.GeoDataFrame,
    frame_manifest: pd.DataFrame,
    cache_dir: Path,
    output_dir: Path,
    *,
    dataset_name: str,
    stack_mode: str,
    incidence_by_zone: dict[int, dict[str, tuple[float, float]]],
    incidence_fallback_by_zone: dict[int, tuple[float, float]],
    max_shard_size: str = "2GB",
    workers: int = 8,
    working_dir: Path | None = None,
) -> dict:
    """Materialize a self-contained 540 m Sentinel/HOT Arrow dataset."""
    validate_samples(samples)
    if stack_mode not in {"retrospective", "causal"}:
        raise ValueError("invalid stack mode")
    if not set(samples.split).issubset({"train", "val", "test"}):
        raise ValueError("guard/excluded samples must be removed before build")
    if frame_manifest.duplicated(["tile_id", "position"]).any():
        raise ValueError("frame manifest has duplicate tile/position rows")
    covered = set(frame_manifest.tile_id.astype(str))
    if covered != set(samples.tile_id.astype(str)):
        raise ValueError("frame manifest does not exactly cover the samples")

    started = time.monotonic()
    frame_groups = {
        str(tile_id): group.copy()
        for tile_id, group in frame_manifest.groupby("tile_id", sort=False)
    }
    labels_dir: Path | None = None

    def encode(sample):
        label_path = labels_dir / f"{sample.tile_id}.tif"
        stats = write_target_tiff(sample, buildings, label_path)
        frames = frame_groups[str(sample.tile_id)].sort_values("position")
        metadata = _record_metadata(
            sample,
            frames,
            cache_dir,
            incidence_by_zone[int(sample.zone)],
            incidence_fallback_by_zone[int(sample.zone)],
        )
        frame_paths = [Path(cache_dir) / name for name in frames.blob_name]

        def optional_timestamp(name):
            value = getattr(sample, name, None)
            return (
                None
                if value is None or pd.isna(value)
                else pd.Timestamp(value).to_pydatetime()
            )

        return {
            "tile_id": str(sample.tile_id),
            "name": str(sample.name),
            "project_id": int(sample.project_id),
            "project_name": str(getattr(sample, "project_name", "") or ""),
            "imagery_capture_date": pd.Timestamp(
                sample.imagery_capture_date
            ).to_pydatetime(),
            "validation_date": pd.Timestamp(
                sample.validation_date
            ).to_pydatetime(),
            "osm_snapshot_at": pd.Timestamp(
                sample.osm_snapshot_at
            ).to_pydatetime(),
            "zone": int(sample.zone),
            "utm_epsg": int(sample.utm_epsg),
            "minx": int(sample.minx),
            "miny": int(sample.miny),
            "side_m": int(sample.side_m),
            "split": str(sample.split),
            "validation_axis": str(sample.validation_axis),
            "spatial_group_id": str(sample.spatial_group_id),
            "stack_mode": stack_mode,
            "frame_count": len(frame_paths),
            "frame_blobs": frames.blob_name.astype(str).tolist(),
            "frames": [_embedded_image(path) for path in frame_paths],
            "label": _embedded_image(label_path),
            "metadata": metadata.tolist(),
            "task_ids": [int(value) for value in sample.task_ids],
            "imagery_release_id": str(
                getattr(sample, "imagery_release_id", "") or ""
            ),
            "imagery_displayed_at": optional_timestamp(
                "imagery_displayed_at"
            ),
            "imagery_release_date": optional_timestamp(
                "imagery_release_date"
            ),
            "imagery_zoom": int(getattr(sample, "imagery_zoom", 0) or 0),
            "building_count": stats["buildings"],
            "valid_pixels": stats["valid_pixels"],
        }

    def examples():
        rows = list(samples.itertuples())
        with ThreadPoolExecutor(max_workers=workers) as pool:
            yield from pool.map(encode, rows)

    with arrow.staged_build(output_dir, dataset_name, working_dir) as (
        temporary,
        hf_cache,
    ):
        labels_dir = temporary / "labels"
        dataset = Dataset.from_generator(
            examples,
            features=_features(),
            cache_dir=str(hf_cache),
            keep_in_memory=False,
        )
        dataset.save_to_disk(
            str(temporary / "arrow"), max_shard_size=max_shard_size
        )
        index = arrow.write_index(
            dataset,
            temporary,
            [
                "tile_id",
                "name",
                "project_id",
                "imagery_capture_date",
                "validation_date",
                "osm_snapshot_at",
                "zone",
                "utm_epsg",
                "minx",
                "miny",
                "side_m",
                "split",
                "validation_axis",
                "spatial_group_id",
                "stack_mode",
                "frame_count",
                "frame_blobs",
                "task_ids",
                "imagery_release_id",
                "imagery_displayed_at",
                "imagery_release_date",
                "imagery_zoom",
                "building_count",
                "valid_pixels",
            ],
        )
        shard_count, arrow_bytes = arrow.shard_sizes(temporary)
        shutil.rmtree(labels_dir, ignore_errors=True)
        return arrow.finalize(
            temporary,
            output_dir,
            {
                "format": FORMAT,
                "schema_version": SCHEMA_VERSION,
                "dataset_name": dataset_name,
                "stack_mode": stack_mode,
                "records": len(index),
                "projects": sorted(
                    index.project_id.unique().astype(int).tolist()
                ),
                "zones": sorted(index.zone.unique().astype(int).tolist()),
                "side_m": SIDE_M,
                "image_scale_m": S2_SCALE_M,
                "image_pixels": S2_PIXELS,
                "label_scale_m": LABEL_SCALE_M,
                "label_pixels": LABEL_PIXELS,
                "lattice_m": LATTICE_M,
                "split_counts": {
                    key: int(value)
                    for key, value in index.split.value_counts().items()
                },
                "buildings": int(index.building_count.sum()),
                "arrow_shards": shard_count,
                "arrow_bytes": arrow_bytes,
                "target_bands": list(TARGET_BANDS),
                "count_cell_area_factor": COUNT_CELL_AREA_FACTOR,
                "metadata_columns": list(METADATA_COLUMNS),
                "source_tiffs_decoded_during_build": False,
                "created_at": datetime.now(timezone.utc).isoformat(),
                "build_seconds": time.monotonic() - started,
            },
        )


def load_local_dataset(path: Path):
    path = Path(path)
    manifest = json.loads((path / "manifest.json").read_text())
    if (
        manifest.get("format") != FORMAT
        or manifest.get("schema_version") != SCHEMA_VERSION
    ):
        raise ValueError(f"unsupported 540 m HOT dataset at {path}")
    return load_from_disk(str(path / "arrow")), manifest
