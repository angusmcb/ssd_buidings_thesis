"""High-resolution, dated imagery teacher dataset from validated HOT tasks.

The sample grid is the provider's native Web Mercator tile grid. Original
provider JPEG responses are retained unchanged; their ``zoom/tile_x/tile_y``
coordinates supply exact georeferencing without a GeoTIFF transcode. OSM
building polygons and the valid-supervision geometry are embedded as WKB and
rasterized onto that exact grid when a training example is read.

Only Esri tasks with a defensible acquisition date and pinned Wayback release
are accepted. This dataset is intended for private/local use because
redistributing basemap pixels may violate provider terms.
"""
from __future__ import annotations

import hashlib
import io
import json
import math
import time
from collections.abc import Iterable
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
from pathlib import Path

import geopandas as gpd
import numpy as np
import pandas as pd
from datasets import Dataset, Features, Sequence, Value, load_from_disk
from datasets import Image as HFImage
from PIL import Image as PILImage
from rasterio.features import rasterize
from rasterio.transform import from_bounds
from shapely import from_wkb
from shapely.geometry import box
from shapely.ops import unary_union

from ssd_rs.sources import esri_ge_imagery

from . import arrow
from .hot import _zone_for_longitude

FORMAT = "ssd-rs-hr-hot-teacher-arrow"
SCHEMA_VERSION = 6
TARGET_BANDS = ("building_mask", "instance_id", "centroid", "valid_mask")
WEB_MERCATOR_LIMIT = 20037508.342789244
TILE_PIXELS = esri_ge_imagery.TILE_PIXELS


def _slippy_tile(lon: float, lat: float, zoom: int) -> tuple[int, int]:
    lat = min(85.05112878, max(-85.05112878, lat))
    scale = 1 << zoom
    x = math.floor((lon + 180.0) / 360.0 * scale)
    y = math.floor(
        (1.0 - math.asinh(math.tan(math.radians(lat))) / math.pi)
        / 2.0 * scale)
    return max(0, min(scale - 1, x)), max(0, min(scale - 1, y))


def tile_bounds_3857(x: int, y: int, zoom: int) -> tuple[float, float, float, float]:
    width = 2.0 * WEB_MERCATOR_LIMIT / (1 << zoom)
    left = -WEB_MERCATOR_LIMIT + x * width
    right = left + width
    top = WEB_MERCATOR_LIMIT - y * width
    bottom = top - width
    return left, bottom, right, top


def _tiles_for_geometry(geometry_4326, zoom: int):
    minlon, minlat, maxlon, maxlat = geometry_4326.bounds
    minx, maxy = _slippy_tile(minlon, minlat, zoom)
    maxx, miny = _slippy_tile(maxlon, maxlat, zoom)
    for x in range(minx, maxx + 1):
        for y in range(miny, maxy + 1):
            yield x, y


def build_tile_records(
    tasks: gpd.GeoDataFrame,
    *,
    zoom: int = 19,
    projects: Iterable[int] | None = None,
    edge_buffer_m: float = 1.0,
) -> gpd.GeoDataFrame:
    """Dissolve dated task coverage into native Web Mercator tile records.

    Exact task OSM snapshots are part of the dissolve key. This prevents a
    native image tile from combining labels reconstructed at different task
    validation instants.
    """
    if tasks.image_date.isna().any():
        raise ValueError("undated HOT tasks are not accepted")
    if projects is not None:
        wanted = {int(project) for project in projects}
        tasks = tasks[tasks.project_id.astype(int).isin(wanted)]
    records = []
    for task in tasks.to_crs(4326).itertuples():
        imagery = str(getattr(task, "imagery", "") or "")
        release = str(getattr(task, "wayback_release", "") or "")
        if not imagery.startswith("Esri"):
            raise ValueError(
                f"task {task.task_id} does not use supported Esri imagery"
            )
        esri_ge_imagery.release_date_from_label(release)
        release_id = str(getattr(task, "release_id", "") or "")
        if not release_id:
            raise ValueError(
                f"task {task.task_id} has no old-imagery release ID"
            )
        task_zoom = int(zoom)
        task_3857 = gpd.GeoSeries([task.geometry], crs=4326).to_crs(3857).iloc[0]
        for x, y in _tiles_for_geometry(task.geometry, task_zoom):
            tile = box(*tile_bounds_3857(x, y, task_zoom))
            clipped = task_3857.intersection(tile)
            if clipped.is_empty:
                continue
            records.append({
                "project_id": int(task.project_id),
                "task_id": int(task.task_id),
                "label_source_id": str(getattr(
                    task, "source_id", f"hot-{int(task.project_id)}"
                )),
                "label_source_kind": str(getattr(task, "source_kind", "hot")),
                "label_source_estimated": bool(getattr(
                    task, "estimated_source", False
                )),
                "label_source_notes": str(getattr(task, "source_notes", "") or ""),
                "source_csv_sha256": str(getattr(
                    task, "source_csv_sha256", ""
                ) or ""),
                "source_exclusion_csv_sha256": str(getattr(
                    task, "source_exclusion_csv_sha256", ""
                ) or ""),
                "configured_split": str(getattr(task, "split", "train") or "train"),
                "capture_date": pd.Timestamp(task.image_date),
                "image_date_source": str(
                    getattr(task, "image_date_source", "") or ""),
                "source_zoom_method": str(
                    getattr(task, "source_zoom_method", "old-imagery-requested")
                ),
                "source_resolution_m": getattr(
                    task, "source_resolution_m", np.nan),
                "source_accuracy_m": getattr(
                    task, "source_accuracy_m", np.nan),
                "source_provider": str(
                    getattr(task, "source_provider", "") or ""),
                "source_description": str(
                    getattr(task, "source_description", "") or ""),
                "source_min_map_level": getattr(
                    task, "source_min_map_level", None),
                "source_max_map_level": getattr(
                    task, "source_max_map_level", None),
                "imagery": imagery,
                "wayback_release": release,
                "release_id": release_id,
                "mapping_start": pd.Timestamp(task.mapping_start),
                "validation_end": pd.Timestamp(task.validation_end),
                "snapshot_date": pd.Timestamp(task.snapshot_date),
                "osm_snapshot_at": pd.Timestamp(
                    getattr(task, "osm_snapshot_at", task.snapshot_date)
                ),
                "validation_snapshot_at": pd.Timestamp(getattr(
                    task,
                    "validation_snapshot_at",
                    getattr(task, "osm_snapshot_at", task.snapshot_date),
                )),
                "label_snapshot_at": pd.Timestamp(getattr(
                    task,
                    "label_snapshot_at",
                    getattr(task, "osm_snapshot_at", task.snapshot_date),
                )),
                "label_snapshot_policy": str(getattr(
                    task, "label_snapshot_policy", "exact-task-validation"
                ) or "exact-task-validation"),
                "label_snapshot_audit_status": str(getattr(
                    task, "label_snapshot_audit_status", "not-audited"
                ) or "not-audited"),
                "label_snapshot_review_required": bool(getattr(
                    task, "label_snapshot_review_required", False
                )),
                "label_snapshot_review_decision": str(getattr(
                    task, "label_snapshot_review_decision", ""
                ) or ""),
                "label_snapshot_review_notes": str(getattr(
                    task, "label_snapshot_review_notes", ""
                ) or ""),
                "project_name": str(
                    getattr(task, "project_name", "") or ""
                ),
                "country": str(getattr(task, "country", "") or ""),
                "imagery_offset_east_m": getattr(
                    task, "imagery_offset_east_m", np.nan
                ),
                "imagery_offset_north_m": getattr(
                    task, "imagery_offset_north_m", np.nan
                ),
                "imagery_offset_review_status": str(getattr(
                    task, "imagery_offset_review_status", ""
                ) or ""),
                "zoom": task_zoom,
                "tile_x": int(x),
                "tile_y": int(y),
                "geometry": clipped,
            })
    if not records:
        return gpd.GeoDataFrame(
            columns=["record_id", "project_id", "capture_date", "zoom",
                     "tile_x", "tile_y", "geometry"],
            geometry="geometry", crs=3857)

    raw = gpd.GeoDataFrame(records, geometry="geometry", crs=3857)
    keys = [
        "project_id", "capture_date", "osm_snapshot_at", "imagery",
        "wayback_release", "release_id",
        "zoom", "tile_x", "tile_y",
    ]
    dissolved = []
    for key, group in raw.groupby(keys, sort=True, dropna=False):
        configured_splits = set(group.configured_split.astype(str))
        if len(configured_splits) != 1:
            raise ValueError(
                f"tile group disagrees on configured split: {sorted(configured_splits)}"
            )
        valid = unary_union(group.geometry.tolist())
        if edge_buffer_m:
            eroded = valid.buffer(-float(edge_buffer_m))
            if not eroded.is_empty:
                valid = eroded
        (
            project_id, capture_date, osm_snapshot_at, imagery, release,
            release_id, zoom, x, y,
        ) = key
        resolutions = pd.to_numeric(
            group.source_resolution_m, errors="coerce").dropna()
        accuracies = pd.to_numeric(
            group.source_accuracy_m, errors="coerce").dropna()
        validation_by_task = {
            str(int(row.task_id)): pd.Timestamp(
                row.validation_snapshot_at
            ).isoformat()
            for row in group[["task_id", "validation_snapshot_at"]]
            .drop_duplicates("task_id")
            .itertuples(index=False)
        }
        digest = hashlib.sha1(
            f"{project_id}:{pd.Timestamp(capture_date).date()}:"
            f"{pd.Timestamp(osm_snapshot_at).isoformat()}:{zoom}:{x}:{y}:"
            f"{imagery}:{release}".encode()).hexdigest()[:14]
        center_lon = gpd.GeoSeries(
            [valid.centroid], crs=3857).to_crs(4326).iloc[0].x
        dissolved.append({
            "record_id": f"hr-hot-{project_id}-{pd.Timestamp(capture_date):%Y%m%d}-{digest}",
            "project_id": int(project_id),
            "label_source_id": " | ".join(sorted(set(
                group.label_source_id.astype(str)
            ))),
            "label_source_kind": " | ".join(sorted(set(
                group.label_source_kind.astype(str)
            ))),
            "label_source_estimated": bool(
                group.label_source_estimated.astype(bool).any()
            ),
            "label_source_notes": " | ".join(sorted(
                value for value in set(group.label_source_notes.astype(str)) if value
            )),
            "source_csv_sha256": " | ".join(sorted(
                value for value in set(group.source_csv_sha256.astype(str)) if value
            )),
            "source_exclusion_csv_sha256": " | ".join(sorted(
                value for value in set(
                    group.source_exclusion_csv_sha256.astype(str)
                ) if value
            )),
            "configured_split": configured_splits.pop(),
            "capture_date": pd.Timestamp(capture_date),
            "osm_snapshot_at": pd.Timestamp(osm_snapshot_at),
            "label_snapshot_at": pd.Timestamp(osm_snapshot_at),
            "validation_snapshot_start": pd.Timestamp(
                group.validation_snapshot_at.min()
            ),
            "validation_snapshot_end": pd.Timestamp(
                group.validation_snapshot_at.max()
            ),
            "task_validation_snapshot_at_json": json.dumps(
                validation_by_task, sort_keys=True, separators=(",", ":")
            ),
            "label_snapshot_policy": " | ".join(sorted(set(
                group.label_snapshot_policy.astype(str)
            ))),
            "label_snapshot_audit_status": " | ".join(sorted(set(
                group.label_snapshot_audit_status.astype(str)
            ))),
            "label_snapshot_review_required": bool(
                group.label_snapshot_review_required.astype(bool).any()
            ),
            "label_snapshot_review_decision": " | ".join(sorted(
                value for value in set(
                    group.label_snapshot_review_decision.astype(str)
                ) if value
            )),
            "label_snapshot_review_notes": " | ".join(sorted(
                value for value in set(
                    group.label_snapshot_review_notes.astype(str)
                ) if value
            )),
            "project_name": " | ".join(sorted({
                value for value in group.project_name if value
            })),
            "country": " | ".join(sorted({
                value for value in group.country if value
            })),
            "imagery_offset_east_m": pd.to_numeric(
                group.imagery_offset_east_m, errors="coerce"
            ).dropna().iloc[0] if pd.to_numeric(
                group.imagery_offset_east_m, errors="coerce"
            ).notna().any() else None,
            "imagery_offset_north_m": pd.to_numeric(
                group.imagery_offset_north_m, errors="coerce"
            ).dropna().iloc[0] if pd.to_numeric(
                group.imagery_offset_north_m, errors="coerce"
            ).notna().any() else None,
            "imagery_offset_review_status": " | ".join(sorted({
                value for value in group.imagery_offset_review_status if value
            })),
            "zone": _zone_for_longitude(center_lon),
            "zoom": int(zoom),
            "tile_x": int(x),
            "tile_y": int(y),
            "task_ids": sorted(int(value) for value in group.task_id.unique()),
            "image_date_source": " | ".join(sorted(set(group.image_date_source))),
            "source_zoom_method": " | ".join(
                sorted(set(group.source_zoom_method))),
            "source_resolution_m": (
                float(resolutions.min()) if len(resolutions) else None),
            # Conservative when more than one source footprint contributes.
            "source_accuracy_m": (
                float(accuracies.max()) if len(accuracies) else None),
            "source_provider": " | ".join(
                sorted(value for value in set(group.source_provider) if value)),
            "source_description": " | ".join(
                sorted(value for value in set(group.source_description) if value)),
            "source_min_map_level": pd.to_numeric(
                group.source_min_map_level, errors="coerce"
            ).min(),
            "source_max_map_level": pd.to_numeric(
                group.source_max_map_level, errors="coerce"
            ).max(),
            "imagery": str(imagery),
            "wayback_release": str(release),
            "release_id": str(release_id),
            "mapping_start": group.mapping_start.min(),
            "validation_end": group.validation_end.max(),
            "snapshot_date": group.snapshot_date.max(),
            "valid_area_m2": float(valid.area),
            "geometry": valid,
        })
    return gpd.GeoDataFrame(
        dissolved, geometry="geometry", crs=3857).sort_values(
            ["project_id", "capture_date", "zoom", "tile_y", "tile_x"]
        ).reset_index(drop=True)


def _building_candidates(record, buildings_by_snapshot) -> gpd.GeoDataFrame:
    """Return buildings whose polygons intersect the native image tile.

    The valid supervision geometry can be eroded at task boundaries, but the
    label inventory for a record must still include footprints crossing the
    tile edge.  The rasterizer clips those full polygons to the valid mask
    later.  Querying the polygon spatial index also avoids the old centroid
    shortcut, which dropped edge-crossing buildings whose centroid was in a
    neighbouring tile.
    """
    empty = gpd.GeoDataFrame(geometry=[], crs=3857)
    group = buildings_by_snapshot.get(
        (int(record.project_id), pd.Timestamp(record.osm_snapshot_at)),
        empty,
    )
    if group.empty:
        return group
    tile = box(*tile_bounds_3857(
        int(record.tile_x), int(record.tile_y), int(record.zoom)))
    # GeoPandas' STRtree query performs the coarse spatial lookup and the
    # predicate applies the exact GEOS intersection test to the candidates.
    positions = group.sindex.query(tile, predicate="intersects")
    candidates = group.iloc[positions].copy()
    if candidates.empty:
        return candidates
    # Keep the exact predicate explicit: this protects the contract if the
    # index implementation changes to return bounding-box hits only.
    candidates = candidates[candidates.geometry.intersects(tile)].copy()
    if candidates.empty:
        return candidates
    order = [column for column in ("osm_type", "osm_id")
             if column in candidates.columns]
    return candidates.sort_values(order).reset_index(drop=True) if order else candidates


def rasterize_targets(
    *,
    valid_geometry_wkb: bytes,
    building_polygons_wkb: Iterable[bytes],
    tile_x: int,
    tile_y: int,
    zoom: int,
) -> np.ndarray:
    """Derive the four training target bands from embedded vector geometry."""
    bounds = tile_bounds_3857(
        int(tile_x), int(tile_y), int(zoom))
    transform = from_bounds(*bounds, TILE_PIXELS, TILE_PIXELS)
    valid_geometry = from_wkb(valid_geometry_wkb)
    valid = rasterize(
        [(valid_geometry, 1)], out_shape=(TILE_PIXELS, TILE_PIXELS),
        transform=transform, fill=0, dtype="uint8")
    geometries = [from_wkb(value) for value in building_polygons_wkb]
    instance = np.zeros((TILE_PIXELS, TILE_PIXELS), dtype=np.uint16)
    centroid = np.zeros_like(instance)
    shapes = []
    for instance_id, geometry in enumerate(geometries, 1):
        shapes.append((geometry, min(instance_id, 65535)))
        col, row = ~transform * (geometry.centroid.x, geometry.centroid.y)
        row, col = math.floor(row), math.floor(col)
        if 0 <= row < TILE_PIXELS and 0 <= col < TILE_PIXELS and valid[row, col]:
            centroid[row, col] = 1
    if shapes:
        instance = rasterize(
            shapes, out_shape=(TILE_PIXELS, TILE_PIXELS), transform=transform,
            fill=0, dtype="uint16")
    instance *= valid.astype(np.uint16)
    encoded = np.stack([
        (instance > 0).astype(np.uint16), instance, centroid,
        valid.astype(np.uint16),
    ])
    return encoded


def _features() -> Features:
    return Features({
        "record_id": Value("string"),
        "project_id": Value("int32"),
        "label_source_id": Value("string"),
        "label_source_kind": Value("string"),
        "label_source_estimated": Value("bool"),
        "label_source_notes": Value("string"),
        "source_csv_sha256": Value("string"),
        "source_exclusion_csv_sha256": Value("string"),
        "capture_date": Value("timestamp[us]"),
        "osm_snapshot_at": Value("timestamp[us]"),
        "label_snapshot_at": Value("timestamp[us]"),
        "validation_snapshot_start": Value("timestamp[us]"),
        "validation_snapshot_end": Value("timestamp[us]"),
        "task_validation_snapshot_at_json": Value("string"),
        "label_snapshot_policy": Value("string"),
        "label_snapshot_audit_status": Value("string"),
        "label_snapshot_review_required": Value("bool"),
        "label_snapshot_review_decision": Value("string"),
        "label_snapshot_review_notes": Value("string"),
        "project_name": Value("string"),
        "country": Value("string"),
        "imagery_offset_east_m": Value("float32"),
        "imagery_offset_north_m": Value("float32"),
        "imagery_offset_review_status": Value("string"),
        "zone": Value("int16"),
        "zoom": Value("int8"),
        "tile_x": Value("int32"),
        "tile_y": Value("int32"),
        "split": Value("string"),
        "validation_axis": Value("string"),
        # Schema 5 is ordinary JPEG, so Hugging Face can lazily decode it with
        # Pillow. Casting this column to HFImage(decode=False) still returns the
        # exact provider bytes for checksums/audits.
        "image": HFImage(),
        "valid_geometry_wkb": Value("binary"),
        "building_polygons_wkb": Sequence(Value("binary")),
        "building_osm_types": Sequence(Value("string")),
        "building_osm_ids": Sequence(Value("int64")),
        "task_ids": Sequence(Value("int32")),
        "imagery": Value("string"),
        "wayback_release": Value("string"),
        "release_id": Value("string"),
        "image_date_source": Value("string"),
        "source_zoom_method": Value("string"),
        "source_resolution_m": Value("float32"),
        "source_accuracy_m": Value("float32"),
        "source_provider": Value("string"),
        "source_description": Value("string"),
        "source_min_map_level": Value("int8"),
        "source_max_map_level": Value("int8"),
        "source_metadata": Value("string"),
        "source_url": Value("string"),
        "source_id": Value("string"),
        "image_sha256": Value("string"),
        "image_format": Value("string"),
        "image_media_type": Value("string"),
        "image_byte_size": Value("int32"),
        "building_count": Value("int32"),
        "valid_pixels": Value("int32"),
    })


def _validated_jpeg_payload(record) -> bytes:
    """Read and verify one schema-5 image without changing its bytes."""
    if (
        str(record.image_format).lower() != "jpeg"
        or str(record.image_media_type).lower() != "image/jpeg"
    ):
        raise ValueError(
            f"record {record.record_id} is not an original JPEG image"
        )
    payload = Path(record.image_path).read_bytes()
    if len(payload) != int(record.image_byte_size):
        raise ValueError(f"record {record.record_id} image byte size changed")
    if hashlib.sha256(payload).hexdigest() != str(record.image_sha256):
        raise ValueError(f"record {record.record_id} image checksum changed")
    try:
        with PILImage.open(io.BytesIO(payload)) as image:
            valid = (
                str(image.format or "").lower() == "jpeg"
                and image.size == (TILE_PIXELS, TILE_PIXELS)
                and image.mode == "RGB"
            )
            image.verify()
    except (OSError, ValueError) as error:
        raise ValueError(
            f"record {record.record_id} image is not a valid JPEG"
        ) from error
    if not valid:
        raise ValueError(
            f"record {record.record_id} image is not a 256 px RGB JPEG"
        )
    return payload


def _split(
    records: gpd.GeoDataFrame,
    val_fraction: float,
    seed: int = 12345,
    test_projects: Iterable[int] = (),
):
    result = records.copy()
    result["split"] = "train"
    result["validation_axis"] = "none"
    configured = (
        result.configured_split.astype(str)
        if "configured_split" in result
        else pd.Series("train", index=result.index)
    )
    unsupported = set(configured) - {"train", "validation", "test"}
    if unsupported:
        raise ValueError(f"unsupported configured splits: {sorted(unsupported)}")
    test_project_ids = {int(value) for value in test_projects}
    test = configured.eq("test") | result.project_id.astype(int).isin(test_project_ids)
    result.loc[test, ["split", "validation_axis"]] = [
        "test", "configured-source"]
    validation = configured.eq("validation") & ~test
    result.loc[validation, ["split", "validation_axis"]] = [
        "val", "configured-source"]
    train = configured.eq("train") & ~test
    keys = (
        (result.loc[train, "tile_x"] // 8).astype(str) + "_"
        + (result.loc[train, "tile_y"] // 8).astype(str))
    scores = keys.map(lambda key: int(hashlib.sha256(
        f"{seed}:{key}".encode()).hexdigest()[:16], 16) / float(1 << 64))
    is_val = scores < val_fraction
    if val_fraction > 0 and len(scores) and not is_val.any():
        is_val.loc[scores.idxmin()] = True
    if (val_fraction > 0 and "building_count_plan" in result
            and result.loc[is_val.index[is_val], "building_count_plan"].sum() == 0):
        block_counts = result.loc[train].groupby(keys)["building_count_plan"].sum()
        if len(block_counts) and block_counts.max() > 0:
            is_val |= keys.eq(block_counts.idxmax())
    result.loc[is_val.index[is_val], "split"] = "val"
    result.loc[is_val.index[is_val], "validation_axis"] = "spatial"
    return result


def build_local_dataset(
    records: gpd.GeoDataFrame,
    buildings: gpd.GeoDataFrame,
    output_dir: Path,
    *,
    dataset_name: str = "hr-hot-teacher-v1",
    workers: int = 8,
    max_shard_size: str = "2GB",
    val_fraction: float = 0.2,
    failures: list[dict] | None = None,
    test_projects: Iterable[int] = (),
    build_provenance: dict | None = None,
) -> dict:
    """Materialize self-contained Hugging Face Arrow shards."""
    records = records.copy()
    if "label_snapshot_at" not in records:
        records["label_snapshot_at"] = records.osm_snapshot_at
    if "validation_snapshot_start" not in records:
        records["validation_snapshot_start"] = records.osm_snapshot_at
    if "validation_snapshot_end" not in records:
        records["validation_snapshot_end"] = records.osm_snapshot_at
    if "task_validation_snapshot_at_json" not in records:
        records["task_validation_snapshot_at_json"] = records.apply(
            lambda row: json.dumps(
                {
                    str(int(task_id)): pd.Timestamp(
                        row.osm_snapshot_at
                    ).isoformat()
                    for task_id in row.task_ids
                },
                sort_keys=True,
                separators=(",", ":"),
            ),
            axis=1,
        )
    provenance_defaults = {
        "label_snapshot_policy": "exact-task-validation",
        "label_snapshot_audit_status": "not-audited",
        "label_snapshot_review_required": False,
        "label_snapshot_review_decision": "",
        "label_snapshot_review_notes": "",
    }
    for column, default in provenance_defaults.items():
        if column not in records:
            records[column] = default
    buildings_3857 = buildings.to_crs(3857)
    buildings_3857["osm_snapshot_at"] = pd.to_datetime(
        buildings_3857.osm_snapshot_at
    )
    buildings_by_project = {
        (int(project_id), pd.Timestamp(snapshot_at)): group.copy()
        for (project_id, snapshot_at), group in buildings_3857.groupby(
            ["project_id", "osm_snapshot_at"]
        )
    }
    # Build each STRtree before entering the worker pool.  This avoids
    # concurrent lazy-index construction while allowing all records for a
    # snapshot to share the same polygon index.
    for group in buildings_by_project.values():
        _ = group.sindex
    input_record_count = len(records)

    def optional_number(value, cast):
        return None if value is None or pd.isna(value) else cast(value)

    def supervision_stats(record):
        bounds = tile_bounds_3857(
            int(record.tile_x), int(record.tile_y), int(record.zoom))
        transform = from_bounds(*bounds, TILE_PIXELS, TILE_PIXELS)
        valid = rasterize(
            [(record.geometry, 1)], out_shape=(TILE_PIXELS, TILE_PIXELS),
            transform=transform, fill=0, dtype="uint8")
        candidates = _building_candidates(record, buildings_by_project)
        count = len(candidates)
        return int(valid.sum()), count

    rows = list(records.itertuples())
    with ThreadPoolExecutor(max_workers=workers) as pool:
        planned_stats = list(pool.map(supervision_stats, rows))
    records = records.copy()
    records["valid_pixels_plan"] = [value[0] for value in planned_stats]
    records["building_count_plan"] = [value[1] for value in planned_stats]
    records = records[records["valid_pixels_plan"] > 0].reset_index(drop=True)
    if records.empty:
        raise ValueError("all HR records rasterize to an empty supervision mask")
    split_records = _split(
        records, val_fraction, test_projects=test_projects
    )
    started = time.monotonic()

    def encode(record):
        candidates = _building_candidates(record, buildings_by_project)
        image_payload = _validated_jpeg_payload(record)
        osm_types = (candidates.osm_type.astype(str).tolist()
                     if "osm_type" in candidates else [""] * len(candidates))
        osm_ids = (candidates.osm_id.astype("int64").tolist()
                   if "osm_id" in candidates else list(range(len(candidates))))
        return {
            "record_id": record.record_id,
            "project_id": int(record.project_id),
            "label_source_id": str(getattr(
                record, "label_source_id", f"hot-{int(record.project_id)}"
            )),
            "label_source_kind": str(getattr(record, "label_source_kind", "hot")),
            "label_source_estimated": bool(getattr(
                record, "label_source_estimated", False
            )),
            "label_source_notes": str(getattr(record, "label_source_notes", "")),
            "source_csv_sha256": str(getattr(record, "source_csv_sha256", "")),
            "source_exclusion_csv_sha256": str(
                getattr(record, "source_exclusion_csv_sha256", "")
            ),
            "capture_date": pd.Timestamp(record.capture_date).to_pydatetime(),
            "osm_snapshot_at": pd.Timestamp(
                record.osm_snapshot_at
            ).to_pydatetime(),
            "label_snapshot_at": pd.Timestamp(
                record.label_snapshot_at
            ).to_pydatetime(),
            "validation_snapshot_start": pd.Timestamp(
                record.validation_snapshot_start
            ).to_pydatetime(),
            "validation_snapshot_end": pd.Timestamp(
                record.validation_snapshot_end
            ).to_pydatetime(),
            "task_validation_snapshot_at_json": str(
                record.task_validation_snapshot_at_json
            ),
            "label_snapshot_policy": str(record.label_snapshot_policy),
            "label_snapshot_audit_status": str(
                record.label_snapshot_audit_status
            ),
            "label_snapshot_review_required": bool(
                record.label_snapshot_review_required
            ),
            "label_snapshot_review_decision": str(
                record.label_snapshot_review_decision
            ),
            "label_snapshot_review_notes": str(
                record.label_snapshot_review_notes
            ),
            "project_name": str(record.project_name),
            "country": str(record.country),
            "imagery_offset_east_m": getattr(
                record, "imagery_offset_east_m", None
            ),
            "imagery_offset_north_m": getattr(
                record, "imagery_offset_north_m", None
            ),
            "imagery_offset_review_status": str(getattr(
                record, "imagery_offset_review_status", ""
            ) or ""),
            "zone": int(record.zone),
            "zoom": int(record.zoom),
            "tile_x": int(record.tile_x),
            "tile_y": int(record.tile_y),
            "split": str(record.split),
            "validation_axis": str(record.validation_axis),
            "image": {
                "bytes": image_payload,
                "path": Path(record.image_path).name,
            },
            "valid_geometry_wkb": record.geometry.wkb,
            "building_polygons_wkb": [
                geometry.wkb for geometry in candidates.geometry
            ],
            "building_osm_types": osm_types,
            "building_osm_ids": osm_ids,
            "task_ids": [int(value) for value in record.task_ids],
            "imagery": str(record.imagery),
            "wayback_release": str(record.wayback_release),
            "release_id": str(getattr(record, "release_id", "") or ""),
            "image_date_source": str(record.image_date_source),
            "source_zoom_method": str(
                getattr(record, "source_zoom_method", "old-imagery-requested")
            ),
            "source_resolution_m": getattr(
                record, "source_resolution_m", None),
            "source_accuracy_m": getattr(
                record, "source_accuracy_m", None),
            "source_provider": str(
                getattr(record, "source_provider", "") or ""),
            "source_description": str(
                getattr(record, "source_description", "") or ""),
            "source_min_map_level": optional_number(
                getattr(record, "source_min_map_level", None), int
            ),
            "source_max_map_level": optional_number(
                getattr(record, "source_max_map_level", None), int
            ),
            "source_metadata": str(
                getattr(record, "source_metadata", "[]") or "[]"),
            "source_url": str(record.source_url),
            "source_id": str(record.source_id),
            "image_sha256": str(record.image_sha256),
            "image_format": str(record.image_format),
            "image_media_type": str(record.image_media_type),
            "image_byte_size": int(record.image_byte_size),
            "building_count": len(candidates),
            "valid_pixels": int(record.valid_pixels_plan),
        }

    def examples():
        rows = list(split_records.itertuples())
        with ThreadPoolExecutor(max_workers=workers) as pool:
            yield from pool.map(encode, rows)

    with arrow.staged_build(output_dir, dataset_name) as (temporary, hf_cache):
        dataset = Dataset.from_generator(
            examples, features=_features(), cache_dir=str(hf_cache),
            keep_in_memory=False)
        dataset.save_to_disk(str(temporary / "arrow"),
                             max_shard_size=max_shard_size)
        index = dataset.remove_columns([
            "image", "valid_geometry_wkb", "building_polygons_wkb",
            "building_osm_types", "building_osm_ids",
        ]).to_pandas()
        index.to_parquet(temporary / "index.parquet", index=False)
        return arrow.finalize(temporary, output_dir, {
            "format": FORMAT,
            "schema_version": SCHEMA_VERSION,
            "dataset_name": dataset_name,
            "dated_only": True,
            "private_imagery": True,
            "redistribution": "not-cleared",
            "native_tile_grid": "WebMercatorQuad",
            "tile_pixels": TILE_PIXELS,
            "stored_imagery": "unchanged-provider-tile-bytes",
            "image_georeferencing": "WebMercatorQuad zoom/tile_x/tile_y",
            "image_format_counts": {
                str(key): int(value)
                for key, value in index.image_format.value_counts().items()
            },
            "image_bytes": int(index.image_byte_size.sum()),
            "stored_labels": "building-polygons-wkb-epsg3857",
            "derived_target_bands": list(TARGET_BANDS),
            "records": len(index),
            "projects": sorted(index.project_id.unique().astype(int).tolist()),
            "label_sources": sorted(index.label_source_id.unique().tolist()),
            "source_csv_sha256": sorted(
                value for value in index.source_csv_sha256.unique() if value
            ),
            "source_exclusion_csv_sha256": sorted(
                value for value in index.source_exclusion_csv_sha256.unique() if value
            ),
            "build_provenance": build_provenance or {},
            "test_projects": sorted(
                int(value) for value in index.loc[
                    index.split.eq("test"), "project_id"
                ].unique()
            ),
            "test_label_sources": sorted(
                index.loc[index.split.eq("test"), "label_source_id"].unique()
            ),
            "capture_date_min": pd.Timestamp(index.capture_date.min()).isoformat(),
            "capture_date_max": pd.Timestamp(index.capture_date.max()).isoformat(),
            "label_snapshot_policy_counts": {
                str(key): int(value)
                for key, value in index.label_snapshot_policy.value_counts().items()
            },
            "snapshot_review_required_records": int(
                index.label_snapshot_review_required.astype(bool).sum()
            ),
            "split_counts": {
                key: int(value) for key, value in index.split.value_counts().items()
            },
            "buildings": int(index.building_count.sum()),
            "failed_downloads": sum(
                int(failure.get("records_omitted", 1))
                for failure in (failures or [])),
            "records_dropped_zero_valid": input_record_count - len(records),
            "created_at": datetime.now(timezone.utc).isoformat(),
            "build_seconds": time.monotonic() - started,
        }, extra_files={"failures.json": failures or []})


def load_local_dataset(path: Path):
    path = Path(path)
    manifest = json.loads((path / "manifest.json").read_text())
    if (manifest.get("format") != FORMAT
            or manifest.get("schema_version") != SCHEMA_VERSION):
        raise ValueError(f"unsupported HR HOT teacher dataset at {path}")
    return load_from_disk(str(path / "arrow")), manifest


def decode_example(example: dict) -> tuple[np.ndarray, np.ndarray]:
    """Decode imagery and rasterize vector supervision on demand."""
    image_value = example["image"]
    if not isinstance(image_value, PILImage.Image):
        raise TypeError("schema-5 image must be Hugging Face decoded JPEG")
    pixels = np.asarray(image_value.convert("RGB"), dtype=np.uint8)
    rgb = pixels.transpose(2, 0, 1).astype(np.float32) / 255.0
    target = rasterize_targets(
        valid_geometry_wkb=example["valid_geometry_wkb"],
        building_polygons_wkb=example["building_polygons_wkb"],
        tile_x=example["tile_x"], tile_y=example["tile_y"],
        zoom=example["zoom"],
    )
    return rgb, target


class HRHotTeacherDataset:
    """Minimal PyTorch adapter for HR teacher segmentation/detection work."""

    def __init__(self, path: Path, *, split: str, limit: int | None = None):
        shards, self.manifest = load_local_dataset(path)
        index = pd.read_parquet(Path(path) / "index.parquet")
        positions = np.flatnonzero(index.split.eq(split).to_numpy())
        if limit is not None:
            positions = positions[:limit]
        if not len(positions):
            raise ValueError(f"dataset contains no {split} records")
        self.arrow = shards.select(positions.tolist())
        self.index = index.iloc[positions].reset_index(drop=True)

    def __len__(self) -> int:
        return len(self.arrow)

    def __getitem__(self, index: int):
        import torch

        image, target = decode_example(self.arrow[int(index)])
        return (torch.from_numpy(image.copy()),
                torch.from_numpy(target.astype(np.float32)))
