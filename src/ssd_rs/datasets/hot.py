"""Dated HOT/OSM supervision on the frozen Sentinel-2 patch grid.

The trainable unit is a ``(campaign, capture date, 1200 m patch)`` record:
Sentinel-2 frames, a four-band target TIFF, and full temporal provenance.
Undated tasks are rejected.  There is deliberately no metadata-only dataset
configuration: the Parquet index is the searchable view of real training
records.

Target TIFF band order and storage:

1. building presence (uint16, value / 10000);
2. centroid count density (uint16, value / 10000; integral x64 = buildings);
3. height in centimetres (zero: HOT has no height supervision);
4. valid supervision mask (uint16, 0 or 10000).
"""
from __future__ import annotations

import hashlib
import json
import math
import shutil
import time
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
from pathlib import Path
from typing import Iterable, TYPE_CHECKING

import geopandas as gpd
import numpy as np
import pandas as pd
import pyproj
import rasterio
from datasets import Dataset, Features, Image, Sequence, Value, load_from_disk
from rasterio.features import rasterize
from rasterio.transform import from_origin
from shapely.geometry import box
from shapely.ops import unary_union

from ..config import (
    COUNT_CELL_AREA_FACTOR,
    HOT_S2_PREFIX,
    LABEL_PX,
    LABEL_SCALE,
    PATCH_M,
    X0,
    Y0,
    tiff_creation_options,
)
from ..training import data as training_data
from ..training.data import frame_metadata, select_stack_frames
from . import arrow
from .schema import METADATA_COLUMNS, META_CHANNELS

if TYPE_CHECKING:
    from google.cloud.storage import Bucket


FORMAT = "ssd-rs-dated-hot-arrow"
SCHEMA_VERSION = 1
TARGET_BANDS = ("presence", "count_density", "height", "valid_mask")


def _zone_for_longitude(longitude: float) -> int:
    return int(math.floor((longitude + 180.0) / 6.0) + 1)


def _patch_floor(value: float, anchor: int) -> int:
    return int(anchor + math.floor((value - anchor) / PATCH_M) * PATCH_M)


def _normalize_dates(frame: gpd.GeoDataFrame) -> gpd.GeoDataFrame:
    result = frame.copy()
    for column in (
        "image_date", "mapping_start", "validation_end", "snapshot_date",
        "osm_snapshot_at", "validation_snapshot_at", "label_snapshot_at",
    ):
        if column in result:
            result[column] = pd.to_datetime(result[column], errors="coerce")
    return result


def load_dated_hot(tasks_path: Path, buildings_path: Path) \
        -> tuple[gpd.GeoDataFrame, gpd.GeoDataFrame]:
    """Load source vectors and enforce the dated-only contract."""
    def read(path: Path) -> gpd.GeoDataFrame:
        return (
            gpd.read_parquet(path)
            if Path(path).suffix.lower() in {".parquet", ".geoparquet"}
            else gpd.read_file(path)
        ).to_crs(4326)

    tasks = _normalize_dates(read(tasks_path))
    buildings = _normalize_dates(read(buildings_path))
    required_tasks = {
        "project_id", "task_id", "image_date", "mapping_start",
        "validation_end", "snapshot_date", "geometry",
    }
    missing = required_tasks - set(tasks.columns)
    if missing:
        raise ValueError(f"HOT tasks are missing columns: {sorted(missing)}")
    required_buildings = {"project_id", "osm_id", "geometry"}
    missing = required_buildings - set(buildings.columns)
    if missing:
        raise ValueError(f"HOT buildings are missing columns: {sorted(missing)}")
    if tasks.image_date.isna().any():
        examples = tasks.loc[tasks.image_date.isna(), ["project_id", "task_id"]]
        raise ValueError(
            "undated HOT tasks are not accepted by this dataset "
            f"(examples: {examples.head(3).to_dict('records')})"
        )
    if not tasks.geometry.is_valid.all() or not buildings.geometry.is_valid.all():
        raise ValueError("HOT source contains invalid geometries")
    return tasks, buildings


def _iter_patch_cells(geometry, zone: int):
    minx, miny, maxx, maxy = geometry.bounds
    x = _patch_floor(minx, X0)
    while x < maxx:
        y = _patch_floor(miny, Y0)
        while y < maxy:
            cell = box(x, y, x + PATCH_M, y + PATCH_M)
            if geometry.intersects(cell):
                yield x, y, cell
            y += PATCH_M
        x += PATCH_M


def build_patch_records(
    tasks: gpd.GeoDataFrame,
    *,
    projects: Iterable[int] | None = None,
    edge_buffer_m: float = 8.0,
) -> gpd.GeoDataFrame:
    """Intersect dated task coverage with the frozen grid.

    Tasks from the same project/capture date that touch one patch are dissolved
    into one valid-supervision geometry.  The geometry is eroded before
    rasterization so task boundaries are never trained as background.
    """
    if projects is not None:
        wanted = {int(project) for project in projects}
        tasks = tasks[tasks.project_id.astype(int).isin(wanted)].copy()
    records = []
    for project_id, project in tasks.groupby("project_id"):
        longitude = float(project.geometry.union_all().centroid.x)
        zone = _zone_for_longitude(longitude)
        projected = project.to_crs(32600 + zone)
        for capture_date, dated in projected.groupby("image_date"):
            capture_date = pd.Timestamp(capture_date)
            for task in dated.itertuples():
                for minx, miny, cell in _iter_patch_cells(task.geometry, zone):
                    intersection = task.geometry.intersection(cell)
                    if not intersection.is_empty:
                        records.append({
                            "project_id": int(project_id),
                            "task_id": int(task.task_id),
                            "capture_date": capture_date,
                            "zone": zone,
                            "minx": minx,
                            "miny": miny,
                            "name": f"{zone}N_{minx}_{miny}_{PATCH_M}",
                            "geometry": intersection,
                            "mapping_start": pd.Timestamp(task.mapping_start),
                            "validation_end": pd.Timestamp(task.validation_end),
                            "snapshot_date": pd.Timestamp(task.snapshot_date),
                            "imagery": str(getattr(task, "imagery", "") or ""),
                            "image_date_source": str(
                                getattr(task, "image_date_source", "") or ""),
                            "source_resolution_m": getattr(
                                task, "source_resolution_m", np.nan),
                            "source_accuracy_m": getattr(
                                task, "source_accuracy_m", np.nan),
                            "source_provider": str(
                                getattr(task, "source_provider", "") or ""),
                            "source_max_zoom": getattr(
                                task, "source_max_zoom", np.nan),
                        })
    if not records:
        return gpd.GeoDataFrame(
            columns=["record_id", "project_id", "capture_date", "zone",
                     "minx", "miny", "name", "geometry"],
            geometry="geometry", crs=4326)

    # Each project stays in one UTM zone, but GeoPandas needs one CRS at a time.
    dissolved = []
    raw = pd.DataFrame(records)
    for zone, zoned in raw.groupby("zone"):
        frame = gpd.GeoDataFrame(zoned, geometry="geometry", crs=32600 + int(zone))
        keys = ["project_id", "capture_date", "zone", "minx", "miny", "name"]
        for key, grouped in frame.groupby(keys, sort=True):
            valid = unary_union(grouped.geometry.tolist())
            if edge_buffer_m:
                eroded = valid.buffer(-float(edge_buffer_m))
                if not eroded.is_empty:
                    valid = eroded
            project_id, capture_date, zone_value, minx, miny, name = key
            source_resolution = pd.to_numeric(
                grouped.source_resolution_m, errors="coerce").dropna()
            source_accuracy = pd.to_numeric(
                grouped.source_accuracy_m, errors="coerce").dropna()
            source_max_zoom = pd.to_numeric(
                grouped.source_max_zoom, errors="coerce").dropna()
            digest = hashlib.sha1(
                f"{project_id}:{pd.Timestamp(capture_date).date()}:{name}".encode()
            ).hexdigest()[:12]
            dissolved.append({
                "record_id": f"hot-{project_id}-{pd.Timestamp(capture_date):%Y%m%d}-{digest}",
                "project_id": int(project_id),
                "capture_date": pd.Timestamp(capture_date),
                "zone": int(zone_value),
                "minx": int(minx),
                "miny": int(miny),
                "name": str(name),
                "task_ids": sorted(int(value) for value in grouped.task_id.unique()),
                "mapping_start": grouped.mapping_start.min(),
                "validation_end": grouped.validation_end.max(),
                "snapshot_date": grouped.snapshot_date.max(),
                "imagery": " | ".join(sorted(set(grouped.imagery))),
                "image_date_source": " | ".join(
                    sorted(set(grouped.image_date_source))),
                "source_resolution_m": (
                    float(source_resolution.min())
                    if not source_resolution.empty else np.nan),
                "source_accuracy_m": (
                    float(source_accuracy.max())
                    if not source_accuracy.empty else np.nan),
                "source_provider": " | ".join(
                    sorted(value for value in set(grouped.source_provider)
                           if value)),
                "source_max_zoom": (
                    int(source_max_zoom.max())
                    if not source_max_zoom.empty else None),
                "valid_area_m2": float(valid.area),
                "geometry": valid,
            })
    result = gpd.GeoDataFrame(dissolved, geometry="geometry", crs=None)
    # Mixed UTM geometries intentionally have no single CRS. Zone identifies
    # the CRS of each row and all consumers group by it.
    return result.sort_values(
        ["project_id", "capture_date", "zone", "miny", "minx"]
    ).reset_index(drop=True)


def _project_buildings(buildings: gpd.GeoDataFrame, project_id: int, zone: int):
    selected = buildings[buildings.project_id.astype(int).eq(int(project_id))]
    return selected.to_crs(32600 + zone)


def write_target_tiff(
    record,
    buildings: gpd.GeoDataFrame,
    destination: Path,
) -> dict:
    """Rasterize one HOT record into the model's four target channels."""
    zone = int(record.zone)
    transform = from_origin(
        int(record.minx), int(record.miny) + PATCH_M, LABEL_SCALE, LABEL_SCALE)
    valid_geometry = record.geometry
    valid = rasterize(
        [(valid_geometry, 1)], out_shape=(LABEL_PX, LABEL_PX),
        transform=transform, fill=0, dtype="uint8")

    candidates = _project_buildings(buildings, int(record.project_id), zone)
    if not candidates.empty:
        centroids = candidates.geometry.centroid
        keep = centroids.map(valid_geometry.covers)
        candidates = candidates[keep].copy()
    presence = rasterize(
        [(geometry, 1) for geometry in candidates.geometry],
        out_shape=(LABEL_PX, LABEL_PX), transform=transform,
        fill=0, dtype="uint8") if len(candidates) else np.zeros(
            (LABEL_PX, LABEL_PX), dtype=np.uint8)
    presence *= valid

    # Match the OBT count units already used by the trainer: a map integral
    # multiplied by COUNT_CELL_AREA_FACTOR is a building count.
    count = np.zeros((LABEL_PX, LABEL_PX), dtype=np.float32)
    inverse = ~transform
    for centroid in candidates.geometry.centroid:
        col_f, row_f = inverse * (centroid.x, centroid.y)
        row, col = int(math.floor(row_f)), int(math.floor(col_f))
        if 0 <= row < LABEL_PX and 0 <= col < LABEL_PX and valid[row, col]:
            count[row, col] += 1.0 / COUNT_CELL_AREA_FACTOR

    encoded = np.stack([
        presence.astype(np.uint16) * 10000,
        np.rint(count * 10000).clip(0, 65535).astype(np.uint16),
        np.zeros_like(presence, dtype=np.uint16),
        valid.astype(np.uint16) * 10000,
    ])
    destination.parent.mkdir(parents=True, exist_ok=True)
    partial = destination.with_name(destination.name + ".part")
    with rasterio.open(
        partial, "w", driver="GTiff", width=LABEL_PX, height=LABEL_PX,
        count=len(TARGET_BANDS), dtype="uint16", crs=f"EPSG:326{zone}",
        transform=transform, nodata=0, **tiff_creation_options(LABEL_PX),
    ) as dataset:
        dataset.write(encoded)
        dataset.descriptions = TARGET_BANDS
        dataset.update_tags(
            LABEL_SOURCE="HOT/OSM",
            PROJECT_ID=str(int(record.project_id)),
            CAPTURE_DATE=pd.Timestamp(record.capture_date).date().isoformat(),
            RECORD_ID=str(record.record_id),
            COUNT_CELL_AREA_FACTOR=str(COUNT_CELL_AREA_FACTOR),
        )
    partial.replace(destination)
    return {
        "buildings": int(len(candidates)),
        "valid_pixels": int(valid.sum()),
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
    """Select a retrospective or strictly causal stack at an arbitrary date."""
    if mode not in {"retrospective", "causal"}:
        raise ValueError("mode must be 'retrospective' or 'causal'")
    anchor = pd.Timestamp(anchor)
    window = [
        (pd.Timestamp(stamp), path) for stamp, path in frames
        if abs((pd.Timestamp(stamp) - anchor).days) < half_window_days
    ]
    if mode == "retrospective":
        return select_stack_frames(window, anchor, t_frames)
    past = sorted(
        (frame for frame in window if frame[0] <= anchor),
        key=lambda frame: frame[0])
    return past[-t_frames:]


def frame_listings(bucket: "Bucket", records: gpd.GeoDataFrame) -> dict[tuple[int, str], list]:
    """List each unique archive patch folder once."""
    keys = sorted({(int(row.zone), str(row.name)) for row in records.itertuples()})

    def one(key):
        zone, name = key
        blobs = bucket.list_blobs(prefix=f"{HOT_S2_PREFIX}/z{zone}/{name}/")
        return key, [blob for blob in blobs if blob.name.endswith(".tif")]

    with ThreadPoolExecutor(max_workers=24) as pool:
        return dict(pool.map(one, keys))


def _blob_frames(blobs) -> list[tuple[pd.Timestamp, str]]:
    frames = []
    for blob in blobs:
        name = blob.name if hasattr(blob, "name") else str(blob)
        stamp = pd.to_datetime(
            name.rsplit("/", 1)[-1][:15], format="%Y%m%dT%H%M%S",
            errors="coerce")
        if not pd.isna(stamp):
            frames.append((pd.Timestamp(stamp), name))
    return sorted(frames)


def resolve_record_frames(
    records: gpd.GeoDataFrame,
    listings: dict,
    *,
    mode: str,
    t_frames: int,
    half_window_days: int,
    min_frames: int,
) -> tuple[gpd.GeoDataFrame, pd.DataFrame]:
    """Freeze exact frame choices and omit records without adequate coverage."""
    if min_frames < 1 or min_frames > t_frames:
        raise ValueError("min_frames must be between 1 and t_frames")
    kept, rows = [], []
    for record in records.itertuples():
        blobs = listings.get((int(record.zone), str(record.name)), [])
        stack = select_dated_stack_frames(
            _blob_frames(blobs), pd.Timestamp(record.capture_date),
            mode=mode, t_frames=t_frames, half_window_days=half_window_days)
        if len(stack) < min_frames:
            continue
        kept.append(record.Index)
        rows.extend({
            "record_id": record.record_id,
            "position": position,
            "timestamp": stamp,
            "blob_name": blob_name,
        } for position, (stamp, blob_name) in enumerate(stack))
    return records.loc[kept].reset_index(drop=True), pd.DataFrame(rows)


def download_frames(
    bucket: "Bucket",
    frame_manifest: pd.DataFrame,
    cache_dir: Path,
    *,
    workers: int = 32,
) -> int:
    names = list(dict.fromkeys(frame_manifest.blob_name.astype(str)))
    missing = [name for name in names if not (cache_dir / name).is_file()]

    def one(name: str):
        destination = cache_dir / name
        destination.parent.mkdir(parents=True, exist_ok=True)
        partial = destination.with_name(destination.name + ".part")
        bucket.blob(name).download_to_filename(partial)
        partial.replace(destination)

    with ThreadPoolExecutor(max_workers=workers) as pool:
        list(pool.map(one, missing))
    return len(missing)


def _features() -> Features:
    return Features({
        "record_id": Value("string"),
        "name": Value("string"),
        "capture_date": Value("timestamp[us]"),
        "project_id": Value("int32"),
        "zone": Value("int16"),
        "minx": Value("int32"),
        "miny": Value("int32"),
        "split": Value("string"),
        "validation_axis": Value("string"),
        "stack_mode": Value("string"),
        "frame_count": Value("int8"),
        "frame_blobs": Sequence(Value("string")),
        "frames": Sequence(Image(decode=False)),
        "label": Image(decode=False),
        "metadata": Sequence(Sequence(Value("float32"), length=META_CHANNELS)),
        "task_ids": Sequence(Value("int32")),
        "mapping_start": Value("timestamp[us]"),
        "validation_end": Value("timestamp[us]"),
        "snapshot_date": Value("timestamp[us]"),
        "image_date_source": Value("string"),
        "imagery": Value("string"),
        "source_resolution_m": Value("float32"),
        "source_accuracy_m": Value("float32"),
        "source_provider": Value("string"),
        "source_max_zoom": Value("int16"),
        "building_count": Value("int32"),
        "valid_pixels": Value("int32"),
    })


def _embedded_image(path: Path) -> dict:
    return {"bytes": path.read_bytes(), "path": path.name}


def _record_metadata(
    record,
    frame_rows: pd.DataFrame,
    cache_dir: Path,
    incidence: dict[str, tuple[float, float]],
    incidence_fallback: tuple[float, float],
) -> np.ndarray:
    transformer = pyproj.Transformer.from_crs(
        32600 + int(record.zone), 4326, always_xy=True)
    lon, lat = transformer.transform(
        int(record.minx) + PATCH_M / 2, int(record.miny) + PATCH_M / 2)
    anchor = pd.Timestamp(record.capture_date)
    metadata = []
    for frame in frame_rows.sort_values("position").itertuples():
        path = cache_dir / frame.blob_name
        granules = training_data.frame_granules(path).split(",")
        angles = [incidence[g] for g in granules if g in incidence]
        metadata.append(frame_metadata(
            pd.Timestamp(frame.timestamp), anchor, angles,
            incidence_fallback, lon, lat))
    return np.asarray(metadata, dtype=np.float32)


def _spatial_split(records: gpd.GeoDataFrame, *, val_fraction: float = 0.2,
                   block_km: int = 4, seed: int = 12345) -> pd.DataFrame:
    """Zone 35 is held-out test; zone 36 uses deterministic spatial train/val."""
    if not 0 <= val_fraction < 1:
        raise ValueError("val_fraction must be in [0, 1)")
    result = records.copy()
    result["split"] = "train"
    result["validation_axis"] = "none"
    result.loc[result.zone.astype(int).eq(35), ["split", "validation_axis"]] = [
        "test", "spatial-zone"]
    zone36 = result.zone.astype(int).eq(36)
    blocks = (
        (result.loc[zone36, "minx"] // (block_km * 1000)).astype(str)
        + "_" +
        (result.loc[zone36, "miny"] // (block_km * 1000)).astype(str)
    )
    unique = sorted(set(blocks))
    val = {
        block for block in unique
        if int(hashlib.sha256(f"{seed}:{block}".encode()).hexdigest()[:16], 16)
        / float(1 << 64) < val_fraction
    }
    selected = zone36.copy()
    selected.loc[:] = False
    selected.loc[blocks.index] = blocks.isin(val)
    result.loc[selected, ["split", "validation_axis"]] = ["val", "spatial"]
    return result


def build_local_dataset(
    records: gpd.GeoDataFrame,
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
    val_fraction: float = 0.2,
) -> dict:
    """Write a self-contained, trainable dated HOT Arrow dataset."""
    if stack_mode not in {"retrospective", "causal"}:
        raise ValueError("invalid stack mode")
    started = time.monotonic()
    split_records = _spatial_split(records, val_fraction=val_fraction)
    frame_groups = {
        record_id: group.copy()
        for record_id, group in frame_manifest.groupby("record_id", sort=False)
    }
    labels_dir: Path | None = None

    def encode(record):
        label_path = labels_dir / f"{record.record_id}.tif"
        stats = write_target_tiff(record, buildings, label_path)
        frames = frame_groups[record.record_id].sort_values("position")
        metadata = _record_metadata(
            record, frames, cache_dir,
            incidence_by_zone[int(record.zone)],
            incidence_fallback_by_zone[int(record.zone)])
        frame_paths = [cache_dir / name for name in frames.blob_name]
        return {
            "record_id": record.record_id,
            "name": record.name,
            "capture_date": pd.Timestamp(record.capture_date).to_pydatetime(),
            "project_id": int(record.project_id),
            "zone": int(record.zone),
            "minx": int(record.minx),
            "miny": int(record.miny),
            "split": str(record.split),
            "validation_axis": str(record.validation_axis),
            "stack_mode": stack_mode,
            "frame_count": len(frame_paths),
            "frame_blobs": frames.blob_name.astype(str).tolist(),
            "frames": [_embedded_image(path) for path in frame_paths],
            "label": _embedded_image(label_path),
            "metadata": metadata.tolist(),
            "task_ids": [int(value) for value in record.task_ids],
            "mapping_start": pd.Timestamp(record.mapping_start).to_pydatetime(),
            "validation_end": pd.Timestamp(record.validation_end).to_pydatetime(),
            "snapshot_date": pd.Timestamp(record.snapshot_date).to_pydatetime(),
            "image_date_source": str(record.image_date_source),
            "imagery": str(record.imagery),
            "source_resolution_m": (None if pd.isna(record.source_resolution_m)
                                    else float(record.source_resolution_m)),
            "source_accuracy_m": (None if pd.isna(record.source_accuracy_m)
                                  else float(record.source_accuracy_m)),
            "source_provider": str(record.source_provider or ""),
            "source_max_zoom": (None if pd.isna(record.source_max_zoom)
                                else int(record.source_max_zoom)),
            "building_count": stats["buildings"],
            "valid_pixels": stats["valid_pixels"],
        }

    def examples():
        rows = list(split_records.itertuples())
        with ThreadPoolExecutor(max_workers=workers) as pool:
            for index, value in enumerate(pool.map(encode, rows), 1):
                if index == 1 or index % 50 == 0 or index == len(rows):
                    print(f"embedded {index}/{len(rows)} HOT records", flush=True)
                yield value

    with arrow.staged_build(output_dir, dataset_name, working_dir) as (
            temporary, hf_cache):
        labels_dir = temporary / "labels"
        dataset = Dataset.from_generator(
            examples, features=_features(), cache_dir=str(hf_cache),
            keep_in_memory=False)
        generated_records = len(dataset)
        dataset = dataset.filter(
            lambda valid_pixels: valid_pixels > 0,
            input_columns=["valid_pixels"],
            desc="Dropping HOT records with no rasterized supervision",
        )
        zero_valid_records_omitted = generated_records - len(dataset)
        if not len(dataset):
            raise ValueError("no HOT records contain rasterized supervision")
        dataset.save_to_disk(str(temporary / "arrow"), max_shard_size=max_shard_size)
        index = arrow.write_index(dataset, temporary, [
            "record_id", "name", "capture_date", "project_id", "zone",
            "minx", "miny", "split", "validation_axis", "stack_mode",
            "frame_count", "frame_blobs", "task_ids", "mapping_start",
            "validation_end", "snapshot_date", "image_date_source",
            "source_resolution_m", "source_accuracy_m", "source_provider",
            "source_max_zoom",
            "building_count", "valid_pixels",
        ])
        shard_count, arrow_bytes = arrow.shard_sizes(temporary)
        # The label TIFFs are now embedded in the shards; the staging copies
        # would otherwise double the dataset's label bytes on disk.
        shutil.rmtree(labels_dir, ignore_errors=True)
        return arrow.finalize(temporary, output_dir, {
            "format": FORMAT,
            "schema_version": SCHEMA_VERSION,
            "dataset_name": dataset_name,
            "stack_mode": stack_mode,
            "dated_only": True,
            "records": len(index),
            "source_records": generated_records,
            "zero_valid_records_omitted": zero_valid_records_omitted,
            "projects": sorted(index.project_id.unique().astype(int).tolist()),
            "zones": sorted(index.zone.unique().astype(int).tolist()),
            "capture_date_min": pd.Timestamp(index.capture_date.min()).isoformat(),
            "capture_date_max": pd.Timestamp(index.capture_date.max()).isoformat(),
            "split_counts": {
                split: int(count) for split, count in index.split.value_counts().items()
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
        })


def load_local_dataset(path: Path):
    path = Path(path)
    manifest = json.loads((path / "manifest.json").read_text())
    if manifest.get("format") != FORMAT or \
            manifest.get("schema_version") != SCHEMA_VERSION:
        raise ValueError(f"unsupported dated HOT dataset at {path}")
    return load_from_disk(str(path / "arrow")), manifest
