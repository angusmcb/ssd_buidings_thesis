"""Index existing native Esri task mosaics against canonical 540 m samples.

The selected HOT acquisition already stores zoom-17, release-pinned task
mosaics as complete WebMercatorQuad tiles. This module inventories those local
pixels once and builds a many-to-many relation from canonical ``tile_id``
samples to provider-native 256 px tiles. No imagery is reprojected or
downloaded.
"""
from __future__ import annotations

import math
import hashlib
import io
import json
import shutil
import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path

import geopandas as gpd
import numpy as np
import pandas as pd
import rasterio
import shapely
from datasets import Dataset, Features, Image as HFImage, Sequence, Value, load_from_disk
from PIL import Image
from rasterio.features import rasterize
from rasterio.windows import Window
from shapely.geometry import box

from . import arrow
from . import hot540
from .hot_hr import TILE_PIXELS, WEB_MERCATOR_LIMIT, tile_bounds_3857


TEACHER_TARGET_BANDS = (
    "building_mask",
    "instance_id",
    "centroid",
    "valid_mask",
)
FORMAT = "ssd-rs-hot-540-esri-teacher-arrow"
SCHEMA_VERSION = 1


@dataclass(frozen=True)
class EsriNativeIndex:
    """Unique source windows and their canonical sample memberships."""

    native_tiles: gpd.GeoDataFrame
    memberships: pd.DataFrame
    failures: pd.DataFrame


def _tile_width(zoom: int) -> float:
    return 2.0 * WEB_MERCATOR_LIMIT / (1 << int(zoom))


def _tile_range(geometry, zoom: int) -> tuple[range, range]:
    width = _tile_width(zoom)
    minx, miny, maxx, maxy = geometry.bounds
    x0 = math.floor((minx + WEB_MERCATOR_LIMIT) / width)
    x1 = math.floor(
        (math.nextafter(maxx, -math.inf) + WEB_MERCATOR_LIMIT) / width
    )
    y0 = math.floor((WEB_MERCATOR_LIMIT - maxy) / width)
    y1 = math.floor(
        (WEB_MERCATOR_LIMIT - math.nextafter(miny, math.inf)) / width
    )
    return range(x0, x1 + 1), range(y0, y1 + 1)


def _source_tile_windows(
    path: Path,
    *,
    project_id: int,
    release_id: str,
    displayed_at,
    release_date,
    zoom: int,
) -> list[dict]:
    with rasterio.open(path) as source:
        if source.crs is None or source.crs.to_epsg() != 3857:
            raise ValueError(f"Esri source is not EPSG:3857: {path}")
        if source.count != 3:
            raise ValueError(f"Esri source is not RGB: {path}")
        if source.width % TILE_PIXELS or source.height % TILE_PIXELS:
            raise ValueError(f"Esri source is not provider-tile aligned: {path}")
        provider_width = _tile_width(zoom)
        expected_resolution = provider_width / TILE_PIXELS
        if not math.isclose(
            source.transform.a,
            expected_resolution,
            rel_tol=0,
            abs_tol=1e-8,
        ) or not math.isclose(
            -source.transform.e,
            expected_resolution,
            rel_tol=0,
            abs_tol=1e-8,
        ):
            raise ValueError(f"unexpected Esri pixel resolution: {path}")
        start_x = round(
            (source.bounds.left + WEB_MERCATOR_LIMIT) / provider_width
        )
        start_y = round(
            (WEB_MERCATOR_LIMIT - source.bounds.top) / provider_width
        )
        expected_left, _, _, expected_top = tile_bounds_3857(
            start_x, start_y, zoom
        )
        if not math.isclose(
            source.bounds.left, expected_left, rel_tol=0, abs_tol=1e-6
        ) or not math.isclose(
            source.bounds.top, expected_top, rel_tol=0, abs_tol=1e-6
        ):
            raise ValueError(f"Esri source origin is off the native grid: {path}")
        tags = source.tags()
        recorded_displayed = tags.get("DISPLAYED_AT")
        if recorded_displayed and pd.Timestamp(recorded_displayed) != pd.Timestamp(
            displayed_at
        ):
            raise ValueError(f"displayed-at mismatch in {path}")
        recorded_release = tags.get("WAYBACK_RELEASE_DATE")
        if recorded_release and pd.Timestamp(recorded_release) != pd.Timestamp(
            release_date
        ):
            raise ValueError(f"release-date mismatch in {path}")
        records = []
        rows = source.height // TILE_PIXELS
        columns = source.width // TILE_PIXELS
        for row in range(rows):
            for column in range(columns):
                tile_x = start_x + column
                tile_y = start_y + row
                records.append(
                    {
                        "native_tile_id": (
                            f"hot-{project_id}-{release_id}-"
                            f"z{zoom}-{tile_x}-{tile_y}"
                        ),
                        "project_id": int(project_id),
                        "release_id": str(release_id),
                        "displayed_at": pd.Timestamp(displayed_at),
                        "release_date": pd.Timestamp(release_date),
                        "zoom": int(zoom),
                        "tile_x": int(tile_x),
                        "tile_y": int(tile_y),
                        "source_path": str(path.resolve()),
                        "source_col_off": int(column * TILE_PIXELS),
                        "source_row_off": int(row * TILE_PIXELS),
                        "geometry": box(
                            *tile_bounds_3857(tile_x, tile_y, zoom)
                        ),
                    }
                )
    return records


def index_existing_task_mosaics(
    samples: gpd.GeoDataFrame,
    tasks: gpd.GeoDataFrame,
    status: gpd.GeoDataFrame | pd.DataFrame,
    selections: gpd.GeoDataFrame | pd.DataFrame,
) -> EsriNativeIndex:
    """Build a native Esri tile index without reading or copying pixel arrays."""
    hot540.validate_samples(samples)
    hot540._required(
        tasks,
        {"project_id", "task_id", "area_id"},
        "HOT tasks",
    )
    hot540._required(
        status,
        {"area_id", "imagery_path", "imagery_complete"},
        "HOT acquisition status",
    )
    hot540._required(
        selections,
        {
            "area_id",
            "displayed_at",
            "release_date",
            "layer_identifier",
            "zoom",
        },
        "Esri selections",
    )
    project_ids = set(samples.project_id.astype(int))
    source_rows = (
        tasks[tasks.project_id.astype(int).isin(project_ids)][
            ["project_id", "task_id", "area_id"]
        ]
        .merge(
            pd.DataFrame(status).drop(columns="geometry", errors="ignore")[
                ["area_id", "imagery_path", "imagery_complete"]
            ],
            on="area_id",
            how="left",
            validate="one_to_one",
        )
        .merge(
            pd.DataFrame(selections).drop(columns="geometry", errors="ignore")[
                [
                    "area_id",
                    "displayed_at",
                    "release_date",
                    "layer_identifier",
                    "zoom",
                ]
            ],
            on="area_id",
            how="left",
            validate="one_to_one",
        )
    )
    failures = []
    inventory = []
    for row in source_rows.itertuples(index=False):
        path = Path(str(row.imagery_path)) if pd.notna(row.imagery_path) else None
        if (
            not bool(row.imagery_complete)
            or path is None
            or not path.is_file()
        ):
            failures.append(
                {
                    "project_id": int(row.project_id),
                    "task_id": int(row.task_id),
                    "area_id": str(row.area_id),
                    "error": "missing imagery",
                }
            )
            continue
        try:
            inventory.extend(
                _source_tile_windows(
                    path,
                    project_id=int(row.project_id),
                    release_id=str(row.layer_identifier),
                    displayed_at=row.displayed_at,
                    release_date=row.release_date,
                    zoom=int(row.zoom),
                )
            )
        except Exception as error:
            failures.append(
                {
                    "project_id": int(row.project_id),
                    "task_id": int(row.task_id),
                    "area_id": str(row.area_id),
                    "error": f"{type(error).__name__}: {error}",
                }
            )
    if not inventory:
        return EsriNativeIndex(
            native_tiles=gpd.GeoDataFrame(
                {"geometry": []}, geometry="geometry", crs=3857
            ),
            memberships=pd.DataFrame(),
            failures=pd.DataFrame(failures),
        )
    native = gpd.GeoDataFrame(inventory, geometry="geometry", crs=3857)
    # A native provider tile commonly occurs in several overlapping task
    # mosaics. Retain one deterministic source window.
    native = (
        native.sort_values(
            ["project_id", "release_id", "zoom", "tile_y", "tile_x", "source_path"]
        )
        .drop_duplicates(
            ["project_id", "release_id", "zoom", "tile_x", "tile_y"],
            keep="first",
        )
        .reset_index(drop=True)
    )
    lookup = {
        (
            int(row.project_id),
            str(row.release_id),
            int(row.zoom),
            int(row.tile_x),
            int(row.tile_y),
        ): row.native_tile_id
        for row in native.itertuples(index=False)
    }
    memberships = []
    for sample in samples.itertuples(index=False):
        epsg = int(sample.utm_epsg)
        geometry = hot540.tile_geometry(sample)
        geometry_3857 = gpd.GeoSeries(
            [geometry], crs=epsg
        ).to_crs(3857).iloc[0]
        zoom = int(sample.imagery_zoom)
        release_id = str(sample.imagery_release_id)
        x_range, y_range = _tile_range(geometry_3857, zoom)
        found = []
        for tile_x in x_range:
            for tile_y in y_range:
                native_geometry = box(
                    *tile_bounds_3857(tile_x, tile_y, zoom)
                )
                if geometry_3857.intersection(native_geometry).area <= 0:
                    continue
                key = (
                    int(sample.project_id),
                    release_id,
                    zoom,
                    int(tile_x),
                    int(tile_y),
                )
                native_id = lookup.get(key)
                if native_id is None:
                    raise ValueError(
                        f"sample {sample.tile_id} lacks native Esri tile "
                        f"z{zoom}/{tile_x}/{tile_y}"
                    )
                found.append(native_id)
        for native_id in sorted(found):
            memberships.append(
                {
                    "tile_id": str(sample.tile_id),
                    "native_tile_id": native_id,
                    "project_id": int(sample.project_id),
                    "imagery_capture_date": pd.Timestamp(
                        sample.imagery_capture_date
                    ),
                    "split": str(getattr(sample, "split", "")),
                }
            )
    membership_frame = pd.DataFrame(memberships)
    if membership_frame.duplicated(["tile_id", "native_tile_id"]).any():
        raise ValueError("duplicate sample/native Esri memberships")
    used = set(membership_frame.native_tile_id.astype(str))
    native = native[
        native.native_tile_id.astype(str).isin(used)
    ].reset_index(drop=True)
    return EsriNativeIndex(
        native_tiles=native,
        memberships=membership_frame,
        failures=pd.DataFrame(failures),
    )


def build_teacher_records(
    samples: gpd.GeoDataFrame,
    native_tiles: gpd.GeoDataFrame,
    memberships: pd.DataFrame,
) -> gpd.GeoDataFrame:
    """Create native-tile supervision records from canonical sample masks."""
    hot540.validate_samples(samples)
    if not native_tiles.native_tile_id.is_unique:
        raise ValueError("native Esri tile IDs must be unique")
    required = {
        "tile_id",
        "native_tile_id",
        "project_id",
        "imagery_capture_date",
        "split",
    }
    missing = required - set(memberships.columns)
    if missing:
        raise ValueError(
            f"Esri membership table is missing columns: {sorted(missing)}"
        )
    sample_lookup = {
        str(row.tile_id): row for row in samples.itertuples(index=False)
    }
    native_lookup = native_tiles.set_index("native_tile_id", drop=False)
    records = []
    keys = [
        "native_tile_id",
        "project_id",
        "imagery_capture_date",
        "split",
    ]
    for key, group in memberships.groupby(keys, sort=True):
        native_id, project_id, capture_date, split = key
        if native_id not in native_lookup.index:
            raise ValueError(f"unknown native Esri tile: {native_id}")
        native = native_lookup.loc[native_id]
        if isinstance(native, pd.DataFrame):
            raise ValueError(f"duplicate native Esri tile: {native_id}")
        selected_samples = [
            sample_lookup[str(tile_id)]
            for tile_id in sorted(group.tile_id.astype(str).unique())
        ]
        snapshots = {
            pd.Timestamp(sample.osm_snapshot_at)
            for sample in selected_samples
        }
        if len(snapshots) != 1:
            raise ValueError(
                f"native teacher group {native_id} mixes OSM snapshots"
            )
        valid_parts = []
        for sample in selected_samples:
            geometry = gpd.GeoSeries(
                [hot540.tile_geometry(sample)],
                crs=int(sample.utm_epsg),
            ).to_crs(3857).iloc[0]
            clipped = geometry.intersection(native.geometry)
            if not clipped.is_empty:
                valid_parts.append(clipped)
        valid = shapely.union_all(valid_parts)
        if valid.is_empty:
            raise ValueError(
                f"native teacher group {native_id} has no valid geometry"
            )
        digest = hashlib.sha1(
            (
                f"{native_id}:{project_id}:"
                f"{pd.Timestamp(capture_date).date()}:{split}"
            ).encode()
        ).hexdigest()[:14]
        records.append(
            {
                "record_id": f"hot540-esri-{digest}",
                "native_tile_id": str(native_id),
                "project_id": int(project_id),
                "sample_tile_ids": sorted(
                    group.tile_id.astype(str).unique()
                ),
                "imagery_capture_date": pd.Timestamp(capture_date),
                "validation_date": max(
                    pd.Timestamp(sample.validation_date)
                    for sample in selected_samples
                ),
                "osm_snapshot_at": next(iter(snapshots)),
                "split": str(split),
                "validation_axis": str(
                    getattr(selected_samples[0], "validation_axis", "none")
                ),
                "release_id": str(native.release_id),
                "displayed_at": pd.Timestamp(native.displayed_at),
                "release_date": pd.Timestamp(native.release_date),
                "zoom": int(native.zoom),
                "tile_x": int(native.tile_x),
                "tile_y": int(native.tile_y),
                "source_path": str(native.source_path),
                "source_col_off": int(native.source_col_off),
                "source_row_off": int(native.source_row_off),
                "geometry": valid,
            }
        )
    return gpd.GeoDataFrame(records, geometry="geometry", crs=3857)


def read_native_rgb(record) -> np.ndarray:
    """Read one unresampled CHW uint8 provider tile from its source mosaic."""
    window = Window(
        int(record.source_col_off),
        int(record.source_row_off),
        TILE_PIXELS,
        TILE_PIXELS,
    )
    with rasterio.open(record.source_path) as source:
        rgb = source.read(window=window)
        mask = source.dataset_mask(window=window)
    if rgb.shape != (3, TILE_PIXELS, TILE_PIXELS):
        raise ValueError(f"incomplete native Esri window for {record.record_id}")
    if not np.all(mask == 255):
        raise ValueError(f"masked native Esri pixels for {record.record_id}")
    return rgb


def write_teacher_target(
    record,
    buildings: gpd.GeoDataFrame,
    destination: Path,
) -> dict:
    """Rasterize OSM instances on the exact native Esri tile transform."""
    bounds = tile_bounds_3857(
        int(record.tile_x), int(record.tile_y), int(record.zoom)
    )
    transform = rasterio.transform.from_bounds(
        *bounds, TILE_PIXELS, TILE_PIXELS
    )
    valid = rasterize(
        [(record.geometry, 1)],
        out_shape=(TILE_PIXELS, TILE_PIXELS),
        transform=transform,
        fill=0,
        dtype="uint8",
    )
    candidates = buildings[
        buildings.project_id.astype(int).eq(int(record.project_id))
        & pd.to_datetime(buildings.osm_snapshot_at).eq(
            pd.Timestamp(record.osm_snapshot_at)
        )
    ].to_crs(3857)
    if not candidates.empty:
        candidates = candidates[
            candidates.geometry.centroid.map(record.geometry.covers)
        ].copy()
    instance = np.zeros((TILE_PIXELS, TILE_PIXELS), dtype=np.uint16)
    centroid = np.zeros_like(instance)
    if len(candidates):
        instance = rasterize(
            [
                (geometry, min(index, 65_535))
                for index, geometry in enumerate(candidates.geometry, 1)
            ],
            out_shape=(TILE_PIXELS, TILE_PIXELS),
            transform=transform,
            fill=0,
            dtype="uint16",
        )
        inverse = ~transform
        for geometry in candidates.geometry:
            column_f, row_f = inverse * (
                geometry.centroid.x,
                geometry.centroid.y,
            )
            row, column = int(math.floor(row_f)), int(math.floor(column_f))
            if (
                0 <= row < TILE_PIXELS
                and 0 <= column < TILE_PIXELS
                and valid[row, column]
            ):
                centroid[row, column] = 1
    instance *= valid.astype(np.uint16)
    encoded = np.stack(
        [
            (instance > 0).astype(np.uint16),
            instance,
            centroid,
            valid.astype(np.uint16),
        ]
    )
    destination = Path(destination)
    destination.parent.mkdir(parents=True, exist_ok=True)
    partial = destination.with_name(destination.name + ".part")
    with rasterio.open(
        partial,
        "w",
        driver="GTiff",
        width=TILE_PIXELS,
        height=TILE_PIXELS,
        count=4,
        dtype="uint16",
        crs="EPSG:3857",
        transform=transform,
        nodata=0,
        compress="deflate",
        predictor=2,
        tiled=True,
        blockxsize=256,
        blockysize=256,
    ) as dataset:
        dataset.write(encoded)
        dataset.descriptions = TEACHER_TARGET_BANDS
        dataset.update_tags(
            LABEL_SOURCE="HOT/OSM",
            RECORD_ID=str(record.record_id),
            PROJECT_ID=str(int(record.project_id)),
            IMAGERY_CAPTURE_DATE=pd.Timestamp(
                record.imagery_capture_date
            ).date().isoformat(),
            OSM_SNAPSHOT_AT=pd.Timestamp(record.osm_snapshot_at).isoformat(),
        )
    partial.replace(destination)
    return {
        "buildings": int(len(candidates)),
        "valid_pixels": int(valid.sum()),
        "building_pixels": int((instance > 0).sum()),
    }


def _features() -> Features:
    return Features(
        {
            "record_id": Value("string"),
            "native_tile_id": Value("string"),
            "project_id": Value("int32"),
            "sample_tile_ids": Sequence(Value("string")),
            "imagery_capture_date": Value("timestamp[us]"),
            "validation_date": Value("timestamp[us]"),
            "osm_snapshot_at": Value("timestamp[us]"),
            "split": Value("string"),
            "validation_axis": Value("string"),
            "release_id": Value("string"),
            "displayed_at": Value("timestamp[us]"),
            "release_date": Value("timestamp[us]"),
            "zoom": Value("int8"),
            "tile_x": Value("int32"),
            "tile_y": Value("int32"),
            "source_path": Value("string"),
            "source_col_off": Value("int32"),
            "source_row_off": Value("int32"),
            "image": HFImage(decode=False),
            "label": HFImage(decode=False),
            "building_count": Value("int32"),
            "valid_pixels": Value("int32"),
        }
    )


def _png_payload(rgb: np.ndarray) -> bytes:
    buffer = io.BytesIO()
    Image.fromarray(np.moveaxis(rgb, 0, -1), mode="RGB").save(
        buffer, format="PNG", optimize=False
    )
    return buffer.getvalue()


def build_local_teacher_dataset(
    records: gpd.GeoDataFrame,
    buildings: gpd.GeoDataFrame,
    output_dir: Path,
    *,
    dataset_name: str = "hot-540-esri-teacher-v2",
    workers: int = 8,
    max_shard_size: str = "2GB",
    working_dir: Path | None = None,
) -> dict:
    """Materialize native Esri pixels and matching OSM labels as Arrow."""
    if records.empty:
        raise ValueError("no native Esri teacher records")
    if not set(records.split).issubset({"train", "val", "test"}):
        raise ValueError("guard/excluded Esri records must be removed")
    started = time.monotonic()
    labels_dir: Path | None = None

    def encode(record):
        rgb = read_native_rgb(record)
        label_path = labels_dir / f"{record.record_id}.tif"
        stats = write_teacher_target(record, buildings, label_path)
        return {
            "record_id": str(record.record_id),
            "native_tile_id": str(record.native_tile_id),
            "project_id": int(record.project_id),
            "sample_tile_ids": [
                str(value) for value in record.sample_tile_ids
            ],
            "imagery_capture_date": pd.Timestamp(
                record.imagery_capture_date
            ).to_pydatetime(),
            "validation_date": pd.Timestamp(
                record.validation_date
            ).to_pydatetime(),
            "osm_snapshot_at": pd.Timestamp(
                record.osm_snapshot_at
            ).to_pydatetime(),
            "split": str(record.split),
            "validation_axis": str(record.validation_axis),
            "release_id": str(record.release_id),
            "displayed_at": pd.Timestamp(record.displayed_at).to_pydatetime(),
            "release_date": pd.Timestamp(record.release_date).to_pydatetime(),
            "zoom": int(record.zoom),
            "tile_x": int(record.tile_x),
            "tile_y": int(record.tile_y),
            "source_path": str(record.source_path),
            "source_col_off": int(record.source_col_off),
            "source_row_off": int(record.source_row_off),
            "image": {
                "bytes": _png_payload(rgb),
                "path": f"{record.record_id}.png",
            },
            "label": {
                "bytes": label_path.read_bytes(),
                "path": label_path.name,
            },
            "building_count": stats["buildings"],
            "valid_pixels": stats["valid_pixels"],
        }

    def examples():
        rows = list(records.itertuples(index=False))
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
                "record_id",
                "native_tile_id",
                "project_id",
                "sample_tile_ids",
                "imagery_capture_date",
                "validation_date",
                "osm_snapshot_at",
                "split",
                "validation_axis",
                "release_id",
                "displayed_at",
                "release_date",
                "zoom",
                "tile_x",
                "tile_y",
                "source_path",
                "source_col_off",
                "source_row_off",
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
                "records": len(index),
                "projects": sorted(
                    index.project_id.unique().astype(int).tolist()
                ),
                "native_grid": "WebMercatorQuad",
                "native_tile_pixels": TILE_PIXELS,
                "rgb_encoding": "lossless PNG from existing native pixels",
                "native_pixels_reprojected": False,
                "target_bands": list(TEACHER_TARGET_BANDS),
                "split_counts": {
                    key: int(value)
                    for key, value in index.split.value_counts().items()
                },
                "buildings": int(index.building_count.sum()),
                "arrow_shards": shard_count,
                "arrow_bytes": arrow_bytes,
                "private_imagery": True,
                "redistribution": "not-cleared",
                "created_at": datetime.now(timezone.utc).isoformat(),
                "build_seconds": time.monotonic() - started,
            },
        )


def load_local_teacher_dataset(path: Path):
    path = Path(path)
    manifest = json.loads((path / "manifest.json").read_text())
    if (
        manifest.get("format") != FORMAT
        or manifest.get("schema_version") != SCHEMA_VERSION
    ):
        raise ValueError(f"unsupported HOT 540 Esri teacher at {path}")
    return load_from_disk(str(path / "arrow")), manifest
