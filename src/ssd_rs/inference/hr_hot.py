"""Resumable high-resolution building inference over sparse Esri tile archives."""

from __future__ import annotations

import hashlib
import io
import json
import math
import shutil
import sqlite3
import zlib
from collections.abc import Iterable
from pathlib import Path

import geopandas as gpd
import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
import torch
from PIL import Image
from pyproj import Transformer
from rasterio.features import rasterize, shapes
from rasterio.transform import from_bounds
from scipy import ndimage
from shapely import union_all
from shapely.geometry import MultiPolygon, Polygon, box, shape
from shapely.ops import transform
from shapely.strtree import STRtree

from ssd_rs.config import PATCH_M
from ssd_rs.datasets import hot_hr
from ssd_rs.sources.bing import tiles_for_geometry
from ssd_rs.training import hr_semantic

TILE_TABLE = "esri_wayback"
PREDICTION_TABLE = "tile_predictions"
STATE_FORMAT = "ssd-rs-hr-hot-tile-predictions"
STATE_VERSION = 2
GEOMETRY_COMPONENT_DTYPE = np.dtype(
    [
        ("component_id", "<u4"),
        ("positive_pixels", "<u4"),
        ("round_probability", "<f2"),
        ("rectangle_probability", "<f2"),
        ("complex_probability", "<f2"),
        ("orientation_cos", "<f2"),
        ("orientation_sin", "<f2"),
        ("log_aspect", "<f2"),
    ]
)


def compact_geoparquet_shards(
    shard_paths: list[Path],
    output_path: Path,
    *,
    target_row_group_rows: int = 128_000,
) -> int:
    """Atomically compact compatible GeoParquet shards into one file."""
    if not shard_paths:
        raise ValueError("at least one GeoParquet shard is required")
    if target_row_group_rows < 1:
        raise ValueError("target row-group size must be positive")
    output_path.parent.mkdir(parents=True, exist_ok=True)
    temporary = output_path.with_suffix(".part.parquet")
    schema = pq.read_schema(shard_paths[0])
    geo_metadata = json.loads(schema.metadata[b"geo"])
    geometry_metadata = geo_metadata["columns"][geo_metadata["primary_column"]]
    bounding_boxes = []
    for shard_path in shard_paths:
        shard_schema = pq.read_schema(shard_path)
        if not shard_schema.equals(schema, check_metadata=False):
            raise ValueError(f"GeoParquet schema mismatch: {shard_path}")
        shard_geo = json.loads(shard_schema.metadata[b"geo"])
        bounding_boxes.append(shard_geo["columns"][shard_geo["primary_column"]]["bbox"])
    geometry_metadata["bbox"] = [
        min(bounds[0] for bounds in bounding_boxes),
        min(bounds[1] for bounds in bounding_boxes),
        max(bounds[2] for bounds in bounding_boxes),
        max(bounds[3] for bounds in bounding_boxes),
    ]
    metadata = dict(schema.metadata)
    metadata[b"geo"] = json.dumps(geo_metadata).encode()
    schema = schema.with_metadata(metadata)
    total_rows = 0
    buffered_rows = 0
    buffered_tables = []
    try:
        with pq.ParquetWriter(temporary, schema, compression="zstd") as writer:
            for shard_path in shard_paths:
                table = pq.read_table(shard_path).replace_schema_metadata(metadata)
                buffered_tables.append(table)
                buffered_rows += len(table)
                total_rows += len(table)
                if buffered_rows >= target_row_group_rows:
                    combined = pa.concat_tables(buffered_tables)
                    writer.write_table(combined, row_group_size=target_row_group_rows)
                    buffered_rows = 0
                    buffered_tables.clear()
            if buffered_tables:
                combined = pa.concat_tables(buffered_tables)
                writer.write_table(combined, row_group_size=target_row_group_rows)
        if pq.ParquetFile(temporary).metadata.num_rows != total_rows:
            raise ValueError("compacted GeoParquet row count is incomplete")
        temporary.replace(output_path)
    finally:
        temporary.unlink(missing_ok=True)
    return total_rows


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as source:
        for chunk in iter(lambda: source.read(8 * 1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def encode_mask(mask: np.ndarray) -> bytes:
    """Pack a 2-D boolean mask deterministically and compress it."""
    values = np.asarray(mask, dtype=np.bool_)
    if values.ndim != 2:
        raise ValueError("mask must be two-dimensional")
    return zlib.compress(np.packbits(values, bitorder="little").tobytes(), level=6)


def decode_mask(payload: bytes, pixels: int) -> np.ndarray:
    packed = np.frombuffer(zlib.decompress(payload), dtype=np.uint8)
    count = pixels * pixels
    values = np.unpackbits(packed, bitorder="little", count=count)
    return values.reshape(pixels, pixels).astype(bool)


def encode_count_density(values: np.ndarray) -> bytes:
    array = np.asarray(values, dtype="<f2")
    if array.ndim != 2:
        raise ValueError("count density must be two-dimensional")
    return zlib.compress(array.tobytes(order="C"), level=6)


def decode_count_density(payload: bytes, pixels: int = 256) -> np.ndarray:
    values = np.frombuffer(zlib.decompress(payload), dtype="<f2")
    if values.size != pixels * pixels:
        raise ValueError("count-density payload has the wrong size")
    return values.reshape(pixels, pixels).astype(np.float32)


def label_footprint_components(mask: np.ndarray) -> tuple[np.ndarray, int]:
    """Label 8-connected footprint components deterministically."""
    values = np.asarray(mask, dtype=np.bool_)
    if values.ndim != 2:
        raise ValueError("footprint mask must be two-dimensional")
    labels, count = ndimage.label(values, structure=np.ones((3, 3), dtype=np.uint8))
    return labels.astype(np.int32, copy=False), int(count)


def encode_geometry_components(
    footprint: np.ndarray,
    shape_probability: np.ndarray,
    orientation: np.ndarray,
    log_aspect: np.ndarray,
) -> bytes:
    """Aggregate dense geometry-head outputs into compact component records."""
    labels, count = label_footprint_components(footprint)
    pixels = footprint.shape[0]
    if shape_probability.shape != (3, pixels, pixels):
        raise ValueError("shape probability must have shape (3, pixels, pixels)")
    if orientation.shape != (2, pixels, pixels):
        raise ValueError("orientation must have shape (2, pixels, pixels)")
    if log_aspect.shape != (pixels, pixels):
        raise ValueError("log aspect must match the footprint shape")
    records = np.zeros(count, dtype=GEOMETRY_COMPONENT_DTYPE)
    for component_id in range(1, count + 1):
        selected = labels == component_id
        probabilities = shape_probability[:, selected].mean(axis=1)
        vector = orientation[:, selected].mean(axis=1)
        vector_norm = float(np.linalg.norm(vector))
        if vector_norm > 1e-6:
            vector = vector / vector_norm
        records[component_id - 1] = (
            component_id,
            int(selected.sum()),
            *probabilities,
            *vector,
            float(log_aspect[selected].mean()),
        )
    return zlib.compress(records.tobytes(), level=6)


def decode_geometry_components(payload: bytes) -> dict[int, dict[str, float]]:
    raw = zlib.decompress(payload)
    if len(raw) % GEOMETRY_COMPONENT_DTYPE.itemsize:
        raise ValueError("geometry-component payload has the wrong size")
    records = np.frombuffer(raw, dtype=GEOMETRY_COMPONENT_DTYPE)
    return {
        int(record["component_id"]): {
            name: float(record[name])
            for name in GEOMETRY_COMPONENT_DTYPE.names
            if name != "component_id"
        }
        for record in records
    }


def source_config(package: Path) -> dict:
    uri = f"file:{package.resolve().as_posix()}?mode=ro&immutable=1"
    with sqlite3.connect(uri, uri=True) as connection:
        row = connection.execute(
            "SELECT value FROM ssd_rs_manifest WHERE key='config'"
        ).fetchone()
        if row is None:
            raise ValueError("source GeoPackage lacks ssd_rs config metadata")
        config = json.loads(row[0])
        count = int(connection.execute(f"SELECT count(*) FROM {TILE_TABLE}").fetchone()[0])
    if config.get("tile_format") != "jpeg" or config.get("tile_pixels") != 256:
        raise ValueError("source must contain native 256-pixel JPEG tiles")
    if count != int(config["candidate_tiles"]):
        raise ValueError("source tile count disagrees with its manifest")
    return config


def initialize_state(path: Path, provenance: dict) -> sqlite3.Connection:
    path.parent.mkdir(parents=True, exist_ok=True)
    connection = sqlite3.connect(path, timeout=120)
    connection.execute("PRAGMA journal_mode=WAL")
    connection.execute("PRAGMA synchronous=NORMAL")
    connection.executescript(f"""
        CREATE TABLE IF NOT EXISTS manifest (
            key TEXT PRIMARY KEY,
            value TEXT NOT NULL
        );
        CREATE TABLE IF NOT EXISTS {PREDICTION_TABLE} (
            zoom_level INTEGER NOT NULL,
            tile_column INTEGER NOT NULL,
            tile_row INTEGER NOT NULL,
            predicted_count REAL NOT NULL,
            footprint_positive_pixels INTEGER NOT NULL,
            footprint_mask BLOB NOT NULL,
            count_density BLOB NOT NULL,
            geometry_components BLOB NOT NULL,
            PRIMARY KEY (zoom_level, tile_column, tile_row)
        );
    """)
    encoded = json.dumps(provenance, sort_keys=True)
    row = connection.execute("SELECT value FROM manifest WHERE key='provenance'").fetchone()
    if row is not None and row[0] != encoded:
        raise ValueError("existing inference state has different provenance")
    connection.execute(
        "INSERT OR IGNORE INTO manifest(key, value) VALUES ('provenance', ?)",
        (encoded,),
    )
    connection.commit()
    return connection


def load_model(checkpoint_path: Path, device: torch.device):
    checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
    config = checkpoint["config"]
    footprint_scale = int(config.get("footprint_scale", 1))
    if footprint_scale <= 1:
        raise ValueError("checkpoint has no detailed footprint branch")
    model = hr_semantic.BuildingUNet.create(
        int(config["base_channels"]),
        footprint_scale=footprint_scale,
        geometry_head=bool(config.get("geometry_head", False)),
    )
    if not bool(config.get("geometry_head", False)):
        raise ValueError("checkpoint has no building-geometry head")
    model.load_state_dict(checkpoint["model"], strict=True)
    model.to(device).eval()
    return model, checkpoint


def _decode_images(rows: list[tuple]) -> torch.Tensor:
    decoded = []
    for _, _, _, payload in rows:
        with Image.open(io.BytesIO(payload)) as image:
            decoded.append(hr_semantic.decode_rgb(image).copy())
    return torch.from_numpy(np.stack(decoded))


@torch.inference_mode()
def infer_tiles(
    source_package: Path,
    state_path: Path,
    checkpoint_path: Path,
    *,
    device: torch.device,
    batch_size: int = 4,
    max_tiles: int | None = None,
    commit_every_batches: int = 25,
) -> dict:
    """Infer every native source tile into compact resumable SQLite state."""
    if batch_size < 1 or commit_every_batches < 1:
        raise ValueError("batch and commit sizes must be positive")
    config = source_config(source_package)
    checkpoint_hash = sha256(checkpoint_path)
    source_hash = sha256(source_package)
    model, checkpoint = load_model(checkpoint_path, device)
    footprint_scale = int(checkpoint["config"]["footprint_scale"])
    threshold = float(checkpoint["validation"]["footprint_best_threshold"])
    provenance = {
        "format": STATE_FORMAT,
        "version": STATE_VERSION,
        "source_package": str(source_package.resolve()),
        "source_sha256": source_hash,
        "source_config": config,
        "checkpoint": str(checkpoint_path.resolve()),
        "checkpoint_sha256": checkpoint_hash,
        "checkpoint_epoch": int(checkpoint["epoch"]),
        "footprint_scale": footprint_scale,
        "footprint_threshold": threshold,
        "count_scale": float(checkpoint["config"]["count_scale"]),
        "couple_count_to_presence": bool(checkpoint["config"]["couple_count_to_presence"]),
        "geometry_head": True,
    }
    state = initialize_state(state_path, provenance)
    completed = {
        (int(row[0]), int(row[1]), int(row[2]))
        for row in state.execute(
            f"SELECT zoom_level, tile_column, tile_row FROM {PREDICTION_TABLE}"
        )
    }
    uri = f"file:{source_package.resolve().as_posix()}?mode=ro&immutable=1"
    source = sqlite3.connect(uri, uri=True)
    rows_written = 0
    batches = 0
    batch: list[tuple] = []

    def flush(values: list[tuple]) -> None:
        nonlocal rows_written, batches
        if not values:
            return
        images = _decode_images(values).to(device)
        raw = model(images)
        prediction = hr_semantic.predictions(
            raw,
            float(checkpoint["config"]["count_scale"]),
            couple_count_to_presence=bool(checkpoint["config"]["couple_count_to_presence"]),
        )
        footprints = (prediction["building_footprint"] >= threshold).cpu().numpy()[:, 0]
        densities = prediction["building_fractional_count"].cpu().numpy()[:, 0]
        shape_probabilities = prediction["building_shape_probability"].cpu().numpy()
        orientations = prediction["building_orientation"].cpu().numpy()
        log_aspects = prediction["building_log_aspect"].cpu().numpy()[:, 0]
        output_rows = []
        for row, footprint, density, shape_probability, orientation, log_aspect in zip(
            values,
            footprints,
            densities,
            shape_probabilities,
            orientations,
            log_aspects,
            strict=True,
        ):
            zoom, tile_x, tile_y, _ = row
            output_rows.append(
                (
                    int(zoom),
                    int(tile_x),
                    int(tile_y),
                    float(density.sum(dtype=np.float64)),
                    int(footprint.sum()),
                    encode_mask(footprint),
                    encode_count_density(density),
                    encode_geometry_components(
                        footprint, shape_probability, orientation, log_aspect
                    ),
                )
            )
        state.executemany(
            f"INSERT OR REPLACE INTO {PREDICTION_TABLE} VALUES (?, ?, ?, ?, ?, ?, ?, ?)",
            output_rows,
        )
        rows_written += len(output_rows)
        batches += 1
        if batches % commit_every_batches == 0:
            state.commit()
            print(
                f"inferred {rows_written:,} new tiles; {len(completed) + rows_written:,} total",
                flush=True,
            )

    query = (
        f"SELECT zoom_level, tile_column, tile_row, tile_data "
        f"FROM {TILE_TABLE} ORDER BY zoom_level, tile_row, tile_column"
    )
    source_zoom = int(config["zoom"])
    for _, tile_x, tile_y, payload in source.execute(query):
        row = (source_zoom, int(tile_x), int(tile_y), payload)
        key = (int(row[0]), int(row[1]), int(row[2]))
        if key in completed:
            continue
        batch.append(row)
        if len(batch) == batch_size:
            flush(batch)
            batch = []
        if max_tiles is not None and rows_written >= max_tiles:
            break
    flush(batch)
    state.commit()
    source.close()
    total = int(state.execute(f"SELECT count(*) FROM {PREDICTION_TABLE}").fetchone()[0])
    summary = {
        **provenance,
        "source_tiles": int(config["candidate_tiles"]),
        "completed_tiles": total,
        "new_tiles": rows_written,
        "complete": total == int(config["candidate_tiles"]),
    }
    state.execute(
        "INSERT OR REPLACE INTO manifest(key, value) VALUES ('summary', ?)",
        (json.dumps(summary, sort_keys=True),),
    )
    state.commit()
    state.close()
    return summary


def polygonize_footprint_mask(
    mask: np.ndarray,
    *,
    tile_x: int,
    tile_y: int,
    zoom: int,
) -> list[Polygon]:
    """Convert one detailed mask to exact Web-Mercator pixel polygons."""
    return [
        geometry
        for _, geometry in polygonize_footprint_components(
            mask, tile_x=tile_x, tile_y=tile_y, zoom=zoom
        )
    ]


def polygonize_footprint_components(
    mask: np.ndarray,
    *,
    tile_x: int,
    tile_y: int,
    zoom: int,
) -> list[tuple[int, Polygon | MultiPolygon]]:
    """Convert a detailed mask to labeled Web-Mercator component polygons."""
    pixels = int(mask.shape[0])
    if mask.shape != (pixels, pixels):
        raise ValueError("footprint mask must be square")
    labels, _ = label_footprint_components(mask)
    affine = from_bounds(*hot_hr.tile_bounds_3857(tile_x, tile_y, zoom), pixels, pixels)
    return [
        (int(value), shape(geometry))
        for geometry, value in shapes(labels, mask=labels > 0, transform=affine, connectivity=8)
        if value > 0
    ]


def _polygon_parts(geometry) -> Iterable[Polygon]:
    if geometry.is_empty:
        return []
    if isinstance(geometry, Polygon):
        return [geometry]
    if isinstance(geometry, MultiPolygon):
        return list(geometry.geoms)
    return [part for part in geometry.geoms if isinstance(part, Polygon)]


def aggregate_geometry_attributes(
    component: Polygon,
    source_geometries: list[Polygon],
    source_attributes: list[dict[str, float]],
    spatial_index: STRtree | None = None,
) -> dict[str, float | str]:
    """Area-weight tile-component attributes onto one merged patch component."""
    if len(source_geometries) != len(source_attributes):
        raise ValueError("geometry and attribute counts differ")
    if not source_geometries:
        raise ValueError("at least one attributed source geometry is required")
    tree = spatial_index or STRtree(source_geometries)
    indices = tree.query(component, predicate="intersects")
    probability_sum = np.zeros(3, dtype=np.float64)
    orientation_sum = np.zeros(2, dtype=np.float64)
    log_aspect_sum = 0.0
    total_area = 0.0
    rectangle_area = 0.0
    for index in indices:
        geometry = source_geometries[int(index)]
        area = float(component.intersection(geometry).area)
        if area <= 0:
            continue
        attributes = source_attributes[int(index)]
        probabilities = np.array(
            [
                attributes["round_probability"],
                attributes["rectangle_probability"],
                attributes["complex_probability"],
            ]
        )
        probability_sum += area * probabilities
        rectangle_weight = area * float(attributes["rectangle_probability"])
        orientation_sum += rectangle_weight * np.array(
            [attributes["orientation_cos"], attributes["orientation_sin"]]
        )
        log_aspect_sum += rectangle_weight * float(attributes["log_aspect"])
        rectangle_area += rectangle_weight
        total_area += area
    if total_area <= 0:
        raise ValueError("merged component has no attributed source overlap")
    probabilities = probability_sum / total_area
    probability_total = float(probabilities.sum())
    if probability_total > 0:
        probabilities /= probability_total
    shape_index = int(np.argmax(probabilities))
    orientation_norm = float(np.linalg.norm(orientation_sum))
    if orientation_norm > 1e-6:
        orientation_sum /= orientation_norm
        orientation_degrees = (
            math.degrees(0.5 * math.atan2(-orientation_sum[1], orientation_sum[0])) % 180.0
        )
    else:
        orientation_degrees = math.nan
    log_aspect = log_aspect_sum / rectangle_area if rectangle_area > 0 else 0.0
    return {
        "predicted_shape_type": hr_semantic.SHAPE_NAMES[shape_index],
        "shape_confidence": float(probabilities[shape_index]),
        "round_probability": float(probabilities[0]),
        "rectangle_probability": float(probabilities[1]),
        "complex_probability": float(probabilities[2]),
        "predicted_orientation_degrees": float(orientation_degrees),
        "predicted_aspect_ratio": float(math.exp(log_aspect)),
    }


def aggregate_patches(
    state_path: Path,
    patch_index_path: Path,
    output_dir: Path,
    *,
    zone: int = 36,
    minimum_polygon_area_m2: float = 3.0,
    simplify_m: float = 0.4,
    chunk_size: int = 100,
    max_patches: int | None = None,
) -> dict:
    """Clip tile predictions to frozen patches and write vector shards."""
    if minimum_polygon_area_m2 < 0 or simplify_m < 0 or chunk_size < 1:
        raise ValueError("aggregation parameters must be non-negative")
    state = sqlite3.connect(state_path)
    provenance_row = state.execute("SELECT value FROM manifest WHERE key='provenance'").fetchone()
    if provenance_row is None:
        raise ValueError("prediction state lacks provenance")
    provenance = json.loads(provenance_row[0])
    if int(state.execute(f"SELECT count(*) FROM {PREDICTION_TABLE}").fetchone()[0]) != int(
        provenance["source_config"]["candidate_tiles"]
    ):
        raise ValueError("tile inference is incomplete")
    zoom = int(provenance["source_config"]["zoom"])
    footprint_pixels = 256 * int(provenance["footprint_scale"])
    patches = pd.read_parquet(patch_index_path).sort_values("name").reset_index(drop=True)
    if max_patches is not None:
        patches = patches.iloc[:max_patches].copy()
    if not patches.zone.astype(int).eq(zone).all():
        raise ValueError("patch index contains another UTM zone")
    output_dir.mkdir(parents=True, exist_ok=True)
    final_summary_path = output_dir / "patch_predictions.parquet"
    final_building_path = output_dir / "building_polygons.parquet"
    manifest_path = output_dir / "manifest.json"
    work_dir = output_dir / ".aggregation-work"
    patch_index_digest = sha256(patch_index_path)
    if manifest_path.is_file() and final_summary_path.is_file() and final_building_path.is_file():
        completed = json.loads(manifest_path.read_text())
        expected = {
            "checkpoint_sha256": provenance["checkpoint_sha256"],
            "source_sha256": provenance["source_sha256"],
            "patch_index_sha256": patch_index_digest,
            "patches": len(patches),
            "minimum_polygon_area_m2": minimum_polygon_area_m2,
            "simplify_m": simplify_m,
            "building_polygons": final_building_path.name,
        }
        if any(completed.get(key) != value for key, value in expected.items()):
            raise ValueError("completed aggregation has different provenance or settings")
        shutil.rmtree(work_dir, ignore_errors=True)
        state.close()
        return completed
    chunk_dir = work_dir / "patch-chunks"
    building_dir = work_dir / "building-polygons"
    work_dir.mkdir(parents=True, exist_ok=True)
    chunk_dir.mkdir(exist_ok=True)
    building_dir.mkdir(exist_ok=True)
    to_wgs84 = Transformer.from_crs(32600 + zone, 4326, always_xy=True).transform
    to_3857 = Transformer.from_crs(32600 + zone, 3857, always_xy=True).transform
    to_utm = Transformer.from_crs(3857, 32600 + zone, always_xy=True).transform

    for start in range(0, len(patches), chunk_size):
        stop = min(start + chunk_size, len(patches))
        chunk_summary_path = chunk_dir / f"patches-{start:06d}-{stop:06d}.parquet"
        building_path = building_dir / f"buildings-{start:06d}-{stop:06d}.parquet"
        done_path = chunk_dir / f"patches-{start:06d}-{stop:06d}.done.json"
        if done_path.is_file() and chunk_summary_path.is_file():
            completed = json.loads(done_path.read_text())
            if completed["building_components"] == 0 or building_path.is_file():
                continue
        summary_rows = []
        building_rows = []
        for patch in patches.iloc[start:stop].itertuples(index=False):
            patch_geometry = box(
                float(patch.minx),
                float(patch.miny),
                float(patch.minx) + PATCH_M,
                float(patch.miny) + PATCH_M,
            )
            patch_wgs84 = transform(to_wgs84, patch_geometry)
            patch_3857 = transform(to_3857, patch_geometry)
            keys = list(tiles_for_geometry(patch_wgs84, zoom, max_tiles=100))
            count_total = 0.0
            polygon_parts = []
            attributed_geometries = []
            attributed_values = []
            missing = []
            for tile_x, tile_y in keys:
                row = state.execute(
                    f"""SELECT footprint_mask, count_density, geometry_components
                    FROM {PREDICTION_TABLE}
                    WHERE zoom_level=? AND tile_column=? AND tile_row=?""",
                    (zoom, tile_x, tile_y),
                ).fetchone()
                if row is None:
                    missing.append((tile_x, tile_y))
                    continue
                tile_bounds = hot_hr.tile_bounds_3857(tile_x, tile_y, zoom)
                native_affine = from_bounds(*tile_bounds, 256, 256)
                patch_mask = rasterize(
                    [(patch_3857, 1)],
                    out_shape=(256, 256),
                    transform=native_affine,
                    fill=0,
                    dtype="uint8",
                )
                density = decode_count_density(row[1])
                count_total += float((density * patch_mask).sum(dtype=np.float64))
                mask = decode_mask(row[0], footprint_pixels)
                geometry_attributes = decode_geometry_components(row[2])
                for component_id, candidate in polygonize_footprint_components(
                    mask, tile_x=tile_x, tile_y=tile_y, zoom=zoom
                ):
                    if component_id not in geometry_attributes:
                        raise ValueError(
                            f"tile {(tile_x, tile_y)} lacks geometry component {component_id}"
                        )
                    candidate_utm = transform(to_utm, candidate)
                    clipped = candidate_utm.intersection(patch_geometry)
                    if not clipped.is_empty:
                        for part in _polygon_parts(clipped):
                            polygon_parts.append(part)
                            attributed_geometries.append(part)
                            attributed_values.append(geometry_attributes[component_id])
            if missing:
                raise ValueError(f"patch {patch.name} lacks {len(missing)} predictions")
            merged = union_all(polygon_parts) if polygon_parts else MultiPolygon()
            components = []
            for candidate in _polygon_parts(merged):
                candidate = candidate.simplify(simplify_m, preserve_topology=True)
                if candidate.area >= minimum_polygon_area_m2:
                    components.append(candidate)
            attribute_index = STRtree(attributed_geometries) if attributed_geometries else None
            for component_index, geometry in enumerate(components):
                attributes = aggregate_geometry_attributes(
                    geometry,
                    attributed_geometries,
                    attributed_values,
                    attribute_index,
                )
                building_rows.append(
                    {
                        "patch_name": str(patch.name),
                        "component_index": component_index,
                        "area_m2": float(geometry.area),
                        **attributes,
                        "geometry": geometry,
                    }
                )
            summary_rows.append(
                {
                    "patch_name": str(patch.name),
                    "zone": zone,
                    "minx": int(patch.minx),
                    "miny": int(patch.miny),
                    "predicted_count": count_total,
                    "polygon_components": len(components),
                    "polygon_area_m2": float(sum(value.area for value in components)),
                    "source_tiles": len(keys),
                    "geometry": patch_geometry,
                }
            )
        summary = gpd.GeoDataFrame(summary_rows, geometry="geometry", crs=32600 + zone)
        summary.to_parquet(chunk_summary_path, index=False)
        if building_rows:
            buildings = gpd.GeoDataFrame(building_rows, geometry="geometry", crs=32600 + zone)
            buildings.to_parquet(building_path, index=False)
        done_path.write_text(
            json.dumps(
                {
                    "start": start,
                    "stop": stop,
                    "patches": len(summary_rows),
                    "building_components": len(building_rows),
                },
                indent=2,
            )
            + "\n"
        )
        print(
            f"aggregated patches {start:,}:{stop:,}; {len(building_rows):,} components",
            flush=True,
        )

    summary_parts = sorted(chunk_dir.glob("patches-*.parquet"))
    summaries = pd.concat([gpd.read_parquet(path) for path in summary_parts], ignore_index=True)
    summaries = gpd.GeoDataFrame(summaries, geometry="geometry", crs=32600 + zone)
    temporary = final_summary_path.with_suffix(".part.parquet")
    summaries.to_parquet(temporary, index=False)
    temporary.replace(final_summary_path)
    building_paths = sorted(building_dir.glob("buildings-*.parquet"))
    if building_paths:
        polygon_rows = compact_geoparquet_shards(building_paths, final_building_path)
    else:
        empty_buildings = gpd.GeoDataFrame(
            {
                "patch_name": pd.Series(dtype="string"),
                "component_index": pd.Series(dtype="int64"),
                "area_m2": pd.Series(dtype="float64"),
                "geometry": gpd.GeoSeries([], crs=32600 + zone),
            },
            crs=32600 + zone,
        )
        temporary_building_path = final_building_path.with_suffix(".part.parquet")
        empty_buildings.to_parquet(temporary_building_path, index=False)
        temporary_building_path.replace(final_building_path)
        polygon_rows = 0
    expected_polygon_rows = int(summaries.polygon_components.sum())
    if polygon_rows != expected_polygon_rows:
        raise ValueError(f"polygon shard rows {polygon_rows} != summaries {expected_polygon_rows}")
    result = {
        **provenance,
        "patch_index": str(patch_index_path.resolve()),
        "patch_index_sha256": patch_index_digest,
        "patches": len(summaries),
        "predicted_count_total": float(summaries.predicted_count.sum()),
        "polygon_components": expected_polygon_rows,
        "polygon_area_m2": float(summaries.polygon_area_m2.sum()),
        "minimum_polygon_area_m2": minimum_polygon_area_m2,
        "simplify_m": simplify_m,
        "patch_predictions": final_summary_path.name,
        "patch_predictions_sha256": sha256(final_summary_path),
        "building_polygons": final_building_path.name,
        "building_polygons_sha256": sha256(final_building_path),
    }
    temporary_manifest = manifest_path.with_suffix(".part.json")
    temporary_manifest.write_text(json.dumps(result, indent=2, sort_keys=True) + "\n")
    temporary_manifest.replace(manifest_path)
    shutil.rmtree(work_dir)
    state.close()
    return result
