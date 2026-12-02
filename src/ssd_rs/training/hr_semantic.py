"""Local semantic training utilities for the polygon-schema HR HOT dataset.

The vector labels remain authoritative.  Each item is decoded independently
and polygons are rasterized at a configurable sub-pixel scale to derive:

``building_presence``
    Binary positive-area building support on the native image grid.

``building_fractional_count``
    Non-negative count density.  Every supervised polygon contributes unit
    mass, so the map integral is the building count even when centroids share
    an output pixel.

``building_footprint``
    Optional antialiased polygon occupancy on a finer grid.  Unlike native
    presence, which marks any touched source pixel, this target retains
    sub-pixel boundary coverage for footprint refinement and vectorization.

``building_shape``
    Optional per-building geometry supervision on the detailed grid.  Shape
    class, 180-degree-periodic orientation and log aspect ratio are derived
    from each stored polygon.  Per-pixel weights integrate to one per building,
    preventing large roofs from dominating the geometry objective.

The module deliberately does not apply HOT editor offsets.  Those values are
unreviewed provenance in the current South Sudan dataset, not approved image
transforms.
"""

from __future__ import annotations

import hashlib
import json
import math
import shutil
import time
import warnings
import zlib
from collections import OrderedDict
from collections.abc import Iterable
from datetime import datetime, timezone
from itertools import pairwise
from pathlib import Path

import numpy as np
import pandas as pd
from datasets import Features, Value, load_from_disk
from PIL import Image as PILImage
from rasterio.features import rasterize
from rasterio.transform import from_bounds
from shapely import from_wkb, make_valid
from shapely.geometry import MultiPolygon, Point, Polygon

from ssd_rs.datasets import hot_hr

SHAPE_ROUND = 0
SHAPE_RECTANGLE = 1
SHAPE_COMPLEX = 2
SHAPE_NAMES = ("round", "rectangle", "complex")
CIRCULAR_RASTER_CACHE_FORMAT = "ssd-rs-hr-p256-circular-raster-targets"
CIRCULAR_RASTER_CACHE_VERSION = 1


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as source:
        for chunk in iter(lambda: source.read(8 * 1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def materialize_geometry_attribute_cache(
    dataset_path: Path,
    output_path: Path,
) -> dict:
    """Persist compact vector-derived geometry attributes once per polygon."""
    dataset_path = Path(dataset_path).resolve()
    output_path = Path(output_path).resolve()
    manifest_path = output_path.with_suffix(".manifest.json")
    dataset_manifest_path = dataset_path / "manifest.json"
    dataset_index_path = dataset_path / "index.parquet"
    provenance = {
        "format": "ssd-rs-hr-hot-geometry-attributes",
        "version": 1,
        "dataset": str(dataset_path),
        "dataset_manifest_sha256": _sha256(dataset_manifest_path),
        "dataset_index_sha256": _sha256(dataset_index_path),
    }
    if output_path.is_file() and manifest_path.is_file():
        completed = json.loads(manifest_path.read_text())
        if all(completed.get(key) == value for key, value in provenance.items()):
            return completed
        raise ValueError("geometry attribute cache has different provenance")
    shards, _ = hot_hr.load_local_dataset(dataset_path)
    labels = shards.select_columns(["record_id", "building_polygons_wkb"])
    rows = []
    buildings = 0
    for example in labels:
        attributes = [
            polygon_geometry_target(from_wkb(encoded))[:4]
            for encoded in example["building_polygons_wkb"]
        ]
        buildings += len(attributes)
        rows.append(
            {
                "record_id": example["record_id"],
                "shape_class": [value[0] for value in attributes],
                "orientation_cos": [value[1] for value in attributes],
                "orientation_sin": [value[2] for value in attributes],
                "log_aspect": [value[3] for value in attributes],
            }
        )
    output_path.parent.mkdir(parents=True, exist_ok=True)
    temporary = output_path.with_suffix(".part.parquet")
    pd.DataFrame(rows).to_parquet(temporary, index=False)
    temporary.replace(output_path)
    result = {
        **provenance,
        "records": len(rows),
        "buildings": buildings,
        "output": str(output_path),
        "output_sha256": _sha256(output_path),
    }
    temporary_manifest = manifest_path.with_suffix(".part.json")
    temporary_manifest.write_text(json.dumps(result, indent=2, sort_keys=True) + "\n")
    temporary_manifest.replace(manifest_path)
    return result


def _encode_binary_mask(values: np.ndarray) -> bytes:
    mask = np.asarray(values, dtype=np.bool_)
    if mask.shape != (hot_hr.TILE_PIXELS, hot_hr.TILE_PIXELS):
        raise ValueError("cached mask must use the native tile dimensions")
    return zlib.compress(np.packbits(mask, bitorder="little").tobytes(), level=6)


def _decode_binary_mask(payload: bytes) -> np.ndarray:
    packed = np.frombuffer(zlib.decompress(payload), dtype=np.uint8)
    count = hot_hr.TILE_PIXELS**2
    values = np.unpackbits(packed, bitorder="little", count=count)
    return values.reshape(hot_hr.TILE_PIXELS, hot_hr.TILE_PIXELS).astype(bool)


def _encode_float_target(values: np.ndarray) -> bytes:
    array = np.asarray(values, dtype="<f4")
    if array.shape != (hot_hr.TILE_PIXELS, hot_hr.TILE_PIXELS):
        raise ValueError("cached float target must use the native tile dimensions")
    return zlib.compress(array.tobytes(order="C"), level=6)


def _decode_float_target(payload: bytes) -> np.ndarray:
    values = np.frombuffer(zlib.decompress(payload), dtype="<f4")
    count = hot_hr.TILE_PIXELS**2
    if values.size != count:
        raise ValueError("cached float target has the wrong size")
    return values.reshape(hot_hr.TILE_PIXELS, hot_hr.TILE_PIXELS).astype(
        np.float32, copy=False
    )


def _circular_raster_cache_provenance(
    dataset_path: Path,
    geometry_attribute_cache: Path,
    supersample: int,
) -> dict:
    return {
        "format": CIRCULAR_RASTER_CACHE_FORMAT,
        "version": CIRCULAR_RASTER_CACHE_VERSION,
        "dataset_manifest_sha256": _sha256(Path(dataset_path) / "manifest.json"),
        "dataset_index_sha256": _sha256(Path(dataset_path) / "index.parquet"),
        "geometry_attribute_cache_sha256": _sha256(Path(geometry_attribute_cache)),
        "presence_scale": 1,
        "supersample": int(supersample),
        "tile_pixels": hot_hr.TILE_PIXELS,
        "encoding": "zlib-packed-bool-and-little-endian-float32",
    }


def validate_circular_raster_target_cache(
    path: Path,
    *,
    dataset_path: Path,
    geometry_attribute_cache: Path,
    supersample: int,
) -> dict:
    """Validate one immutable P256 raster-target Arrow dataset."""
    path = Path(path)
    expected = _circular_raster_cache_provenance(
        dataset_path, geometry_attribute_cache, supersample
    )
    manifest_path = path / "target_manifest.json"
    if not manifest_path.is_file():
        raise ValueError("raster target cache lacks its manifest")
    manifest = json.loads(manifest_path.read_text())
    mismatches = {
        key: (manifest.get(key), value)
        for key, value in expected.items()
        if manifest.get(key) != value
    }
    if mismatches:
        raise ValueError(f"raster target cache provenance differs: {mismatches}")
    targets = load_from_disk(str(path))
    if len(targets) != int(manifest.get("records", -1)):
        raise ValueError("raster target cache row count disagrees with its manifest")
    for data_file in manifest.get("data_files", []):
        file_path = path / data_file["name"]
        if file_path.stat().st_size != int(data_file["bytes"]):
            raise ValueError(f"raster target cache size differs for {file_path.name}")
        if _sha256(file_path) != data_file["sha256"]:
            raise ValueError(f"raster target cache hash differs for {file_path.name}")
    return manifest


def materialize_circular_raster_target_cache(
    dataset_path: Path,
    geometry_attribute_cache: Path,
    output_path: Path,
    *,
    supersample: int = 4,
    workers: int = 8,
) -> dict:
    """Rasterize full-tile P256 circular targets once with Arrow ``map``."""
    dataset_path = Path(dataset_path).resolve()
    geometry_attribute_cache = Path(geometry_attribute_cache).resolve()
    output_path = Path(output_path).resolve()
    workers = int(workers)
    if workers < 1:
        raise ValueError("workers must be positive")
    provenance = _circular_raster_cache_provenance(
        dataset_path, geometry_attribute_cache, supersample
    )
    if output_path.is_dir():
        manifest = validate_circular_raster_target_cache(
            output_path,
            dataset_path=dataset_path,
            geometry_attribute_cache=geometry_attribute_cache,
            supersample=supersample,
        )
        return {**manifest, "output": str(output_path)}

    shards, _ = hot_hr.load_local_dataset(dataset_path)
    labels = shards.select_columns(
        [
            "record_id",
            "valid_geometry_wkb",
            "building_polygons_wkb",
            "tile_x",
            "tile_y",
            "zoom",
        ]
    )
    # ``Dataset.map(num_proc=...)`` assigns contiguous row ranges to workers.
    # Dense urban records take much longer to rasterize, so distribute them
    # before the map and restore the authoritative source order afterwards.
    labels = labels.add_column("_source_position", list(range(len(labels)))).shuffle(
        seed=20260816
    )
    attributes = pd.read_parquet(geometry_attribute_cache)
    if attributes.record_id.duplicated().any():
        raise ValueError("geometry attribute cache has duplicate record IDs")
    geometry_attributes = {
        str(row.record_id): list(
            zip(
                (int(value) for value in row.shape_class),
                (float(value) for value in row.orientation_cos),
                (float(value) for value in row.orientation_sin),
                (float(value) for value in row.log_aspect),
                strict=True,
            )
        )
        for row in attributes.itertuples(index=False)
    }
    missing = set(shards["record_id"]) - geometry_attributes.keys()
    if missing:
        raise ValueError(f"geometry attribute cache lacks {len(missing)} records")

    def encode(example: dict) -> dict:
        targets = rasterize_detailed_targets(
            valid_geometry_wkb=example["valid_geometry_wkb"],
            building_polygons_wkb=example["building_polygons_wkb"],
            tile_x=example["tile_x"],
            tile_y=example["tile_y"],
            zoom=example["zoom"],
            supersample=supersample,
            footprint_scale=1,
            geometry_attributes=geometry_attributes[str(example["record_id"])],
        )
        presence, count_density, valid, footprint, _footprint_valid = targets[:5]
        shape_class, shape_weight = targets[5:7]
        return {
            "_source_position": int(example["_source_position"]),
            "record_id": str(example["record_id"]),
            "presence": _encode_binary_mask(presence > 0),
            "count_density": _encode_float_target(count_density),
            "valid": _encode_binary_mask(valid > 0),
            "footprint": _encode_float_target(footprint),
            "circular": _encode_binary_mask(shape_class == SHAPE_ROUND),
            "circular_weight": _encode_float_target(shape_weight),
        }

    output_path.parent.mkdir(parents=True, exist_ok=True)
    temporary = output_path.with_name(output_path.name + ".part")
    shutil.rmtree(temporary, ignore_errors=True)
    started = time.monotonic()
    features = Features(
        {
            "_source_position": Value("int64"),
            "record_id": Value("string"),
            "presence": Value("binary"),
            "count_density": Value("binary"),
            "valid": Value("binary"),
            "footprint": Value("binary"),
            "circular": Value("binary"),
            "circular_weight": Value("binary"),
        }
    )
    try:
        targets = labels.map(
            encode,
            num_proc=(workers if workers > 1 else None),
            remove_columns=labels.column_names,
            features=features,
            load_from_cache_file=False,
            keep_in_memory=False,
            writer_batch_size=64,
            desc="Rasterizing P256 circular targets",
        )
        targets = targets.sort("_source_position").remove_columns("_source_position")
        targets.save_to_disk(str(temporary), max_shard_size="4GB")
        data_files = [
            {
                "name": file_path.name,
                "bytes": file_path.stat().st_size,
                "sha256": _sha256(file_path),
            }
            for file_path in sorted(temporary.glob("*.arrow"))
        ]
        manifest = {
            **provenance,
            "records": len(labels),
            "created_at": datetime.now(timezone.utc).isoformat(),
            "build_seconds": time.monotonic() - started,
            "storage": "huggingface-datasets-arrow-memory-mapped",
            "data_files": data_files,
        }
        (temporary / "target_manifest.json").write_text(
            json.dumps(manifest, indent=2, sort_keys=True) + "\n"
        )
    except BaseException:
        shutil.rmtree(temporary, ignore_errors=True)
        raise
    temporary.replace(output_path)
    return {
        **manifest,
        "output": str(output_path),
        "bytes": sum(int(value["bytes"]) for value in data_files),
    }


def _largest_polygon(geometry) -> Polygon | None:
    valid = make_valid(geometry)
    if isinstance(valid, Polygon):
        return valid
    if isinstance(valid, MultiPolygon):
        return max(valid.geoms, key=lambda value: value.area, default=None)
    polygons = [part for part in valid.geoms if isinstance(part, Polygon)]
    return max(polygons, key=lambda value: value.area, default=None)


def polygon_geometry_target(geometry) -> tuple[int, float, float, float, float]:
    """Classify one polygon and return class, image angle vector and log aspect.

    Orientation is represented as ``cos(2 theta), sin(2 theta)`` because a
    rectangle is unchanged by a 180-degree turn.  ``theta`` uses image axes
    (positive y down), hence the sign inversion from map coordinates.
    """
    source = _largest_polygon(geometry)
    if source is None or source.area <= 0 or source.length <= 0:
        raise ValueError("geometry must contain a non-empty polygon")
    with warnings.catch_warnings():
        warnings.filterwarnings(
            "ignore", message=".*encountered in oriented_envelope", category=RuntimeWarning
        )
        rectangle = source.minimum_rotated_rectangle
    coordinates = list(rectangle.exterior.coords)
    edges = []
    for start, stop in pairwise(coordinates):
        delta_x = stop[0] - start[0]
        delta_y = stop[1] - start[1]
        edges.append((math.hypot(delta_x, delta_y), delta_x, delta_y))
    length, delta_x, delta_y = max(edges)
    width = min(value[0] for value in edges)
    aspect_ratio = max(1.0, length / max(width, 1e-9))
    map_angle = math.atan2(delta_y, delta_x)
    image_angle = -map_angle
    orientation_cos = math.cos(2.0 * image_angle)
    orientation_sin = math.sin(2.0 * image_angle)
    rectangle_intersection = source.intersection(rectangle).area
    rectangle_union = source.area + rectangle.area - rectangle_intersection
    rectangle_iou = rectangle_intersection / max(rectangle_union, 1e-9)
    radius = math.sqrt(source.area / math.pi)
    circle = Point(source.centroid).buffer(radius, quad_segs=16)
    circle_intersection = source.intersection(circle).area
    circle_union = source.area + circle.area - circle_intersection
    circle_iou = circle_intersection / max(circle_union, 1e-9)
    circularity = min(1.0, 4.0 * math.pi * source.area / source.length**2)
    if rectangle_iou >= 0.88 and rectangle_iou >= circle_iou + 0.02:
        shape_class = SHAPE_RECTANGLE
    elif circularity >= 0.72 and circle_iou >= 0.82:
        shape_class = SHAPE_ROUND
    else:
        shape_class = SHAPE_COMPLEX
    return (
        shape_class,
        orientation_cos,
        orientation_sin,
        math.log(aspect_ratio),
        max(rectangle_iou, circle_iou),
    )


def rasterize_geometry_targets(
    *,
    valid_geometry_wkb: bytes,
    building_polygons_wkb: Iterable[bytes],
    tile_x: int,
    tile_y: int,
    zoom: int,
    footprint_scale: int = 2,
    minimum_pixels: int = 4,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Rasterize building-balanced shape, orientation and aspect targets."""
    if footprint_scale < 1 or int(footprint_scale) != footprint_scale:
        raise ValueError("footprint_scale must be a positive integer")
    if minimum_pixels < 1:
        raise ValueError("minimum_pixels must be positive")
    pixels = hot_hr.TILE_PIXELS * int(footprint_scale)
    bounds = hot_hr.tile_bounds_3857(int(tile_x), int(tile_y), int(zoom))
    transform = from_bounds(*bounds, pixels, pixels)
    valid_geometry = from_wkb(valid_geometry_wkb)
    valid = rasterize(
        [(valid_geometry, 1)],
        out_shape=(pixels, pixels),
        transform=transform,
        fill=0,
        dtype="uint8",
    ).astype(bool)
    shape_class = np.full((pixels, pixels), SHAPE_COMPLEX, dtype=np.int64)
    shape_weight = np.zeros((pixels, pixels), dtype=np.float32)
    orientation = np.zeros((2, pixels, pixels), dtype=np.float32)
    log_aspect = np.zeros((pixels, pixels), dtype=np.float32)
    rectangle_weight = np.zeros((pixels, pixels), dtype=np.float32)
    occupied = np.zeros((pixels, pixels), dtype=bool)
    for encoded_geometry in building_polygons_wkb:
        geometry = from_wkb(encoded_geometry)
        mask = rasterize(
            [(geometry, 1)],
            out_shape=(pixels, pixels),
            transform=transform,
            fill=0,
            dtype="uint8",
        ).astype(bool)
        mask &= valid
        available = mask & ~occupied
        pixel_count = int(available.sum())
        overlap = mask & occupied
        if overlap.any():
            shape_weight[overlap] = 0.0
            rectangle_weight[overlap] = 0.0
        occupied |= mask
        if pixel_count < minimum_pixels:
            continue
        target_class, cosine, sine, target_log_aspect, _ = polygon_geometry_target(geometry)
        weight = 1.0 / pixel_count
        shape_class[available] = target_class
        shape_weight[available] = weight
        if target_class == SHAPE_RECTANGLE:
            orientation[0, available] = cosine
            orientation[1, available] = sine
            log_aspect[available] = target_log_aspect
            rectangle_weight[available] = weight
    return shape_class, shape_weight, orientation, log_aspect, rectangle_weight


def _pool_blocks(values: np.ndarray, factor: int, reduction: str) -> np.ndarray:
    height = hot_hr.TILE_PIXELS
    blocks = values.reshape(height, factor, height, factor)
    if reduction == "sum":
        return blocks.sum(axis=(1, 3))
    if reduction == "max":
        return blocks.max(axis=(1, 3))
    raise ValueError(f"unsupported block reduction: {reduction}")


def _pool_to_pixels(
    values: np.ndarray,
    output_pixels: int,
    reduction: str,
) -> np.ndarray:
    """Pool a square supersampled array to an exact square output grid."""
    if values.ndim != 2 or values.shape[0] != values.shape[1]:
        raise ValueError("values must be a square 2-D array")
    if output_pixels < 1 or values.shape[0] % output_pixels:
        raise ValueError("output_pixels must divide the input dimensions")
    factor = values.shape[0] // output_pixels
    blocks = values.reshape(output_pixels, factor, output_pixels, factor)
    if reduction == "sum":
        return blocks.sum(axis=(1, 3))
    if reduction == "max":
        return blocks.max(axis=(1, 3))
    if reduction == "mean":
        return blocks.mean(axis=(1, 3))
    raise ValueError(f"unsupported block reduction: {reduction}")


def rasterize_detailed_targets(
    *,
    valid_geometry_wkb: bytes,
    building_polygons_wkb: Iterable[bytes],
    tile_x: int,
    tile_y: int,
    zoom: int,
    supersample: int = 4,
    footprint_scale: int = 2,
    geometry_attributes: list[tuple[int, float, float, float]] | None = None,
    return_geometry_instance: bool = False,
) -> tuple[np.ndarray, ...]:
    """Rasterize native detection/count and detailed footprint targets.

    Native presence deliberately retains the existing any-coverage semantics.
    The detailed footprint is mean-pooled occupancy on a
    ``256 * footprint_scale`` grid.  Its fractional edge cells preserve the
    polygon area represented by the supersampled raster instead of expanding
    every touched source pixel to full occupancy.
    """
    if supersample < 1 or int(supersample) != supersample:
        raise ValueError("supersample must be a positive integer")
    if footprint_scale < 1 or int(footprint_scale) != footprint_scale:
        raise ValueError("footprint_scale must be a positive integer")
    supersample = int(supersample)
    footprint_scale = int(footprint_scale)
    if footprint_scale > supersample or supersample % footprint_scale:
        raise ValueError("footprint_scale must divide supersample")
    building_polygons_wkb = list(building_polygons_wkb)
    if geometry_attributes is not None and len(geometry_attributes) != len(building_polygons_wkb):
        raise ValueError("geometry attribute count does not match polygon count")
    if return_geometry_instance and geometry_attributes is None:
        raise ValueError("geometry instances require geometry attributes")

    bounds = hot_hr.tile_bounds_3857(int(tile_x), int(tile_y), int(zoom))
    native_transform = from_bounds(*bounds, hot_hr.TILE_PIXELS, hot_hr.TILE_PIXELS)
    valid_geometry = from_wkb(valid_geometry_wkb)
    valid = rasterize(
        [(valid_geometry, 1)],
        out_shape=(hot_hr.TILE_PIXELS, hot_hr.TILE_PIXELS),
        transform=native_transform,
        fill=0,
        dtype="uint8",
    )

    high_pixels = hot_hr.TILE_PIXELS * supersample
    high_transform = from_bounds(*bounds, high_pixels, high_pixels)
    high_valid = np.repeat(np.repeat(valid, supersample, axis=0), supersample, axis=1)
    high_presence = np.zeros((high_pixels, high_pixels), dtype=np.uint8)
    high_fractional_count = np.zeros((high_pixels, high_pixels), dtype=np.float32)
    footprint_pixels = hot_hr.TILE_PIXELS * footprint_scale
    if geometry_attributes is not None:
        shape_class = np.full((footprint_pixels, footprint_pixels), SHAPE_COMPLEX, dtype=np.int64)
        shape_weight = np.zeros((footprint_pixels, footprint_pixels), dtype=np.float32)
        orientation = np.zeros((2, footprint_pixels, footprint_pixels), dtype=np.float32)
        log_aspect = np.zeros((footprint_pixels, footprint_pixels), dtype=np.float32)
        rectangle_weight = np.zeros((footprint_pixels, footprint_pixels), dtype=np.float32)
        geometry_occupied = np.zeros((footprint_pixels, footprint_pixels), dtype=bool)
        if return_geometry_instance:
            geometry_instance = np.zeros(
                (footprint_pixels, footprint_pixels), dtype=np.int32
            )

    for geometry_index, encoded_geometry in enumerate(building_polygons_wkb):
        geometry = from_wkb(encoded_geometry)
        mask = rasterize(
            [(geometry, 1)],
            out_shape=(high_pixels, high_pixels),
            transform=high_transform,
            fill=0,
            dtype="uint8",
        )
        mask *= high_valid
        mass_pixels = int(mask.sum())
        if mass_pixels == 0:
            column, row = ~high_transform * (geometry.centroid.x, geometry.centroid.y)
            row, column = math.floor(row), math.floor(column)
            if 0 <= row < high_pixels and 0 <= column < high_pixels and high_valid[row, column]:
                mask[row, column] = 1
                mass_pixels = 1
        if mass_pixels == 0:
            # Polygon inventories are queried against the complete image tile,
            # while the task boundary can cover only part of that tile.  A
            # building may therefore be a valid tile intersection but lie
            # wholly outside the task's supervision geometry.  It contributes
            # no target pixels and must be ignored rather than aborting the
            # entire materialization.
            continue
        high_presence |= mask
        high_fractional_count += mask.astype(np.float32) / mass_pixels
        if geometry_attributes is not None:
            detailed_mask = _pool_to_pixels(mask, footprint_pixels, "max").astype(bool)
            available = detailed_mask & ~geometry_occupied
            overlap = detailed_mask & geometry_occupied
            if overlap.any():
                shape_weight[overlap] = 0.0
                rectangle_weight[overlap] = 0.0
                if return_geometry_instance:
                    geometry_instance[overlap] = 0
            geometry_occupied |= detailed_mask
            detailed_pixels = int(available.sum())
            if return_geometry_instance:
                geometry_instance[available] = geometry_index + 1
            if detailed_pixels >= 4:
                target_class, cosine, sine, target_log_aspect = geometry_attributes[geometry_index]
                weight = 1.0 / detailed_pixels
                shape_class[available] = target_class
                shape_weight[available] = weight
                if target_class == SHAPE_RECTANGLE:
                    orientation[0, available] = cosine
                    orientation[1, available] = sine
                    log_aspect[available] = target_log_aspect
                    rectangle_weight[available] = weight

    presence = _pool_to_pixels(high_presence, hot_hr.TILE_PIXELS, "max").astype(np.float32)
    fractional_count = _pool_to_pixels(high_fractional_count, hot_hr.TILE_PIXELS, "sum").astype(
        np.float32
    )
    valid_float = valid.astype(np.float32)
    presence *= valid_float
    fractional_count *= valid_float

    footprint = _pool_to_pixels(high_presence, footprint_pixels, "mean").astype(np.float32)
    footprint_valid = _pool_to_pixels(high_valid, footprint_pixels, "mean").astype(np.float32)
    footprint *= footprint_valid
    result = (presence, fractional_count, valid_float, footprint, footprint_valid)
    if geometry_attributes is not None:
        result = (
            *result,
            shape_class,
            shape_weight,
            orientation,
            log_aspect,
            rectangle_weight,
        )
        if return_geometry_instance:
            result = (*result, geometry_instance)
    return result


def rasterize_fractional_targets(
    *,
    valid_geometry_wkb: bytes,
    building_polygons_wkb: Iterable[bytes],
    tile_x: int,
    tile_y: int,
    zoom: int,
    supersample: int = 4,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Rasterize presence, count density and validity from one Arrow row.

    Count mass is normalized after clipping to supervised native pixels.  This
    preserves one unit per stored building, including at valid-region edges.
    A centroid-cell fallback handles polygons smaller than one supersampled
    cell.  The returned arrays are all ``(256, 256)`` float32 values.
    """
    presence, fractional_count, valid, _, _ = rasterize_detailed_targets(
        valid_geometry_wkb=valid_geometry_wkb,
        building_polygons_wkb=building_polygons_wkb,
        tile_x=tile_x,
        tile_y=tile_y,
        zoom=zoom,
        supersample=supersample,
        footprint_scale=1,
    )
    return presence, fractional_count, valid


def decode_rgb(encoded_image: PILImage.Image) -> np.ndarray:
    """Convert one Hugging Face decoded JPEG to channel-first float32 RGB."""
    if not isinstance(encoded_image, PILImage.Image):
        raise TypeError("schema-5 image must be Hugging Face decoded JPEG")
    pixels = np.asarray(encoded_image.convert("RGB"), dtype=np.uint8)
    return pixels.transpose(2, 0, 1).astype(np.float32) / 255.0


class HRSemanticDataset:
    """Self-contained image/vector rows for local semantic training.

    ``max_records`` is a deterministic exploratory subset, not a replacement
    split.  The original spatial train/validation/test assignments are always
    respected.  Optional dihedral augmentation needs no pixels outside the
    stored 256 px item.
    """

    def __init__(
        self,
        dataset_path: Path,
        *,
        split: str,
        supersample: int = 4,
        footprint_scale: int = 1,
        geometry_targets: bool = False,
        circular_targets: bool = False,
        geometry_attribute_cache: Path | None = None,
        raster_target_cache: Path | None = None,
        return_circular_instances: bool = False,
        augment: bool = False,
        max_records: int | None = None,
        seed: int = 12345,
        target_cache_size: int = 128,
    ):
        shards, self.manifest = hot_hr.load_local_dataset(dataset_path)
        index = pd.read_parquet(Path(dataset_path) / "index.parquet")
        positions = np.flatnonzero(index.split.eq(split).to_numpy())
        if max_records is not None and len(positions) > max_records:
            random = np.random.default_rng(seed)
            positions = np.sort(random.choice(positions, size=int(max_records), replace=False))
        if not len(positions):
            raise ValueError(f"dataset contains no {split} records")
        self.arrow = shards.select(positions.tolist())
        self.index = index.iloc[positions].reset_index(drop=True)
        self.supersample = int(supersample)
        self.footprint_scale = int(footprint_scale)
        self.geometry_targets = bool(geometry_targets)
        self.circular_targets = bool(circular_targets)
        self.return_circular_instances = bool(return_circular_instances)
        if self.geometry_targets and self.circular_targets:
            raise ValueError("geometry_targets and circular_targets are mutually exclusive")
        if self.return_circular_instances and not self.circular_targets:
            raise ValueError("circular instances require circular targets")
        if self.geometry_targets and self.footprint_scale <= 1:
            raise ValueError("geometry targets require footprint_scale > 1")
        self.raster_targets = None
        if raster_target_cache is not None:
            if not self.circular_targets or self.footprint_scale != 1:
                raise ValueError("raster target cache supports only P256 circular targets")
            if self.return_circular_instances:
                raise ValueError("raster target cache does not store crop-boundary instances")
            if geometry_attribute_cache is None:
                raise ValueError("raster target cache validation requires geometry attributes")
            manifest = validate_circular_raster_target_cache(
                raster_target_cache,
                dataset_path=dataset_path,
                geometry_attribute_cache=geometry_attribute_cache,
                supersample=supersample,
            )
            raster_targets = load_from_disk(str(Path(raster_target_cache).resolve()))
            if len(raster_targets) != len(shards) or len(raster_targets) != manifest["records"]:
                raise ValueError("raster target cache does not align with the source dataset")
            self.raster_targets = raster_targets.select(positions.tolist())
        self.geometry_attributes: dict[str, list[tuple[int, float, float, float]]] | None = None
        if (self.geometry_targets or self.circular_targets) and self.raster_targets is None:
            if geometry_attribute_cache is None:
                raise ValueError("shape targets require a materialized attribute cache")
            cache = pd.read_parquet(Path(geometry_attribute_cache))
            if cache.record_id.duplicated().any():
                raise ValueError("geometry attribute cache has duplicate record IDs")
            self.geometry_attributes = {
                str(row.record_id): list(
                    zip(
                        (int(value) for value in row.shape_class),
                        (float(value) for value in row.orientation_cos),
                        (float(value) for value in row.orientation_sin),
                        (float(value) for value in row.log_aspect),
                        strict=True,
                    )
                )
                for row in cache.itertuples(index=False)
            }
            missing = set(self.index.record_id) - self.geometry_attributes.keys()
            if missing:
                raise ValueError(f"geometry attribute cache lacks {len(missing)} selected records")
        self.augment = bool(augment)
        self.target_cache_size = max(0, int(target_cache_size))
        self._target_cache: OrderedDict[int, tuple[np.ndarray, ...]] = OrderedDict()

    def __len__(self) -> int:
        return len(self.arrow)

    def _targets(self, position: int):
        cached = self._target_cache.pop(position, None)
        if cached is not None:
            self._target_cache[position] = cached
            return cached
        example = self.arrow[position]
        if self.raster_targets is not None:
            row = self.raster_targets[position]
            if str(row["record_id"]) != str(example["record_id"]):
                raise ValueError("raster target cache record order differs from the source")
            presence = _decode_binary_mask(row["presence"]).astype(np.float32)
            fractional_count = _decode_float_target(row["count_density"])
            valid = _decode_binary_mask(row["valid"]).astype(np.float32)
            footprint = _decode_float_target(row["footprint"])
            circular = _decode_binary_mask(row["circular"])
            shape_class = np.where(circular, SHAPE_ROUND, SHAPE_COMPLEX).astype(
                np.int64
            )
            shape_weight = _decode_float_target(row["circular_weight"])
            result = (
                presence,
                fractional_count,
                valid,
                footprint,
                valid.copy(),
                shape_class,
                shape_weight,
            )
        else:
            result = rasterize_detailed_targets(
                valid_geometry_wkb=example["valid_geometry_wkb"],
                building_polygons_wkb=example["building_polygons_wkb"],
                tile_x=example["tile_x"],
                tile_y=example["tile_y"],
                zoom=example["zoom"],
                supersample=self.supersample,
                footprint_scale=self.footprint_scale,
                geometry_attributes=(
                    self.geometry_attributes[str(example["record_id"])]
                    if self.geometry_attributes is not None
                    else None
                ),
                return_geometry_instance=self.return_circular_instances,
            )
        if self.target_cache_size:
            self._target_cache[position] = result
            while len(self._target_cache) > self.target_cache_size:
                self._target_cache.popitem(last=False)
        return result

    def __getitem__(self, position: int) -> dict:
        import torch

        position = int(position)
        example = self.arrow[position]
        image = torch.from_numpy(decode_rgb(example["image"]).copy())
        targets = self._targets(position)
        presence, fractional_count, valid, footprint, footprint_valid = targets[:5]
        presence = torch.from_numpy(presence.copy())[None]
        fractional_count = torch.from_numpy(fractional_count.copy())[None]
        valid = torch.from_numpy(valid.copy())[None]
        footprint = torch.from_numpy(footprint.copy())[None]
        footprint_valid = torch.from_numpy(footprint_valid.copy())[None]
        result = {
            "image": image,
            "building_presence": presence,
            "building_fractional_count": fractional_count,
            "valid_mask": valid,
            "building_footprint": footprint,
            "footprint_valid_mask": footprint_valid,
            "building_count": torch.tensor(float(example["building_count"]), dtype=torch.float32),
            "record_id": example["record_id"],
        }
        if self.geometry_targets:
            shape_class, shape_weight, orientation, log_aspect, rectangle_weight = targets[5:]
            result.update(
                {
                    "building_shape_class": torch.from_numpy(shape_class.copy())[None],
                    "building_shape_weight": torch.from_numpy(shape_weight.copy())[None],
                    "building_orientation": torch.from_numpy(orientation.copy()),
                    "building_log_aspect": torch.from_numpy(log_aspect.copy())[None],
                    "building_rectangle_weight": torch.from_numpy(rectangle_weight.copy())[None],
                }
            )
        elif self.circular_targets:
            shape_class, shape_weight = targets[5:7]
            result.update(
                {
                    "building_circular": torch.from_numpy(
                        (shape_class == SHAPE_ROUND).astype(np.float32)
                    )[None],
                    "building_circular_weight": torch.from_numpy(shape_weight.copy())[None],
                }
            )
            if self.return_circular_instances:
                result["_building_circular_instance"] = torch.from_numpy(
                    targets[10].copy()
                )[None]
        if self.augment:
            rotations = int(torch.randint(0, 4, ()).item())
            spatial_keys = [
                "image",
                "building_presence",
                "building_fractional_count",
                "valid_mask",
                "building_footprint",
                "footprint_valid_mask",
            ]
            if self.geometry_targets:
                spatial_keys.extend(
                    [
                        "building_shape_class",
                        "building_shape_weight",
                        "building_orientation",
                        "building_log_aspect",
                        "building_rectangle_weight",
                    ]
                )
            elif self.circular_targets:
                spatial_keys.extend(["building_circular", "building_circular_weight"])
                if self.return_circular_instances:
                    spatial_keys.append("_building_circular_instance")
            if rotations:
                for key in spatial_keys:
                    result[key] = torch.rot90(result[key], rotations, (-2, -1))
                if self.geometry_targets and rotations % 2:
                    result["building_orientation"] *= -1
            horizontal_flip = bool(torch.rand(()) < 0.5)
            if horizontal_flip:
                for key in spatial_keys:
                    result[key] = result[key].flip(-1)
                if self.geometry_targets:
                    result["building_orientation"][1] *= -1
        return result


def balanced_record_weights(
    index: pd.DataFrame,
    positive_fraction: float = 0.5,
    positive_count_power: float = 0.0,
):
    """Per-record weights with controlled positive and dense-tile exposure.

    ``positive_fraction`` is the total sampling probability assigned to
    building-positive records. Within that class, a record receives weight
    proportional to ``building_count ** positive_count_power``. Zero preserves
    uniform positive-record sampling; a small positive value gives dense tiles
    more exposure without removing empty negatives.
    """
    import torch

    if not 0 < positive_fraction < 1:
        raise ValueError("positive_fraction must lie strictly between 0 and 1")
    if not math.isfinite(positive_count_power) or positive_count_power < 0:
        raise ValueError("positive_count_power must be finite and non-negative")
    positive = index.building_count.to_numpy() > 0
    positive_count = int(positive.sum())
    negative_count = int((~positive).sum())
    if not positive_count or not negative_count:
        return torch.ones(len(index), dtype=torch.double)
    values = np.full(len(index), (1.0 - positive_fraction) / negative_count, dtype=np.float64)
    positive_values = (
        index.loc[positive, "building_count"].to_numpy(dtype=np.float64) ** positive_count_power
    )
    values[positive] = positive_fraction * positive_values / positive_values.sum()
    return torch.from_numpy(values.astype(np.float64))


def prioritized_geography_record_weights(
    index: pd.DataFrame,
    primary_mask: Iterable[bool],
    *,
    primary_fraction: float = 0.8,
    positive_fraction: float = 0.7,
    positive_count_power: float = 0.25,
):
    """Balance geography first, then positive/empty exposure within each domain.

    This is intended for a combined dataset in which South Sudan is the primary
    domain and nearby or otherwise useful regions provide secondary variation.
    ``primary_fraction`` fixes South Sudan's expected share of every sampled
    epoch regardless of how many auxiliary records are added. Within both the
    primary and auxiliary domains, :func:`balanced_record_weights` preserves
    the requested positive/empty mix (where both classes exist) and optional
    dense-tile emphasis.
    """
    import torch

    if not 0 < primary_fraction < 1:
        raise ValueError("primary_fraction must lie strictly between 0 and 1")
    primary = np.asarray(list(primary_mask), dtype=bool)
    if primary.ndim != 1 or len(primary) != len(index):
        raise ValueError("primary_mask must contain one value per index row")
    if not primary.any() or primary.all():
        raise ValueError("primary_mask must select both primary and auxiliary rows")

    values = np.zeros(len(index), dtype=np.float64)
    for selected, probability_mass in (
        (primary, primary_fraction),
        (~primary, 1.0 - primary_fraction),
    ):
        domain_weights = balanced_record_weights(
            index.loc[selected],
            positive_fraction=positive_fraction,
            positive_count_power=positive_count_power,
        ).numpy()
        values[selected] = probability_mass * domain_weights / domain_weights.sum()
    return torch.from_numpy(values)


COUNT_GROUP_EDGES = (-np.inf, 0, 1, 2, 5, 10, 20, 50, np.inf)
COUNT_GROUP_LABELS = ("empty", "1", "2", "3–5", "6–10", "11–20", "21–50", "51+")


def summarize_count_predictions(
    target_counts: Iterable[float],
    predicted_counts: Iterable[float],
) -> dict[str, float | int]:
    """Summarize tile counts without hiding errors behind empty examples.

    WAPE is the sum of absolute tile errors divided by the sum of true
    buildings.  It is undefined when a group contains no true buildings, so
    empty-only groups report ``NaN`` for WAPE and aggregate bias fraction.
    """
    target = np.asarray(list(target_counts), dtype=np.float64)
    predicted = np.asarray(list(predicted_counts), dtype=np.float64)
    if target.ndim != 1 or predicted.ndim != 1 or target.shape != predicted.shape:
        raise ValueError("target_counts and predicted_counts must be matching 1-D values")
    if not len(target):
        raise ValueError("count metrics require at least one tile")
    if not np.isfinite(target).all() or not np.isfinite(predicted).all():
        raise ValueError("count metrics require finite values")
    error = predicted - target
    true_total = float(target.sum())
    return {
        "tiles": len(target),
        "true_buildings": true_total,
        "predicted_buildings": float(predicted.sum()),
        "mean_true_count": float(target.mean()),
        "mae": float(np.mean(np.abs(error))),
        "bias": float(error.mean()),
        "rmse": float(np.sqrt(np.mean(error**2))),
        "wape": float(np.abs(error).sum() / true_total) if true_total > 0 else math.nan,
        "aggregate_bias_fraction": (
            float(error.sum() / true_total) if true_total > 0 else math.nan
        ),
        "median_absolute_error": float(np.median(np.abs(error))),
    }


def count_metrics_by_group(
    target_counts: Iterable[float],
    predicted_counts: Iterable[float],
) -> pd.DataFrame:
    """Return all/empty/positive and fixed true-count-bin metrics."""
    target = np.asarray(list(target_counts), dtype=np.float64)
    predicted = np.asarray(list(predicted_counts), dtype=np.float64)
    # Validate once and retain the all-tile summary as the first row.
    all_metrics = summarize_count_predictions(target, predicted)
    # Rasterized fractional-count mass is conserved to float32 precision, so
    # values such as 1.0000001 still represent an integer scalar count.
    grouped_target = np.where(
        np.isclose(target, np.rint(target), atol=1e-4), np.rint(target), target
    )
    groups = pd.cut(
        grouped_target,
        bins=COUNT_GROUP_EDGES,
        labels=COUNT_GROUP_LABELS,
        right=True,
    )
    rows = [{"count_group": "all", **all_metrics}]
    positive = target > 0
    for label, mask in (
        ("empty", target == 0),
        ("positive", positive),
        *((label, np.asarray(groups == label)) for label in COUNT_GROUP_LABELS[1:]),
    ):
        if mask.any():
            rows.append(
                {
                    "count_group": label,
                    **summarize_count_predictions(target[mask], predicted[mask]),
                }
            )
    return pd.DataFrame(rows).set_index("count_group")


def preferred_device():
    """Choose Apple MPS, CUDA, then CPU in that order."""
    import torch

    if torch.backends.mps.is_available():
        return torch.device("mps")
    if torch.cuda.is_available():
        return torch.device("cuda")
    return torch.device("cpu")


def _groups(channels: int) -> int:
    for groups in (8, 4, 2):
        if channels % groups == 0:
            return groups
    return 1


def _conv_block(input_channels: int, output_channels: int):
    import torch

    return torch.nn.Sequential(
        torch.nn.Conv2d(input_channels, output_channels, 3, padding=1, bias=False),
        torch.nn.GroupNorm(_groups(output_channels), output_channels),
        torch.nn.SiLU(inplace=True),
        torch.nn.Conv2d(output_channels, output_channels, 3, padding=1, bias=False),
        torch.nn.GroupNorm(_groups(output_channels), output_channels),
        torch.nn.SiLU(inplace=True),
    )


class BuildingUNet:
    """Factory namespace for a compact U-Net with optional footprint detail."""

    @staticmethod
    def create(
        base_channels: int = 16,
        footprint_scale: int = 1,
        geometry_head: bool = False,
        circular_head: bool = False,
    ):
        import torch
        from torch.nn import functional

        class Model(torch.nn.Module):
            def __init__(self):
                super().__init__()
                if footprint_scale < 1 or int(footprint_scale) != footprint_scale:
                    raise ValueError("footprint_scale must be a positive integer")
                self.footprint_scale = int(footprint_scale)
                self.geometry_head_enabled = bool(geometry_head)
                self.circular_head_enabled = bool(circular_head)
                if self.geometry_head_enabled and self.footprint_scale <= 1:
                    raise ValueError("geometry head requires footprint_scale > 1")
                if self.geometry_head_enabled and self.circular_head_enabled:
                    raise ValueError("geometry_head and circular_head are mutually exclusive")
                channels = [base_channels * 2**index for index in range(4)]
                self.encoders = torch.nn.ModuleList(
                    [
                        _conv_block(3, channels[0]),
                        _conv_block(channels[0], channels[1]),
                        _conv_block(channels[1], channels[2]),
                        _conv_block(channels[2], channels[3]),
                    ]
                )
                self.bottleneck = _conv_block(channels[3], channels[3] * 2)
                decoder_inputs = [channels[3] * 2, *reversed(channels[1:])]
                decoder_outputs = list(reversed(channels))
                self.decoders = torch.nn.ModuleList(
                    [
                        _conv_block(before + skip, after)
                        for before, skip, after in zip(
                            decoder_inputs, reversed(channels), decoder_outputs
                        )
                    ]
                )
                self.head = torch.nn.Conv2d(channels[0], 2, 1)
                torch.nn.init.constant_(self.head.bias[0], -4.0)
                torch.nn.init.constant_(self.head.bias[1], -6.0)
                if self.circular_head_enabled and self.footprint_scale == 1:
                    self.circular_head = torch.nn.Conv2d(channels[0], 1, 1)
                    torch.nn.init.zeros_(self.circular_head.weight)
                    torch.nn.init.zeros_(self.circular_head.bias)
                if self.footprint_scale > 1:
                    self.footprint_upsample = torch.nn.Sequential(
                        torch.nn.Conv2d(
                            channels[0],
                            channels[0] * self.footprint_scale**2,
                            3,
                            padding=1,
                        ),
                        torch.nn.PixelShuffle(self.footprint_scale),
                    )
                    self.footprint_refine = torch.nn.Sequential(
                        torch.nn.Conv2d(
                            channels[0] + 3,
                            channels[0],
                            3,
                            padding=1,
                            bias=False,
                        ),
                        torch.nn.GroupNorm(_groups(channels[0]), channels[0]),
                        torch.nn.SiLU(inplace=True),
                    )
                    self.footprint_head = torch.nn.Conv2d(channels[0], 1, 1)
                    torch.nn.init.constant_(self.footprint_head.bias, -4.0)
                    if self.geometry_head_enabled:
                        self.geometry_head = torch.nn.Conv2d(channels[0], 6, 1)
                        torch.nn.init.zeros_(self.geometry_head.weight)
                        torch.nn.init.zeros_(self.geometry_head.bias)
                    elif self.circular_head_enabled:
                        self.circular_head = torch.nn.Conv2d(channels[0], 1, 1)
                        torch.nn.init.zeros_(self.circular_head.weight)
                        torch.nn.init.zeros_(self.circular_head.bias)

            def forward(self, image):
                skips = []
                value = image
                for encoder in self.encoders:
                    value = encoder(value)
                    skips.append(value)
                    value = functional.max_pool2d(value, 2)
                value = self.bottleneck(value)
                for decoder, skip in zip(self.decoders, reversed(skips)):
                    value = functional.interpolate(
                        value, size=skip.shape[-2:], mode="bilinear", align_corners=False
                    )
                    value = decoder(torch.cat([value, skip], dim=1))
                native = self.head(value)
                if self.footprint_scale == 1:
                    if self.circular_head_enabled:
                        return {
                            "native": native,
                            "circular_logits": self.circular_head(value),
                        }
                    return native
                detailed = self.footprint_upsample(value)
                detailed_image = functional.interpolate(
                    image,
                    size=detailed.shape[-2:],
                    mode="bilinear",
                    align_corners=False,
                )
                detailed = self.footprint_refine(torch.cat([detailed, detailed_image], dim=1))
                result = {
                    "native": native,
                    "footprint_logits": self.footprint_head(detailed),
                }
                if self.geometry_head_enabled:
                    result["geometry"] = self.geometry_head(detailed)
                elif self.circular_head_enabled:
                    result["circular_logits"] = self.circular_head(detailed)
                return result

        return Model()


def predictions(
    raw_output,
    count_scale: float = 100.0,
    *,
    couple_count_to_presence: bool = True,
):
    """Convert raw heads to presence and optionally presence-gated count density.

    The soft multiplicative gate makes count density conditional on the
    presence head instead of allowing an independent positive density across
    empty background. It remains differentiable, so count supervision also
    teaches the presence head where count mass should and should not exist.
    Setting ``couple_count_to_presence=False`` reproduces legacy checkpoints'
    independent-head decoding.
    """
    import torch

    if not math.isfinite(count_scale) or count_scale <= 0:
        raise ValueError("count_scale must be finite and positive")
    native = raw_output["native"] if isinstance(raw_output, dict) else raw_output
    probability = native[:, 0:1].sigmoid()
    fractional_count = torch.nn.functional.softplus(native[:, 1:2]) / count_scale
    if couple_count_to_presence:
        fractional_count = fractional_count * probability
    result = {
        "building_presence": probability,
        "building_fractional_count": fractional_count,
    }
    if isinstance(raw_output, dict):
        if "footprint_logits" in raw_output:
            result["building_footprint"] = raw_output["footprint_logits"].sigmoid()
        if "geometry" in raw_output:
            geometry = raw_output["geometry"]
            orientation = torch.nn.functional.normalize(geometry[:, 3:5], dim=1, eps=1e-6)
            result.update(
                {
                    "building_shape_probability": geometry[:, :3].softmax(dim=1),
                    "building_orientation": orientation,
                    "building_log_aspect": geometry[:, 5:6].clamp(min=0.0, max=math.log(20.0)),
                }
            )
        if "circular_logits" in raw_output:
            result["building_circular_probability"] = raw_output["circular_logits"].sigmoid()
    return result


def semantic_losses(
    raw_output,
    batch: dict,
    *,
    count_scale: float = 100.0,
    presence_positive_weight: float = 10.0,
    dice_weight: float = 1.0,
    count_density_weight: float = 0.5,
    tile_count_weight: float = 0.25,
    couple_count_to_presence: bool = True,
    footprint_loss_weight: float = 1.0,
    shape_loss_weight: float = 0.5,
    orientation_loss_weight: float = 0.25,
    aspect_loss_weight: float = 0.10,
) -> dict:
    """Masked BCE+Dice presence and coupled density+integral count losses."""
    import torch
    from torch.nn import functional

    presence = batch["building_presence"]
    fractional_count = batch["building_fractional_count"]
    valid = batch["valid_mask"]
    valid_pixels = valid.sum().clamp_min(1.0)
    native = raw_output["native"] if isinstance(raw_output, dict) else raw_output
    logits = native[:, 0:1]
    positive_weight = torch.as_tensor(
        presence_positive_weight, device=logits.device, dtype=logits.dtype
    )
    bce_map = functional.binary_cross_entropy_with_logits(
        logits, presence, reduction="none", pos_weight=positive_weight
    )
    presence_bce = (bce_map * valid).sum() / valid_pixels
    probability = logits.sigmoid()
    intersection = (probability * presence * valid).sum(dim=(1, 2, 3))
    denominator = (probability * valid).sum(dim=(1, 2, 3)) + (presence * valid).sum(dim=(1, 2, 3))
    presence_dice = (1.0 - (2.0 * intersection + 1.0) / (denominator + 1.0)).mean()

    predicted = predictions(
        raw_output,
        count_scale=count_scale,
        couple_count_to_presence=couple_count_to_presence,
    )
    predicted_scaled = predicted["building_fractional_count"] * count_scale
    target_scaled = fractional_count * count_scale
    density_weights = 1.0 + 9.0 * presence
    density_map = functional.smooth_l1_loss(predicted_scaled, target_scaled, reduction="none")
    count_density = (density_map * density_weights * valid).sum() / (
        density_weights * valid
    ).sum().clamp_min(1.0)
    predicted_count = (predicted_scaled / count_scale * valid).sum(dim=(1, 2, 3))
    target_count = (fractional_count * valid).sum(dim=(1, 2, 3))
    tile_count = functional.smooth_l1_loss(torch.log1p(predicted_count), torch.log1p(target_count))
    total = (
        presence_bce
        + dice_weight * presence_dice
        + count_density_weight * count_density
        + tile_count_weight * tile_count
    )
    result = {
        "total": total,
        "presence_bce": presence_bce,
        "presence_dice": presence_dice,
        "count_density": count_density,
        "tile_count": tile_count,
    }
    if isinstance(raw_output, dict):
        footprint = batch["building_footprint"]
        footprint_valid = batch["footprint_valid_mask"]
        footprint_valid_pixels = footprint_valid.sum().clamp_min(1.0)
        footprint_logits = raw_output["footprint_logits"]
        footprint_bce_map = functional.binary_cross_entropy_with_logits(
            footprint_logits,
            footprint,
            reduction="none",
            pos_weight=positive_weight,
        )
        footprint_bce = (footprint_bce_map * footprint_valid).sum() / footprint_valid_pixels
        footprint_probability = footprint_logits.sigmoid()
        footprint_intersection = (footprint_probability * footprint * footprint_valid).sum(
            dim=(1, 2, 3)
        )
        footprint_denominator = (footprint_probability * footprint_valid).sum(dim=(1, 2, 3)) + (
            footprint * footprint_valid
        ).sum(dim=(1, 2, 3))
        footprint_dice = (
            1.0 - (2.0 * footprint_intersection + 1.0) / (footprint_denominator + 1.0)
        ).mean()
        footprint_loss = footprint_bce + dice_weight * footprint_dice
        result.update(
            {
                "total": total + footprint_loss_weight * footprint_loss,
                "footprint_bce": footprint_bce,
                "footprint_dice": footprint_dice,
            }
        )
        if "geometry" in raw_output:
            geometry = raw_output["geometry"]
            shape_target = batch["building_shape_class"][:, 0].long()
            shape_weight = batch["building_shape_weight"][:, 0]
            shape_denominator = shape_weight.sum().clamp_min(1e-6)
            shape_map = functional.cross_entropy(geometry[:, :3], shape_target, reduction="none")
            shape_loss = (shape_map * shape_weight).sum() / shape_denominator
            rectangle_weight = batch["building_rectangle_weight"]
            rectangle_denominator = rectangle_weight.sum().clamp_min(1e-6)
            predicted_orientation = functional.normalize(geometry[:, 3:5], dim=1, eps=1e-6)
            orientation_similarity = (predicted_orientation * batch["building_orientation"]).sum(
                dim=1, keepdim=True
            )
            orientation_loss = (
                (1.0 - orientation_similarity) * rectangle_weight
            ).sum() / rectangle_denominator
            aspect_map = functional.smooth_l1_loss(
                geometry[:, 5:6],
                batch["building_log_aspect"],
                reduction="none",
            )
            aspect_loss = (aspect_map * rectangle_weight).sum() / rectangle_denominator
            geometry_loss = (
                shape_loss_weight * shape_loss
                + orientation_loss_weight * orientation_loss
                + aspect_loss_weight * aspect_loss
            )
            result.update(
                {
                    "total": result["total"] + geometry_loss,
                    "geometry": geometry_loss,
                    "shape": shape_loss,
                    "orientation": orientation_loss,
                    "aspect": aspect_loss,
                }
            )
    return result
