"""Conservative architectural shape fitting for predicted building polygons."""

from __future__ import annotations

import json
import math
import shutil
import warnings
from dataclasses import asdict, dataclass
from itertools import pairwise
from pathlib import Path

import geopandas as gpd
import pyarrow.parquet as pq
from shapely import make_valid
from shapely.affinity import rotate, scale
from shapely.geometry import MultiPolygon, Point, Polygon, box

from ssd_rs.inference.hr_hot import compact_geoparquet_shards, sha256


@dataclass(frozen=True)
class RegularizationConfig:
    minimum_round_fit_iou: float = 0.85
    minimum_rectangle_fit_iou: float = 0.84
    minimum_orthogonal_fit_iou: float = 0.92
    minimum_circularity: float = 0.62
    maximum_orthogonal_vertices: int = 20
    minimum_orthogonal_vertex_reduction_fraction: float = 0.10
    simplicity_iou_tolerance: float = 0.04
    circle_resolution: int = 4
    allow_ellipses: bool = False
    minimum_learned_shape_confidence: float = 0.60
    minimum_learned_fit_iou: float = 0.65

    def validate(self) -> None:
        for label, value in (
            ("round", self.minimum_round_fit_iou),
            ("rectangle", self.minimum_rectangle_fit_iou),
            ("orthogonal", self.minimum_orthogonal_fit_iou),
        ):
            if not 0 < value <= 1:
                raise ValueError(f"minimum {label} fit IoU must be in (0, 1]")
        if not 0 <= self.minimum_circularity <= 1:
            raise ValueError("minimum circularity must be in [0, 1]")
        if self.maximum_orthogonal_vertices < 4:
            raise ValueError("maximum orthogonal vertices must be at least four")
        if not 0 <= self.minimum_orthogonal_vertex_reduction_fraction < 1:
            raise ValueError("orthogonal vertex reduction must be in [0, 1)")
        if not 0 <= self.simplicity_iou_tolerance < 1:
            raise ValueError("simplicity IoU tolerance must be in [0, 1)")
        if self.circle_resolution < 4:
            raise ValueError("circle resolution must be at least four")
        if not 0 < self.minimum_learned_shape_confidence <= 1:
            raise ValueError("learned shape confidence must be in (0, 1]")
        if not 0 < self.minimum_learned_fit_iou <= 1:
            raise ValueError("learned fit IoU must be in (0, 1]")


@dataclass(frozen=True)
class RegularizedGeometry:
    geometry: Polygon
    shape_type: str
    fit_iou: float
    area_ratio: float
    circularity: float
    rectangularity: float
    orientation_degrees: float
    source_vertices: int
    regularized_vertices: int
    clipped_to_patch: bool
    selection_source: str


DEFAULT_CONFIG = RegularizationConfig()
REGULARIZATION_VERSION = 4


def _polygon_parts(geometry) -> list[Polygon]:
    if geometry is None or geometry.is_empty:
        return []
    if isinstance(geometry, Polygon):
        return [geometry]
    if isinstance(geometry, MultiPolygon):
        return list(geometry.geoms)
    if hasattr(geometry, "geoms"):
        return [polygon for part in geometry.geoms for polygon in _polygon_parts(part)]
    return []


def _largest_polygon(geometry) -> Polygon | None:
    parts = _polygon_parts(make_valid(geometry))
    return max(parts, key=lambda value: value.area) if parts else None


def _vertex_count(geometry: Polygon) -> int:
    return max(0, len(geometry.exterior.coords) - 1)


def _fit_iou(source: Polygon, candidate: Polygon) -> float:
    intersection = source.intersection(candidate).area
    union = source.area + candidate.area - intersection
    return float(intersection / union) if union > 0 else 0.0


def _oriented_rectangle(geometry: Polygon) -> tuple[Polygon, float, float, float]:
    with warnings.catch_warnings():
        warnings.filterwarnings(
            "ignore", message=".*encountered in oriented_envelope", category=RuntimeWarning
        )
        rectangle = geometry.minimum_rotated_rectangle
    coordinates = list(rectangle.exterior.coords)
    edges = []
    for start, stop in pairwise(coordinates):
        delta_x = stop[0] - start[0]
        delta_y = stop[1] - start[1]
        edges.append((math.hypot(delta_x, delta_y), delta_x, delta_y))
    length, delta_x, delta_y = max(edges)
    width = min(edge[0] for edge in edges)
    angle = math.degrees(math.atan2(delta_y, delta_x)) % 180.0
    return rectangle, angle, length, width


def _ellipse_candidate(
    geometry: Polygon,
    angle: float,
    length: float,
    width: float,
    resolution: int,
) -> Polygon:
    ratio = max(1.0, length / max(width, 1e-9))
    semi_major = math.sqrt(geometry.area * ratio / math.pi)
    semi_minor = math.sqrt(geometry.area / (math.pi * ratio))
    unit_circle = Point(geometry.centroid).buffer(1.0, quad_segs=resolution)
    ellipse = scale(
        unit_circle,
        xfact=semi_major,
        yfact=semi_minor,
        origin=geometry.centroid,
    )
    return rotate(ellipse, angle, origin=geometry.centroid)


def _predicted_rectangle_candidate(
    geometry: Polygon,
    angle_degrees: float,
    aspect_ratio: float,
) -> Polygon:
    ratio = min(20.0, max(1.0, aspect_ratio))
    length = math.sqrt(geometry.area * ratio)
    width = math.sqrt(geometry.area / ratio)
    center_x, center_y = geometry.centroid.coords[0]
    candidate = box(
        center_x - length / 2,
        center_y - width / 2,
        center_x + length / 2,
        center_y + width / 2,
    )
    return rotate(candidate, angle_degrees, origin=geometry.centroid)


def _orthogonal_candidate(geometry: Polygon, angle: float) -> Polygon | None:
    rotated = rotate(geometry, -angle, origin=geometry.centroid)
    coordinates = list(rotated.exterior.coords[:-1])
    while len(coordinates) >= 4:
        orientations = []
        for index, start in enumerate(coordinates):
            stop = coordinates[(index + 1) % len(coordinates)]
            orientations.append(
                "horizontal" if abs(stop[0] - start[0]) >= abs(stop[1] - start[1]) else "vertical"
            )
        repeated = next(
            (
                index
                for index, orientation in enumerate(orientations)
                if orientation == orientations[(index + 1) % len(orientations)]
            ),
            None,
        )
        if repeated is None:
            break
        coordinates.pop((repeated + 1) % len(coordinates))
    if len(coordinates) < 4:
        return None
    orientations = []
    constants = []
    for index, start in enumerate(coordinates):
        stop = coordinates[(index + 1) % len(coordinates)]
        horizontal = abs(stop[0] - start[0]) >= abs(stop[1] - start[1])
        orientations.append("horizontal" if horizontal else "vertical")
        constants.append((start[1] + stop[1]) / 2 if horizontal else (start[0] + stop[0]) / 2)
    if any(
        orientations[index] == orientations[(index + 1) % len(orientations)]
        for index in range(len(orientations))
    ):
        return None
    snapped = []
    for index in range(len(coordinates)):
        previous = (index - 1) % len(coordinates)
        if orientations[previous] == "vertical":
            x_value = constants[previous]
            y_value = constants[index]
        else:
            x_value = constants[index]
            y_value = constants[previous]
        snapped.append((x_value, y_value))
    candidate = _largest_polygon(Polygon(snapped))
    if candidate is None:
        return None
    return rotate(candidate, angle, origin=geometry.centroid)


def regularize_geometry(
    geometry: Polygon,
    config: RegularizationConfig = DEFAULT_CONFIG,
    *,
    clip_geometry: Polygon | None = None,
    predicted_shape_type: str | None = None,
    shape_confidence: float | None = None,
    predicted_orientation_degrees: float | None = None,
    predicted_aspect_ratio: float | None = None,
) -> RegularizedGeometry:
    """Fit a conservative architectural candidate or retain the source."""
    config.validate()
    source = _largest_polygon(geometry)
    if source is None or source.area <= 0 or source.length <= 0:
        raise ValueError("geometry must contain a non-empty polygon")
    source_vertices = _vertex_count(source)
    circularity = min(1.0, 4 * math.pi * source.area / source.length**2)
    rectangle, angle, length, width = _oriented_rectangle(source)
    rectangularity = min(1.0, source.area / max(rectangle.area, 1e-9))
    candidates: list[tuple[str, Polygon, float, str]] = []

    learned_shape = (
        predicted_shape_type
        if predicted_shape_type in {"round", "rectangle", "complex"}
        and shape_confidence is not None
        and math.isfinite(shape_confidence)
        and shape_confidence >= config.minimum_learned_shape_confidence
        else None
    )

    radius = math.sqrt(source.area / math.pi)
    circle = Point(source.centroid).buffer(radius, quad_segs=config.circle_resolution)
    circle_iou = _fit_iou(source, circle)
    if learned_shape == "round" and circle_iou >= config.minimum_learned_fit_iou:
        candidates.append(("circle", circle, circle_iou, "model"))
    elif (
        learned_shape == "rectangle"
        and predicted_orientation_degrees is not None
        and predicted_aspect_ratio is not None
        and math.isfinite(predicted_orientation_degrees)
        and math.isfinite(predicted_aspect_ratio)
    ):
        learned_rectangle = _predicted_rectangle_candidate(
            source,
            predicted_orientation_degrees,
            predicted_aspect_ratio,
        )
        learned_rectangle_iou = _fit_iou(source, learned_rectangle)
        if learned_rectangle_iou >= config.minimum_learned_fit_iou:
            candidates.append(("rectangle", learned_rectangle, learned_rectangle_iou, "model"))

    rectangle_iou = _fit_iou(source, rectangle)
    if learned_shape is None:
        if rectangle_iou >= config.minimum_rectangle_fit_iou:
            candidates.append(("rectangle", rectangle, rectangle_iou, "geometry"))
        if circularity >= config.minimum_circularity and circle_iou >= config.minimum_round_fit_iou:
            candidates.append(("circle", circle, circle_iou, "geometry"))

    if config.allow_ellipses:
        ellipse = _ellipse_candidate(source, angle, length, width, config.circle_resolution)
        ellipse_iou = _fit_iou(source, ellipse)
        if (
            circularity >= config.minimum_circularity
            and ellipse_iou >= config.minimum_round_fit_iou
        ):
            candidates.append(("ellipse", ellipse, ellipse_iou, "geometry"))

    orthogonal = _orthogonal_candidate(source, angle)
    if orthogonal is not None:
        orthogonal_iou = _fit_iou(source, orthogonal)
        orthogonal_vertices = _vertex_count(orthogonal)
        reduction = 1 - orthogonal_vertices / max(source_vertices, 1)
        if (
            orthogonal_iou >= config.minimum_orthogonal_fit_iou
            and orthogonal_vertices <= config.maximum_orthogonal_vertices
            and reduction >= config.minimum_orthogonal_vertex_reduction_fraction
        ):
            candidates.append(("orthogonal", orthogonal, orthogonal_iou, "geometry"))

    if candidates:
        best_fit = max(candidate[2] for candidate in candidates)
        simple_candidates = [
            candidate
            for candidate in candidates
            if candidate[2] >= best_fit - config.simplicity_iou_tolerance
        ]
        complexity = {"circle": 0, "rectangle": 0, "ellipse": 1, "orthogonal": 2}
        shape_type, result, fit_iou, selection_source = min(
            simple_candidates,
            key=lambda value: (complexity[value[0]], -value[2]),
        )
    else:
        shape_type, result, fit_iou, selection_source = (
            "raw",
            source,
            1.0,
            "model-complex" if learned_shape == "complex" else "fallback",
        )
    clipped_to_patch = False
    if clip_geometry is not None and not clip_geometry.covers(result):
        clipped = _largest_polygon(result.intersection(clip_geometry))
        if clipped is None:
            shape_type, result, fit_iou, selection_source = ("raw", source, 1.0, "fallback")
        else:
            result = clipped
            fit_iou = _fit_iou(source, result)
            clipped_to_patch = True
    result_orientation = (
        float(predicted_orientation_degrees)
        if shape_type == "rectangle"
        and selection_source == "model"
        and predicted_orientation_degrees is not None
        else float(angle)
    )
    return RegularizedGeometry(
        geometry=result,
        shape_type=shape_type,
        fit_iou=fit_iou,
        area_ratio=float(result.area / source.area),
        circularity=float(circularity),
        rectangularity=float(rectangularity),
        orientation_degrees=result_orientation,
        source_vertices=source_vertices,
        regularized_vertices=_vertex_count(result),
        clipped_to_patch=clipped_to_patch,
        selection_source=selection_source,
    )


def _frozen_patch_geometry(patch_name: str) -> Polygon:
    parts = patch_name.split("_")
    if len(parts) != 4 or not parts[0].endswith("N"):
        raise ValueError(f"invalid frozen patch name: {patch_name}")
    minx, miny, size = (int(value) for value in parts[1:])
    return box(minx, miny, minx + size, miny + size)


def regularize_geoparquet(
    source_path: Path,
    output_path: Path,
    *,
    config: RegularizationConfig = DEFAULT_CONFIG,
    max_records: int | None = None,
) -> dict:
    """Regularize a GeoParquet file by row group with resumable work shards."""
    config.validate()
    source_path = source_path.resolve()
    output_path = output_path.resolve()
    source_digest = sha256(source_path)
    manifest_path = output_path.with_suffix(".manifest.json")
    parameters = asdict(config)
    if output_path.is_file() and manifest_path.is_file():
        completed = json.loads(manifest_path.read_text())
        if (
            completed.get("version") == REGULARIZATION_VERSION
            and completed.get("source_sha256") == source_digest
            and completed.get("parameters") == parameters
            and completed.get("max_records") == max_records
        ):
            return completed
        raise ValueError("existing regularized output has different provenance")

    parquet_file = pq.ParquetFile(source_path)
    work_dir = output_path.parent / f".{output_path.stem}-work"
    work_dir.mkdir(parents=True, exist_ok=True)
    written = 0
    shape_counts: dict[str, int] = {}
    fit_iou_sum = 0.0
    clipped_to_patch_count = 0
    for row_group in range(parquet_file.num_row_groups):
        if max_records is not None and written >= max_records:
            break
        shard_path = work_dir / f"part-{row_group:06d}.parquet"
        done_path = work_dir / f"part-{row_group:06d}.done.json"
        if done_path.is_file() and shard_path.is_file():
            completed = json.loads(done_path.read_text())
            written += int(completed["rows"])
            fit_iou_sum += float(completed["fit_iou_sum"])
            clipped_to_patch_count += int(completed["clipped_to_patch_count"])
            for shape_type, count in completed["shape_counts"].items():
                shape_counts[shape_type] = shape_counts.get(shape_type, 0) + int(count)
            continue
        table = parquet_file.read_row_group(row_group)
        frame = table.to_pandas()
        if max_records is not None:
            frame = frame.iloc[: max_records - written].copy()
        geometries = gpd.GeoSeries.from_wkb(frame.pop("geometry"), crs=32636)
        row_records = frame.to_dict("records")
        results = [
            regularize_geometry(
                geometry,
                config,
                clip_geometry=_frozen_patch_geometry(patch_name),
                predicted_shape_type=row.get("predicted_shape_type"),
                shape_confidence=row.get("shape_confidence"),
                predicted_orientation_degrees=row.get("predicted_orientation_degrees"),
                predicted_aspect_ratio=row.get("predicted_aspect_ratio"),
            )
            for geometry, patch_name, row in zip(
                geometries, frame.patch_name, row_records, strict=True
            )
        ]
        learned_columns = [
            column
            for column in (
                "predicted_shape_type",
                "shape_confidence",
                "round_probability",
                "rectangle_probability",
                "complex_probability",
                "predicted_orientation_degrees",
                "predicted_aspect_ratio",
            )
            if column in frame
        ]
        output = gpd.GeoDataFrame(
            {
                "patch_name": frame.patch_name.astype("string"),
                "component_index": frame.component_index.astype("int64"),
                "source_area_m2": frame.area_m2.astype("float64"),
                "area_m2": [result.geometry.area for result in results],
                "shape_type": [result.shape_type for result in results],
                "shape_selection_source": [result.selection_source for result in results],
                "fit_iou": [result.fit_iou for result in results],
                "area_ratio": [result.area_ratio for result in results],
                "circularity": [result.circularity for result in results],
                "rectangularity": [result.rectangularity for result in results],
                "orientation_degrees": [result.orientation_degrees for result in results],
                "source_vertices": [result.source_vertices for result in results],
                "regularized_vertices": [result.regularized_vertices for result in results],
                "clipped_to_patch": [result.clipped_to_patch for result in results],
                **{column: frame[column].to_numpy() for column in learned_columns},
                "geometry": [result.geometry for result in results],
            },
            crs=32636,
        )
        output.to_parquet(shard_path, index=False)
        chunk_counts = output.shape_type.value_counts().to_dict()
        chunk_fit_sum = float(output.fit_iou.sum())
        chunk_clipped_count = int(output.clipped_to_patch.sum())
        done_path.write_text(
            json.dumps(
                {
                    "rows": len(output),
                    "shape_counts": chunk_counts,
                    "fit_iou_sum": chunk_fit_sum,
                    "clipped_to_patch_count": chunk_clipped_count,
                },
                indent=2,
                sort_keys=True,
            )
            + "\n"
        )
        written += len(output)
        fit_iou_sum += chunk_fit_sum
        clipped_to_patch_count += chunk_clipped_count
        for shape_type, count in chunk_counts.items():
            shape_counts[shape_type] = shape_counts.get(shape_type, 0) + int(count)
        print(
            f"regularized {written:,} records; "
            + ", ".join(f"{key}={value:,}" for key, value in sorted(shape_counts.items())),
            flush=True,
        )

    shard_paths = sorted(work_dir.glob("part-*.parquet"))
    rows = compact_geoparquet_shards(shard_paths, output_path)
    if rows != written:
        raise ValueError(f"compacted rows {rows} != processed rows {written}")
    result = {
        "format": "ssd-rs-regularized-building-polygons",
        "version": REGULARIZATION_VERSION,
        "source": str(source_path),
        "source_sha256": source_digest,
        "output": output_path.name,
        "output_sha256": sha256(output_path),
        "rows": rows,
        "max_records": max_records,
        "parameters": parameters,
        "shape_counts": dict(sorted(shape_counts.items())),
        "clipped_to_patch_count": clipped_to_patch_count,
        "mean_selected_fit_iou": fit_iou_sum / rows if rows else None,
        "crs": "EPSG:32636",
    }
    temporary_manifest = manifest_path.with_suffix(".part.json")
    temporary_manifest.write_text(json.dumps(result, indent=2, sort_keys=True) + "\n")
    temporary_manifest.replace(manifest_path)
    shutil.rmtree(work_dir)
    return result
