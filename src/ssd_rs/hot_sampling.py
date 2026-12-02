"""Lattice-aligned square sampling inside dissolved HOT coverage."""
from __future__ import annotations

import math
from collections.abc import Mapping
from dataclasses import dataclass

import geopandas as gpd
import numpy as np
import pandas as pd
import pyproj
import shapely


@dataclass(frozen=True)
class GridPhase:
    """One regular square-grid phase on an absolute metre lattice."""

    x: int
    y: int
    count: int


@dataclass(frozen=True)
class ProjectSamplingResult:
    """Project-aware sampling artifacts in one consistent output CRS."""

    tiles: gpd.GeoDataFrame
    islands: gpd.GeoDataFrame
    projects: gpd.GeoDataFrame


@dataclass(frozen=True)
class DatedProjectSamplingResult:
    """Capture-date-aware sampling artifacts in one output CRS."""

    tiles: gpd.GeoDataFrame
    islands: gpd.GeoDataFrame
    projects: gpd.GeoDataFrame
    imagery_regions: gpd.GeoDataFrame


def validate_grid(side_m: int, lattice_m: int) -> None:
    """Validate a square side against the Sentinel-2 alignment lattice."""
    if side_m <= 0:
        raise ValueError("side_m must be positive")
    if lattice_m <= 0:
        raise ValueError("lattice_m must be positive")
    if side_m % lattice_m:
        raise ValueError(
            f"side_m={side_m} must be a multiple of lattice_m={lattice_m}"
        )


def dissolve_coverage(
    tasks: gpd.GeoDataFrame,
    *,
    project_ids: tuple[int, ...] | list[int] | None = None,
    target_crs: str | int,
    closing_tolerance_m: float = 0.0,
):
    """Project and dissolve selected HOT task polygons into one geometry.

    ``closing_tolerance_m`` applies an outward then inward buffer after the
    union. This closes gaps narrower than roughly twice the tolerance while
    preserving larger, meaningful holes.
    """
    if closing_tolerance_m < 0:
        raise ValueError("closing_tolerance_m must be non-negative")
    selected = tasks
    if project_ids is not None:
        wanted = {int(value) for value in project_ids}
        selected = tasks[tasks.project_id.astype(int).isin(wanted)]
    if selected.empty:
        raise ValueError("no HOT task polygons matched the selection")
    projected = selected.to_crs(target_crs)
    coverage = shapely.make_valid(projected.geometry.union_all())
    if closing_tolerance_m:
        coverage = shapely.make_valid(
            coverage
            .buffer(closing_tolerance_m, join_style="mitre")
            .buffer(-closing_tolerance_m, join_style="mitre")
        )
    if coverage.is_empty:
        raise ValueError("dissolved HOT coverage is empty")
    return coverage


def _axis_origins(
    minimum: float,
    maximum: float,
    *,
    side_m: int,
    phase_m: int,
) -> np.ndarray:
    """Integer origins in ``[minimum, maximum - side_m]`` for one phase."""
    # Projected polygon bounds can carry sub-nanometre floating noise after a
    # CRS transform. The tolerance prevents losing a truly boundary-aligned
    # origin without admitting a meaningfully exterior square.
    tolerance = 1e-8
    first_index = math.ceil((minimum - phase_m - tolerance) / side_m)
    last_index = math.floor(
        (maximum - side_m - phase_m + tolerance) / side_m
    )
    if last_index < first_index:
        return np.empty(0, dtype=np.int64)
    return (
        phase_m
        + np.arange(first_index, last_index + 1, dtype=np.int64) * side_m
    )


def covered_tile_origins(
    coverage,
    *,
    side_m: int,
    phase_x: int,
    phase_y: int,
) -> tuple[np.ndarray, np.ndarray]:
    """Lower-left origins of phase-grid squares fully covered by ``coverage``."""
    if coverage.is_empty:
        empty = np.empty(0, dtype=np.int64)
        return empty, empty
    minx, miny, maxx, maxy = coverage.bounds
    xs = _axis_origins(minx, maxx, side_m=side_m, phase_m=phase_x)
    ys = _axis_origins(miny, maxy, side_m=side_m, phase_m=phase_y)
    if not len(xs) or not len(ys):
        empty = np.empty(0, dtype=np.int64)
        return empty, empty
    grid_x, grid_y = np.meshgrid(xs, ys)
    flat_x = grid_x.ravel()
    flat_y = grid_y.ravel()
    squares = shapely.box(
        flat_x,
        flat_y,
        flat_x + side_m,
        flat_y + side_m,
    )
    keep = shapely.covers(coverage, squares)
    return flat_x[keep], flat_y[keep]


def best_global_phase(
    coverage,
    *,
    side_m: int,
    lattice_m: int = 60,
    lattice_origin_x: int = 0,
    lattice_origin_y: int = 0,
) -> GridPhase:
    """Exhaustively select the regular-grid phase with most covered squares.

    Ties use the lexicographically smallest ``(phase_x, phase_y)`` so repeated
    builds are deterministic.
    """
    validate_grid(side_m, lattice_m)
    if coverage.is_empty:
        return GridPhase(
            lattice_origin_x % side_m,
            lattice_origin_y % side_m,
            0,
        )
    best: GridPhase | None = None
    phase_x_values = sorted(
        {
            (lattice_origin_x + offset) % side_m
            for offset in range(0, side_m, lattice_m)
        }
    )
    phase_y_values = sorted(
        {
            (lattice_origin_y + offset) % side_m
            for offset in range(0, side_m, lattice_m)
        }
    )
    for phase_x in phase_x_values:
        for phase_y in phase_y_values:
            xs, _ = covered_tile_origins(
                coverage,
                side_m=side_m,
                phase_x=phase_x,
                phase_y=phase_y,
            )
            candidate = GridPhase(phase_x, phase_y, len(xs))
            if best is None or candidate.count > best.count:
                best = candidate
    assert best is not None
    return best


def build_global_phase_tiles(
    coverage,
    *,
    zone: int,
    crs: str | int,
    side_m: int,
    lattice_m: int = 60,
    hemisphere: str = "N",
    lattice_origin_x: int = 0,
    lattice_origin_y: int = 0,
) -> tuple[gpd.GeoDataFrame, GridPhase]:
    """Build the maximum-count single-phase regular grid inside coverage."""
    hemisphere = hemisphere.upper()
    if hemisphere not in {"N", "S"}:
        raise ValueError("hemisphere must be 'N' or 'S'")
    phase = best_global_phase(
        coverage,
        side_m=side_m,
        lattice_m=lattice_m,
        lattice_origin_x=lattice_origin_x,
        lattice_origin_y=lattice_origin_y,
    )
    xs, ys = covered_tile_origins(
        coverage,
        side_m=side_m,
        phase_x=phase.x,
        phase_y=phase.y,
    )
    order = np.lexsort((xs, ys))
    xs = xs[order]
    ys = ys[order]
    tiles = gpd.GeoDataFrame(
        {
            "name": [
                f"{zone}{hemisphere}_{int(x)}_{int(y)}_{side_m}"
                for x, y in zip(xs, ys, strict=True)
            ],
            "zone": np.full(len(xs), zone, dtype=np.int16),
            "minx": xs,
            "miny": ys,
            "side_m": np.full(len(xs), side_m, dtype=np.int32),
            "phase_x": np.full(len(xs), phase.x, dtype=np.int32),
            "phase_y": np.full(len(xs), phase.y, dtype=np.int32),
            "geometry": shapely.box(xs, ys, xs + side_m, ys + side_m),
        },
        geometry="geometry",
        crs=crs,
    )
    return tiles, phase


def build_per_polygon_phase_tiles(
    coverage,
    *,
    zone: int,
    crs: str | int,
    side_m: int,
    lattice_m: int = 60,
    passes: int = 1,
    island_prefix: str = "",
    hemisphere: str = "N",
    lattice_origin_x: int = 0,
    lattice_origin_y: int = 0,
) -> tuple[gpd.GeoDataFrame, gpd.GeoDataFrame]:
    """Run repeated best-phase packing independently per polygon component.

    Components are disjoint, so squares contained by different components
    cannot overlap even when their grid phases differ. Before every additional
    pass, all previously selected tile footprints are subtracted; later passes
    therefore fill residual space without overlapping earlier tiles.
    """
    if passes < 1:
        raise ValueError("passes must be at least one")
    if coverage.geom_type == "Polygon":
        parts = [coverage]
    elif coverage.geom_type == "MultiPolygon":
        parts = list(coverage.geoms)
    else:
        raise ValueError(
            "coverage must be a Polygon or MultiPolygon, "
            f"got {coverage.geom_type}"
        )
    parts.sort(key=lambda part: (*part.bounds, part.area))

    tile_frames = []
    island_records = []
    for index, part in enumerate(parts, start=1):
        island_id = f"{island_prefix}island-{index:04d}"
        available = part
        island_record = {
            "island_id": island_id,
            "area_m2": float(part.area),
            "geometry": part,
        }
        total_tiles = 0
        for pass_index in range(1, passes + 1):
            component_tiles, phase = build_global_phase_tiles(
                available,
                zone=zone,
                crs=crs,
                side_m=side_m,
                lattice_m=lattice_m,
                hemisphere=hemisphere,
                lattice_origin_x=lattice_origin_x,
                lattice_origin_y=lattice_origin_y,
            )
            component_tiles.insert(0, "pass_index", pass_index)
            component_tiles.insert(0, "island_id", island_id)
            tile_frames.append(component_tiles)
            island_record[f"pass_{pass_index}_phase_x"] = phase.x
            island_record[f"pass_{pass_index}_phase_y"] = phase.y
            island_record[f"pass_{pass_index}_tile_count"] = phase.count
            total_tiles += phase.count
            if not component_tiles.empty:
                available = shapely.make_valid(
                    available.difference(component_tiles.geometry.union_all())
                )
        island_record["tile_count"] = total_tiles
        island_record["untiled_area_m2"] = float(available.area)
        island_records.append(island_record)

    tiles = gpd.GeoDataFrame(
        pd.concat(tile_frames, ignore_index=True),
        geometry="geometry",
        crs=crs,
    )
    islands = gpd.GeoDataFrame(
        island_records,
        geometry="geometry",
        crs=crs,
    )
    return tiles, islands


def _topology_counts(geometry) -> tuple[int, int]:
    if geometry.geom_type == "Polygon":
        parts = [geometry]
    elif geometry.geom_type == "MultiPolygon":
        parts = list(geometry.geoms)
    else:
        return 0, 0
    return len(parts), sum(len(part.interiors) for part in parts)


def _polygonal_geometry(geometry):
    """Return only polygonal parts of an arbitrary valid geometry."""
    polygons = []

    def collect(value) -> None:
        if value.is_empty:
            return
        if value.geom_type == "Polygon":
            polygons.append(value)
            return
        if value.geom_type in {"MultiPolygon", "GeometryCollection"}:
            for part in value.geoms:
                collect(part)

    collect(shapely.make_valid(geometry))
    if not polygons:
        return shapely.Polygon()
    return shapely.make_valid(shapely.union_all(polygons))


def _single_metadata(
    frame: pd.DataFrame,
    column: str,
    *,
    project_id,
    required: bool = False,
):
    """Return one project-level footprint value, rejecting ambiguity."""
    if column not in frame:
        if required:
            raise ValueError(
                f"imagery footprints for project {project_id} are missing "
                f"{column!r}"
            )
        return None
    values = frame[column].dropna().unique().tolist()
    if not values:
        if required:
            raise ValueError(
                f"imagery footprints for project {project_id} have no "
                f"{column!r}"
            )
        return None
    if len(values) != 1:
        raise ValueError(
            f"imagery footprints for project {project_id} contain multiple "
            f"{column!r} values: {values}"
        )
    return values[0]


def _project_crs(
    project: gpd.GeoDataFrame,
    project_id,
    target_crs: str | int | Mapping | None,
) -> tuple[pyproj.CRS, int, str]:
    if isinstance(target_crs, Mapping):
        if project_id not in target_crs:
            raise ValueError(f"no target CRS supplied for project {project_id}")
        selected_crs = target_crs[project_id]
    elif target_crs is not None:
        selected_crs = target_crs
    else:
        lonlat = project.to_crs(4326).geometry.union_all().centroid
        zone = max(1, min(60, int(math.floor((lonlat.x + 180) / 6) + 1)))
        selected_crs = (32600 if lonlat.y >= 0 else 32700) + zone

    crs = pyproj.CRS.from_user_input(selected_crs)
    if not crs.is_projected or not crs.utm_zone:
        raise ValueError(
            f"project {project_id} requires a projected UTM CRS, got {crs}"
        )
    zone_text = crs.utm_zone
    return crs, int(zone_text[:-1]), zone_text[-1].upper()


def _text_metadata(project: gpd.GeoDataFrame, column: str) -> str:
    if column not in project:
        return ""
    values = sorted(
        {
            str(value).strip()
            for value in project[column].dropna()
            if str(value).strip()
        }
    )
    return " | ".join(values)


def _date_metadata(
    project: gpd.GeoDataFrame,
    column: str,
    *,
    reducer: str,
) -> pd.Timestamp | pd.NaT:
    if column not in project:
        return pd.NaT
    values = pd.to_datetime(project[column], errors="coerce").dropna()
    if values.empty:
        return pd.NaT
    value = values.min() if reducer == "min" else values.max()
    return pd.Timestamp(value).normalize()


def build_project_sampling_tiles(
    tasks: gpd.GeoDataFrame,
    *,
    side_m: int = 540,
    lattice_m: int = 60,
    closing_tolerance_m: float = 5.0,
    passes: int = 2,
    project_column: str = "project_id",
    validation_column: str = "validation_end",
    target_crs: str | int | Mapping | None = None,
    output_crs: str | int | None = None,
) -> ProjectSamplingResult:
    """Build project-preserving, repeated-phase HOT sample tiles.

    Every project is independently projected, dissolved, tolerance-closed,
    split into polygon islands and packed for ``passes`` iterations. Tile
    geometry is returned in ``output_crs`` while integer ``minx``/``miny`` and
    phase columns remain in the tile's recorded ``utm_epsg`` CRS. Packing is
    non-overlapping within each project; geographically overlapping projects
    remain separate dated samples, distinguished by ``tile_id``. The project
    validation date is the latest non-null ``validation_column`` value among
    that project's source tasks.
    """
    validate_grid(side_m, lattice_m)
    if tasks.crs is None:
        raise ValueError("HOT tasks must declare a CRS")
    if project_column not in tasks:
        raise ValueError(f"HOT tasks are missing {project_column!r}")
    if validation_column not in tasks:
        raise ValueError(f"HOT tasks are missing {validation_column!r}")
    if tasks[project_column].isna().any():
        raise ValueError("HOT tasks contain null project identifiers")
    if closing_tolerance_m < 0:
        raise ValueError("closing_tolerance_m must be non-negative")
    if passes < 1:
        raise ValueError("passes must be at least one")
    output_crs = output_crs or tasks.crs

    tile_frames = []
    island_frames = []
    project_records = []
    grouped = tasks.groupby(project_column, sort=True)
    for project_id, project in grouped:
        grid_crs, zone, hemisphere = _project_crs(
            project,
            project_id,
            target_crs,
        )
        validation_date = _date_metadata(
            project,
            validation_column,
            reducer="max",
        )
        if pd.isna(validation_date):
            raise ValueError(
                f"project {project_id} has no valid {validation_column}"
            )
        metadata = {
            "project_id": project_id,
            "project_name": _text_metadata(project, "project_name"),
            "imagery": _text_metadata(project, "imagery"),
            "imagery_offset_east_m": _single_metadata(
                project, "imagery_offset_east_m", project_id=project_id
            ),
            "imagery_offset_north_m": _single_metadata(
                project, "imagery_offset_north_m", project_id=project_id
            ),
            "imagery_offset_source": _single_metadata(
                project, "imagery_offset_source", project_id=project_id
            ),
            "imagery_offset_scope": _single_metadata(
                project, "imagery_offset_scope", project_id=project_id
            ),
            "imagery_offset_review_status": _single_metadata(
                project, "imagery_offset_review_status", project_id=project_id
            ),
            "mapping_start": _date_metadata(
                project, "mapping_start", reducer="min"
            ),
            "mapping_end": _date_metadata(
                project, "mapping_end", reducer="max"
            ),
            "validation_date": validation_date,
            "osm_snapshot_at": _date_metadata(
                project, "osm_snapshot_at", reducer="max"
            ),
            "source_task_count": len(project),
            "utm_epsg": grid_crs.to_epsg(),
            "zone": zone,
            "hemisphere": hemisphere,
            # Southern UTM false northing shifts ESA's absolute 60 m lattice.
            "lattice_origin_x": 0,
            "lattice_origin_y": 0 if hemisphere == "N" else -40,
        }
        raw_coverage = dissolve_coverage(
            project,
            target_crs=grid_crs,
        )
        coverage = dissolve_coverage(
            project,
            target_crs=grid_crs,
            closing_tolerance_m=closing_tolerance_m,
        )
        project_tiles, project_islands = build_per_polygon_phase_tiles(
            coverage,
            zone=zone,
            crs=grid_crs,
            side_m=side_m,
            lattice_m=lattice_m,
            passes=passes,
            island_prefix=f"project-{project_id}-",
            hemisphere=hemisphere,
            lattice_origin_x=metadata["lattice_origin_x"],
            lattice_origin_y=metadata["lattice_origin_y"],
        )
        for column, value in reversed(metadata.items()):
            if column in project_tiles:
                project_tiles[column] = value
            else:
                project_tiles.insert(0, column, value)
            if column in project_islands:
                project_islands[column] = value
            else:
                project_islands.insert(0, column, value)
        project_tiles.insert(
            0,
            "tile_id",
            [
                f"hot-{project_id}-{name}-pass{pass_index}"
                for name, pass_index in zip(
                    project_tiles.name,
                    project_tiles.pass_index,
                    strict=True,
                )
            ],
        )
        tile_frames.append(project_tiles.to_crs(output_crs))
        island_frames.append(project_islands.to_crs(output_crs))

        raw_components, raw_holes = _topology_counts(raw_coverage)
        components, holes = _topology_counts(coverage)
        added_area = coverage.difference(raw_coverage).area
        removed_area = raw_coverage.difference(coverage).area
        project_geometry = gpd.GeoSeries(
            [coverage],
            crs=grid_crs,
        ).to_crs(output_crs).iloc[0]
        project_records.append(
            {
                **metadata,
                "closing_tolerance_m": closing_tolerance_m,
                "raw_area_m2": float(raw_coverage.area),
                "area_m2": float(coverage.area),
                "added_area_m2": float(added_area),
                "removed_area_m2": float(removed_area),
                "raw_components": raw_components,
                "components": components,
                "raw_holes": raw_holes,
                "holes": holes,
                "island_count": len(project_islands),
                "tile_count": len(project_tiles),
                "geometry": project_geometry,
            }
        )

    tiles = gpd.GeoDataFrame(
        pd.concat(tile_frames, ignore_index=True),
        geometry="geometry",
        crs=output_crs,
    )
    islands = gpd.GeoDataFrame(
        pd.concat(island_frames, ignore_index=True),
        geometry="geometry",
        crs=output_crs,
    )
    projects = gpd.GeoDataFrame(
        project_records,
        geometry="geometry",
        crs=output_crs,
    )
    if not tiles.tile_id.is_unique:
        raise ValueError("project sampling generated duplicate tile IDs")
    return ProjectSamplingResult(tiles=tiles, islands=islands, projects=projects)


def build_dated_project_sampling_tiles(
    tasks: gpd.GeoDataFrame,
    imagery_footprints: gpd.GeoDataFrame,
    *,
    side_m: int = 540,
    lattice_m: int = 60,
    closing_tolerance_m: float = 5.0,
    seam_clearance_m: float = 20.0,
    passes: int = 2,
    project_column: str = "project_id",
    footprint_project_column: str = "project_id",
    capture_date_column: str = "capture_date",
    validation_column: str = "validation_end",
    target_crs: str | int | Mapping | None = None,
    output_crs: str | int | None = None,
) -> DatedProjectSamplingResult:
    """Build project- and capture-date-preserving HOT sampling tiles.

    HOT tasks are dissolved and tolerance-closed per project. Esri source
    footprints are dissolved by capture date; overlaps between different dates
    are treated as ambiguous and removed. Each exclusive date geometry is then
    eroded by ``seam_clearance_m`` before intersection with the authoritative
    HOT coverage. The existing per-island repeated phase search runs only on
    those safe temporal regions.

    The footprint query should extend beyond the HOT coverage. When a
    ``query_padding_m`` column is present, every value must be at least the seam
    clearance so a query-clipping edge cannot enter the accepted area.
    """
    validate_grid(side_m, lattice_m)
    if tasks.crs is None:
        raise ValueError("HOT tasks must declare a CRS")
    if imagery_footprints.crs is None:
        raise ValueError("imagery footprints must declare a CRS")
    if project_column not in tasks:
        raise ValueError(f"HOT tasks are missing {project_column!r}")
    if validation_column not in tasks:
        raise ValueError(f"HOT tasks are missing {validation_column!r}")
    if footprint_project_column not in imagery_footprints:
        raise ValueError(
            "imagery footprints are missing "
            f"{footprint_project_column!r}"
        )
    if capture_date_column not in imagery_footprints:
        raise ValueError(
            f"imagery footprints are missing {capture_date_column!r}"
        )
    if closing_tolerance_m < 0:
        raise ValueError("closing_tolerance_m must be non-negative")
    if seam_clearance_m < 0:
        raise ValueError("seam_clearance_m must be non-negative")
    if passes < 1:
        raise ValueError("passes must be at least one")
    if tasks[project_column].isna().any():
        raise ValueError("HOT tasks contain null project identifiers")
    if imagery_footprints[footprint_project_column].isna().any():
        raise ValueError("imagery footprints contain null project identifiers")
    output_crs = output_crs or tasks.crs

    tile_frames = []
    island_frames = []
    region_frames = []
    project_records = []
    for project_id, project in tasks.groupby(project_column, sort=True):
        project_footprints = imagery_footprints.loc[
            imagery_footprints[footprint_project_column].astype(str)
            == str(project_id)
        ].copy()
        if project_footprints.empty:
            raise ValueError(
                f"project {project_id} has no imagery capture footprints"
            )
        project_footprints[capture_date_column] = pd.to_datetime(
            project_footprints[capture_date_column],
            errors="coerce",
        ).dt.normalize()
        if project_footprints[capture_date_column].isna().any():
            raise ValueError(
                f"project {project_id} has undated imagery footprints"
            )
        if "query_padding_m" in project_footprints:
            padding = pd.to_numeric(
                project_footprints.query_padding_m,
                errors="coerce",
            )
            if padding.isna().any() or (padding < seam_clearance_m).any():
                raise ValueError(
                    f"project {project_id} query padding must be at least "
                    f"the {seam_clearance_m:g} m seam clearance"
                )

        grid_crs, zone, hemisphere = _project_crs(
            project,
            project_id,
            target_crs,
        )
        validation_date = _date_metadata(
            project,
            validation_column,
            reducer="max",
        )
        if pd.isna(validation_date):
            raise ValueError(
                f"project {project_id} has no valid {validation_column}"
            )
        coverage = dissolve_coverage(
            project,
            target_crs=grid_crs,
            closing_tolerance_m=closing_tolerance_m,
        )
        projected_footprints = project_footprints.to_crs(grid_crs)

        displayed_at = _single_metadata(
            project_footprints,
            "displayed_at",
            project_id=project_id,
        )
        release_id = _single_metadata(
            project_footprints,
            "release_id",
            project_id=project_id,
        )
        release_date = _single_metadata(
            project_footprints,
            "release_date",
            project_id=project_id,
        )
        release_title = _single_metadata(
            project_footprints,
            "release_title",
            project_id=project_id,
        )
        imagery_zoom = _single_metadata(
            project_footprints,
            "imagery_zoom",
            project_id=project_id,
        )
        query_padding_m = _single_metadata(
            project_footprints,
            "query_padding_m",
            project_id=project_id,
        )
        old_imagery_version = _single_metadata(
            project_footprints,
            "old_imagery_version",
            project_id=project_id,
        )
        old_imagery_revision = _single_metadata(
            project_footprints,
            "old_imagery_revision",
            project_id=project_id,
        )
        lattice_origin_x = 0
        lattice_origin_y = 0 if hemisphere == "N" else -40
        project_metadata = {
            "project_id": project_id,
            "project_name": _text_metadata(project, "project_name"),
            "imagery": _text_metadata(project, "imagery"),
            "imagery_offset_east_m": _single_metadata(
                project, "imagery_offset_east_m", project_id=project_id
            ),
            "imagery_offset_north_m": _single_metadata(
                project, "imagery_offset_north_m", project_id=project_id
            ),
            "imagery_offset_source": _single_metadata(
                project, "imagery_offset_source", project_id=project_id
            ),
            "imagery_offset_scope": _single_metadata(
                project, "imagery_offset_scope", project_id=project_id
            ),
            "imagery_offset_review_status": _single_metadata(
                project, "imagery_offset_review_status", project_id=project_id
            ),
            "mapping_start": _date_metadata(
                project, "mapping_start", reducer="min"
            ),
            "mapping_end": _date_metadata(
                project, "mapping_end", reducer="max"
            ),
            "validation_date": validation_date,
            "osm_snapshot_at": _date_metadata(
                project, "osm_snapshot_at", reducer="max"
            ),
            "source_task_count": len(project),
            "imagery_displayed_at": (
                pd.Timestamp(displayed_at).normalize()
                if displayed_at is not None
                else pd.NaT
            ),
            "imagery_release_id": str(release_id or ""),
            "imagery_release_date": (
                pd.Timestamp(release_date).normalize()
                if release_date is not None
                else pd.NaT
            ),
            "imagery_release_title": str(release_title or ""),
            "imagery_zoom": (
                int(imagery_zoom) if imagery_zoom is not None else None
            ),
            "query_padding_m": (
                float(query_padding_m)
                if query_padding_m is not None
                else None
            ),
            "seam_clearance_m": float(seam_clearance_m),
            "old_imagery_version": str(old_imagery_version or ""),
            "old_imagery_revision": str(old_imagery_revision or ""),
            "utm_epsg": grid_crs.to_epsg(),
            "zone": zone,
            "hemisphere": hemisphere,
            "lattice_origin_x": lattice_origin_x,
            "lattice_origin_y": lattice_origin_y,
        }

        dated_geometries = {}
        for capture_date, dated_rows in projected_footprints.groupby(
            capture_date_column,
            sort=True,
        ):
            dated_geometries[pd.Timestamp(capture_date).normalize()] = (
                _polygonal_geometry(dated_rows.geometry.union_all())
            )

        ambiguous_parts = []
        dated_items = sorted(dated_geometries.items())
        for index, (_, geometry) in enumerate(dated_items):
            for _, other in dated_items[index + 1:]:
                overlap = geometry.intersection(other)
                if not overlap.is_empty:
                    ambiguous_parts.append(overlap)
        ambiguous = _polygonal_geometry(
            shapely.union_all(ambiguous_parts)
            if ambiguous_parts
            else shapely.Polygon()
        )
        known = _polygonal_geometry(
            shapely.union_all(list(dated_geometries.values()))
        )

        safe_geometries = []
        project_region_rows = []
        project_tile_frames = []
        project_island_frames = []
        for capture_date, source_geometry in dated_items:
            exclusive = _polygonal_geometry(
                source_geometry.difference(ambiguous)
            )
            safe = _polygonal_geometry(
                exclusive
                .buffer(-seam_clearance_m, join_style="mitre")
                .intersection(coverage)
            )
            capture_token = capture_date.date().isoformat()
            region_id = (
                f"project-{project_id}-capture-{capture_token}"
            )
            source_inside = _polygonal_geometry(
                source_geometry.intersection(coverage)
            )
            exclusive_inside = _polygonal_geometry(
                exclusive.intersection(coverage)
            )
            region_tile_count = 0
            region_island_count = 0
            if not safe.is_empty:
                region_tiles, region_islands = (
                    build_per_polygon_phase_tiles(
                        safe,
                        zone=zone,
                        crs=grid_crs,
                        side_m=side_m,
                        lattice_m=lattice_m,
                        passes=passes,
                        island_prefix=f"{region_id}-",
                        hemisphere=hemisphere,
                        lattice_origin_x=lattice_origin_x,
                        lattice_origin_y=lattice_origin_y,
                    )
                )
                region_tile_count = len(region_tiles)
                region_island_count = len(region_islands)
                date_metadata = {
                    **project_metadata,
                    "imagery_capture_date": capture_date,
                    "imagery_date_source": "esri_mosaic_as_of",
                    "imagery_region_id": region_id,
                }
                for column, value in reversed(date_metadata.items()):
                    if column in region_tiles:
                        region_tiles[column] = value
                    else:
                        region_tiles.insert(0, column, value)
                    if column in region_islands:
                        region_islands[column] = value
                    else:
                        region_islands.insert(0, column, value)
                region_tiles.insert(
                    0,
                    "tile_id",
                    [
                        (
                            f"hot-{project_id}-{capture_date:%Y%m%d}-"
                            f"{name}-pass{pass_index}"
                        )
                        for name, pass_index in zip(
                            region_tiles.name,
                            region_tiles.pass_index,
                            strict=True,
                        )
                    ],
                )
                project_tile_frames.append(region_tiles)
                project_island_frames.append(region_islands)
                safe_geometries.append(safe)

            project_region_rows.append({
                **project_metadata,
                "imagery_capture_date": capture_date,
                "imagery_date_source": "esri_mosaic_as_of",
                "imagery_region_id": region_id,
                "source_area_in_project_m2": float(source_inside.area),
                "exclusive_area_in_project_m2": float(
                    exclusive_inside.area
                ),
                "safe_area_m2": float(safe.area),
                "seam_removed_area_m2": float(
                    exclusive_inside.area - safe.area
                ),
                "island_count": region_island_count,
                "tile_count": region_tile_count,
                "geometry": safe,
            })

        safe_union = _polygonal_geometry(
            shapely.union_all(safe_geometries)
            if safe_geometries
            else shapely.Polygon()
        )
        safe_area_sum = sum(geometry.area for geometry in safe_geometries)
        if not math.isclose(
            safe_area_sum,
            safe_union.area,
            rel_tol=0,
            abs_tol=1e-6,
        ):
            raise ValueError(
                f"project {project_id} safe imagery-date regions overlap"
            )
        known_inside = _polygonal_geometry(known.intersection(coverage))
        ambiguous_inside = _polygonal_geometry(
            ambiguous.intersection(coverage)
        )
        exclusive_known = _polygonal_geometry(
            known_inside.difference(ambiguous_inside)
        )

        if project_tile_frames:
            project_tiles = gpd.GeoDataFrame(
                pd.concat(project_tile_frames, ignore_index=True),
                geometry="geometry",
                crs=grid_crs,
            )
            project_tile_area = float(project_tiles.geometry.area.sum())
            project_tile_union_area = float(
                project_tiles.geometry.union_all().area
            )
            if not math.isclose(
                project_tile_area,
                project_tile_union_area,
                rel_tol=0,
                abs_tol=1e-6,
            ):
                raise ValueError(
                    f"project {project_id} dated sample tiles overlap"
                )
            tile_frames.append(project_tiles.to_crs(output_crs))
        if project_island_frames:
            project_islands = gpd.GeoDataFrame(
                pd.concat(project_island_frames, ignore_index=True),
                geometry="geometry",
                crs=grid_crs,
            )
            island_frames.append(project_islands.to_crs(output_crs))

        region_frame = gpd.GeoDataFrame(
            project_region_rows,
            geometry="geometry",
            crs=grid_crs,
        ).to_crs(output_crs)
        region_frames.append(region_frame)
        project_geometry = gpd.GeoSeries(
            [coverage],
            crs=grid_crs,
        ).to_crs(output_crs).iloc[0]
        project_records.append({
            **project_metadata,
            "capture_date_count": len(dated_geometries),
            "capture_dates": " | ".join(
                value.date().isoformat() for value in dated_geometries
            ),
            "closing_tolerance_m": closing_tolerance_m,
            "coverage_area_m2": float(coverage.area),
            "known_imagery_area_m2": float(known_inside.area),
            "unknown_imagery_area_m2": float(
                coverage.difference(known_inside).area
            ),
            "ambiguous_imagery_area_m2": float(ambiguous_inside.area),
            "exclusive_imagery_area_m2": float(exclusive_known.area),
            "safe_imagery_area_m2": float(safe_union.area),
            "seam_removed_area_m2": float(
                exclusive_known.area - safe_union.area
            ),
            "island_count": sum(
                row["island_count"] for row in project_region_rows
            ),
            "tile_count": sum(
                row["tile_count"] for row in project_region_rows
            ),
            "geometry": project_geometry,
        })

    if tile_frames:
        tiles = gpd.GeoDataFrame(
            pd.concat(tile_frames, ignore_index=True),
            geometry="geometry",
            crs=output_crs,
        )
    else:
        tiles = gpd.GeoDataFrame(
            {"tile_id": [], "geometry": []},
            geometry="geometry",
            crs=output_crs,
        )
    if island_frames:
        islands = gpd.GeoDataFrame(
            pd.concat(island_frames, ignore_index=True),
            geometry="geometry",
            crs=output_crs,
        )
    else:
        islands = gpd.GeoDataFrame(
            {"island_id": [], "geometry": []},
            geometry="geometry",
            crs=output_crs,
        )
    imagery_regions = gpd.GeoDataFrame(
        pd.concat(region_frames, ignore_index=True),
        geometry="geometry",
        crs=output_crs,
    )
    projects = gpd.GeoDataFrame(
        project_records,
        geometry="geometry",
        crs=output_crs,
    )
    if not tiles.tile_id.is_unique:
        raise ValueError("dated project sampling generated duplicate tile IDs")
    return DatedProjectSamplingResult(
        tiles=tiles,
        islands=islands,
        projects=projects,
        imagery_regions=imagery_regions,
    )
