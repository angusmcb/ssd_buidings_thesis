"""Experimental, non-canonical patch-index construction.

The production archive uses the frozen 1,200 m index in :mod:`ssd_rs.patches`.
This module deliberately does not write that index.  It supports prospective
grid-size audits with an explicit two-stage spatial mean, so a 600 m proposal
can be measured before any archive or training configuration changes.
"""
from __future__ import annotations

import math

import ee
import pandas as pd
import pyproj

from . import eeutils
from .config import MIN_DENSITY, X0, Y0, zone_crs
from .patches import zone_lonlat_bounds, zone_region

SOURCE_SCALE_M = 4
INTERMEDIATE_SCALE_M = 20
SENTINEL_LATTICE_M = 60
BUILDINGS_PER_HA_FACTOR = 40_000


def validate_experimental_side(side_m: int) -> None:
    """Require exact nesting on the label and Sentinel-2 lattices."""
    if side_m <= 0:
        raise ValueError("side_m must be positive")
    if side_m % SOURCE_SCALE_M:
        raise ValueError(
            f"side_m must be divisible by {SOURCE_SCALE_M} m")
    if side_m % INTERMEDIATE_SCALE_M:
        raise ValueError(
            f"side_m must be divisible by {INTERMEDIATE_SCALE_M} m")
    if side_m % SENTINEL_LATTICE_M:
        raise ValueError(
            f"side_m must be divisible by {SENTINEL_LATTICE_M} m")


def grid_transform(side_m: int) -> list[float]:
    """GDAL-order affine for a prospective grid on the frozen anchors."""
    validate_experimental_side(side_m)
    return [side_m, 0, X0, 0, -side_m, Y0]


def _projection(zone: int, scale_m: int) -> ee.Projection:
    return ee.Projection(
        zone_crs(zone),
        [scale_m, 0, X0, 0, -scale_m, Y0],
    )


def explicit_temporal_max_density(
    zone: int,
    side_m: int,
    *,
    region: ee.Geometry | None = None,
) -> ee.Image:
    """Return explicit mean building density on ``side_m`` grid cells.

    Temporal maximum is evaluated on the archive's effective 4 m grid. Spatial
    aggregation is then a weighted mean from 4 m to 20 m and from 20 m to the
    requested output size.  Both stages are exactly nested on the frozen
    anchors.  This avoids relying on an implicit coarse pyramid lookup at the
    final output scale.
    """
    validate_experimental_side(side_m)
    temporal_max = (
        eeutils.open_buildings(zone)
        .select("building_fractional_count")
        .max()
        .unmask(0)
        .multiply(BUILDINGS_PER_HA_FACTOR)
        .rename("buildings_per_ha")
    )
    if region is not None:
        # A global 4 m default-projection request exceeds Earth Engine's
        # 2^31-pixel graph limit. Clipping each aligned client-side chunk
        # before setting the 4 m projection preserves the calculation while
        # bounding every server request.
        temporal_max = temporal_max.clip(region)
    density_4m = temporal_max.setDefaultProjection(
        _projection(zone, SOURCE_SCALE_M))
    density_20m = (
        density_4m
        .reduceResolution(
            reducer=ee.Reducer.mean(),
            bestEffort=False,
            maxPixels=(INTERMEDIATE_SCALE_M // SOURCE_SCALE_M) ** 2,
        )
        .reproject(_projection(zone, INTERMEDIATE_SCALE_M))
    )
    cells_per_side = side_m // INTERMEDIATE_SCALE_M
    return (
        density_20m
        .reduceResolution(
            reducer=ee.Reducer.mean(),
            bestEffort=False,
            maxPixels=cells_per_side**2,
        )
        .reproject(_projection(zone, side_m))
        .rename("buildings_per_ha")
    )


def selected_features(
    zone: int,
    side_m: int,
    *,
    minimum_density: float = MIN_DENSITY,
    region: ee.Geometry | None = None,
    tile_scale: int = 16,
) -> ee.FeatureCollection:
    """Selected full-region cells as point features with density values."""
    if tile_scale < 1:
        raise ValueError("tile_scale must be positive")
    if region is None:
        region = full_zone_region(zone)
    density = explicit_temporal_max_density(
        zone, side_m, region=region)
    return (
        density
        .updateMask(density.gt(minimum_density))
        .sample(
            region=region,
            projection=_projection(zone, side_m),
            geometries=True,
            dropNulls=True,
            tileScale=tile_scale,
        )
    )


def full_zone_region(zone: int) -> ee.Geometry:
    """Buffered South Sudan intersected with this UTM-zone longitude slice."""
    return (
        eeutils.south_sudan_geometry()
        .intersection(zone_region(zone), 1000)
    )


def projected_chunk_bounds(
    zone: int,
    *,
    chunk_side_m: int = 90_000,
) -> list[tuple[int, int, int, int]]:
    """Aligned UTM chunk bounds covering the configured zone lon/lat box."""
    if chunk_side_m <= 0 or chunk_side_m % SENTINEL_LATTICE_M:
        raise ValueError(
            f"chunk_side_m must be a positive multiple of "
            f"{SENTINEL_LATTICE_M}")
    transformer = pyproj.Transformer.from_crs(
        4326, 32600 + zone, always_xy=True)
    left, bottom, right, top = transformer.transform_bounds(
        *zone_lonlat_bounds(zone), densify_pts=21)
    start_x = X0 + math.floor((left - X0) / chunk_side_m) * chunk_side_m
    start_y = Y0 + math.floor((bottom - Y0) / chunk_side_m) * chunk_side_m
    bounds = []
    for miny in range(int(start_y), math.ceil(top), chunk_side_m):
        for minx in range(int(start_x), math.ceil(right), chunk_side_m):
            bounds.append((
                minx,
                miny,
                minx + chunk_side_m,
                miny + chunk_side_m,
            ))
    return bounds


def chunk_region(
    zone: int,
    bounds: tuple[int, int, int, int],
    *,
    overall_region: ee.Geometry | None = None,
) -> ee.Geometry:
    """One projected rectangular chunk intersected with the full AOI."""
    rectangle = ee.Geometry.Rectangle(
        list(bounds), proj=zone_crs(zone), geodesic=False)
    target = (
        overall_region
        if overall_region is not None
        else full_zone_region(zone)
    )
    return rectangle.intersection(target, 1000)


def intersecting_chunk_indices(
    zone: int,
    bounds: list[tuple[int, int, int, int]],
    *,
    overall_region: ee.Geometry | None = None,
) -> list[int]:
    """Indices of projected chunks that intersect the full analysis region."""
    target = (
        overall_region
        if overall_region is not None
        else full_zone_region(zone)
    )
    collection = ee.FeatureCollection([
        ee.Feature(
            ee.Geometry.Rectangle(
                list(one_bounds), proj=zone_crs(zone), geodesic=False),
            {"chunk_index": index},
        )
        for index, one_bounds in enumerate(bounds)
    ])
    return [
        int(value)
        for value in (
            collection
            .filterBounds(target)
            .aggregate_array("chunk_index")
            .getInfo()
        )
    ]


def _snapped_lower_left(
    longitude: float,
    latitude: float,
    *,
    zone: int,
    side_m: int,
) -> tuple[int, int]:
    to_utm = pyproj.Transformer.from_crs(
        4326, 32600 + zone, always_xy=True)
    easting, northing = to_utm.transform(longitude, latitude)
    minx = X0 + math.floor((easting - X0) / side_m) * side_m
    maxy = Y0 - math.floor((Y0 - northing) / side_m) * side_m
    return int(minx), int(maxy - side_m)


def feature_page_to_frame(
    feature_page: dict,
    *,
    zone: int,
    side_m: int,
) -> pd.DataFrame:
    """Convert one Earth Engine GeoJSON page to a deterministic index frame."""
    rows = []
    for feature in feature_page.get("features", []):
        longitude, latitude = feature["geometry"]["coordinates"]
        minx, miny = _snapped_lower_left(
            longitude, latitude, zone=zone, side_m=side_m)
        rows.append({
            "minx": minx,
            "miny": miny,
            "zone": int(zone),
            "name": f"{zone}N_{minx}_{miny}_{side_m}",
            "buildings_per_ha": float(
                feature["properties"]["buildings_per_ha"]),
        })
    return pd.DataFrame.from_records(rows)


def virtual_parent_columns(
    frame: pd.DataFrame,
    *,
    parent_side_m: int = 1200,
    imagery_scale_m: int = 10,
    label_scale_m: int = 4,
) -> pd.DataFrame:
    """Map nested experimental cells to windows in frozen parent patches."""
    required = {"minx", "miny", "zone"}
    missing = required - set(frame.columns)
    if missing:
        raise ValueError(f"index is missing columns: {sorted(missing)}")
    if parent_side_m <= 0:
        raise ValueError("parent_side_m must be positive")

    result = frame.copy()
    parent_minx = (
        X0
        + ((result.minx.astype(int) - X0) // parent_side_m) * parent_side_m
    )
    parent_miny = (
        Y0
        - ((Y0 - result.miny.astype(int) + parent_side_m - 1)
           // parent_side_m) * parent_side_m
    )
    child_side = (
        result.name.str.rsplit("_", n=1).str[-1].astype(int)
        if "name" in result
        else None
    )
    if child_side is None or child_side.nunique() != 1:
        raise ValueError("index must contain one child size encoded in name")
    child_side_m = int(child_side.iloc[0])
    if parent_side_m % child_side_m:
        raise ValueError("child size must divide parent_side_m")
    if child_side_m % imagery_scale_m or child_side_m % label_scale_m:
        raise ValueError("child size must align to imagery and label pixels")

    parent_top = parent_miny + parent_side_m
    child_top = result.miny.astype(int) + child_side_m
    result["parent_minx"] = parent_minx.astype(int)
    result["parent_miny"] = parent_miny.astype(int)
    result["parent_name"] = [
        f"{int(zone)}N_{int(minx)}_{int(miny)}_{parent_side_m}"
        for zone, minx, miny in zip(
            result.zone, parent_minx, parent_miny, strict=True)
    ]
    result["imagery_row"] = (
        (parent_top - child_top) // imagery_scale_m).astype(int)
    result["imagery_col"] = (
        (result.minx.astype(int) - parent_minx) // imagery_scale_m).astype(int)
    result["label_row"] = (
        (parent_top - child_top) // label_scale_m).astype(int)
    result["label_col"] = (
        (result.minx.astype(int) - parent_minx) // label_scale_m).astype(int)
    return result
