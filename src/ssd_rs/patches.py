"""Sample selection: which 1200 m rectangles to export.

The patch grid is shared by the Sentinel-2 imagery archive (``s2_export``) and
the Open Buildings label archive (``ob_export``), so it lives on its own here
rather than inside either one. A tile is selected where Open Buildings Temporal
shows building density above :data:`~ssd_rs.config.MIN_DENSITY` (max over all
years — "buildings ever"), intersected with the buffered South Sudan border,
with corners snapped to the frozen grid. The resulting table is cached in the
bucket and simply loaded thereafter.

Building the table needs Earth Engine and the Open Buildings collection; a
headless worker that only consumes the rectangles should call
:func:`load_patch_table` instead.
"""
from __future__ import annotations

import math

import ee
import pandas as pd
import pyproj

from . import ee_setup, eeutils, gcs
from .config import (
    MIN_DENSITY, PATCH_M, PREFIX, SSD_BBOX, X0, Y0, grid_transform, zone_crs,
)


def zone_lonlat_bounds(zone: int) -> tuple[float, float, float, float]:
    """The zone's slice of the South Sudan bounding box, in lon/lat."""
    return (max(SSD_BBOX[0], 6 * zone - 186), SSD_BBOX[1],
            min(SSD_BBOX[2], 6 * zone - 180), SSD_BBOX[3])


def zone_region(zone: int) -> ee.Geometry:
    """The zone's lon/lat slice as an Earth Engine rectangle (EPSG:4326)."""
    return ee.Geometry.BBox(*zone_lonlat_bounds(zone))


def patch_mask(zone: int) -> ee.Image:
    """A 0/1 image on the frozen 1200 m grid: 1 where a tile holds at least
    :data:`~ssd_rs.config.MIN_DENSITY` buildings per hectare (Open Buildings
    Temporal fractional count, max over all years). ``eeutils.open_buildings``
    already restricts to this zone's own image, avoiding the neighbouring-zone
    mixing a plain region filter would cause."""
    density = (
        eeutils.open_buildings(zone)
        .select("building_fractional_count")
        .max()
        .unmask(0)
        .multiply(4e4)  # fraction of a 0.25 m^2 pixel -> ~buildings per hectare
    )
    on_grid = density.reproject(crs=zone_crs(zone), crsTransform=grid_transform())
    return on_grid.gt(MIN_DENSITY)


def _table_path(zone: int) -> str:
    return f"{PREFIX}/index/patches_z{zone}.parquet"


def build_patch_table(zone: int) -> pd.DataFrame:
    """Build (or load the cached) table of exportable tiles for ``zone``:
    columns ``minx, miny, zone, name``, corners on the frozen lattice, clipped
    to the buffered South Sudan border. Cached in the bucket."""
    cached = gcs.read_parquet(ee_setup.bucket, _table_path(zone))
    if cached is not None:
        print(f"zone {zone}: {len(cached)} patches (cached)")
        return cached

    region = eeutils.south_sudan_geometry().intersection(zone_region(zone), 1000)
    sampled = patch_mask(zone).selfMask().sample(
        region=region, scale=PATCH_M,
        projection=ee.Projection(zone_crs(zone)), geometries=True)
    count = sampled.size().getInfo()

    to_utm = pyproj.Transformer.from_crs(4326, 32600 + zone, always_xy=True)
    corners = []
    for offset in range(0, count, 3000):
        for feature in sampled.toList(3000, offset).getInfo():
            longitude, latitude = feature["geometry"]["coordinates"]
            easting, northing = to_utm.transform(longitude, latitude)
            minx = X0 + math.floor((easting - X0) / PATCH_M) * PATCH_M
            maxy = Y0 - math.floor((Y0 - northing) / PATCH_M) * PATCH_M
            corners.append((minx, maxy - PATCH_M))

    table = (pd.DataFrame(corners, columns=["minx", "miny"]).drop_duplicates()
             .sort_values(["miny", "minx"]).reset_index(drop=True))
    table["zone"] = zone
    table["name"] = [f"{zone}N_{row.minx:.0f}_{row.miny:.0f}_{PATCH_M}"
                     for row in table.itertuples()]
    gcs.write_parquet(ee_setup.bucket, table, _table_path(zone))
    print(f"zone {zone}: {len(table)} patches (built + cached)")
    return table


def load_patch_table(zone: int) -> pd.DataFrame:
    """Load the cached patch table; error if it has not been built yet."""
    table = gcs.read_parquet(ee_setup.bucket, _table_path(zone))
    if table is None:
        raise FileNotFoundError(
            f"patch table for zone {zone} not found — run "
            "patches.build_patch_table() in the notebook once first")
    return table
