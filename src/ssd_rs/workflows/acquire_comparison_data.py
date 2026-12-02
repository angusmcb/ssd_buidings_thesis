"""Selected-location workflow for acquiring building products.

The source modules remain independently callable; this file only sequences
them for the common comparison-study use case.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import geopandas as gpd
from ssd_rs.cache import Cache, default_cache
from ssd_rs.sources import (
    combine_assets,
    global_building_atlas,
    microsoft_buildings,
    open_buildings,
)


@dataclass(frozen=True)
class AcquisitionOptions:
    """Products, years, and concurrency for selected-sample acquisition.

    Attributes:
        temporal_years: Open Buildings Temporal v1 years to acquire.
        open_buildings_temporal: Acquire OBT probability rasters.
        open_buildings_polygons: Acquire Open Buildings v3 polygons.
        microsoft_buildings: Acquire Microsoft GlobalML footprints.
        global_building_atlas_odbl: Acquire the ODbL GBA product.
        global_building_atlas_noncommercial: Also acquire the CC-BY-NC GBA
            product.
        workers: Per-source concurrency limit.
    """

    temporal_years: tuple[int, ...] = tuple(range(2016, 2024))
    open_buildings_temporal: bool = True
    open_buildings_polygons: bool = True
    microsoft_buildings: bool = False
    global_building_atlas_odbl: bool = False
    global_building_atlas_noncommercial: bool = False
    workers: int = 4


def acquire_building_products(
    areas: gpd.GeoDataFrame,
    output_dir: str | Path,
    *,
    options: AcquisitionOptions = AcquisitionOptions(),
    area_id_column: str = "area_id",
    cache: Cache | None = None,
) -> gpd.GeoDataFrame:
    """Acquire selected building products and combine their manifests.

    This convenience workflow only sequences independent source modules. Each
    downloader can also be called directly.

    Args:
        areas: Selected polygon download areas with stable identifiers.
        output_dir: Caller-owned root directory for downloaded artifacts.
        options: Product switches, OBT years, and concurrency.
        area_id_column: Input column containing stable area identifiers.
        cache: Shared source cache.

    Returns:
        Combined asset GeoDataFrame.  Source-specific manifests can instead be
        retained separately when calling downloaders directly.

    Raises:
        ValueError: If a selected source receives unsupported options.
        Exception: Propagates source discovery, download, and write failures.
    """
    store = cache if cache is not None else default_cache()
    manifests = []
    if options.open_buildings_temporal:
        manifests.append(open_buildings.download_temporal(
            areas,
            output_dir,
            years=options.temporal_years,
            workers=options.workers,
            area_id_column=area_id_column,
            cache=store,
        ))
    if options.open_buildings_polygons:
        manifests.append(open_buildings.download_polygons(
            areas,
            output_dir,
            workers=options.workers,
            area_id_column=area_id_column,
            cache=store,
        ))
    if options.microsoft_buildings:
        manifests.append(microsoft_buildings.download(
            areas,
            output_dir,
            workers=options.workers,
            area_id_column=area_id_column,
            cache=store,
        ))
    if (
        options.global_building_atlas_odbl
        or options.global_building_atlas_noncommercial
    ):
        manifests.append(global_building_atlas.download(
            areas,
            output_dir,
            include_noncommercial_part=(
                options.global_building_atlas_noncommercial
            ),
            area_id_column=area_id_column,
            cache=store,
        ))
    return combine_assets(*manifests)
