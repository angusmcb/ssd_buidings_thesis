"""Align legitimately acquired imagery using explicit asset manifests."""

from __future__ import annotations

from collections.abc import Mapping
from pathlib import Path

import geopandas as gpd
import rasterio
from rasterio.warp import Resampling, reproject

from ssd_rs.assets import asset_frame, output_path, safe_id

from .grids import GridSpec


def align_imagery(
    imagery_assets: gpd.GeoDataFrame,
    grids: Mapping[str, GridSpec],
    output_dir: str | Path,
    *,
    resampling: Resampling = Resampling.bilinear,
) -> gpd.GeoDataFrame:
    """Align imagery assets onto explicitly supplied per-area grids.

    Native rasters remain untouched.  Each returned row describes a replaceable
    derivative, so multiple capture dates remain separate and can be joined to
    masks by ``area_id`` and temporal fields.

    Args:
        imagery_assets: Asset GeoDataFrame containing georeferenced image paths.
        grids: Mapping from ``area_id`` to exact destination grid.
        output_dir: Caller-owned directory for aligned derivatives.
        resampling: Rasterio resampling algorithm.  Bilinear is appropriate for
            continuous optical imagery.

    Returns:
        Asset GeoDataFrame with one aligned raster per input row.

    Raises:
        KeyError: If an asset's area has no supplied grid.
        ValueError: If required fields or raster CRS metadata are missing.
    """
    required = {
        "area_id",
        "source",
        "product",
        "data_kind",
        "time_label",
        "path",
        "geometry",
    }
    missing = sorted(required.difference(imagery_assets.columns))
    if missing:
        raise ValueError(f"imagery asset manifest lacks columns: {missing}")
    records = []
    for record in imagery_assets.itertuples(index=False):
        if record.area_id not in grids:
            raise KeyError(f"no grid supplied for area {record.area_id!r}")
        grid = grids[str(record.area_id)]
        source_path = Path(record.path)
        label = safe_id(
            "undated" if record.time_label is None else record.time_label
        )
        destination = output_path(
            output_dir,
            "aligned-imagery",
            str(record.area_id),
            safe_id(str(record.source)),
            f"{safe_id(str(record.product))}--{label}.tif",
        )
        with rasterio.open(source_path) as source:
            if source.crs is None:
                raise ValueError(f"imagery raster has no CRS: {source_path}")
            profile = source.profile.copy()
            profile.update(
                driver="GTiff",
                crs=grid.crs,
                transform=grid.transform,
                width=grid.width,
                height=grid.height,
                compress="ZSTD",
                tiled=True,
                BIGTIFF="IF_SAFER",
            )
            with rasterio.open(destination, "w", **profile) as output:
                for band in range(1, source.count + 1):
                    reproject(
                        rasterio.band(source, band),
                        rasterio.band(output, band),
                        src_transform=source.transform,
                        src_crs=source.crs,
                        dst_transform=grid.transform,
                        dst_crs=grid.crs,
                        resampling=resampling,
                    )
                    if source.descriptions[band - 1]:
                        output.set_band_description(
                            band,
                            source.descriptions[band - 1],
                        )
                output.update_tags(
                    GRID_FINGERPRINT=grid.fingerprint,
                    ALIGNMENT_RESAMPLING=resampling.name,
                )
        values = record._asdict()
        records.append({
            "area_id": record.area_id,
            "source": record.source,
            "product": f"{record.product}-aligned",
            "data_kind": "aligned-optical-imagery",
            "time_label": record.time_label,
            "time_start": values.get("time_start"),
            "time_end": values.get("time_end"),
            "time_semantics": values.get("time_semantics"),
            "publication_date": values.get("publication_date"),
            "native": False,
            "path": destination,
            "source_uri": str(source_path),
            "license": values.get("license"),
            "size_bytes": destination.stat().st_size,
            "notes": f"Aligned with {resampling.name} resampling.",
            "geometry": record.geometry,
            "grid_fingerprint": grid.fingerprint,
            "grid_crs": grid.crs,
            "resolution_m": grid.resolution_m,
            "derived_from": str(source_path),
            "parameters": f'{{"resampling": "{resampling.name}"}}',
        })
    return asset_frame(records)


__all__ = ["align_imagery"]
