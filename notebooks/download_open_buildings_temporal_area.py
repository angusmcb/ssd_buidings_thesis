# ---
# jupyter:
#   jupytext:
#     formats: ipynb,py:percent
#     text_representation:
#       extension: .py
#       format_name: percent
#       format_version: '1.3'
#       jupytext_version: 1.19.3
#   kernelspec:
#     display_name: ssd-rs
#     language: python
#     name: python3
# ---

# %% [markdown]
# # Download Open Buildings Temporal for a UTM rectangle
#
# Run from the repository root or `notebooks/`, using the project's Python
# environment (`uv run jupyter lab`). Edit the bounds and `YEARS` below.
# Downloads use Google's public Cloud Optimized GeoTIFFs; no Earth Engine
# account or authentication is needed.
#
# All three source bands are retained: building presence, fractional building
# count, and height. These are annual model outputs, not building polygons.
# Files have 0.5 m stored pixels and about 4 m effective resolution.
# [Google's dataset description](https://sites.research.google/gr/open-buildings/temporal/)

# %%
from importlib import reload

import geopandas as gpd
import pandas as pd
import rasterio
from shapely.geometry import box

from ssd_rs.paths import data_dir
from ssd_rs.sources import open_buildings

reload(open_buildings)

# %% [markdown]
# ## Choose the rectangle and years
#
# Each named area has its own CRS (Waat: UTM 36N; Warrap: UTM 35N).
# Coordinates are metres, ordered
# `(minimum easting, minimum northing, maximum easting, maximum northing)`.
# The confirmed upper northing is 907500, correcting the original 097500.
# This rectangle is 3 km wide and 4.5 km tall. OBT v1 provides 2016–2023;
# replace `YEARS` with e.g. `[2016, 2019, 2023]` for selected years.
# Outputs respect `SSD_RS_DATA_DIR` and otherwise live in `data/sources/`.

# %%
AREA_DEFINITIONS = {
    "waat": ((405000, 903000, 408000, 907500), "EPSG:32636"),
    "warrap": ((678000, 893000 ,682000, 896000), "EPSG:32635"),
    "warrap_detail": ((678000, 894500 ,678500, 895000), "EPSG:32635"),  # For testing
}

AREA_NAME = "warrap_detail"
BOUNDS, CRS = AREA_DEFINITIONS[AREA_NAME]

YEARS = list(range(2016, 2024))

OUTPUT_DIR = data_dir() / "sources/open_buildings_temporal" / AREA_NAME

minimum_easting, minimum_northing, maximum_easting, maximum_northing = BOUNDS
if minimum_easting >= maximum_easting or minimum_northing >= maximum_northing:
    raise ValueError(
        "Bounds must be ordered (min easting, min northing, max easting, max northing)"
    )
if not YEARS:
    raise ValueError("Choose at least one year")
areas = gpd.GeoDataFrame(
    {"area_id": [AREA_NAME]},
    geometry=[box(*BOUNDS)],
    crs=CRS,
)
areas

# %% [markdown]
# ## Check the size before downloading
#
# The estimate assumes three float32 bands at the stored 0.5 m spacing.
# The next cell calculates the size for the selected area and years, before
# compression. Network traffic depends on compressed source blocks and
# fragment overlap. One worker keeps peak memory lower; each native fragment
# is read into memory by the existing downloader.

# %%
square_metres = areas.geometry.area.iloc[0]
uncompressed_bytes_per_year = square_metres / 0.5**2 * 3 * 4
print(f"Area: {square_metres / 1e6:g} km²; years: {YEARS}")
print(f"Uncompressed: {uncompressed_bytes_per_year / 2**30:.2f} GiB/year")
print(f"Selected years: {uncompressed_bytes_per_year * len(set(YEARS)) / 2**30:.2f} GiB")
print(f"Output: {OUTPUT_DIR}")

# %% [markdown]
# ## Download native raster crops
#
# Only intersecting windows are read from the remote files. Source pixel grids,
# values, and band names are preserved without reprojection or interpolation.
# Files are written directly into `OUTPUT_DIR` as `<AREA_NAME>_<year>.tif`.
# When the rectangle intersects multiple source tiles, aligned native pixels
# are combined into one file per year. Overlapping tiles use the first valid
# source value; no interpolation is applied. Crops may extend by a pixel at
# the boundary, with pixels outside the rectangle masked.
#
# The library reuses completed crops for the same geometry on reruns and caches
# source manifests under `SSD_RS_CACHE_DIR` (default `cache/`). Downloaded rasters
# remain in `OUTPUT_DIR`. If you change the bounds, choose another area name or
# output folder; existing files with different bounds are not overwritten.

# %%
assets = open_buildings.download_temporal(
    areas,
    OUTPUT_DIR,
    years=YEARS,
    workers=1,
    flat_output=True,
)
missing_years = set(map(str, YEARS)) - set(assets.time_label)
if missing_years:
    raise RuntimeError(f"No source rasters found for years: {sorted(missing_years)}")
assets[["time_label", "path", "size_bytes"]].sort_values(["time_label", "path"])

# %% [markdown]
# ## Inspect the downloaded files
#
# Open the printed GeoTIFF paths in QGIS, or use `assets` in subsequent cells.
# The table shows each year's actual CRS, resolution, band names and bounds;
# multiple aligned source tiles may share one annual file. Band scales and offsets are shown
# because rasterio reads raw stored values: physical values are
# `raw * scale + offset`.

# %%
rasters = []
for asset in assets.itertuples(index=False):
    with rasterio.open(asset.path) as source:
        rasters.append(
            {
                "year": asset.time_label,
                "path": str(asset.path),
                "crs": str(source.crs),
                "resolution_m": source.res,
                "dimensions": (source.width, source.height),
                "bands": source.descriptions,
                "scales": source.scales,
                "offsets": source.offsets,
                "nodata": source.nodata,
                "bounds": tuple(source.bounds),
            }
        )
pd.DataFrame(rasters)

# %% [markdown]
# ## Sum each band by year
#
# Sum valid pixel values, applying any stored band scales and offsets. Read in
# blocks to keep memory use small; nodata and non-finite values are excluded.
# These are pixel sums: the height sum is not a total building height.

# %%
import numpy as np

band_sum_rows = []
for asset in assets.itertuples(index=False):
    with rasterio.open(asset.path) as source:
        for band in source.indexes:
            total = 0.0
            for _, window in source.block_windows(band):
                values = source.read(band, window=window, masked=True).astype("float64")
                values = np.ma.masked_invalid(
                    values * source.scales[band - 1] + source.offsets[band - 1]
                )
                total += values.filled(0).sum(dtype="float64")
            band_sum_rows.append({
                "year": int(asset.time_label),
                "band": source.descriptions[band - 1] or f"band_{band}",
                "sum": total,
            })

band_sums = pd.DataFrame(band_sum_rows).pivot_table(
    index="year", columns="band", values="sum", aggfunc="sum"
).sort_index()
band_sums

# %% [markdown]
# ## Count pixels in band 3 above 0.35
#
# Band 3 is `building_presence`. Count valid stored-resolution pixels whose
# value is strictly greater than 0.35 (not equal to it), after band scaling.
# This counts raster pixels, not individual buildings.

# %%
PRESENCE_THRESHOLD = 0.35

presence_count_rows = []
for asset in assets.itertuples(index=False):
    count = 0
    with rasterio.open(asset.path) as source:
        for _, window in source.block_windows(3):
            values = source.read(3, window=window, masked=True).astype("float64")
            values = np.ma.masked_invalid(values * source.scales[2] + source.offsets[2])
            count += int((values > PRESENCE_THRESHOLD).filled(False).sum())
    presence_count_rows.append({
        "year": int(asset.time_label),
        "pixels_above_threshold": count,
    })

presence_pixel_counts = pd.DataFrame(presence_count_rows).groupby("year").sum().sort_index()
presence_pixel_counts
