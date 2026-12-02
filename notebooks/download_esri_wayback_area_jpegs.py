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
# # Esri Wayback rectangles as georeferenced JPEGs
#
# Run with the repository Python environment (`uv run jupyter lab`). Areas and
# selection below are copied from the current OBT notebook; edit them here freely.
# Each release ID selects an exact published Wayback basemap, which may
# contain imagery captured on several older dates.
#
# JPEGs are cropped to the chosen rectangle and projected into its CRS using
# nearest-neighbour sampling. Keep the `.wld` and `.aux.xml` companion files
# beside each JPEG so GIS software can recover its position and CRS.
# [Download library documentation](https://github.com/angusmcb/old-imagery)

# %%
import math

import geopandas as gpd
import old_imagery
import pandas as pd
import rasterio.shutil
from rasterio.enums import Resampling
from rasterio.transform import from_bounds
from rasterio.vrt import WarpedVRT
from shapely.geometry import box

from ssd_rs.paths import cache_dir, data_dir

# %% [markdown]
# ## Area, release IDs and output spacing
#
# Set `RELEASE_IDS` using the catalogue below. `ZOOM` controls the
# requested source tiles; `PIXEL_METRES` controls output spacing, not source detail.
# Defaults use the small Warrap test area and release `WB_2023_R11`.
# Each JPEG is named `<area>_<release-id>.jpg`.

# %%
AREA_DEFINITIONS = {
    "waat": ((405000, 903000, 408000, 907500), "EPSG:32636"),
    "warrap": ((678000, 893000, 682000, 896000), "EPSG:32635"),
    "warrap_detail": ((678000, 894500, 678500, 895000), "EPSG:32635"),
}
AREA_NAME = "warrap_detail"
BOUNDS, CRS = AREA_DEFINITIONS[AREA_NAME]
RELEASE_IDS = ["WB_2020_R01","WB_2020_R11"]  # Add release IDs from the catalogue below.
ZOOM = 17
PIXEL_METRES = 1
OUTPUT_DIR = data_dir() / "sources/esri_wayback_jpegs" / AREA_NAME
CACHE_DIR = cache_dir() / "old-imagery"

area = gpd.GeoSeries([box(*BOUNDS)], crs=CRS)
aoi = area.to_crs(4326).iloc[0]
left, bottom, right, top = BOUNDS
width = math.ceil((right - left) / PIXEL_METRES)
height = math.ceil((top - bottom) / PIXEL_METRES)
output_transform = from_bounds(*BOUNDS, width, height)
print(f"{width:,} × {height:,} pixels; {width * height * 3 / 2**20:.1f} MiB RGB per release")
print(OUTPUT_DIR)

# %% [markdown]
# ## Inspect available releases
#
# Copy the desired `release_id` values into `RELEASE_IDS` above.
# Release dates are publication dates; imagery capture dates may be older.

# %%
releases = old_imagery.esri_wayback_releases(cache_dir=CACHE_DIR)
releases[["release_date", "release_id", "release_title"]]

# %% [markdown]
# ## Download JPEGs
#
# The library handles source tiles, caching and mosaicking. Rasterio projects
# that mosaic onto the selected rectangle. JPEG encoding is lossy; output pixels
# outside available imagery are black. Rerunning writes the same filenames again,
# using the library cache. The final table records resolved releases and any
# missing source tiles.

# %%
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
downloads = []
for release_id in RELEASE_IDS:
    release = releases.set_index("release_id").loc[release_id]
    destination = OUTPUT_DIR / f"{AREA_NAME}_{release_id}.jpg"
    with old_imagery.download(
        aoi,
        ZOOM,
        provider="esri",
        esri_wayback_release_id=release_id,
        cache_dir=CACHE_DIR,
    ) as source:
        with WarpedVRT(
            source,
            crs=CRS,
            transform=output_transform,
            width=width,
            height=height,
            resampling=Resampling.nearest,
        ) as projected:
            rasterio.shutil.copy(
                projected,
                destination,
                driver="JPEG",
                QUALITY=85,
                WORLDFILE="YES",
            )
        downloads.append(
            {
                "release_date": release.release_date,
                "release_id": release_id,
                "capture_dates": source.tags().get("dates", ""),
                "missing_tiles": int(source.tags().get("tiles_missing", 0)),
                "path": str(destination),
            }
        )
pd.DataFrame(downloads)
