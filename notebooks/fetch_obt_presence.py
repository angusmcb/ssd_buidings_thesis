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
#     display_name: Python 3 (ipykernel)
#     language: python
#     name: python3
# ---

# %% [markdown]
# # Fetch Open Buildings Temporal presence
#
# Standalone notebook: uses Earth Engine and standard geospatial libraries only.
# Run cells in order. No `ssd_rs` imports or other notebook is required.
# Install if needed: `%pip install earthengine-api numpy rasterio pyproj matplotlib`.
# Authenticate with your own Earth Engine account and a registered Cloud project.
#
# Output: one single-band GeoTIFF per year, on the same local UTM grid,
# uint8 presence confidence 0–100, nodata 255. Zero is valid absence evidence.
# These files are the inputs to `experiment_presence_change.ipynb`.
# OBT is annual (2016–2023), stored at 0.5 m with about 4 m effective resolution.
# Its confidence is uncalibrated; 80 does not mean an 80% probability.
# [Dataset documentation](https://developers.google.com/earth-engine/datasets/catalog/GOOGLE_Research_open-buildings-temporal_v1)

# %%
from pathlib import Path
import math

import ee
import matplotlib.pyplot as plt
import numpy as np
from pyproj import Transformer
import rasterio
from rasterio.transform import from_origin
from rasterio.windows import Window

# %% [markdown]
# ## Choose an area and years
#
# Default: a 1 km square at Waat, two epochs. Change these ordinary variables
# for another experiment. Files live under `data/sources`, not in a cache.
# The 1 m request grid matches the student's output spacing; it does not create
# 1 m information in OBT. Earth Engine selects its source pyramid at request
# scale. No local resampling or interpolation is used to write the rasters.

# %%
EE_PROJECT = "earthengine-experiment"
AREA_NAME = "waat"
LONGITUDE, LATITUDE = 32.152, 8.179
SIDE_METRES = 1_000
PIXEL_METRES = 1
YEARS = [2016, 2019]

# Works from the repository root or its notebooks directory; edit for elsewhere.
ROOT = Path.cwd().parent if Path.cwd().name == "notebooks" else Path.cwd()
OUTPUT_DIR = ROOT / "data/sources/obt-presence-visualisation" / AREA_NAME

zone = int((LONGITUDE + 180) // 6) + 1
crs = f"EPSG:{32600 + zone if LATITUDE >= 0 else 32700 + zone}"
centre_x, centre_y = Transformer.from_crs(4326, crs, always_xy=True).transform(
    LONGITUDE, LATITUDE
)
width = height = math.ceil(SIDE_METRES / PIXEL_METRES)
left = math.floor((centre_x - SIDE_METRES / 2) / PIXEL_METRES) * PIXEL_METRES
top = math.ceil((centre_y + SIDE_METRES / 2) / PIXEL_METRES) * PIXEL_METRES
transform = from_origin(left, top, PIXEL_METRES, PIXEL_METRES)
if not YEARS or not set(YEARS).issubset(range(2016, 2024)):
    raise ValueError("Choose years from 2016–2023")
print(f"{crs}: {width:,} × {height:,} pixels per year")
print(f"Uncompressed uint8 responses/files: {width * height * len(YEARS) / 2**20:.1f} MiB each total")
print(f"Requests: {math.ceil(width / 512) * math.ceil(height / 512) * len(YEARS)}")
print(OUTPUT_DIR)

# %% [markdown]
# ## Authenticate and inspect available images
#
# `ee.Authenticate()` reuses saved credentials. On a service-account machine,
# replace these two lines with `ee.Initialize(credentials=..., project=...)`.
# The zone-centre point selects the native UTM asset, rather than mosaicking
# overlapping zones at the area's boundary. This small-area example assumes the
# square lies within the selected zone's coverage.

# %%
ee.Authenticate()
ee.Initialize(project=EE_PROJECT)
collection = ee.ImageCollection("GOOGLE/Research/open-buildings-temporal/v1")
zone_point = ee.Geometry.Point(zone * 6 - 183, LATITUDE)
images = {}
for year in YEARS:
    candidates = collection.filterBounds(zone_point).filterDate(f"{year}-01-01", f"{year + 1}-01-01")
    identifiers = candidates.aggregate_array("system:id").getInfo()
    if len(identifiers) != 1:
        raise ValueError(f"Expected one native-zone asset for {year}, got {identifiers}")
    images[year] = ee.Image(identifiers[0]).select("building_presence")
    print(year, identifiers[0])

# %% [markdown]
# ## Fetch presence in small windows
#
# Only presence is requested. Masked source pixels become 255; valid zero values
# remain zero. Requests are sequential and at most 512² bytes after quantisation.
# Each completed file is atomically renamed. A rerun fetches the selected years
# again, replacing those files; source settings are recorded inside each raster.
# Change `OUTPUT_DIR` to retain an earlier experiment with different geometry.

# %%
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
paths = {}
for year, image in images.items():
    destination = OUTPUT_DIR / f"presence_{year}.tif"
    temporary = destination.with_suffix(".part.tif")
    expression = image.multiply(100).round().clamp(0, 100).toUint8().unmask(255, False)
    with rasterio.open(
        temporary, "w", driver="GTiff", width=width, height=height, count=1,
        dtype="uint8", crs=crs, transform=transform, nodata=255,
        tiled=True, compress="DEFLATE",
    ) as output:
        output.set_band_description(1, "building_presence_percent")
        output.update_tags(source="Google Open Buildings Temporal v1", year=year,
                           units="uncalibrated confidence percent")
        for row in range(0, height, 512):
            for column in range(0, width, 512):
                window = Window(column, row, min(512, width - column), min(512, height - row))
                window_transform = rasterio.windows.transform(window, transform)
                pixels = ee.data.computePixels({
                    "expression": expression,
                    "fileFormat": "NUMPY_NDARRAY",
                    "bandIds": ["building_presence"],
                    "grid": {
                        "dimensions": {"width": int(window.width), "height": int(window.height)},
                        "affineTransform": {
                            "scaleX": PIXEL_METRES, "shearX": 0,
                            "translateX": window_transform.c, "shearY": 0,
                            "scaleY": -PIXEL_METRES, "translateY": window_transform.f,
                        },
                        "crsCode": crs,
                    },
                })["building_presence"]
                output.write(pixels, 1, window=window)
    temporary.replace(destination)
    paths[year] = destination
    print(destination)

# %% [markdown]
# ## Inspect the result
#
# Missing data are transparent. Use the printed paths in the second notebook;
# there is no manifest or dependency on variables from this kernel.

# %%
figure, axes = plt.subplots(1, len(paths), figsize=(6 * len(paths), 6), squeeze=False)
for axis, (year, path) in zip(axes.ravel(), paths.items()):
    with rasterio.open(path) as source:
        values = source.read(1, masked=True)
    shown = axis.imshow(values, vmin=0, vmax=100, cmap="gray_r")
    axis.set_title(f"{AREA_NAME}: {year}")
    axis.set_axis_off()
figure.colorbar(shown, ax=axes.ravel().tolist(), label="Presence confidence (0–100)", shrink=0.7)
plt.show()
