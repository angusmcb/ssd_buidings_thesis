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
# # Save the selected MGRS tiles
#
# Read the chosen tile names from `config/s2_tiles_of_interest.csv` in private
# HF bucket `angusmcb/ssd_rs`. Construct the full 100 km squares in native UTM,
# densify their edges and transform the vector geometry to WGS84.
# The output has one feature per tile with its `mgrs_tile` name, `utm_zone`
# and `geometry_utm_wkt`: the exact native square as WKT in metres. These are
# northern UTM zones, so a zone of 36 means EPSG:32636. The main GeoJSON
# geometry stays in WGS84. Tiles include portions outside South Sudan.
# Run this notebook before the national Esri capture-date notebook.

# %%
import os
from pathlib import Path

import geopandas as gpd
import huggingface_hub
import matplotlib.pyplot as plt
import pandas as pd
import shapely
from pyproj import Transformer
from shapely.geometry import box

# %% [markdown]
# ## Storage

# %%
BUCKET_ID = "angusmcb/ssd_rs"
BUCKET_PATH = "mgrs_tiles/selected_mgrs_tiles.geojson"
PROJECT_ROOT = next(
    (p for p in (Path.cwd(), *Path.cwd().parents) if (p / "pyproject.toml").is_file()),
    Path.cwd(),
)
DATA_ROOT = Path(os.environ.get("SSD_RS_DATA_DIR", PROJECT_ROOT / "data")).expanduser()
TILE_CONFIG_PATH = DATA_ROOT / "sources/mgrs_tiles/config/s2_tiles_of_interest.csv"
GEOJSON_PATH = DATA_ROOT / "inventories/mgrs_tiles/selected_mgrs_tiles.geojson"
for directory in (TILE_CONFIG_PATH.parent, GEOJSON_PATH.parent):
    directory.mkdir(parents=True, exist_ok=True)

# %% [markdown]
# ## Read the chosen tile names

# %%
huggingface_hub.download_bucket_files(
    BUCKET_ID,
    [("config/s2_tiles_of_interest.csv", TILE_CONFIG_PATH)],
    raise_on_missing_files=True,
)
tile_config = pd.read_csv(TILE_CONFIG_PATH, dtype=str)
tile_names = tile_config["s2_tile"].str.strip().str.upper()
if tile_names.empty or tile_names.isna().any() or tile_names.duplicated().any():
    raise ValueError("The MGRS selection must contain non-empty, unique tile names")

# %% [markdown]
# ## Construct the 100 km squares
#
# The decoder covers the N/P latitude bands and UTM zones used by this project.

# %%
def mgrs_tile_record(name):
    column_sets = ("ABCDEFGH", "JKLMNPQR", "STUVWXYZ")
    rows = "ABCDEFGHJKLMNPQRSTUV"
    band_minimum_northing = {"N": 0, "P": 800_000}
    if len(name) != 5 or name[:2] not in {"34", "35", "36"}:
        raise ValueError(f"Unsupported MGRS tile: {name!r}")
    zone = int(name[:2])
    band, column, row = name[2:]
    columns = column_sets[(zone - 1) % 3]
    if band not in band_minimum_northing or column not in columns or row not in rows:
        raise ValueError(f"Unsupported MGRS tile: {name!r}")
    left = (columns.index(column) + 1) * 100_000
    row_origin = 0 if zone % 2 else 5
    bottom = ((rows.index(row) - row_origin) % len(rows)) * 100_000
    while bottom + 100_000 <= band_minimum_northing[band]:
        bottom += 2_000_000
    square = box(left, bottom, left + 100_000, bottom + 100_000)
    transformer = Transformer.from_crs(f"EPSG:326{zone:02d}", 4326, always_xy=True)
    return {
        "mgrs_tile": name,
        "utm_zone": zone,
        "geometry_utm_wkt": square.wkt,
        "geometry": shapely.transform(
            square.segmentize(1_000), transformer.transform, interleaved=False,
        ),
    }


mgrs_tiles = gpd.GeoDataFrame(
    [mgrs_tile_record(name) for name in tile_names],
    geometry="geometry",
    crs=4326,
)

# %% [markdown]
# ## Inspect and save the GeoJSON

# %%
print(f"{len(mgrs_tiles)} selected MGRS squares")
mgrs_tiles.plot(facecolor="none", edgecolor="black", figsize=(9, 9))
plt.show()
GEOJSON_PATH.write_text(mgrs_tiles.to_json(drop_id=True) + "\n", encoding="utf-8")
print(f"Saved {GEOJSON_PATH}")

# %% [markdown]
# ## Upload the GeoJSON
#
# Replace the single selected-tiles file in the bucket.

# %%
huggingface_hub.batch_bucket_files(BUCKET_ID, add=[(GEOJSON_PATH, BUCKET_PATH)])
print(f"Uploaded hf://buckets/{BUCKET_ID}/{BUCKET_PATH}")
