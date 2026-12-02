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
# # Sentinel-2 L2A acquisitions per year — Juba
#
# Microsoft Planetary Computer equivalent of the Earth Engine point query:
# count acquisitions with valid B04 data at longitude 31.5825, latitude 4.8594,
# without filtering clouds. These are **available acquisitions, not clear views**.
# Only L2A is queried. Catalogue coverage and processing differ from Earth Engine.
#
# Run from the repository environment (`uv run jupyter lab`). The catalogue
# search reads metadata only; the next stage reads one native B04 pixel per
# item using COG range requests. A one-pixel read still transfers the containing
# compressed block and TIFF headers, typically tens to hundreds of KB per item;
# the full archive may transfer hundreds of MB. No full tiles are downloaded.

# %%
import matplotlib.pyplot as plt
import pandas as pd
import rasterio
from pystac_client import Client
from rasterio.warp import transform
from rasterio.windows import Window
from tqdm.auto import tqdm

from ssd_rs.inference.mpc_l2a import MPC_STAC_URL, PlanetaryComputerL2A

LONGITUDE, LATITUDE = 31.5825, 4.8594
START_YEAR, END_YEAR = 2015, 2026
point = {"type": "Point", "coordinates": [LONGITUDE, LATITUDE]}

# %% [markdown]
# ## Find intersecting L2A items
#
# Include every item in the selected calendar years. The current year is
# partial until the archive has caught up with December 31.

# %%
catalog = Client.open(MPC_STAC_URL)
items = list(catalog.search(
    collections=["sentinel-2-l2a"],
    intersects=point,
    datetime=f"{START_YEAR}-01-01T00:00:00Z/{END_YEAR}-12-31T23:59:59.999999Z",
).items())
print(f"{len(items):,} catalogue items intersect the Juba point")

# %% [markdown]
# ## Check valid data at the point
#
# Test the original 10 m B04 pixel mask, matching the Earth Engine script's
# B04 validity check. Footprint intersection alone does not guarantee data.
# Network failures raise an error rather than being counted as missing data.
# `observations` keeps each item's validity and datatake identifier inspectable.

# %%
client = PlanetaryComputerL2A()


def valid_red_pixel(item):
    """Read the mask of the single native B04 pixel containing the point."""
    with rasterio.Env(GDAL_DISABLE_READDIR_ON_OPEN="EMPTY_DIR", GDAL_PAM_ENABLED="NO"):
        with rasterio.open(client.signed_asset_href(item, "B04")) as source:
            x, y = transform("EPSG:4326", source.crs, [LONGITUDE], [LATITUDE])
            row, column = source.index(x[0], y[0])
            if not (0 <= row < source.height and 0 <= column < source.width):
                return False
            return bool(source.read_masks(1, window=Window(column, row, 1, 1))[0, 0])


rows = []
for item in tqdm(items, desc="Checking B04 at Juba"):
    rows.append({
        "item_id": item.id,
        "datetime": item.datetime,
        "datatake_id": item.properties["s2:datatake_id"],
        "valid_pixel": valid_red_pixel(item),
    })
observations = pd.DataFrame(rows, columns=["item_id", "datetime", "datatake_id", "valid_pixel"])
observations["datetime"] = pd.to_datetime(observations["datetime"], utc=True)
observations

# %% [markdown]
# ## Count unique acquisitions and plot
#
# Use `s2:datatake_id`, the counterpart of Earth Engine's
# `DATATAKE_IDENTIFIER`, so overlapping granules count once. Remove its trailing
# processing-baseline suffix (`_N05.10`, for example) so reprocessed versions
# of the same physical acquisition also count once. An acquisition counts if
# at least one of its granules has valid B04 data at the point.

# %%
valid = observations.loc[observations.valid_pixel.eq(True)].copy()
valid["acquisition"] = valid.datatake_id.str.replace(r"_N\d+\.\d+$", "", regex=True)
annual = (
    valid.groupby(valid.datetime.dt.year)["acquisition"].nunique()
    .reindex(range(START_YEAR, END_YEAR + 1), fill_value=0)
    .rename_axis("year").rename("captures").to_frame()
)
display(annual)

axis = annual.captures.plot.bar(figsize=(10, 4), rot=0, color="steelblue")
axis.set_title("Sentinel-2 L2A acquisitions per year — Juba (Planetary Computer)")
axis.set_xlabel("Year")
axis.set_ylabel("Number of acquisitions with valid B04 data")
plt.tight_layout()
plt.show()
