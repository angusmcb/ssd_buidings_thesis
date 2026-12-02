# ---
# jupyter:
#   jupytext:
#     formats: ipynb,py:percent
#     text_representation:
#       extension: .py
#       format_name: percent
#       format_version: '1.3'
#   kernelspec:
#     display_name: Python 3 (ipykernel)
#     language: python
#     name: python3
# ---

# %% [markdown]
# # Africa: Esri Wayback 2026_R05 coverage at zooms 17, 18 and 19
#
# Query the capture/source footprints displayed by exact release `WB_2026_R05`.
# Coverage means **land with Esri capture-footprint metadata**, not a test of
# imagery tile availability or native source resolution. Missing metadata does
# not prove missing imagery. Publication dates and capture dates are distinct.
# No imagery pixels are downloaded. `old-imagery` handles batching, retries,
# caching, clipping and source/date dissolving, and rejects incomplete queries.
#
# Africa is the union of Natural Earth's 1:10m map units whose `CONTINENT` or
# `REGION_UN` is Africa, including island territories and the outlying islands
# assigned to Africa by that dataset. This explicit choice includes Seychelles,
# Mauritius, Réunion and Saint Helena. It is a cartographic land boundary,
# not a pixel-precise coastline. The exact selected units are saved alongside
# the results. Area statistics use equal-area EPSG:6933 and union footprints
# before measuring, so overlapping sources do not double-count coverage.
#
# Run cells in order, or submit `sbatch/africa_esri_wayback_coverage.sbatch`.
# Each completed zoom is saved immediately and reused on rerun. Maps and CSVs
# are regenerated from the saved layers. Outputs stay on disk; no upload needed.

# %%
import os
from pathlib import Path

import geopandas as gpd
import matplotlib.pyplot as plt
import old_imagery
import pandas as pd
import requests
import shapely
from IPython.display import display
from matplotlib.patches import Patch

RELEASE_ID = "WB_2026_R05"
ZOOMS = [17, 18, 19]
MAX_FOOTPRINTS = 1_000_000
BOUNDARY_URL = "https://naturalearth.s3.amazonaws.com/10m_cultural/ne_10m_admin_0_map_units.zip"
PROJECT_ROOT = next(
    (p for p in (Path.cwd(), *Path.cwd().parents) if (p / "pyproject.toml").is_file()),
    Path.cwd(),
)
DATA_ROOT = Path(os.environ.get("SSD_RS_DATA_DIR", PROJECT_ROOT / "data")).expanduser()
CACHE_ROOT = Path(os.environ.get("SSD_RS_CACHE_DIR", PROJECT_ROOT / "cache")).expanduser()
OUTPUT_ROOT = DATA_ROOT / "inventories/esri-wayback-africa" / RELEASE_ID
BOUNDARY_PATH = DATA_ROOT / "sources/natural-earth/ne_10m_admin_0_map_units.zip"
GEOPACKAGE_PATH = OUTPUT_ROOT / "africa-coverage-z17-z18-z19.gpkg"
for directory in (OUTPUT_ROOT, BOUNDARY_PATH.parent, CACHE_ROOT):
    directory.mkdir(parents=True, exist_ok=True)

# %% [markdown]
# ## Read Africa's mainland and islands
#
# The boundary download is about 5 MB. Metadata traffic depends on Esri's
# footprint count and vertex complexity, rather than the number of XYZ tiles;
# allow up to tens of GB for the response cache on a continent-scale run.
# The library's existing cache is reused. Completed outputs are not caches.

# %%
if not BOUNDARY_PATH.exists():
    response = requests.get(BOUNDARY_URL, timeout=120)
    response.raise_for_status()
    BOUNDARY_PATH.write_bytes(response.content)
map_units = gpd.read_file(BOUNDARY_PATH).to_crs(4326)
africa = map_units.loc[
    map_units.CONTINENT.eq("Africa") | map_units.REGION_UN.eq("Africa"),
    ["NAME", "GEOUNIT", "CONTINENT", "REGION_UN", "SUBREGION", "geometry"],
].copy().reset_index(drop=True)
africa.geometry = africa.geometry.make_valid()
area_of_interest = africa.geometry.union_all()
africa_area_km2 = gpd.GeoSeries([area_of_interest], crs=4326).to_crs(6933).area.iloc[0] / 1e6
print(f"{len(africa)} map units; {africa_area_km2:,.0f} km²; bounds {area_of_interest.bounds}")
display(africa.drop(columns="geometry"))
if GEOPACKAGE_PATH.exists():
    saved_africa = gpd.read_file(GEOPACKAGE_PATH, layer="africa_map_units")
    # GeoPackage promotes single Polygons to MultiPolygons in this mixed layer.
    if not (
        saved_africa.crs == africa.crs
        and saved_africa.NAME.equals(africa.NAME)
        and shapely.equals(saved_africa.geometry, africa.geometry).all()
    ):
        raise ValueError("Saved boundary differs: choose a new output directory before rerunning")
else:
    africa.to_file(GEOPACKAGE_PATH, layer="africa_map_units", driver="GPKG")

# %% [markdown]
# ## Resolve the exact release and fetch each zoom
#
# Save one layer per zoom, retaining source resolution, provider, dates and
# release identity. A completed zoom is reused if a later zoom is interrupted.
# A zoom layer is written only after the strict library query returns in full.
# Retain original clipped footprint boundaries: continent-scale coverage
# validation for optional simplification exceeded a 12-hour allocation.

# %%
releases = old_imagery.esri_wayback_releases(cache_dir=CACHE_ROOT / "old-imagery")
release = releases.loc[releases.release_id.eq(RELEASE_ID)].iloc[0]
display(release.to_frame("value"))
existing_layers = set(gpd.list_layers(GEOPACKAGE_PATH)["name"])
for zoom in ZOOMS:
    layer = f"footprints_z{zoom}"
    if layer in existing_layers:
        print(f"Reusing {layer}", flush=True)
        continue
    print(f"Querying {RELEASE_ID}, z{zoom}", flush=True)
    footprints = old_imagery.esri_mosaic_as_of(
        area_of_interest,
        zoom,
        RELEASE_ID,
        cache_dir=CACHE_ROOT / "old-imagery",
        max_footprints=MAX_FOOTPRINTS,
        simplify=False,
    )
    if not footprints.empty and (
        not footprints.release_id.eq(RELEASE_ID).all() or not footprints.zoom.eq(zoom).all()
    ):
        raise ValueError("Esri returned an unexpected release or zoom")
    footprints["release_date"] = pd.Timestamp(release.release_date).date().isoformat()
    footprints["release_title"] = str(release.release_title)
    footprints["capture_date"] = pd.to_datetime(footprints.capture_date).dt.strftime("%Y-%m-%d")
    # Replace the library's Mercator ratios with equal-area measurements.
    footprints = footprints.drop(columns="area_fraction")
    footprints["area_km2"] = footprints.to_crs(6933).area / 1e6
    footprints["area_fraction"] = footprints.area_km2 / africa_area_km2
    footprints.to_file(GEOPACKAGE_PATH, layer=layer, driver="GPKG")
    print(f"Saved {layer}: {len(footprints):,} source/date footprints", flush=True)
    del footprints

# %% [markdown]
# ## Measure union coverage and uncovered land
#
# Coverage masks store both covered land and land without metadata. The CSVs
# summarize Africa and each selected map unit. They do not sum source areas,
# which can overlap. Original source/date footprints remain separately available.

# %%
summary_rows = []
unit_rows = []
metric_units = africa.to_crs(6933)
for zoom in ZOOMS:
    layer = f"coverage_z{zoom}"
    if layer in existing_layers:
        mask = gpd.read_file(GEOPACKAGE_PATH, layer=layer)
        covered = mask.loc[mask.status.eq("capture_metadata"), "geometry"].iloc[0]
        footprint_rows = gpd.read_file(
            GEOPACKAGE_PATH, layer=f"footprints_z{zoom}", columns=["zoom"], ignore_geometry=True,
        ).shape[0]
    else:
        footprints = gpd.read_file(GEOPACKAGE_PATH, layer=f"footprints_z{zoom}")
        footprint_rows = len(footprints)
        covered = shapely.union_all(footprints.geometry)
        del footprints
        missing = area_of_interest.difference(covered)
        mask = gpd.GeoDataFrame(
            {"zoom": [zoom, zoom], "status": ["capture_metadata", "no_capture_metadata"]},
            geometry=[covered, missing], crs=4326,
        )
        mask["area_km2"] = mask.to_crs(6933).area / 1e6
        mask["fraction_of_africa"] = mask.area_km2 / africa_area_km2
        mask.to_file(GEOPACKAGE_PATH, layer=layer, driver="GPKG")
    summary_rows.append({
        "release_id": RELEASE_ID,
        "release_date": pd.Timestamp(release.release_date).date().isoformat(),
        "zoom": zoom,
        "footprint_rows": footprint_rows,
        "africa_area_km2": africa_area_km2,
        "covered_area_km2": mask.area_km2.iloc[0],
        "missing_metadata_area_km2": mask.area_km2.iloc[1],
        "coverage_percent": 100 * mask.fraction_of_africa.iloc[0],
    })
    # Reprojection can collapse tiny rings in an otherwise valid union.
    covered_metric = shapely.make_valid(
        mask.to_crs(6933).geometry.iloc[0], method="structure", keep_collapsed=False,
    )
    for unit in metric_units.itertuples(index=False):
        unit_area = unit.geometry.area / 1e6
        unit_covered = unit.geometry.intersection(covered_metric).area / 1e6
        unit_rows.append({
            "name": unit.NAME, "zoom": zoom, "area_km2": unit_area,
            "covered_area_km2": unit_covered, "coverage_percent": 100 * unit_covered / unit_area,
        })
    print(f"z{zoom}: {summary_rows[-1]['coverage_percent']:.3f}% of Africa has capture metadata")
summary = pd.DataFrame(summary_rows)
unit_summary = pd.DataFrame(unit_rows)
summary.to_csv(OUTPUT_ROOT / "coverage-summary.csv", index=False)
unit_summary.to_csv(OUTPUT_ROOT / "coverage-by-map-unit.csv", index=False)
display(summary)

# %% [markdown]
# ## Plot the three coverage maps
#
# Blue is capture metadata; grey is land without metadata. Outlying islands are
# retained in the vector data and statistics even when too small to see here.

# %%
fig, axes = plt.subplots(1, 3, figsize=(18, 9), layout="constrained")
for zoom, axis in zip(ZOOMS, axes, strict=True):
    mask = gpd.read_file(GEOPACKAGE_PATH, layer=f"coverage_z{zoom}").to_crs(6933)
    metric_units.plot(ax=axis, facecolor="#dddddd", edgecolor="none")
    known = mask.loc[mask.status.eq("capture_metadata")]
    if not known.geometry.is_empty.all():
        known.plot(ax=axis, color="#1976b5", edgecolor="none")
    metric_units.boundary.plot(ax=axis, color="#444444", linewidth=0.2)
    percent = summary.loc[summary.zoom.eq(zoom), "coverage_percent"].iloc[0]
    axis.set_title(f"Zoom {zoom}: {percent:.2f}%")
    axis.set_axis_off()
fig.legend(handles=[
    Patch(facecolor="#1976b5", label="Capture metadata"),
    Patch(facecolor="#dddddd", label="No capture metadata"),
], loc="lower center", ncol=2)
fig.suptitle(f"Africa · {RELEASE_ID} · capture-footprint coverage")
fig.savefig(OUTPUT_ROOT / "africa-coverage-z17-z18-z19.png", dpi=180, bbox_inches="tight")
plt.show()
plt.close(fig)
print(f"Completed outputs: {OUTPUT_ROOT}")
