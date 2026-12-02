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
# # South Sudan Esri Wayback imagery-change history
#
# This notebook scans every published Esri World Imagery Wayback release over
# the South Sudan boundary, then reports the country area whose imagery source
# metadata changed relative to the previous successful release.
#
# A change is based on capture date, source description/sensor, source
# resolution, scale range, or coverage. Provider-only relabels such as
# DigitalGlobe to Maxar to Vantor are excluded. Percentages use equal-area
# EPSG:6933. The compact four-decimal AOI is embedded below, so this notebook
# can run from any directory. Each release is queried once for the whole AOI;
# old_imagery handles response batching and HTTP caching.

# %%
from __future__ import annotations

import json
from pathlib import Path
import os
import shapely
import geopandas as gpd
import huggingface_hub
import matplotlib.pyplot as plt
import old_imagery
import pandas as pd
from shapely import Polygon, union_all

WGS84 = "EPSG:4326"
METRIC_CRS = "EPSG:6933"
ZOOM = 17
MAX_FOOTPRINTS_PER_QUERY = 1_000_000
RELEASE_LIMIT = None  # Set to 3 for a small connectivity test.

SOUTH_SUDAN_AOI = Polygon(
    [
        (24.0317, 8.6219),
        (23.4317, 8.6971),
        (23.3703, 9.7054),
        (25.4271, 10.5021),
        (28.5, 10.4),
        (29.2862, 10.1171),
        (29.9476, 10.4533),
        (30.75, 9.75),
        (31.8, 10.25),
        (32.0439, 12.0244),
        (33.2458, 12.4921),
        (34.1, 10.15),
        (34.2583, 8.1570),
        (34.2004, 7.8615),
        (35.9524, 5.3534),
        (36.0729, 4.4213),
        (34.7481, 4.4938),
        (33.6038, 3.4694),
        (30.85, 3.5),
        (29.8425, 4.2846),
        (28.0232, 4.1956),
        (27.2, 5.0),
        (26.4538, 5.5855),
        (25.6955, 6.6373),
        (24.1103, 8.1515),
        (24.0317, 8.6219),
    ]
)

# %% [markdown]
# ## Boundary and metric area

# %% [markdown]
# Either use South Sudan as AOI or download student dataset areas.

# %%
# AOI = SOUTH_SUDAN_AOI

# %%
BUCKET_ID = "angusmcb/ssd_rs"
AREA_PREFIX = "sample_areas"
IS_SLURM = bool(os.environ.get("SLURM_JOB_ID"))
PROJECT_ROOT = next(
    (p for p in (Path.cwd(), *Path.cwd().parents) if (p / "pyproject.toml").is_file()), Path.cwd()
)
DATA_ROOT = Path.home() / "ssd_rs/data" if IS_SLURM else PROJECT_ROOT / "data"
DATA_ROOT = Path(os.environ.get("SSD_RS_DATA_DIR", DATA_ROOT)).expanduser().resolve()
AREA_PATH = DATA_ROOT / "inventories/sample_areas/selected_areas.gpkg"
AREA_PATH.parent.mkdir(parents=True, exist_ok=True)
huggingface_hub.download_bucket_files(
    BUCKET_ID,
    [(f"{AREA_PREFIX}/selected_areas.gpkg", AREA_PATH)],
    raise_on_missing_files=True,
)

parts = []
for _, layer_data in gpd.list_layers(AREA_PATH).iterrows():
    samples = gpd.read_file(AREA_PATH, layer=layer_data["name"])
    area = shapely.union_all(samples.geometry)
    parts.append(gpd.GeoSeries([area.segmentize(100)], crs=samples.crs).to_crs(4326).iloc[0])
AOI = shapely.union_all(parts)


# %%
metric_AOI = gpd.GeoSeries([AOI], crs=WGS84).to_crs(METRIC_CRS).iloc[0]
AOI_AREA_KM2 = metric_AOI.area / 1_000_000
print(f"AOI area: {AOI_AREA_KM2:,.1f} km²")
AOI

# %% [markdown]
# ## Esri Wayback releases

# %%
releases = old_imagery.esri_wayback_releases().copy()
releases["release_date"] = pd.to_datetime(releases["release_date"])
releases = releases.sort_values(["release_date", "release_id"]).reset_index(drop=True)
if RELEASE_LIMIT is not None:
    releases = releases.tail(RELEASE_LIMIT).reset_index(drop=True)

releases

# %% [markdown]
# ## Query release snapshots
#
# `old_imagery` supplies the clipped, dissolved imagery footprints and release
# ID. The notebook only adds a provider-independent comparison key.
# Its HTTP client handles transient request retries internally.

# %%
def comparison_key(footprint) -> tuple:
    capture_date = getattr(footprint, "capture_date", None)
    capture_date = (
        pd.Timestamp(capture_date).date().isoformat()
        if capture_date is not None and not pd.isna(capture_date)
        else None
    )
    return (
        capture_date,
        getattr(footprint, "source_description", None),
        getattr(footprint, "source_resolution_m", None),
        getattr(footprint, "source_accuracy_m", None),
        getattr(footprint, "min_map_level", None),
        getattr(footprint, "max_map_level", None),
    )


def build_snapshot(release) -> gpd.GeoDataFrame:
    release_id = str(release.release_id)
    snapshot = old_imagery.esri_mosaic_as_of(
        AOI,
        ZOOM,
        release_id,
        max_footprints=MAX_FOOTPRINTS_PER_QUERY,
    )
    snapshot["imagery_key"] = [
        json.dumps(comparison_key(row), separators=(",", ":"), default=str)
        for row in snapshot.itertuples(index=False)
    ]
    return snapshot


# %% [markdown]
# This is the expensive stage. Snapshots are kept in memory for the comparison
# below. Set RELEASE_LIMIT above for a small test before running all releases.

# %%
snapshots = []
for number, release in enumerate(releases.itertuples(index=False), start=1):
    print(f"Release {number}/{len(releases)}: {release.release_id} ({release.release_date.date()})")
    snapshots.append(build_snapshot(release))
print(f"Snapshots ready: {len(snapshots):,}")

# %%
# %time a = old_imagery.esri_mosaic_as_of(AOI.buffer(0.015),17,"WB_2021_R16")
# %time b = old_imagery.esri_mosaic_as_of(AOI.buffer(0.015),17,"WB_2021_R16")
# %time c = old_imagery.esri_mosaic_as_of(SOUTH_SUDAN_AOI.buffer(0.015),17,"WB_2021_R16", max_footprints=5000)
# %time d = old_imagery.esri_mosaic_as_of(SOUTH_SUDAN_AOI.buffer(0.015),17,"WB_2021_R16", max_footprints=5000)

# %% [markdown]
# ## Calculate changed country area
#
# Compare raw geometry bytes first. Identical keyed geometries need no spatial
# operation; only changed, added, or removed pieces are unioned and projected.

# %%
def compare_snapshots(
    previous_by_key, current_by_key, current_capture_date, previous_release, current_release
) -> dict:
    changed_parts = []
    for key in previous_by_key.keys() & current_by_key.keys():
        previous_pieces = previous_by_key[key]
        current_pieces = current_by_key[key]
        if previous_pieces != current_pieces:
            changed_parts.append(
                union_all(list(previous_pieces)).symmetric_difference(
                    union_all(list(current_pieces))
                )
            )
    for key in previous_by_key.keys() - current_by_key.keys():
        changed_parts.extend(previous_by_key[key])
    for key in current_by_key.keys() - previous_by_key.keys():
        changed_parts.extend(current_by_key[key])
    if changed_parts:
        changed_area = (
            gpd.GeoSeries([union_all(changed_parts)], crs=WGS84).to_crs(METRIC_CRS).iloc[0].area
        )
    else:
        changed_area = 0.0
    return {
        "release_id": str(current_release.release_id),
        "release_date": pd.Timestamp(current_release.release_date),
        "release_title": str(current_release.release_title),
        "previous_release_id": (
            str(previous_release.release_id) if previous_release is not None else None
        ),
        "previous_release_date": (
            pd.Timestamp(previous_release.release_date) if previous_release is not None else pd.NaT
        ),
        "country_area_km2": AOI_AREA_KM2,
        "changed_area_km2": changed_area / 1_000_000,
        "changed_country_pct": changed_area / metric_AOI.area * 100,
        "latest_capture_date": current_capture_date,
        "new_source_key_count": len(current_by_key.keys() - previous_by_key.keys()),
        "dropped_source_key_count": len(previous_by_key.keys() - current_by_key.keys()),
        "is_initial_coverage": previous_release is None,
    }


keyed_snapshots = [
    {str(key): set(group.geometry) for key, group in snapshot.groupby("imagery_key")}
    for snapshot in snapshots
]
latest_capture_dates = [
    pd.to_datetime(snapshot["capture_date"], errors="coerce").dropna().max()
    for snapshot in snapshots
]

comparison_rows = []
for index, release in enumerate(releases.itertuples(index=False)):
    if index == 0:
        comparison_rows.append(
            compare_snapshots(
                {}, keyed_snapshots[index], latest_capture_dates[index], None, release
            )
        )
    else:
        comparison_rows.append(
            compare_snapshots(
                keyed_snapshots[index - 1],
                keyed_snapshots[index],
                latest_capture_dates[index],
                releases.iloc[index - 1],
                release,
            )
        )

changes = pd.DataFrame(comparison_rows)
changes["release_date"] = pd.to_datetime(changes["release_date"])
changes["latest_capture_date"] = pd.to_datetime(changes["latest_capture_date"])
changes["imagery_changed"] = changes["is_initial_coverage"] | (
    changes["changed_country_pct"] > 1e-8
)

imagery_age_rows = []
for release, snapshot in zip(releases.itertuples(index=False), snapshots, strict=True):
    capture_dates = pd.to_datetime(snapshot["capture_date"], errors="coerce").dropna()
    imagery_age_days = (pd.Timestamp(release.release_date) - capture_dates).dt.days
    quartiles = imagery_age_days.quantile([0, 0.25, 0.5, 0.75, 1])
    imagery_age_rows.append(
        {
            "release_id": str(release.release_id),
            "imagery_age_min_days": quartiles.loc[0],
            "imagery_age_q1_days": quartiles.loc[0.25],
            "imagery_age_median_days": quartiles.loc[0.5],
            "imagery_age_q3_days": quartiles.loc[0.75],
            "imagery_age_max_days": quartiles.loc[1],
        }
    )

changes = changes.merge(pd.DataFrame(imagery_age_rows), on="release_id", validate="one_to_one")

# %%
changes

# %% [markdown]
# ## Requested release-level report
#
# Imagery age is the number of days from source-image capture to Wayback
# publication. The five-number summary is calculated across footprint records
# with known capture dates in each changed release; it is not area-weighted.

# %%
report_columns = [
    "release_date",
    "release_id",
    "previous_release_date",
    "previous_release_id",
    "latest_capture_date",
    "imagery_age_min_days",
    "imagery_age_q1_days",
    "imagery_age_median_days",
    "imagery_age_q3_days",
    "imagery_age_max_days",
    "changed_area_km2",
    "changed_country_pct",
    "new_source_key_count",
    "dropped_source_key_count",
]
changed_releases = changes.loc[changes["imagery_changed"], report_columns].copy()
display(
    changed_releases.style.format(
        {
            "release_date": lambda value: value.date().isoformat(),
            "previous_release_date": lambda value: (
                "" if pd.isna(value) else value.date().isoformat()
            ),
            "latest_capture_date": lambda value: "" if pd.isna(value) else value.date().isoformat(),
            "imagery_age_min_days": "{:,.1f}",
            "imagery_age_q1_days": "{:,.1f}",
            "imagery_age_median_days": "{:,.1f}",
            "imagery_age_q3_days": "{:,.1f}",
            "imagery_age_max_days": "{:,.1f}",
            "changed_area_km2": "{:,.1f}",
            "changed_country_pct": "{:,.4f}",
        }
    )
)
print(f"Displayed {len(changed_releases):,} releases with imagery changes.")

# %% [markdown]
# ## Plot

# %% [markdown]
#

# %%
plot_data = changed_releases.sort_values("release_date")
fig, axis = plt.subplots(figsize=(14, 5))
axis.bar(
    plot_data["release_id"] + plot_data["release_date"].dt.strftime(" (%Y-%m-%d)"),
    plot_data["changed_country_pct"],
)
axis.set_ylabel("South Sudan changed (%)")
axis.set_xlabel("Esri Wayback release publication date")
axis.set_title("Esri World Imagery changes within South Sudan")
axis.tick_params(axis="x", rotation=90)
axis.grid(axis="y", alpha=0.25)
fig.tight_layout()
plt.show()

# %%

import matplotlib.dates as mdates

release_image_dates = [
    pd.to_datetime(snapshot["capture_date"], errors="coerce").dropna()
    for snapshot in snapshots
]

plot_data = releases.loc[[len(dates) > 0 for dates in release_image_dates]].copy()
plot_data["image_dates"] = [
    dates for dates in release_image_dates if len(dates) > 0
]

fig, axis = plt.subplots(figsize=(14, 6))
axis.boxplot(
    [mdates.date2num(dates.to_numpy()) for dates in plot_data["image_dates"]],
    labels=plot_data["release_id"].astype(str).tolist(),
    patch_artist=True,
)
axis.set_ylabel("Source-image capture date")
axis.set_xlabel("Esri Wayback release")
axis.set_title("Source-image dates per Esri Wayback release")
axis.tick_params(axis="x", rotation=90)
axis.yaxis_date()
axis.yaxis.set_major_formatter(mdates.DateFormatter("%Y-%m"))
axis.grid(axis="y", alpha=0.25)
fig.tight_layout()
plt.show()


# %% [markdown]
# ## Interpretation
#
# Release publication date and source-image capture date are distinct. The
# The changed percentage includes replaced, added, or removed imagery coverage.
# Wayback composes imagery by scale, so changing ZOOM intentionally changes the
# result. The release-level results remain visible in the DataFrame above and
# are not written to CSV.
