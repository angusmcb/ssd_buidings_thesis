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
# # How many Sentinel-2 captures must be downloaded for N cloud-free views?
#
# A download is one MGRS tile at one capture time. The tile is split into
# windows; for each window we take its `REQUIRED_CLEAR` most recent clear
# captures, and the tile's downloads are the union of those per-window sets.
# A capture counts for a window only when every 1 km cell in that window is
# cloud-free. Larger windows are harder to keep fully clear, so fewer captures
# qualify and the union grows. This notebook measures that effect on the
# published `sentinel2-quality-masks` grids: per-tile `bad_pct_1km` is the
# percentage of valid SCL samples in classes 3, 8, 9, or 10 (shadow, cloud,
# cirrus), and `255` marks cells with incomplete SCL coverage, which never
# count as clear.

# %%
from __future__ import annotations

import os
from pathlib import Path

import huggingface_hub
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import zarr

# %% [markdown]
# ## Configuration
#
# `AS_OF_DATE` freezes the archive: only captures on or before that date can
# be downloaded. `REQUIRED_CLEAR` is the number of cloud-free views each
# window needs. Edit both as ordinary variables and rerun.

# %%
AS_OF_DATE = "2026-08-19"
REQUIRED_CLEAR = 16
WINDOW_SIZES_KM = (1, 2, 4)
# Cutoff spans to compare, in days; None means the full archive.
CUTOFF_SPANS_DAYS = (None, 365)
HF_BUCKET = "angusmcb/ssd_rs"
QUALITY_PREFIX = "sentinel2-quality-masks/mpc-l2a-v1/latest"
# One full-tile L2A COG set measured ~0.21 GB on a clear scene; cloudy scenes
# compress worse, so this is a planning figure, not a measurement.
BYTES_PER_CAPTURE_GB = 0.3

PROJECT_ROOT = next(
    (path for path in (Path.cwd(), *Path.cwd().parents) if (path / "pyproject.toml").is_file()),
    Path.cwd(),
)
CACHE_ROOT = Path(os.environ.get("SSD_RS_CACHE_DIR", PROJECT_ROOT / "cache")).expanduser()
QUALITY_DIR = CACHE_ROOT / "sentinel2-quality-masks" / "mpc-l2a-v1" / "latest"

# %% [markdown]
# ## Fetch the quality grids from Hugging Face
#
# The capture inventory is one small parquet file; the per-tile 1 km grids
# arrive as a zarr store (tens of MB). Both land in the disposable cache.

# %%
QUALITY_DIR.mkdir(parents=True, exist_ok=True)
huggingface_hub.download_bucket_files(
    HF_BUCKET,
    [(f"{QUALITY_PREFIX}/captures.parquet", QUALITY_DIR / "captures.parquet")],
    raise_on_missing_files=True,
)
huggingface_hub.sync_bucket(
    source=f"hf://buckets/{HF_BUCKET}/{QUALITY_PREFIX}/quality.zarr",
    dest=str(QUALITY_DIR / "quality.zarr"),
)
parquet_bytes = (QUALITY_DIR / "captures.parquet").stat().st_size
zarr_bytes = sum(path.stat().st_size for path in (QUALITY_DIR / "quality.zarr").rglob("*") if path.is_file())
print(f"captures.parquet: {parquet_bytes / 1e6:.1f} MB")
print(f"quality.zarr: {zarr_bytes / 1e6:.1f} MB")

# %% [markdown]
# ## Load the archive as of the cutoff date
#
# Per-tile capture dates are kept alongside the grids so the analysis can
# order captures by date. Zarr time steps are joined to inventory rows on
# exact timestamps; anything that does not join is reported rather than
# silently kept.

# %%
captures = pd.read_parquet(QUALITY_DIR / "captures.parquet")
captures["datetime"] = pd.to_datetime(captures["datetime"]).dt.tz_localize(None)
as_of = pd.Timestamp(AS_OF_DATE)
archive = captures[captures["datetime"] <= as_of].copy()
print(f"{len(archive):,} captures on or before {AS_OF_DATE} across {archive['mgrs_tile'].nunique()} tiles")

store = zarr.open_group(str(QUALITY_DIR / "quality.zarr"), mode="r")
tiles = {}
for tile, tile_captures in archive.groupby("mgrs_tile"):
    group = store[tile]
    zarr_time = pd.to_datetime(group["time"][:], unit="ms")
    stamps = tile_captures["datetime"].to_numpy()
    ranked = tile_captures.iloc[np.lexsort(
        (tile_captures["datetime"].to_numpy(), tile_captures["eo:cloud_cover"].to_numpy())
    )]
    missing = set(zarr_time) - set(stamps)
    extra = set(stamps) - set(zarr_time)
    if missing or extra:
        print(f"{tile}: {len(missing)} zarr times without inventory rows, {len(extra)} inventory rows without zarr cover")
    keep = ranked[ranked["datetime"].isin(set(zarr_time))]
    position = {stamp: index for index, stamp in enumerate(zarr_time)}
    index = np.array([position[stamp] for stamp in keep["datetime"]])
    tiles[tile] = {
        "bad": group["bad_pct_1km"][:][index],
        "available": len(keep),
        "ranked_dates": keep["datetime"].to_numpy(),
    }
print(f"{len(tiles)} tiles with joined quality grids")

# %% [markdown]
# ## Downloads required per window size
#
# A window is clear in a capture when its worst 1 km cell has zero bad
# samples. Each window contributes its `REQUIRED_CLEAR` most recent clear
# captures (in ascending date order, the last ones); the tile downloads their
# union. Windows that never reach `REQUIRED_CLEAR` clear views in the whole
# archive (persistent cloud or always-missing SCL) contribute what they have
# and are counted separately. `span_days` is the cutoff date minus the oldest
# capture in the tile's union: how far back the downloads reach. The whole
# computation repeats for each cutoff span in `CUTOFF_SPANS_DAYS`: with a
# cutoff, only young-enough captures count, so more windows go unfillable.

# %%
def window_clear(bad_1km: np.ndarray, window_km: int) -> np.ndarray:
    """Clear (time, blocks) mask: True where every 1 km cell in the window is clean."""
    _, height, width = bad_1km.shape
    trimmed = bad_1km[:, : height // window_km * window_km, : width // window_km * window_km]
    blocks = trimmed.reshape(
        len(trimmed), trimmed.shape[1] // window_km, window_km,
        trimmed.shape[2] // window_km, window_km,
    ).max(axis=(2, 4))
    return blocks == 0


def recent_union(clear: np.ndarray, required: int) -> tuple[np.ndarray, int]:
    """Union mask of every window's `required` most recent clear captures.

    `clear` is (time, windows) in ascending date order. A capture belongs to
    a window's recent set when it is clear and at most `required` clear views
    follow it. Also returns the count of windows that never reach `required`.
    """
    recent_counts = np.cumsum(clear.reshape(len(clear), -1)[::-1], axis=0)[::-1]
    flat = recent_counts.reshape(len(clear), -1)
    union = ((flat <= required) & clear.reshape(len(clear), -1)).any(axis=1)
    unfillable = int((flat[0] < required).sum())
    return union, unfillable


cutoff_labels = ["full archive" if span is None else f"{span} days" for span in CUTOFF_SPANS_DAYS]
rows = []
for tile, tile_data in sorted(tiles.items()):
    for window_km in WINDOW_SIZES_KM:
        order = np.argsort(tile_data["ranked_dates"], kind="stable")
        dates = tile_data["ranked_dates"][order]
        for cutoff, label in zip(CUTOFF_SPANS_DAYS, cutoff_labels):
            if cutoff is None:
                use = np.ones(len(order), dtype=bool)
            else:
                use = dates >= np.datetime64(as_of - pd.Timedelta(days=cutoff))
            clear = window_clear(tile_data["bad"][order][use], window_km)
            union, unfillable = recent_union(clear, REQUIRED_CLEAR)
            downloads = int(union.sum())
            if downloads:
                span_days = (as_of - dates[use][union].min()).days
            else:
                span_days = None
            rows.append(
                {
                    "tile": tile,
                    "window_km": window_km,
                    "cutoff": label,
                    "windows": clear.shape[1] * clear.shape[2],
                    "available": int(use.sum()),
                    "downloads": downloads,
                    "span_days": span_days,
                    "unfillable": unfillable,
                }
            )
requirement = pd.DataFrame(rows)
requirement["cutoff"] = pd.Categorical(requirement["cutoff"], categories=cutoff_labels, ordered=True)
requirement

# %% [markdown]
# ## Totals and the window-size effect

# %%
totals = requirement.groupby(["window_km", "cutoff"], observed=True)[["downloads", "unfillable"]].sum()
totals["approx_gb"] = totals["downloads"] * BYTES_PER_CAPTURE_GB
spans = requirement.groupby(["window_km", "cutoff"], observed=True)["span_days"].agg(median="median", max="max")
spans

# %%
pivot = totals["downloads"].unstack("cutoff")
positions = np.arange(len(pivot))
width = 0.8 / len(pivot.columns)
figure, axis = plt.subplots()
for position, cutoff in enumerate(pivot.columns):
    axis.bar(positions + (position - (len(pivot.columns) - 1) / 2) * width,
             pivot[cutoff], width, label=cutoff)
axis.set_xticks(positions, pivot.index.astype(str))
axis.set_xlabel("Window size (km)")
axis.set_ylabel(f"Tile-capture downloads for {REQUIRED_CLEAR} clear views per window")
axis.set_title(f"Downloads required as of {AS_OF_DATE}")
axis.legend(title="Cutoff span")
plt.show()
full = totals.xs("full archive", level="cutoff")
limited = totals.xs(cutoff_labels[-1], level="cutoff")
print(f"Full archive: {full['downloads'].sum():,} downloads "
      f"(~{full['approx_gb'].sum():,.0f} GB), {full['unfillable'].sum():,} unfillable windows.")
print(f"{cutoff_labels[-1]}: {limited['downloads'].sum():,} downloads "
      f"(~{limited['approx_gb'].sum():,.0f} GB), {limited['unfillable'].sum():,} unfillable windows.")

# %% [markdown]
# ## How the required span varies through the year
#
# Fix the window size and, for the last day of each month over several years,
# ask every window for its `n` most recent clear views. The span of a window
# is the cutoff date minus its `n`th-latest clear view; windows that never
# reach `n` are left out and counted. Pooled over all tiles, the median,
# quartiles, and 95th percentile show when the archive must reach furthest
# back: spans stretch just after the wet season, when recent captures are
# cloudy, and shrink at the end of the dry season. The maximum is left off
# the plot: a few pathological windows reach back to the 2015 archive start
# and would flatten the scale.

# %%
SEASON_WINDOW_KM = 4
SEASON_CLEAR_COUNTS = (4, 32)
season_dates = pd.date_range("2020-01-01", AS_OF_DATE, freq="ME")

# %% [markdown]
# Per tile, pack each window's clear dates into one padded day-resolution
# matrix, so every monthly cutoff is a vectorized comparison per window.

# %%
season_tiles = []
for tile, tile_data in sorted(tiles.items()):
    order = np.argsort(tile_data["ranked_dates"], kind="stable")
    days = (tile_data["ranked_dates"][order] - np.datetime64("1970-01-01")) // np.timedelta64(1, "D")
    clear = window_clear(tile_data["bad"][order], SEASON_WINDOW_KM).reshape(len(order), -1)
    counts = clear.sum(axis=0)
    matrix = np.full((clear.shape[1], counts.max()), -1)
    for window in np.flatnonzero(counts):
        matrix[window, : counts[window]] = days[clear[:, window]]
    season_tiles.append(matrix)
print(f"{len(season_tiles)} tiles packed")

# %%
season_stats = {n: [] for n in SEASON_CLEAR_COUNTS}
for cutoff in season_dates:
    day = (cutoff.to_numpy() - np.datetime64("1970-01-01")) // np.timedelta64(1, "D")
    pooled = {}
    for matrix in season_tiles:
        reached = ((matrix >= 0) & (matrix <= day)).sum(axis=1)
        for n in SEASON_CLEAR_COUNTS:
            valid = reached >= n
            if valid.any():
                recent = matrix[np.flatnonzero(valid), reached[valid] - n]
                pooled.setdefault(n, []).append(day - recent)
    for n in SEASON_CLEAR_COUNTS:
        spans = np.concatenate(pooled.get(n, [[np.nan]])).astype(float)
        season_stats[n].append(
            {
                "date": cutoff,
                "median": np.nanmedian(spans),
                "q25": np.nanpercentile(spans, 25),
                "q75": np.nanpercentile(spans, 75),
                "p95": np.nanpercentile(spans, 95),
                "max": np.nanmax(spans),
                "windows": int(np.isfinite(spans).sum()),
            }
        )
season = {n: pd.DataFrame(rows) for n, rows in season_stats.items()}
print(f"{len(season_dates)} monthly cutoffs; windows scored at the last one: "
      f"{ {n: frame['windows'].iloc[-1] for n, frame in season.items()} }")

# %%
figure, axes = plt.subplots(len(SEASON_CLEAR_COUNTS), 1, sharex=True, figsize=(8, 6))
if len(SEASON_CLEAR_COUNTS) == 1:
    axes = [axes]
for axis, n in zip(axes, SEASON_CLEAR_COUNTS):
    frame = season[n]
    axis.fill_between(frame["date"], frame["q25"], frame["q75"], alpha=0.3, label="IQR")
    axis.plot(frame["date"], frame["median"], label="median")
    axis.plot(frame["date"], frame["p95"], linestyle="--", label="p95")
    axis.set_ylabel("Span (days)")
    axis.set_ylim(bottom=0)

    axis.grid(axis="y", linestyle="--", alpha=0.4)
    axis.set_title(f"Days in past to find {n} most recent clear views per {SEASON_WINDOW_KM} km window")
    axis.legend(loc="upper left", fontsize="small")
axes[-1].set_xlabel("Cutoff date")
plt.tight_layout()
plt.show()
for n, frame in season.items():
    monthly = frame.set_index("date")["median"].groupby(lambda stamp: stamp.month).mean()
    print(f"n={n}: longest median span for cutoffs in month {monthly.idxmax()} "
          f"({monthly.max():.0f} days), shortest in month {monthly.idxmin()} "
          f"({monthly.min():.0f} days)")

# %% [markdown]
# ## How many clear views does a trailing window hold?
#
# The mirror image of the span analysis: fix a lookback period (e.g. 180
# days) and, for the last day of each month, count each window's clear views
# inside the trailing window. Pooled over all tiles this shows when the
# archive offers plenty of fresh views and when it runs thin. It reuses the
# packed per-window clear-date matrices and window size from the span
# analysis above.

# %%
LOOKBACK_PERIODS = (90, 180, 365)

# %%
lookback_stats = {days: [] for days in LOOKBACK_PERIODS}
for cutoff in season_dates:
    day = (cutoff.to_numpy() - np.datetime64("1970-01-01")) // np.timedelta64(1, "D")
    pooled = {days: [] for days in LOOKBACK_PERIODS}
    for matrix in season_tiles:
        recent = (matrix >= 0) & (matrix <= day)
        for days in LOOKBACK_PERIODS:
            pooled[days].append(((matrix >= day - days) & recent).sum(axis=1))
    for days in LOOKBACK_PERIODS:
        counts = np.concatenate(pooled[days]).astype(float)
        lookback_stats[days].append(
            {
                "date": cutoff,
                "median": np.median(counts),
                "p5": np.percentile(counts, 5),
                "q25": np.percentile(counts, 25),
                "q75": np.percentile(counts, 75),
                "p95": np.percentile(counts, 95),
                "max": np.max(counts),
            }
        )
lookback = {days: pd.DataFrame(rows) for days, rows in lookback_stats.items()}
print(f"{len(season_dates)} monthly cutoffs scored")

# %%
from matplotlib.ticker import MultipleLocator
figure, axes = plt.subplots(len(LOOKBACK_PERIODS), 1, sharex=True, figsize=(8, 6))
if len(LOOKBACK_PERIODS) == 1:
    axes = [axes]
for axis, days in zip(axes, LOOKBACK_PERIODS):
    frame = lookback[days]
    axis.fill_between(frame["date"], frame["q25"], frame["q75"], alpha=0.3, label="IQR")
    axis.plot(frame["date"], frame["median"], label="median")
    axis.plot(frame["date"], frame["p95"], linestyle="--", label="p95")
    axis.plot(frame["date"], frame["p5"], linestyle="--", label="p5")
    #axis.plot(frame["date"], frame["max"], linestyle=":", label="max")
    axis.set_ylim(bottom=0)
    axis.yaxis.set_major_locator(MultipleLocator(4))
    axis.grid(axis="y", linestyle="--", alpha=0.4)
    axis.set_ylabel("Clear views")
    axis.set_title(f"Clear views per {SEASON_WINDOW_KM} km window in the trailing {days} days")
    axis.legend(loc="upper left", fontsize="small")
axes[-1].set_xlabel("Cutoff date")

plt.tight_layout()
plt.show()
for days, frame in lookback.items():
    monthly = frame.set_index("date")["median"].groupby(lambda stamp: stamp.month).mean()
    print(f"{days} days: richest median availability for cutoffs in month {monthly.idxmax()} "
          f"({monthly.max():.0f} views), thinnest in month {monthly.idxmin()} "
          f"({monthly.min():.0f} views)")

# %% [markdown]
# ## Clear views per calendar month
#
# Collapse the years: for each window, count its clear views in every
# calendar month it was observed, and pool window-years by month across all
# tiles. Each monthly bucket therefore mixes all years of archive, showing
# the seasonal cycle directly. The y-axis ticks in multiples of eight, with
# faint gridlines to read values off against.

# %%
MONTH_NAMES = ["Jan", "Feb", "Mar", "Apr", "May", "Jun",
               "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"]
monthly_pool = {month: [] for month in range(1, 13)}
for tile, tile_data in sorted(tiles.items()):
    order = np.argsort(tile_data["ranked_dates"], kind="stable")
    months = tile_data["ranked_dates"][order].astype("datetime64[M]").astype(int)
    clear = window_clear(tile_data["bad"][order], SEASON_WINDOW_KM).reshape(len(order), -1)
    for stamp in np.unique(months):
        monthly_pool[stamp % 12 + 1].append(clear[months == stamp].sum(axis=0))
monthly = pd.DataFrame(
    [
        {
            "month": month,
            "median": np.median(counts),
            "q25": np.percentile(counts, 25),
            "q75": np.percentile(counts, 75),
            "p95": np.percentile(counts, 95),
            "max": np.max(counts),
        }
        for month, buckets in monthly_pool.items()
        for counts in [np.concatenate(buckets).astype(float)]
    ]
).set_index("month")
monthly.index = monthly.index.map(lambda number: MONTH_NAMES[number - 1])
monthly

# %%
figure, axis = plt.subplots()
months = np.arange(len(monthly))
axis.fill_between(months, monthly["q25"], monthly["q75"], alpha=0.3, label="IQR")
axis.plot(months, monthly["median"], label="median")
axis.plot(months, monthly["p95"], linestyle="--", label="p95")
axis.plot(months, monthly["max"], linestyle=":", label="max")
axis.set_xticks(months, MONTH_NAMES)
axis.set_yticks(np.arange(0, monthly["max"].max() + 8, 8))
axis.grid(axis="y", alpha=0.3)
axis.set_ylabel("Clear views in the month")
axis.set_title(f"Monthly clear views per {SEASON_WINDOW_KM} km window, all years pooled")
axis.legend(loc="upper left", fontsize="small")
plt.show()
print(f"Richest month: {monthly['median'].idxmax()} ({monthly['median'].max():.0f} median views), "
      f"thinnest: {monthly['median'].idxmin()} ({monthly['median'].min():.0f})")

# %% [markdown]
# ## Trailing availability by calendar month
#
# The two views combined: for each month-end cutoff, count each window's
# clear views in the trailing 90, 180, and 365 days, then pool cutoffs by
# calendar month across years and tiles. Each monthly bucket mixes all
# years of archive. The y-axis ticks in multiples of eight, with faint
# gridlines to read values off against.

# %%
month_lookback_pool = {days: {month: [] for month in range(1, 13)} for days in LOOKBACK_PERIODS}
for cutoff in season_dates:
    day = (cutoff.to_numpy() - np.datetime64("1970-01-01")) // np.timedelta64(1, "D")
    month = cutoff.month
    for matrix in season_tiles:
        recent = (matrix >= 0) & (matrix <= day)
        for days in LOOKBACK_PERIODS:
            month_lookback_pool[days][month].append(((matrix >= day - days) & recent).sum(axis=1))
month_lookback = {
    days: pd.DataFrame(
        [
            {
                "month": MONTH_NAMES[month - 1],
                "median": np.median(counts),
                "q25": np.percentile(counts, 25),
                "q75": np.percentile(counts, 75),
                "p95": np.percentile(counts, 95),
                "max": np.max(counts),
            }
            for month, buckets in pools.items()
            for counts in [np.concatenate(buckets).astype(float)]
        ]
    ).set_index("month").reindex(MONTH_NAMES)
    for days, pools in month_lookback_pool.items()
}
print(f"{len(season_dates)} monthly cutoffs pooled by calendar month")

# %%
figure, axes = plt.subplots(len(LOOKBACK_PERIODS), 1, sharex=True, figsize=(8, 6))
if len(LOOKBACK_PERIODS) == 1:
    axes = [axes]
for axis, days in zip(axes, LOOKBACK_PERIODS):
    frame = month_lookback[days]
    months = np.arange(len(frame))
    axis.fill_between(months, frame["q25"], frame["q75"], alpha=0.3, label="IQR")
    axis.plot(months, frame["median"], label="median")
    axis.plot(months, frame["p95"], linestyle="--", label="p95")
    axis.plot(months, frame["max"], linestyle=":", label="max")
    axis.set_xticks(months, MONTH_NAMES)
    axis.set_yticks(np.arange(0, frame["max"].max() + 8, 8))
    axis.grid(axis="y", alpha=0.3)
    axis.set_ylabel("Clear views")
    axis.set_title(f"Clear views per {SEASON_WINDOW_KM} km window in the trailing {days} days, by month")
    axis.legend(loc="upper left", fontsize="small")
axes[-1].set_xlabel("Month")
plt.tight_layout()
plt.show()
for days, frame in month_lookback.items():
    print(f"{days} days: richest month {frame['median'].idxmax()} "
          f"({frame['median'].max():.0f} median views), thinnest {frame['median'].idxmin()} "
          f"({frame['median'].min():.0f})")
