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
# # 1. Select student dataset areas
#
# Reuse the stratified Open Buildings Temporal selection from
# `prepare_old_imagery_inference.ipynb`: populated areas sampled to explicit
# density targets, balanced across temporal-change strata and MGRS tiles, plus
# optional manual selections.
# This notebook selects geographic sampling areas, **not final training crops**.
# The candidate population consists of 500 m areas aggregated from 5 × 5 blocks
# of the 100 m Open Buildings Temporal grid, so both the areas and their
# density/change attributes have 500 m support. Area IDs retain the containing
# 1 km MGRS reference and add `_SW`, `_SE`, `_NW`, or `_NE`, because the 500 m
# areas cannot be expressed at MGRS 1 km precision.
#
# The canonical output is a vector GeoPackage, `selected_areas.gpkg`, with one sample
# layer per CRS: `samples_utm35n` and `samples_utm36n`.
# The notebook also writes `eligible_areas.gpkg` before sampling, with the full
# threshold-eligible population in the same per-UTM-zone layers. Density and
# temporal classifications remain feature attributes. Both files are published under the top-level
# `sample_areas/` folder in the private bucket.
# Each feature retains its `mgrs_tile`; no buffered download layers are stored.
# This retains exact metric polygons and opens
# directly in QGIS. A single GeoParquet geometry column has one CRS; a native
# GeoParquet alternative would require multiple files partitioned by CRS.
# GeoJSON would convert the canonical geometries to WGS84. A compact vector
# GeoPackage is therefore the simpler hand-off between these notebooks.
#
# Both notebooks are self-contained and can run without importing `ssd_rs`.
# Use the project's locked environment. Final compact inventories live outside
# scratch/cache; large downloaded inputs use scratch on Slurm.

# %%
import os
from collections import defaultdict
from pathlib import Path

import geopandas as gpd
import huggingface_hub
import numpy as np
import pandas as pd
import shapely
import xarray as xr
from IPython.display import display
from shapely.geometry import Point, box

# %% [markdown]
# ## Configuration
# Manual polygons use the existing `area_id` and optional `maximum_cells`
# contract. They add selected 500 m areas without consuming automatic quotas.
# Set `IGNORE_MANUAL_MAXIMUM_CELLS = True` to include every intersecting cell
# regardless of those caps. The default `False` keeps the per-polygon limits.
# An optional `split` protects every selected area intersecting that polygon;
# blank manual splits default to `train`. Seeded 15% validation and 15% test
# samples are drawn within each automatic density/temporal image category.
# Assign whole, geographically distinct manual areas to validation rather than
# splitting neighboring cells inside one manual polygon across train and validation.
# Notebook 2 chooses and computes the imagery halo at download time.

# %%
UPLOAD_TO_HF = True
BUCKET_ID = "angusmcb/ssd_rs"
AREA_PREFIX = "sample_areas"
MINIMUM_AREA_COUNT = 1.0
MAXIMUM_AUTOMATIC_AREAS = 100_000
IGNORE_MANUAL_MAXIMUM_CELLS = True
AREA_SELECTION_SEED = 20260823
AUTOMATIC_TEST_FRACTION = 0.15
AUTOMATIC_VALIDATION_FRACTION = 0.15
SPLIT_SELECTION_SEED = 20260913
DATASET_AREA_SIZE_M = 500
OBT_SOURCE_CELL_SIZE_M = 100
DENSITY_THRESHOLDS = (10.0, 50.0, 500.0)
DENSITY_TARGET_SHARES = {
    "sparse_rural": 0.12,
    "rural_settlement": 0.35,
    "village_town": 0.5,
    "dense": 0.03,
}
OBT_PREFIX = "open-buildings-temporal-100m/counts.zarr"
OBT_VARIABLE = "building_count_100m"
MANUAL_AREAS_BUCKET_PATH = "config/old_imagery_manual_areas.geojson"

IS_SLURM = bool(os.environ.get("SLURM_JOB_ID"))
PROJECT_ROOT = next(
    (p for p in (Path.cwd(), *Path.cwd().parents) if (p / "pyproject.toml").is_file()), Path.cwd()
)
DATA_ROOT = Path.home() / "ssd_rs/data" if IS_SLURM else PROJECT_ROOT / "data"
DATA_ROOT = Path(os.environ.get("SSD_RS_DATA_DIR", DATA_ROOT)).expanduser().resolve()
SOURCE_ROOT = (
    Path.home() / "scratch/ssd_rs/data/sources/student-selection"
    if IS_SLURM
    else DATA_ROOT / "sources/student-selection"
)
OUTPUT_ROOT = DATA_ROOT / "inventories" / AREA_PREFIX
TILE_CSV = SOURCE_ROOT / "config/s2_tiles_of_interest.csv"
OBT_ZARR_PATH = SOURCE_ROOT / "open-buildings-temporal-100m/counts.zarr"
MANUAL_AREAS_BUCKET_LOCAL_PATH = SOURCE_ROOT / "config/old_imagery_manual_areas.geojson"

# %% [markdown]
# ## Fetch the inputs
# Download the configured MGRS tile list and manual polygons, then synchronize the
# OBT Zarr locally. Rerun this cell when the source inputs change; changing the
# sampling seed or sample count only needs the sampling and inspection cells below.

# %%
downloads = {
    "config/s2_tiles_of_interest.csv": TILE_CSV,
    MANUAL_AREAS_BUCKET_PATH: MANUAL_AREAS_BUCKET_LOCAL_PATH,
}
for destination in downloads.values():
    destination.parent.mkdir(parents=True, exist_ok=True)
huggingface_hub.download_bucket_files(
    BUCKET_ID,
    list(downloads.items()),
    raise_on_missing_files=True,
)
OBT_ZARR_PATH.parent.mkdir(parents=True, exist_ok=True)
huggingface_hub.sync_bucket(
    source=f"hf://buckets/{BUCKET_ID}/{OBT_PREFIX}",
    dest=str(OBT_ZARR_PATH),
    delete=True,
)

# %% [markdown]
# ## Read the tile list and manual areas
# Read the manual polygons and normalize the fields used below. A missing or blank
# `maximum_cells` means no cap.

# %%
tile_table = pd.read_csv(TILE_CSV, dtype=str)
tile_names = tile_table.s2_tile.str.strip().str.upper()
TILE_NAMES = tile_names.tolist()
TILE_NAMES[:5]


# %%
def load_manual_areas(path: Path) -> gpd.GeoDataFrame:
    areas = gpd.read_file(path)
    areas = areas.to_crs(4326)
    areas["area_id"] = areas.area_id.astype(str).str.strip()
    if "maximum_cells" not in areas:
        areas["maximum_cells"] = pd.NA
    maximum_cells = pd.to_numeric(areas.maximum_cells, errors="raise")
    areas["maximum_cells"] = maximum_cells.astype("Int64")
    if "split" not in areas:
        areas["split"] = ""
    areas["split"] = (
        areas["split"].fillna("").astype(str).str.strip().str.lower().replace({"val": "validation"})
    )
    unsupported_splits = set(areas.split) - {"", "train", "validation", "test"}
    if unsupported_splits:
        raise ValueError(f"Unsupported manual-area splits: {sorted(unsupported_splits)}")

    areas = areas.set_geometry(areas.geometry.map(shapely.make_valid))
    return areas.reset_index(drop=True)


MANUAL_AREAS = load_manual_areas(MANUAL_AREAS_BUCKET_LOCAL_PATH)
MANUAL_AREAS


# %% [markdown]
# ## Classify settlement density and temporal change
# Aggregate the source 100 m counts into exact 500 m areas before classification.
# Automatic candidates have a positive maximum annual count at least
# `MINIMUM_AREA_COUNT`. The direct 500 m density thresholds are 1, 5, and 25
# buildings, giving strata of 1, 2–5, 6–24, and 25+ buildings respectively.
#
# Temporal strata compare the first and last annual counts with the peak:
# - **Persistent:** both exceed half the peak.
# - **Emerged:** the peak follows the first year, the first count is at most half
#   the peak, and the last exceeds half.
# - **Declined:** the peak precedes the last year and the last count is at most half.
# - **Arrived then left:** an interior peak with both endpoint counts at most a
#   quarter of the peak. This overrides the broader declined category.
#
# Other trajectories retain `other_variable`; cells with no detected buildings
# are `never_detected`. Missing values are treated as zero, as in the existing
# selection method. Edit these rules here before rebuilding the candidates.

# %%
def aggregate_obt_counts(counts: np.ndarray) -> np.ndarray:
    cells_per_area = DATASET_AREA_SIZE_M // OBT_SOURCE_CELL_SIZE_M
    if DATASET_AREA_SIZE_M % OBT_SOURCE_CELL_SIZE_M:
        raise ValueError("Dataset area size must be a multiple of the OBT cell size")
    years, rows, columns = counts.shape
    if rows % cells_per_area or columns % cells_per_area:
        raise ValueError(f"OBT grid shape {counts.shape} does not divide into 500 m areas")

    source = np.asarray(counts, dtype=np.float32)
    missing = ~np.isfinite(source) | (source == 65535)
    blocks = np.where(missing, 0, source).reshape(
        years,
        rows // cells_per_area,
        cells_per_area,
        columns // cells_per_area,
        cells_per_area,
    )
    totals = blocks.sum(axis=(2, 4), dtype=np.float32)
    incomplete = missing.reshape(blocks.shape).any(axis=(2, 4))
    totals[incomplete] = np.nan
    return totals


def classify_obt_cells(counts: np.ndarray, years: list[int]) -> dict[str, np.ndarray]:
    annual = np.nan_to_num(counts, nan=0.0)
    maximum = annual.max(axis=0)
    first = annual[0]
    last = annual[-1]
    peak_index = annual.argmax(axis=0)

    sparse_maximum, rural_maximum, dense_minimum = DENSITY_THRESHOLDS
    density = np.full(maximum.shape, "dense", dtype="<U24")
    density[maximum < dense_minimum] = "village_town"
    density[maximum <= rural_maximum] = "rural_settlement"
    density[maximum <= sparse_maximum] = "sparse_rural"

    temporal = np.full(maximum.shape, "other_variable", dtype="<U24")
    temporal[(first > 0.5 * maximum) & (last > 0.5 * maximum)] = "persistent"
    temporal[(peak_index > 0) & (first <= 0.5 * maximum) & (last > 0.5 * maximum)] = "emerged"
    temporal[(peak_index < len(years) - 1) & (last <= 0.5 * maximum)] = "declined"
    temporal[
        (peak_index > 0)
        & (peak_index < len(years) - 1)
        & (first <= 0.25 * maximum)
        & (last <= 0.25 * maximum)
    ] = "arrived_then_left"
    temporal[maximum <= 0] = "never_detected"
    return {
        "maximum": maximum,
        "first": first,
        "last": last,
        "peak_index": peak_index,
        "peak_year": np.asarray(years, dtype=np.int16)[peak_index],
        "density": density,
        "temporal": temporal,
    }


# %% [markdown]
# ## Match manual polygons to cells
# Manual areas add intersecting whole cells, including cells below the automatic
# count threshold. They do not consume the automatic sample quota. If a manual
# polygon has a cap and `IGNORE_MANUAL_MAXIMUM_CELLS` is false, choose cells
# spread across it: start near a representative
# point, then repeatedly choose the cell farthest from those already selected.
# Overlapping manual areas retain their memberships without duplicating cells.

# %%
def spatially_spread_indices(
    coordinates: np.ndarray,
    target: np.ndarray,
    maximum: int,
) -> list[int]:
    if len(coordinates) <= maximum:
        return list(range(len(coordinates)))
    first = int(np.argmin(np.square(coordinates - target).sum(axis=1)))
    chosen = [first]
    minimum_distance = np.square(coordinates - coordinates[first]).sum(axis=1)
    minimum_distance[first] = -1
    while len(chosen) < maximum:
        next_index = int(np.argmax(minimum_distance))
        chosen.append(next_index)
        distance = np.square(coordinates - coordinates[next_index]).sum(axis=1)
        minimum_distance = np.minimum(minimum_distance, distance)
        minimum_distance[chosen] = -1
    return sorted(chosen)


def manual_area_cell_memberships(
    dataset: xr.Dataset,
    tile_names: list[str],
    areas: gpd.GeoDataFrame,
) -> dict[tuple[str, int, int], list[tuple[str, str]]]:
    memberships: dict[tuple[str, int, int], list[tuple[str, str]]] = defaultdict(list)
    for area in areas.itertuples(index=False):
        records = []
        for tile_name in tile_names:
            tile_data = dataset.sel(tile=tile_name)
            tile_crs = f"EPSG:{int(tile_data.epsg.values)}"
            source_x = np.asarray(tile_data.x.values, dtype=np.float64)
            source_y = np.asarray(tile_data.y.values, dtype=np.float64)
            cells_per_area = DATASET_AREA_SIZE_M // OBT_SOURCE_CELL_SIZE_M
            x_coordinates = source_x.reshape(-1, cells_per_area).mean(axis=1)
            y_coordinates = source_y.reshape(-1, cells_per_area).mean(axis=1)
            local_area = gpd.GeoSeries([area.geometry], crs=4326).to_crs(tile_crs).iloc[0]
            minx, miny, maxx, maxy = local_area.bounds
            half_size = DATASET_AREA_SIZE_M / 2
            columns = np.flatnonzero(
                (x_coordinates + half_size >= minx) & (x_coordinates - half_size <= maxx)
            )
            rows = np.flatnonzero(
                (y_coordinates + half_size >= miny) & (y_coordinates - half_size <= maxy)
            )
            for row in rows:
                for column in columns:
                    center_x = x_coordinates[column]
                    center_y = y_coordinates[row]
                    cell = box(
                        center_x - half_size,
                        center_y - half_size,
                        center_x + half_size,
                        center_y + half_size,
                    )
                    if not local_area.intersects(cell):
                        continue
                    records.append(
                        {
                            "key": (tile_name, int(row), int(column)),
                            "point": gpd.GeoSeries(
                                [Point(center_x, center_y)],
                                crs=tile_crs,
                            )
                            .to_crs(4326)
                            .iloc[0],
                        }
                    )
        records = sorted(records, key=lambda record: record["key"])
        maximum = (
            len(records)
            if IGNORE_MANUAL_MAXIMUM_CELLS or pd.isna(area.maximum_cells)
            else min(int(area.maximum_cells), len(records))
        )
        points = gpd.GeoSeries(
            [record["point"] for record in records],
            crs=4326,
        )
        projected_crs = gpd.GeoSeries([area.geometry], crs=4326).estimate_utm_crs()
        projected = points.to_crs(projected_crs)
        coordinates = np.column_stack((projected.x.to_numpy(), projected.y.to_numpy()))
        target_geometry = gpd.GeoSeries([area.geometry], crs=4326).to_crs(projected_crs).iloc[0]
        target = np.asarray(target_geometry.representative_point().coords[0])
        chosen = spatially_spread_indices(coordinates, target, maximum)
        for index in chosen:
            memberships[records[index]["key"]].append((str(area.area_id), str(area.split)))
    return dict(memberships)


# %% [markdown]
# ## Build the candidate population
# Read the native metric cell centres and CRS from the Zarr. Keep every eligible
# automatic 500 m area and every selected manual area in `CANDIDATES`, with the
# counts, strata and manual memberships used by the sampler.
#
# Inspect or filter this table before sampling. Changes to the input data,
# manual areas, `IGNORE_MANUAL_MAXIMUM_CELLS`, eligibility threshold or
# classification rules require rerunning
# this stage; a new sampling seed or quota does not.

# %%
def build_candidate_cells(
    store_path: Path,
    tile_names: list[str],
    manual_areas: gpd.GeoDataFrame,
) -> pd.DataFrame:
    candidate_parts = []
    dataset = xr.open_zarr(str(store_path), consolidated=True)
    try:
        years = [int(year) for year in dataset.year.values]
        manual_memberships = manual_area_cell_memberships(
            dataset,
            tile_names,
            manual_areas,
        )
        for tile_name in tile_names:
            tile_data = dataset.sel(tile=tile_name)
            epsg = int(tile_data.epsg.values)
            source_x = np.asarray(tile_data.x.values, dtype=np.float64)
            source_y = np.asarray(tile_data.y.values, dtype=np.float64)
            cells_per_area = DATASET_AREA_SIZE_M // OBT_SOURCE_CELL_SIZE_M
            x_coordinates = source_x.reshape(-1, cells_per_area).mean(axis=1)
            y_coordinates = source_y.reshape(-1, cells_per_area).mean(axis=1)
            counts = aggregate_obt_counts(tile_data[OBT_VARIABLE].values)
            metrics = classify_obt_cells(counts, years)
            annual_maximum = metrics["maximum"]
            threshold_eligible = (annual_maximum > 0) & (annual_maximum >= MINIMUM_AREA_COUNT)
            manual_cells = {
                (row, column): memberships
                for (mgrs_tile, row, column), memberships in manual_memberships.items()
                if mgrs_tile == tile_name
            }
            manual_mask = np.zeros_like(threshold_eligible, dtype=bool)
            for row, column in manual_cells:
                manual_mask[row, column] = True
            candidate_rows, candidate_columns = np.nonzero(threshold_eligible | manual_mask)
            if not len(candidate_rows):
                continue
            candidate_parts.append(
                pd.DataFrame(
                    {
                        "mgrs_tile": tile_name,
                        "utm_zone": epsg - 32600,
                        "utm_crs": f"EPSG:{epsg}",
                        "row": candidate_rows.astype(np.int16),
                        "column": candidate_columns.astype(np.int16),
                        "obt_row_start": (candidate_rows * cells_per_area).astype(np.int16),
                        "obt_column_start": (candidate_columns * cells_per_area).astype(np.int16),
                        "quadrant": [
                            ("N" if row % 2 == 0 else "S") + ("W" if column % 2 == 0 else "E")
                            for row, column in zip(candidate_rows, candidate_columns, strict=True)
                        ],
                        "center_x": x_coordinates[candidate_columns],
                        "center_y": y_coordinates[candidate_rows],
                        "first_annual_count": metrics["first"][
                            candidate_rows, candidate_columns
                        ].astype(np.float32),
                        "last_annual_count": metrics["last"][
                            candidate_rows, candidate_columns
                        ].astype(np.float32),
                        "maximum_annual_count": annual_maximum[
                            candidate_rows, candidate_columns
                        ].astype(np.float32),
                        "peak_year": metrics["peak_year"][candidate_rows, candidate_columns],
                        "density_stratum": metrics["density"][candidate_rows, candidate_columns],
                        "temporal_stratum": metrics["temporal"][candidate_rows, candidate_columns],
                        "threshold_eligible": threshold_eligible[candidate_rows, candidate_columns],
                        "manual_area_ids": [
                            " | ".join(
                                sorted(
                                    area_id
                                    for area_id, _ in manual_cells.get((int(row), int(column)), [])
                                )
                            )
                            for row, column in zip(candidate_rows, candidate_columns)
                        ],
                        "manual_split": [
                            "test"
                            if any(
                                split == "test"
                                for _, split in manual_cells.get((int(row), int(column)), [])
                            )
                            else "validation"
                            if any(
                                split == "validation"
                                for _, split in manual_cells.get((int(row), int(column)), [])
                            )
                            else "train"
                            if any(
                                split == "train"
                                for _, split in manual_cells.get((int(row), int(column)), [])
                            )
                            else ""
                            for row, column in zip(candidate_rows, candidate_columns, strict=True)
                        ],
                    }
                )
            )
    finally:
        dataset.close()

    candidates = pd.concat(candidate_parts, ignore_index=True)
    below_threshold = ~candidates.threshold_eligible
    candidates.loc[below_threshold, "density_stratum"] = "manual_below_threshold"
    candidates["sampling_stratum"] = candidates.density_stratum + "__" + candidates.temporal_stratum
    return candidates


# %%
CANDIDATES = build_candidate_cells(OBT_ZARR_PATH, TILE_NAMES, MANUAL_AREAS)
print(
    f"{len(CANDIDATES):,} candidate 500 m areas across {CANDIDATES.mgrs_tile.nunique()} MGRS tiles"
)
CANDIDATES


# %% [markdown]
# ## Save all eligible areas locally
# Before drawing the balanced sample, save every threshold-eligible 500 m area.
# Each UTM zone has one layer, with density and temporal classifications retained
# as attributes on every feature. Manual override
# areas below the eligibility threshold remain candidates for selection but are
# not part of this eligibility inventory.

# %%
def write_area_geopackage(areas: pd.DataFrame, path: Path) -> None:
    if DATASET_AREA_SIZE_M != 500:
        raise ValueError("This quadrant naming scheme requires 500 m dataset areas")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.unlink(missing_ok=True)
    for layer_number, (zone, group) in enumerate(areas.groupby("utm_zone", sort=True)):
        layer = f"samples_utm{zone}n"
        attributes = pd.DataFrame(group.drop(columns="geometry", errors="ignore")).rename(
            columns={"row": "obt_row", "column": "obt_column"},
            errors="ignore",
        )
        half_size = DATASET_AREA_SIZE_M / 2
        attributes["minx"] = attributes.center_x - half_size
        attributes["miny"] = attributes.center_y - half_size
        attributes["maxx"] = attributes.center_x + half_size
        attributes["maxy"] = attributes.center_y + half_size
        attributes["parent_minx"] = np.floor(attributes.minx / 1_000) * 1_000
        attributes["parent_miny"] = np.floor(attributes.miny / 1_000) * 1_000
        attributes["parent_area_id"] = [
            f"{tile}{int(minx) % 100_000 // 1_000:02d}{int(miny) % 100_000 // 1_000:02d}"
            for tile, minx, miny in zip(
                attributes.mgrs_tile,
                attributes.parent_minx,
                attributes.parent_miny,
                strict=True,
            )
        ]
        attributes["area_id"] = attributes.parent_area_id + "_" + attributes.quadrant
        polygons = [box(r.minx, r.miny, r.maxx, r.maxy) for r in attributes.itertuples()]
        crs = group.utm_crs.iloc[0]
        samples = gpd.GeoDataFrame(attributes, geometry=polygons, crs=crs)
        samples.to_file(
            path,
            layer=layer,
            driver="GPKG",
            index=False,
            mode="w" if layer_number == 0 else "a",
        )


# %%
ELIGIBLE_AREAS = CANDIDATES.loc[CANDIDATES.threshold_eligible].copy()
ELIGIBLE_AREA_PATH = OUTPUT_ROOT / "eligible_areas.gpkg"
write_area_geopackage(ELIGIBLE_AREAS, ELIGIBLE_AREA_PATH)
print(f"Saved {len(ELIGIBLE_AREAS):,} eligible areas: {ELIGIBLE_AREA_PATH}")


# %% [markdown]
# ## Draw the balanced sample
# Keep all manual 500 m areas. Allocate the automatic sample to the explicit
# density targets above, then balance temporal categories within each density.
# Within every density/temporal category, cycle across MGRS tiles before taking
# a second area from the same tile. This prevents building-rich southern tiles
# from dominating while retaining relevant Ugandan border areas and allowing
# empty parts of South Sudan to contribute whenever they contain eligible cells.
#
# If a density target exceeds the eligible population, take every available
# area in that density and report the shortfall. Unfilled quotas are not
# redistributed, so the automatic total and density shares can be below their
# targets. To include all dense candidates, request at least their population
# in the dense quota. Change the seed, total or target shares in configuration
# and rerun this cell without fetching inputs or rebuilding the candidate table.

# %%
def mgrs_balanced_order(group: pd.DataFrame, random: np.random.Generator) -> list[int]:
    """Shuffle candidates, then cycle across their MGRS tiles."""
    tile_names = group.mgrs_tile.drop_duplicates().sort_values().to_numpy()
    random.shuffle(tile_names)
    tile_pools = []
    for tile_name in tile_names:
        indices = group.index[group.mgrs_tile.eq(tile_name)].to_numpy(copy=True)
        random.shuffle(indices)
        tile_pools.append(indices.tolist())

    ordered_indices = []
    for position in range(max((len(indices) for indices in tile_pools), default=0)):
        for indices in tile_pools:
            if position < len(indices):
                ordered_indices.append(indices[position])
    return ordered_indices


def density_quotas(total: int) -> dict[str, int]:
    shares = pd.Series(DENSITY_TARGET_SHARES, dtype=float)
    if not np.isclose(shares.sum(), 1.0) or (shares < 0).any():
        raise ValueError("Density target shares must be non-negative and sum to one")
    exact = shares * total
    quotas = np.floor(exact).astype(int)
    remainder = total - int(quotas.sum())
    fractional_order = (exact - quotas).sort_values(ascending=False, kind="stable").index
    for density in fractional_order[:remainder]:
        quotas[density] += 1
    return quotas.to_dict()


def keep_parent_quadrants_together(
    selected: pd.DataFrame,
    random: np.random.Generator,
) -> pd.DataFrame:
    """Give all selected quadrants of a 1 km parent the same split."""
    selected = selected.copy()
    selected["_parent_row"] = selected.row // 2
    selected["_parent_column"] = selected.column // 2
    parent_columns = ["mgrs_tile", "_parent_row", "_parent_column"]
    manual_priority = {"train": 0, "validation": 1, "test": 2}
    for _, siblings in selected.groupby(parent_columns, sort=True):
        if siblings.split.nunique() == 1:
            continue
        manual_splits = siblings.loc[
            siblings.inclusion_reason.eq("manual_area"), "split"
        ].tolist()
        if manual_splits:
            parent_split = max(manual_splits, key=manual_priority.__getitem__)
        else:
            existing_splits = siblings.split.to_numpy(copy=True)
            random.shuffle(existing_splits)
            parent_split = existing_splits[0]
        selected.loc[siblings.index, "split"] = parent_split
    return selected.drop(columns=parent_columns[1:])


def select_candidate_cells(candidates: pd.DataFrame) -> pd.DataFrame:
    """Union manual cells with a density- and MGRS-balanced automatic draw."""
    ordered = candidates.sort_values(["mgrs_tile", "row", "column", "quadrant"]).reset_index(
        drop=True
    )
    manual_mask = ordered.manual_area_ids.ne("")
    manual = ordered.loc[manual_mask].copy()
    manual["inclusion_reason"] = "manual_area"
    manual["split"] = manual.manual_split.mask(manual.manual_split.eq(""), "train")
    pool = ordered.loc[~manual_mask & ordered.threshold_eligible].copy()
    random = np.random.default_rng(AREA_SELECTION_SEED)
    automatic_indices = []
    for density, quota in density_quotas(MAXIMUM_AUTOMATIC_AREAS).items():
        density_pool = pool.loc[pool.density_stratum.eq(density)]
        if quota > len(density_pool):
            print(
                f"Density target {density!r} requests {quota:,} areas; "
                f"selecting all {len(density_pool):,} eligible areas"
            )
        quota = min(quota, len(density_pool))
        if quota == 0:
            continue
        temporal_pools = [
            mgrs_balanced_order(group, random)
            for _, group in density_pool.groupby("temporal_stratum", sort=True)
        ]
        density_indices = []
        for position in range(max((len(indices) for indices in temporal_pools), default=0)):
            for indices in temporal_pools:
                if position < len(indices):
                    density_indices.append(indices[position])
                if len(density_indices) == quota:
                    break
            if len(density_indices) == quota:
                break
        automatic_indices.extend(density_indices)
    automatic = ordered.loc[automatic_indices].copy()
    automatic["inclusion_reason"] = "stratified_random"
    automatic["split"] = "train"
    if AUTOMATIC_VALIDATION_FRACTION + AUTOMATIC_TEST_FRACTION > 1:
        raise ValueError("Automatic validation and test fractions exceed the selected areas")
    split_random = np.random.default_rng(SPLIT_SELECTION_SEED)
    for _, category in automatic.groupby("sampling_stratum", sort=True):
        category_indices = category.index.to_numpy(copy=True)
        split_random.shuffle(category_indices)
        validation_count = int(round(len(category) * AUTOMATIC_VALIDATION_FRACTION))
        test_count = int(round(len(category) * AUTOMATIC_TEST_FRACTION))
        automatic.loc[category_indices[:validation_count], "split"] = "validation"
        automatic.loc[
            category_indices[validation_count : validation_count + test_count], "split"
        ] = "test"
    selected = pd.concat([manual, automatic], ignore_index=True)
    selected = keep_parent_quadrants_together(
        selected,
        np.random.default_rng(SPLIT_SELECTION_SEED),
    )
    selected = selected.sort_values(["mgrs_tile", "row", "column", "quadrant"]).reset_index(
        drop=True
    )
    selected["selection_order"] = np.arange(1, len(selected) + 1, dtype=np.int32)
    stratum_populations = candidates.groupby("sampling_stratum").size()
    stratum_selections = selected.groupby("sampling_stratum").size()
    selected["stratum_candidate_cells"] = selected.sampling_stratum.map(stratum_populations)
    selected["stratum_selected_cells"] = selected.sampling_stratum.map(stratum_selections)
    return selected


SELECTED_AREAS = select_candidate_cells(CANDIDATES)

# %% [markdown]
# ## Inspect the selection
# Compare the candidate and selected populations by stratum, and check how many
# areas came from manual polygons versus the automatic draw. Candidate totals
# include manual areas below the threshold. Saving and uploading are separate
# steps below, so inspecting a new draw does not replace the saved areas.

# %%
display(
    SELECTED_AREAS.inclusion_reason.value_counts().rename_axis("source").to_frame("selected_cells")
)
display(SELECTED_AREAS.split.value_counts().rename_axis("split").to_frame("selected_areas"))
display(
    SELECTED_AREAS.loc[SELECTED_AREAS.inclusion_reason.eq("manual_area")]
    .groupby(["manual_area_ids", "split"])
    .size()
    .rename("selected_areas")
    .to_frame()
)
SPLIT_CATEGORY_COUNTS = pd.crosstab(
    SELECTED_AREAS.sampling_stratum,
    SELECTED_AREAS.split,
).reindex(columns=["train", "validation", "test"], fill_value=0)
display(SPLIT_CATEGORY_COUNTS)
STRATUM_COUNTS = (
    pd.DataFrame(
        {
            "candidate_cells": CANDIDATES.groupby("sampling_stratum").size(),
            "selected_cells": SELECTED_AREAS.groupby("sampling_stratum").size(),
        }
    )
    .fillna(0)
    .astype(int)
)
display(STRATUM_COUNTS)
display(pd.crosstab(SELECTED_AREAS.density_stratum, SELECTED_AREAS.temporal_stratum, margins=True))
AUTOMATIC_AREAS = SELECTED_AREAS.loc[SELECTED_AREAS.inclusion_reason.eq("stratified_random")]
AUTOMATIC_DENSITY_SUMMARY = pd.DataFrame(
    {
        "target_share": pd.Series(DENSITY_TARGET_SHARES),
        "selected_areas": AUTOMATIC_AREAS.density_stratum.value_counts(),
        "selected_share": AUTOMATIC_AREAS.density_stratum.value_counts(normalize=True),
    }
).fillna(0)
display(AUTOMATIC_DENSITY_SUMMARY)
display(
    AUTOMATIC_AREAS.mgrs_tile.value_counts()
    .describe()
    .rename("selected_areas_per_mgrs_tile")
    .to_frame()
)


# %% [markdown]
# ## Save the selected areas locally
# Write each selected 500 m area once. `area_id` starts with its containing
# cell's reference at MGRS 1 km precision
# (100 km tile plus two easting and two northing digits), then adds a quadrant
# suffix. This replaces the local `selected_areas.gpkg`; open it in QGIS to inspect the
# sample locations and their train/validation/test split.

# %%
AREA_PATH = OUTPUT_ROOT / "medium_areas.gpkg"
write_area_geopackage(SELECTED_AREAS, AREA_PATH)
print(f"Saved {len(SELECTED_AREAS):,} areas: {AREA_PATH}")

# %% [markdown]
# ## Upload the saved GeoPackages
# Publish the local files as the current eligible population and area selection.
# Run this cell after saving the selection you want notebook 2 to use.

# %%
if UPLOAD_TO_HF:
    huggingface_hub.batch_bucket_files(
        BUCKET_ID,
        add=[
            (str(ELIGIBLE_AREA_PATH), f"{AREA_PREFIX}/eligible_areas.gpkg"),
            (str(AREA_PATH), f"{AREA_PREFIX}/selected_areas.gpkg"),
        ],
    )
    print(f"Uploaded GeoPackages to hf://buckets/{BUCKET_ID}/{AREA_PREFIX}/")
