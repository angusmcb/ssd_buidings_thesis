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
# # Build the project-based high-resolution HOT dataset
#
# Reuse the three `hot-osm-analysis/` GeoPackages produced by
# `analyze_highres_hot_projects`. Read projects → select intersecting native
# Esri z17 tiles → attach dated OSM buildings → align → review/filter → write
# the final dataset. There is no intermediate raw dataset, HOT task selection,
# capture-date partitioning, OSM reconstruction, or imagery acquisition here.
#
# Project inclusion assumes the configured area is adequately mapped at its
# recorded OSM snapshot. The valid-supervision polygon masks everything outside
# the project. Tiles with no buildings remain useful negatives when they pass
# the same masked-fraction policy as the raw dataset. The `hard` split preserves
# manually selected areas when at most 90% masked. Undated hard sources have
# empty labels; dated hard sources use their reconstructed OSM buildings.
# Reviewed hard tiles are divided into spatial train/validation blocks. Only
# empty hard tiles carry `is_hard_negative` for training and evaluation.
# Projects whose split is `exclude` are omitted before tile and label lookup.
#
# Buildings and valid polygons are **WKT in tile-local coordinates**: `(0, 0)`
# is top-left, `(1, 1)` bottom-right, y increases downward. Complete building
# polygons may extend beyond the tile or valid mask. Rasterize them with the
# valid mask; do not treat their entire area as supervised. `building_count`
# is the sum of each complete building's fraction inside the mask.
#
# This is a new schema and separate dataset destination. Existing notebooks
# remain unchanged. Consumers must read `building_polygons_wkt` and
# `valid_polygon_wkt` with `shapely.from_wkt`, and use `source_id` as the source
# key; `hot_project_id` is nullable for sources without a public HOT ID.

# %%
from __future__ import annotations

from datetime import date
import hashlib
import io
import json
import os
from pathlib import Path
import sqlite3

import geopandas as gpd
import huggingface_hub
import ipywidgets as widgets
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import pyarrow as pa
import shapely
from affine import Affine
from datasets import Dataset, DatasetDict, Features, Image, List, Value, load_from_disk
from diskcache import Cache
from IPython.display import clear_output, display
from PIL import Image as PILImage
from rasterio.features import rasterize
from scipy import ndimage
from scipy.spatial import cKDTree
from shapely.affinity import affine_transform, translate
from tqdm.auto import tqdm

# %% [markdown]
# ## Choose inputs and outputs
#
# Authenticate with `hf auth login` or `HF_TOKEN`. Run the download cell when
# refreshing the source artifacts; subsequent cells use those local files.
# On Slurm, downloaded GeoPackages, Arrow intermediates, and the final dataset
# use per-job node-local storage. Publish before the job ends. Review decisions
# and compact reports stay in backed-up storage. Publishing is a separate last cell.

# %%
REPOSITORY_ROOT = Path("../")
BUCKET_ID = "angusmcb/ssd_rs"
HF_DATASET_REPOSITORY = "angusmcb/hot-z17-projects"
BUILD_ZOOM = 17
TILE_PIXELS = 256
MAX_SHIFT_PIXELS = 12
VALIDATION_FRACTION = 0.2
SPLIT_SEED = 12345

if os.environ.get("SLURM_JOB_ID"):
    node_local_base = Path(os.environ.get("SLURM_TMPDIR", os.environ.get("TMPDIR", "/scratch")))
    if node_local_base == Path("/scratch"):
        node_local_base /= os.environ.get("USER", "ssd-rs")
    default_work_root = node_local_base / f"ssd-rs-hot-z17-projects-{os.environ['SLURM_JOB_ID']}"
else:
    default_work_root = REPOSITORY_ROOT / "work/hot-z17-projects"
WORK_ROOT = Path(os.environ.get("SSD_RS_NODE_LOCAL_DIR", default_work_root)).expanduser().resolve()
DATA_ROOT = Path(os.environ.get("SSD_RS_DATA_DIR", WORK_ROOT / "data")).expanduser()
CACHE_ROOT = Path(os.environ.get("SSD_RS_CACHE_DIR", WORK_ROOT / "cache")).expanduser()
INPUT_ROOT = DATA_ROOT / "sources/highres-hot-projects"
OUTPUT_ROOT = DATA_ROOT / "datasets/hot-z17-projects"
REPORT_ROOT = (
    Path.home() / "reports/highres-hot-project-dataset" if os.environ.get("SLURM_JOB_ID")
    else REPOSITORY_ROOT / "reports/highres-hot-project-dataset"
)
REVIEW_PATH = REPORT_ROOT / "hot_project_tile_exclusions.csv"
ALIGNMENT_CACHE = Cache(CACHE_ROOT / "highres-hot-project-alignment")
for directory in (INPUT_ROOT, OUTPUT_ROOT.parent, REPORT_ROOT):
    directory.mkdir(parents=True, exist_ok=True)

AREA_PATH = INPUT_ROOT / "generated_teacher_areas.gpkg"
IMAGERY_PATH = INPUT_ROOT / "esri_wayback_imagery.gpkg"
BUILDINGS_PATH = INPUT_ROOT / "osm_buildings.gpkg"
EXCLUSIONS_BUCKET_PATH = "config/hot_project_tile_exclusions.csv"
EXCLUSIONS_PATH = INPUT_ROOT / "hot_project_tile_exclusions.csv"
print(f"Inputs: {INPUT_ROOT}\nDataset: {OUTPUT_ROOT}\nReview decisions: {REVIEW_PATH}")

# %%
huggingface_hub.download_bucket_files(
    BUCKET_ID,
    [(f"hot-osm-analysis/{path.name}", path)
     for path in (AREA_PATH, IMAGERY_PATH, BUILDINGS_PATH)]
    + [(EXCLUSIONS_BUCKET_PATH, EXCLUSIONS_PATH)],
    raise_on_missing_files=True,
)

# %% [markdown]
# ## Read projects and native tile metadata
#
# The project GeoPackage is the configuration snapshot for this build. Check
# its recorded OSM timestamp against each building layer before using labels.
# Rows with split `exclude` are omitted before imagery and building lookup.
# Read tile coordinates and metadata first; image bytes are fetched by primary
# key only when scoring, reviewing, or serializing. Ignore all GPKG overviews.
# Capture dates describe the provider metadata at the tile centre, not a claim
# that every pixel has one date. They do not partition the supervision mask.

# %%
projects = gpd.read_file(AREA_PATH, layer="projects")
if projects.crs is None or projects.crs.to_epsg() != 4326:
    raise ValueError("Expected project geometry in EPSG:4326")
if projects.source_id.duplicated().any():
    raise ValueError("Expected one project row per source_id")
if not projects.zoom.eq(BUILD_ZOOM).all():
    raise ValueError("This notebook uses the native Esri z17 source artifact")
if not set(projects.split).issubset({"train", "validation", "test", "hard", "exclude"}):
    raise ValueError("Project split must be train, validation, test, hard or exclude")
excluded_project_count = int(projects.split.eq("exclude").sum())
projects = projects.loc[projects.split.ne("exclude")].copy()
print(f"Excluded {excluded_project_count} projects with split='exclude'")
if projects.empty:
    raise ValueError("No projects remain after excluding split='exclude'")
projects["osm_snapshot_at"] = pd.to_datetime(projects.osm_snapshot_at, utc=True)
if projects.loc[projects.split.ne("hard"), "osm_snapshot_at"].isna().any():
    raise ValueError("Only hard sources may omit osm_snapshot_at")
if not projects.osm_snapshot_at.dropna().eq(projects.osm_snapshot_at.dropna().dt.floor("s")).all():
    raise ValueError("OSM snapshot timestamps must have exact second precision")
projects["hot_project_id"] = pd.to_numeric(
    projects.hot_project_id.replace({"<NA>": None, "": None}), errors="raise"
).astype("Int32")
projects = projects.to_crs(3857)
projects["geometry"] = shapely.make_valid(projects.geometry)

imagery = sqlite3.connect(f"file:{IMAGERY_PATH.resolve()}?mode=ro", uri=True)
imagery.row_factory = sqlite3.Row
# Read metadata independently of the image table: a multi-table row join can
# scan the entire tile inventory repeatedly on GeoPackages without that index.
tile_metadata = {
    (row["table_name"], row["row_id_value"]): json.loads(row["metadata"])
    for row in imagery.execute(
        "SELECT r.table_name, r.row_id_value, m.metadata "
        "FROM gpkg_metadata_reference r JOIN gpkg_metadata m ON m.id=r.md_file_id "
        "WHERE r.reference_scope='row' AND m.mime_type='application/json'"
    )
}
available_layers = {
    row["table_name"] for row in imagery.execute(
        "SELECT table_name FROM gpkg_contents WHERE data_type='tiles' AND srs_id=3857"
    )
}
if missing := set(projects.esri_release_id) - available_layers:
    raise ValueError(f"Imagery is missing configured releases: {sorted(missing)}")
display(projects.drop(columns="geometry"))

# %%
TILE_SQUARE = shapely.box(0, 0, 1, 1)
TILE_TRANSFORM = Affine.scale(1 / TILE_PIXELS, 1 / TILE_PIXELS)


def polygonal(geometry):
    parts = [part for part in shapely.get_parts(shapely.make_valid(geometry))
             if part.geom_type in {"Polygon", "MultiPolygon"} and not part.is_empty]
    return shapely.union_all(parts) if parts else shapely.Polygon()


def tile_local(geometry, bounds):
    west, south, east, north = bounds
    return affine_transform(geometry, [
        1 / (east - west), 0, 0, -1 / (north - south),
        -west / (east - west), north / (north - south),
    ])


def rasterize_local(geometries):
    shapes = [(geometry, 1) for geometry in geometries if not geometry.is_empty]
    if not shapes:
        return np.zeros((TILE_PIXELS, TILE_PIXELS), dtype=np.uint8)
    return rasterize(shapes, out_shape=(TILE_PIXELS, TILE_PIXELS),
                     transform=TILE_TRANSFORM, fill=0, dtype="uint8")


def fractional_building_count(buildings, valid):
    return float(sum(
        np.clip(building.intersection(valid).area / building.area, 0, 1)
        for building in buildings if not building.is_empty and building.area > 0
    ))


def quote_identifier(name):
    return '"' + str(name).replace('"', '""') + '"'


def image_bytes(tile):
    return imagery.execute(
        f"SELECT tile_data FROM {quote_identifier(tile.release_id)} WHERE id=?",
        (int(tile.image_row_id),),
    ).fetchone()[0]


def optional_date(value):
    return date.fromisoformat(value) if value else None


def spatial_split(tile):
    if tile.configured_split in {"test", "validation", "hard"}:
        return tile.configured_split
    block = f"{tile.tile_x // 8}_{tile.tile_y // 8}"
    score = int(hashlib.sha256(f"{SPLIT_SEED}:{block}".encode()).hexdigest()[:16], 16) / 2**64
    return "validation" if score < VALIDATION_FRACTION else "train"


# %% [markdown]
# ## Select intersecting tiles and preserve the project mask
#
# One candidate is one source/release/native tile, even across imagery seams.
# Tiles with no supervised pixel are omitted. The masked-fraction policy is
# applied after alignment, using the final mask and fractional building count.
# Explicit test/validation areas are protected from overlapping lower-priority
# sources, including another release of the same imagery location. Hard sources
# take priority over spatial train/validation tiles from ordinary train sources.

# %%
tile_rows = []
intersecting_tile_count = 0
for project in projects.itertuples(index=False):
    layer = str(project.esri_release_id)
    matrix = imagery.execute(
        "SELECT t.tile_width,t.tile_height,t.pixel_x_size,t.pixel_y_size,s.min_x,s.max_y "
        "FROM gpkg_tile_matrix t JOIN gpkg_tile_matrix_set s USING(table_name) "
        "WHERE t.table_name=? AND t.zoom_level=?", (layer, BUILD_ZOOM),
    ).fetchone()
    if matrix is None or (matrix["tile_width"], matrix["tile_height"]) != (256, 256):
        raise ValueError(f"{layer}: expected native 256×256 z17 tiles")
    span = TILE_PIXELS * matrix["pixel_x_size"]
    expected_span = 40_075_016.68557849 / 2**BUILD_ZOOM
    if not (np.isclose(span, expected_span) and
            np.isclose(matrix["pixel_y_size"], matrix["pixel_x_size"]) and
            np.isclose(matrix["min_x"], -20_037_508.342789244) and
            np.isclose(matrix["max_y"], 20_037_508.342789244)):
        raise ValueError(f"{layer}: expected the native global WebMercatorQuad grid")
    index = pd.read_sql_query(
        f"SELECT id,tile_column,tile_row FROM {quote_identifier(layer)} WHERE zoom_level=?",
        imagery, params=(BUILD_ZOOM,),
    )
    west = matrix["min_x"] + index.tile_column.to_numpy() * span
    north = matrix["max_y"] - index.tile_row.to_numpy() * span
    boxes = shapely.box(west, north - span, west + span, north)
    shapely.prepare(project.geometry)
    selected = np.flatnonzero(shapely.intersects(project.geometry, boxes))
    intersecting_tile_count += len(selected)
    for position in selected:
        entry = index.iloc[position]
        bounds = boxes[position].bounds
        # Retain a small project halo to compute coverage after a later shift.
        # Buildings outside the exported project are unknown; shifting labels
        # must not turn those missing labels into valid negative supervision.
        padding = span * MAX_SHIFT_PIXELS / TILE_PIXELS
        halo = shapely.box(bounds[0] - padding, bounds[1] - padding,
                           bounds[2] + padding, bounds[3] + padding)
        project_local = tile_local(polygonal(project.geometry.intersection(halo)), bounds)
        valid = polygonal(project_local.intersection(TILE_SQUARE))
        if not rasterize_local([valid]).any():
            continue
        metadata = tile_metadata.get((layer, int(entry.id)), {})
        tile_rows.append({
            "source_id": str(project.source_id),
            "provider": "esri",
            "hot_project_id": None if pd.isna(project.hot_project_id) else int(project.hot_project_id),
            "configured_split": str(project.split),
            "osm_snapshot_at": (
                project.osm_snapshot_at.to_pydatetime()
                if pd.notna(project.osm_snapshot_at) else None
            ),
            "release_id": layer,
            "release_date": optional_date(metadata.get("release_date")),
            "capture_date": optional_date(metadata.get("capture_date")),
            "zoom": BUILD_ZOOM,
            "tile_x": int(entry.tile_column), "tile_y": int(entry.tile_row),
            "image_row_id": int(entry.id),
            "project_polygon_wkt": shapely.to_wkt(project_local, rounding_precision=-1),
            "valid_polygon_wkt": shapely.to_wkt(valid, rounding_precision=-1),
            "masked_fraction": float(np.clip(1 - valid.area, 0, 1)),
            "geometry": boxes[position],
        })
tiles = gpd.GeoDataFrame(tile_rows, geometry="geometry", crs=3857)
if tiles.empty:
    raise ValueError("No source tiles contain a supervised pixel")
selection_counts = [("All intersecting source/release/native tiles", intersecting_tile_count)]
initial_empty_tile_count = intersecting_tile_count - len(tiles)
if initial_empty_tile_count:
    selection_counts.append(("No supervised pixel before alignment", -initial_empty_tile_count))
print(f"All intersecting tiles: {intersecting_tile_count:,}; "
      f"removed {initial_empty_tile_count:,} with no supervised pixel")
tiles["split"] = [spatial_split(tile) for tile in tiles.itertuples(index=False)]
protected_overlap = np.zeros(len(tiles), dtype=bool)
for protected, lower_priority in (
    ("test", {"train", "validation", "hard"}),
    ("validation", {"train", "hard"}),
    ("hard", {"train", "validation"}),
):
    protected_area = projects.loc[projects.split.eq(protected)].geometry.union_all()
    lower_priority_tiles = tiles.split.isin(lower_priority)
    if protected == "hard":
        lower_priority_tiles &= tiles.configured_split.ne("hard")
    overlaps = (
        lower_priority_tiles.to_numpy()
        & shapely.intersects(tiles.geometry.to_numpy(), protected_area)
    )
    removed_count = int((overlaps & ~protected_overlap).sum())
    selection_counts.append((f"Tiles overlapping protected {protected} areas", -removed_count))
    print(f"Removed {removed_count:,} additional tiles overlapping protected {protected} areas")
    protected_overlap |= overlaps
print(f"Removed {protected_overlap.sum():,} tiles overlapping a protected source")
tiles = tiles.loc[~protected_overlap].reset_index(drop=True)
tiles.index.name = "tile_index"
display(tiles.groupby("source_id").agg(
    tiles=("source_id", "size"), mean_masked_fraction=("masked_fraction", "mean"),
))
print(f"Total tiles: {len(tiles):,}, mean masked fraction: {tiles.masked_fraction.mean():.3%}")

# %% [markdown]
# ## Attach complete, dated building polygons
#
# Read each indexed dated project layer once. Undated `hard` sources use empty
# building lists without requiring a layer in the building GeoPackage.
# The buffer is the full alignment
# search distance in each direction, so nearby buildings can move into the
# valid tile. Preserve complete polygons for fractional counts. There is no
# need to regenerate the history PBF or query OSM.

# %%
tiles["building_polygons_wkt"] = pd.Series([None] * len(tiles), dtype=object)
tiles["building_osm_ids"] = pd.Series([None] * len(tiles), dtype=object)
tiles["building_count"] = 0.0
for source_id, source_tiles in tqdm(tiles.groupby("source_id", sort=False), desc="Building layers"):
    expected_snapshot = source_tiles.iloc[0].osm_snapshot_at
    if pd.isna(expected_snapshot):
        for index in source_tiles.index:
            tiles.at[index, "building_polygons_wkt"] = []
            tiles.at[index, "building_osm_ids"] = []
        continue
    buildings = gpd.read_file(BUILDINGS_PATH, layer=source_id)
    if buildings.crs is None or buildings.crs.to_epsg() != 4326:
        raise ValueError(f"{source_id}: expected EPSG:4326 building polygons")
    if not pd.to_datetime(buildings.osm_snapshot_at, utc=True).eq(expected_snapshot).all():
        raise ValueError(f"{source_id}: building layer and project snapshot disagree")
    if not buildings.source_id.eq(source_id).all() or buildings.osm_id.duplicated().any():
        raise ValueError(f"{source_id}: inconsistent building identities")
    buildings = buildings.to_crs(3857)
    buildings["geometry"] = [polygonal(geometry) for geometry in buildings.geometry]
    for tile in source_tiles.itertuples():
        west, south, east, north = tile.geometry.bounds
        padding = (east - west) * MAX_SHIFT_PIXELS / TILE_PIXELS
        search_area = shapely.box(west - padding, south - padding, east + padding, north + padding)
        positions = buildings.sindex.query(search_area, predicate="intersects")
        selected = buildings.iloc[positions].sort_values("osm_id")
        local = [tile_local(geometry, tile.geometry.bounds) for geometry in selected.geometry]
        tiles.at[tile.Index, "building_polygons_wkt"] = list(shapely.to_wkt(local, rounding_precision=-1))
        tiles.at[tile.Index, "building_osm_ids"] = [int(value) for value in selected.osm_id]
        tiles.at[tile.Index, "building_count"] = fractional_building_count(
            local, shapely.from_wkt(tile.valid_polygon_wkt),
        )
display(tiles.groupby("source_id").agg(
    tiles=("source_id", "size"), fractional_buildings=("building_count", "sum"),
))

# %% [markdown]
# ## Read the project tile exclusions
#
# `config/hot_project_tile_exclusions.csv` has already been migrated: no legacy
# files or synthetic project IDs are used by this notebook. Each key identifies
# the whole source/release/z17 tile, without capture-date matching. Decisions for
# currently absent tiles are preserved too. Each rerun reads the downloaded
# bucket configuration. Local review files are outputs, not inputs; publish
# review edits before restarting so they are available on the next run.
# The old z18 configuration is left untouched.

# %%
REVIEW_COLUMNS = ["source_id", "release_id", "zoom", "tile_x", "tile_y"]
exclusions = pd.read_csv(
    EXCLUSIONS_PATH,
    keep_default_na=False,
    dtype={"source_id": str, "release_id": str},
)
if exclusions.duplicated(REVIEW_COLUMNS).any():
    raise ValueError("Exclusions contain duplicate source/imagery/tile keys")
excluded_keys = {
    tuple(getattr(row, column) for column in REVIEW_COLUMNS): str(row.reason)
    for row in exclusions.itertuples(index=False)
}


def review_key(tile):
    return tuple(getattr(tile, column) for column in REVIEW_COLUMNS)


current_keys = {review_key(tile) for tile in tiles.itertuples(index=False)}
applicable_exclusions = tiles.loc[
    [review_key(tile) in excluded_keys for tile in tiles.itertuples(index=False)]
]
train_exclusions = int(applicable_exclusions.split.eq("train").sum())
validation_exclusions = int(applicable_exclusions.split.eq("validation").sum())
hard_exclusions = int(applicable_exclusions.configured_split.eq("hard").sum())
print(f"Loaded {len(excluded_keys)} exclusions from {EXCLUSIONS_PATH}; "
      f"{len(current_keys & excluded_keys.keys())} apply here. "
      "Other decisions are retained in the file.")
print(f"Manually excluded here: {train_exclusions:,} train, "
      f"{validation_exclusions:,} validation tiles; "
      f"{hard_exclusions:,} hard-source tiles are split at finalization.")


# %% [markdown]
# ## Measure alignment against native image edges
#
# Search ±12 pixels for the strongest footprint-boundary match. A correction
# needs a clear direct peak and agreement from at least two nearby anchors in
# the same source/release/zoom. Reliable zero-shift neighbours count against
# moving a tile. There is no capture-group mode or project-wide translation.
# Sparse tiles without enough evidence retain zero shift. These are supervised
# label-cleaning decisions, not an estimator for unlabelled imagery.
#
# Cache only each tile's measured peak, keyed by its actual image, WKT labels,
# mask and search radius. If changing the scoring algorithm, clear
# `ALIGNMENT_CACHE` or change its memoization name. Previously excluded tiles
# are scored as well so including one later does not leave it unprocessed;
# they cannot support other tiles' corrections.

# %%
@ALIGNMENT_CACHE.memoize(name="hot-project-tile-peak-v1")
def alignment_peak(payload, building_wkts, valid_wkt, maximum_shift):
    target = rasterize_local(shapely.from_wkt(building_wkts)).astype(bool)
    valid = rasterize_local([shapely.from_wkt(valid_wkt)]).astype(bool)
    target &= valid
    if target.sum() < 128:
        return None
    boundary = ndimage.binary_dilation(target) ^ ndimage.binary_erosion(target)
    boundary &= ndimage.binary_erosion(valid, iterations=maximum_shift + 2, border_value=0)
    rows, columns = np.nonzero(boundary)
    if len(rows) < 40:
        return None
    if len(rows) > 512:
        selected = np.linspace(0, len(rows) - 1, 512, dtype=int)
        rows, columns = rows[selected], columns[selected]
    with PILImage.open(io.BytesIO(payload)) as image:
        rgb = np.asarray(image.convert("RGB"), dtype=np.float32) / 255
    if rgb.shape != (TILE_PIXELS, TILE_PIXELS, 3):
        raise ValueError("Expected a native 256×256 RGB tile")
    rgb = ndimage.gaussian_filter(rgb, sigma=(1, 1, 0), mode="reflect")
    gradients = [ndimage.sobel(rgb[..., channel], axis=axis, mode="reflect")
                 for channel in range(3) for axis in (0, 1)]
    edge = np.sqrt(sum(gradient**2 for gradient in gradients))
    edge = np.minimum(edge, np.percentile(edge, 99.5))
    shifts = np.arange(-maximum_shift, maximum_shift + 1)
    delta_y, delta_x = np.meshgrid(shifts, shifts, indexing="ij")
    surface = edge[rows[:, None, None] + delta_y, columns[:, None, None] + delta_x].mean(axis=0)
    median = np.median(surface)
    scale = 1.4826 * np.median(np.abs(surface - median))
    if not np.isfinite(scale) or scale <= 1e-8:
        return None
    surface = (surface - median) / scale
    row, column = np.unravel_index(np.argmax(surface), surface.shape)
    east, north = int(shifts[column]), -int(shifts[row])
    distant = np.hypot(delta_x - east, delta_y + north) >= 3
    return {
        "east": east, "north": north,
        "gain": float(surface[row, column] - surface[maximum_shift, maximum_shift]),
        "prominence": float(surface[row, column] - surface[distant].max()),
        "at_limit": max(abs(east), abs(north)) >= maximum_shift,
    }


def supported_shifts(anchors):
    shifts = {}
    for _, group in anchors.groupby(["source_id", "release_id", "zoom"], sort=False):
        positions = group[["tile_x", "tile_y"]].to_numpy()
        offsets = group[["east", "north"]].to_numpy()
        tree = cKDTree(positions)
        direct = group.direct.to_numpy()
        reliable = direct | ((np.linalg.norm(offsets, axis=1) <= 1) & (group.prominence.to_numpy() >= 0.75))
        usable = ~group.excluded.to_numpy()
        for position in np.flatnonzero(direct):
            neighbours = np.array(tree.query_ball_point(positions[position], 5.0), dtype=int)
            neighbours = neighbours[(neighbours != position) & usable[neighbours]]
            distance = np.linalg.norm(positions[neighbours] - positions[position], axis=1)
            supporting = direct[neighbours] & (np.linalg.norm(offsets[neighbours] - offsets[position], axis=1) <= 2.5)
            weights = np.exp(-0.5 * (distance / 2.0)**2)
            total = weights[reliable[neighbours]].sum()
            fraction = weights[supporting].sum() / total if total > 0 else 0
            if supporting.sum() >= 2 and fraction >= 0.35 and distance[supporting].min() <= 3:
                shifts[int(group.iloc[position].tile_index)] = tuple(map(int, offsets[position]))
    return shifts


# %%
anchor_rows = []
for tile in tqdm(tiles.itertuples(), total=len(tiles), desc="Alignment peaks"):
    if tile.building_count < 2:
        continue
    peak = alignment_peak(image_bytes(tile), tuple(tile.building_polygons_wkt),
                          tile.valid_polygon_wkt, MAX_SHIFT_PIXELS)
    if peak is not None:
        anchor_rows.append({
            "tile_index": tile.Index, "source_id": tile.source_id,
            "release_id": tile.release_id, "zoom": tile.zoom,
            "tile_x": tile.tile_x, "tile_y": tile.tile_y,
            "excluded": review_key(tile) in excluded_keys,
            "direct": (not peak["at_limit"] and np.hypot(peak["east"], peak["north"]) >= 2
                       and peak["gain"] >= 2 and peak["prominence"] >= 0.75),
            **peak,
        })
anchors = pd.DataFrame(anchor_rows)
applied_shifts = supported_shifts(anchors) if len(anchors) else {}
print(f"{len(anchors):,} measured anchors; {len(applied_shifts):,} locally supported corrections")

# %% [markdown]
# ## Apply shifts and inspect the final labels
#
# Translate labels only; preserve the original image bytes. The valid mask is
# `tile ∩ project ∩ shifted project`. The last intersection avoids false
# negatives where a correction would require buildings outside the exported
# project's coverage. Keep complete shifted polygons that intersect this mask.
# Recompute all review statistics from these final labels.

# %%
def aligned_labels(tile, east_pixels, north_pixels):
    east, down = east_pixels / TILE_PIXELS, -north_pixels / TILE_PIXELS
    project = shapely.from_wkt(tile.project_polygon_wkt)
    valid = polygonal(TILE_SQUARE.intersection(project).intersection(translate(project, east, down)))
    buildings, osm_ids = [], []
    for value, osm_id in zip(tile.building_polygons_wkt, tile.building_osm_ids):
        shifted = translate(shapely.from_wkt(value), east, down)
        if shifted.intersection(valid).area > 0:
            buildings.append(shifted)
            osm_ids.append(osm_id)
    return valid, buildings, osm_ids


aligned_rows = []
for tile in tqdm(tiles.itertuples(), total=len(tiles), desc="Aligned labels"):
    east, north = applied_shifts.get(tile.Index, (0, 0))
    valid, buildings, osm_ids = aligned_labels(tile, east, north)
    valid_pixels = rasterize_local([valid]).astype(bool)
    aligned_rows.append({
        "tile_index": tile.Index,
        "label_shift_east_pixels": east, "label_shift_north_pixels": north,
        "valid_polygon_wkt": shapely.to_wkt(valid, rounding_precision=-1),
        "building_polygons_wkt": list(shapely.to_wkt(buildings, rounding_precision=-1)),
        "building_osm_ids": osm_ids,
        "building_count": fractional_building_count(buildings, valid),
        "masked_fraction": float(np.clip(1 - valid.area, 0, 1)),
        "building_pixels": int((rasterize_local(buildings).astype(bool) & valid_pixels).sum()),
        "valid_pixels": int(valid_pixels.sum()),
    })
aligned = pd.DataFrame(aligned_rows).set_index("tile_index")
final_tiles = tiles.drop(columns=aligned.columns.intersection(tiles.columns)).join(aligned)
print(f"Removed {final_tiles.valid_pixels.eq(0).sum():,} tiles with no supervised pixel after alignment")
final_tiles = final_tiles.loc[final_tiles.valid_pixels.gt(0)].copy()
display(final_tiles.groupby("source_id").agg(
    tiles=("source_id", "size"), fractional_buildings=("building_count", "sum"),
    mean_masked_fraction=("masked_fraction", "mean"),
))

# %% [markdown]
# ## Inspect and apply the masked-fraction policy
#
# Use the same deterministic limits as the raw building dataset. `building_count`
# is fractional: each complete building contributes its area inside the valid
# mask divided by its full area. Tiles with at most 1 fractional building must
# be completely valid; tiles with more than 1 and fewer than 10, or at least 10,
# may be at most 90% masked. Hard examples also may be at most 90% masked,
# including empty tiles. Empty hard-source tiles have their own table row and
# histogram; the other groups contain all remaining tiles by building count.
# The table and histograms show every aligned tile
# before filtering; red dashed lines mark the active limits. These diagnostics
# include manually excluded tiles. The final deletion table below counts manual
# exclusions first and mask failures only among the remaining tiles.

# %%
MAX_MASKED_FRACTION_0_TO_1_BUILDINGS = 0.0
MAX_MASKED_FRACTION_2_TO_9_BUILDINGS = 0.9
MAX_MASKED_FRACTION_10_PLUS_BUILDINGS = 0.9
MAX_MASKED_FRACTION_HARD = 0.9

MASK_BUILDING_GROUPS = {
    "Hard empty": MAX_MASKED_FRACTION_HARD,
    "≤1 building": MAX_MASKED_FRACTION_0_TO_1_BUILDINGS,
    ">1 and <10 buildings": MAX_MASKED_FRACTION_2_TO_9_BUILDINGS,
    "≥10 buildings": MAX_MASKED_FRACTION_10_PLUS_BUILDINGS,
}


def mask_building_group(building_count):
    if building_count <= 1:
        return "≤1 building"
    if building_count < 10:
        return ">1 and <10 buildings"
    return "≥10 buildings"


mask_review_rows = []
for tile in final_tiles.itertuples(index=True):
    building_group = (
        "Hard empty" if tile.configured_split == "hard" and tile.building_count == 0
        else mask_building_group(tile.building_count)
    )
    limit = MAX_MASKED_FRACTION_HARD if tile.configured_split == "hard" else MASK_BUILDING_GROUPS[building_group]
    mask_review_rows.append({
        "tile_index": tile.Index,
        "building_group": building_group,
        "building_count": tile.building_count,
        "masked_fraction": tile.masked_fraction,
        "limit": limit,
        "retained": tile.masked_fraction <= limit,
    })

mask_review_table = pd.DataFrame(mask_review_rows)
mask_review_table["removed"] = ~mask_review_table.retained
display_columns = ["building_group", "building_count", "masked_fraction", "retained", "removed"]
print(
    mask_review_table[display_columns]
    .groupby("building_group", sort=False)
    .agg(
        candidate_tiles=("masked_fraction", "size"),
        retained_tiles=("retained", "sum"),
        removed_tiles=("removed", "sum"),
        median_masked_fraction=("masked_fraction", "median"),
        p90_masked_fraction=("masked_fraction", lambda values: values.quantile(0.9)),
        p99_masked_fraction=("masked_fraction", lambda values: values.quantile(0.99)),
    )
    .reindex(MASK_BUILDING_GROUPS)
)

figure, axes = plt.subplots(1, len(MASK_BUILDING_GROUPS), figsize=(20, 4), sharex=True)
for axis, (group_name, limit) in zip(axes, MASK_BUILDING_GROUPS.items()):
    values = mask_review_table.loc[
        mask_review_table.building_group.eq(group_name), "masked_fraction"
    ].to_numpy()
    axis.hist(values, bins=np.linspace(0, 1, 51))
    axis.axvline(limit, color="red", linestyle="--", label=f"limit: {limit:.0%}")
    axis.set(
        xlabel="Masked fraction of a tile",
        ylabel="Number of candidate tiles",
        title=f"{group_name} ({len(values):,} tiles)",
    )
    axis.legend()
figure.tight_layout()
plt.show()

tile_count_before_mask = len(final_tiles)
retained_tile_indices = mask_review_table.loc[mask_review_table.retained, "tile_index"]
final_tiles = final_tiles.loc[final_tiles.index.isin(retained_tile_indices)].copy()
print(f"Mask filter retained {len(final_tiles):,} of {tile_count_before_mask:,} aligned project tiles")
if final_tiles.empty:
    raise ValueError("No tiles remain after the masked-fraction policy")

# %% [markdown]
# ## Review and exclude tiles
#
# Inspect RGB and aligned labels side by side. The grey overlay is masked-out
# ground; lime outlines are buildings. Change the source and sort order to
# inspect sparse tiles, heavily masked tiles, and large shifts. Exclude with a
# reason, or include a previously excluded tile. **Save review decisions**
# writes the complete local exclusion CSV, including decisions absent from
# this build. The publish cell uploads the new-format file; old files stay intact.
#
# Finalization below recomputes neighbour support after exclusions. If that
# changes any shifts, it asks you to rerun the alignment-application and review
# cells so the displayed labels remain the labels that will be published.

# %%
source_widget = widgets.Dropdown(options=["all", *sorted(final_tiles.source_id.unique())], description="Source")
sort_widget = widgets.Dropdown(options=["masked_fraction", "building_count", "building_pixels", "shift_pixels"], description="Sort ↓")
position_widget = widgets.IntSlider(min=0, max=max(0, len(final_tiles) - 1), continuous_update=False, description="Tile")
reason_widget = widgets.Text(description="Reason", placeholder="e.g. incomplete mapping, cloud, wrong imagery")
exclude_button = widgets.Button(description="Exclude")
include_button = widgets.Button(description="Include")
save_button = widgets.Button(description="Save review decisions")
review_output = widgets.Output()
review_indices = []


def draw_boundary(axis, geometry, **style):
    for part in shapely.get_parts(geometry):
        if part.geom_type == "Polygon":
            for ring in (part.exterior, *part.interiors):
                coordinates = np.asarray(ring.coords) * TILE_PIXELS
                axis.plot(coordinates[:, 0], coordinates[:, 1], **style)


def show_review(*_):
    if not review_indices:
        return
    tile = final_tiles.loc[review_indices[position_widget.value]]
    payload = image_bytes(tile)
    valid = rasterize_local([shapely.from_wkt(tile.valid_polygon_wkt)]).astype(bool)
    with PILImage.open(io.BytesIO(payload)) as image:
        rgb = np.asarray(image.convert("RGB"))
    figure, axes = plt.subplots(1, 2, figsize=(12, 6), constrained_layout=True)
    for axis in axes:
        axis.imshow(rgb, extent=(0, TILE_PIXELS, TILE_PIXELS, 0))
        axis.set_xlim(0, TILE_PIXELS)
        axis.set_ylim(TILE_PIXELS, 0)
        axis.axis("off")
    overlay = np.zeros((TILE_PIXELS, TILE_PIXELS, 4))
    overlay[~valid] = [0.5, 0.5, 0.5, 0.75]
    axes[1].imshow(overlay, extent=(0, TILE_PIXELS, TILE_PIXELS, 0))
    for building in shapely.from_wkt(tile.building_polygons_wkt):
        draw_boundary(axes[1], building, color="lime", linewidth=0.7)
    draw_boundary(axes[1], shapely.from_wkt(tile.valid_polygon_wkt), color="yellow", linewidth=1)
    axes[0].set_title("Original RGB")
    axes[1].set_title("Aligned buildings and valid mask")
    key = review_key(tile)
    with review_output:
        clear_output(wait=True)
        print(f"{key} · {tile.capture_date} · {tile.split}")
        print(f"{tile.building_count:.2f} fractional buildings · {tile.masked_fraction:.1%} masked · "
              f"shift east/north: {tile.label_shift_east_pixels}/{tile.label_shift_north_pixels} pixels")
        print("EXCLUDED: " + excluded_keys[key] if key in excluded_keys else "Included")
        display(figure)
        plt.close(figure)


def refresh_review(*_):
    global review_indices
    selected = final_tiles if source_widget.value == "all" else final_tiles.loc[final_tiles.source_id.eq(source_widget.value)]
    selected = selected.assign(shift_pixels=np.hypot(selected.label_shift_east_pixels, selected.label_shift_north_pixels))
    review_indices = selected.sort_values(sort_widget.value, ascending=False).index.tolist()
    position_widget.max = max(0, len(review_indices) - 1)
    position_widget.value = 0
    show_review()


def exclude_current(_):
    reason = reason_widget.value.strip()
    if not reason:
        with review_output:
            print("Enter a reason before excluding this tile.")
        return
    excluded_keys[review_key(final_tiles.loc[review_indices[position_widget.value]])] = reason
    show_review()


def include_current(_):
    excluded_keys.pop(review_key(final_tiles.loc[review_indices[position_widget.value]]), None)
    show_review()


def save_review(_=None):
    rows = [dict(zip(REVIEW_COLUMNS, key)) | {"reason": reason}
            for key, reason in sorted(excluded_keys.items())]
    pd.DataFrame(rows, columns=REVIEW_COLUMNS + ["reason"]).to_csv(REVIEW_PATH, index=False)
    print(f"Saved {len(rows)} exclusions to {REVIEW_PATH}")


source_widget.observe(refresh_review, names="value")
sort_widget.observe(refresh_review, names="value")
position_widget.observe(show_review, names="value")
exclude_button.on_click(exclude_current)
include_button.on_click(include_current)
save_button.on_click(save_review)
display(widgets.VBox([widgets.HBox([source_widget, sort_widget]), position_widget,
                      widgets.HBox([reason_widget, exclude_button, include_button, save_button]), review_output]))
refresh_review()

# %% [markdown]
# ## Finalize selection and record a small build report
#
# Run after review. This saves decisions even if the save button was not used.
# Divide reviewed hard-source tiles into 8×8-tile spatial blocks, using the
# same validation fraction as ordinary train sources. Mark only empty hard
# tiles as hard negatives for training and evaluation.
# The report records typed dates in Parquet alongside shifts, counts, masking
# and inclusion. It contains no image copies. Cached alignment evidence can be
# reused when changing exclusions.
#
# The deletion table reconciles intersecting candidates with retained tiles.
# Each tile is counted once: protected overlaps → manual exclusions → no valid
# pixels after alignment → mask failures. Manual splits refer to the original
# assignment, before hard sources are divided into train/validation blocks.
# Building counts and masked fractions use the final aligned labels.

# %%
save_review()
if len(anchors):
    anchors["excluded"] = [review_key(tiles.loc[index]) in excluded_keys for index in anchors.tile_index]
    revised_shifts = supported_shifts(anchors)
    changed = [index for index in final_tiles.index
               if review_key(final_tiles.loc[index]) not in excluded_keys
               and revised_shifts.get(index, (0, 0)) != (
                   final_tiles.loc[index, "label_shift_east_pixels"],
                   final_tiles.loc[index, "label_shift_north_pixels"],
               )]
    applied_shifts = revised_shifts
    if changed:
        raise RuntimeError(
            f"Review changed the support for {len(changed)} tile shifts. "
            "Rerun 'Apply shifts and inspect the final labels' and the review cell, then finalize again."
        )
final_tiles["is_hard_negative"] = final_tiles.configured_split.eq("hard") & final_tiles.building_count.eq(0)
retained = final_tiles.loc[[review_key(tile) not in excluded_keys for tile in final_tiles.itertuples(index=False)]].copy()
if retained.empty:
    raise ValueError("No tiles remain after review")
# Reconcile deletions in reporting order without changing the filtering policy.
selection_summary_tiles = tiles[["split", "configured_split"]].join(
    aligned[["building_count", "masked_fraction", "valid_pixels"]]
)
manually_excluded = pd.Series(
    [review_key(tile) in excluded_keys for tile in tiles.itertuples(index=False)],
    index=tiles.index,
)
hard_source = selection_summary_tiles.configured_split.eq("hard")
hard_empty = hard_source & selection_summary_tiles.building_count.eq(0)
sparse_ordinary = ~hard_source & selection_summary_tiles.building_count.le(1)
mask_removed = selection_summary_tiles.index.isin(
    mask_review_table.loc[~mask_review_table.retained, "tile_index"]
)
remaining = pd.Series(True, index=tiles.index)
selection_summary_rows = list(selection_counts)
for step, rejected in [
    ("Train tiles manually excluded", manually_excluded & ~hard_source & tiles.split.eq("train")),
    ("Validation tiles manually excluded", manually_excluded & ~hard_source & tiles.split.eq("validation")),
    ("Test tiles manually excluded", manually_excluded & tiles.split.eq("test")),
    ("Hard-source tiles manually excluded", manually_excluded & hard_source),
    ("No supervised pixel after alignment", selection_summary_tiles.valid_pixels.eq(0)),
    ("Hard empty tiles with >90% masked area", mask_removed & hard_empty),
    ("Other tiles with ≤1 fractional building and any masked area", mask_removed & sparse_ordinary),
    ("All other tiles with >90% masked area", mask_removed & ~hard_empty & ~sparse_ordinary),
]:
    removed_count = int((remaining & rejected).sum())
    selection_summary_rows.append((step, -removed_count))
    remaining &= ~rejected
selection_summary = pd.DataFrame(selection_summary_rows, columns=["Step", "Tile change"])
selection_summary["Tiles remaining"] = selection_summary["Tile change"].cumsum()
assert set(selection_summary_tiles.index[remaining]) == set(retained.index)
selection_summary.loc[len(selection_summary)] = ["Total retained tiles", 0, len(retained)]
display(selection_summary)

hard_tiles = retained.loc[retained.configured_split.eq("hard")]
if not hard_tiles.empty:
    block_counts = hard_tiles.groupby([hard_tiles.tile_x // 8, hard_tiles.tile_y // 8]).size()
    if len(block_counts) < 2:
        raise ValueError("Hard-source train/validation split needs at least two spatial blocks")
    ranked_blocks = sorted(
        block_counts.index,
        key=lambda block: hashlib.sha256(
            f"{SPLIT_SEED}:hard:{block[0]}_{block[1]}".encode()
        ).hexdigest(),
    )
    validation_blocks = set()
    validation_tile_count = 0
    target_validation_tiles = max(1, round(len(hard_tiles) * VALIDATION_FRACTION))
    for block in ranked_blocks[:-1]:
        if validation_tile_count >= target_validation_tiles:
            break
        validation_blocks.add(block)
        validation_tile_count += int(block_counts.loc[block])
    hard_splits = [
        "validation" if (tile.tile_x // 8, tile.tile_y // 8) in validation_blocks else "train"
        for tile in hard_tiles.itertuples(index=False)
    ]
    retained.loc[hard_tiles.index, "split"] = hard_splits
    final_tiles.loc[hard_tiles.index, "split"] = hard_splits
    print(f"Hard-source tiles: {len(hard_tiles) - validation_tile_count:,} train, "
          f"{validation_tile_count:,} validation across {len(block_counts)} spatial blocks; "
          f"{hard_tiles.is_hard_negative.sum():,} empty hard negatives")
report_columns = REVIEW_COLUMNS + ["capture_date", "release_date", "osm_snapshot_at", "split",
    "is_hard_negative", "building_count", "masked_fraction",
    "label_shift_east_pixels", "label_shift_north_pixels"]
report = final_tiles[report_columns].copy()
report["included"] = report.index.isin(retained.index)
report.to_parquet(REPORT_ROOT / "tiles.parquet", index=False)
if len(anchors):
    anchors.to_parquet(REPORT_ROOT / "alignment.parquet", index=False)
display(retained.groupby(["source_id", "split"]).agg(
    tiles=("source_id", "size"), fractional_buildings=("building_count", "sum"),
))

# %% [markdown]
# ## Serialize the final dataset with explicit Arrow types
#
# `capture_date` and `release_date`: nullable `date32` (calendar day).
# `osm_snapshot_at`: nullable `timestamp[s, tz=UTC]` (OSM history has second precision).
# `is_hard_negative` marks empty hard-source tiles within train/validation.
# Source/release identities and WKT are strings. HOT IDs are nullable int32;
# OSM IDs are int64; native tile coordinates are int32; zoom and ±12 pixel
# shifts are int8; fractional counts and masked fractions are float32.
# The mask describes **valid** supervision, so pixels outside it are ignored.
#
# Original image payloads are embedded without decoding or recompression.
# Full shifted polygons preserve the denominator of fractional counts.
# Changing WKB to WKT is intentional; this dataset is not a drop-in replacement
# for trainers that still read the old `_wkb` columns.

# %%
features = Features({
    "image": Image(decode=False),
    "source_id": Value("string"), "hot_project_id": Value("int32"),
    "provider": Value("string"), "tile_scheme": Value("string"),
    "release_id": Value("string"), "release_date": Value("date32"),
    "capture_date": Value("date32"), "osm_snapshot_at": Value("timestamp[s, tz=UTC]"),
    "zoom": Value("int8"), "tile_x": Value("int32"), "tile_y": Value("int32"),
    "is_hard_negative": Value("bool"),
    "building_count": Value("float32"), "masked_fraction": Value("float32"),
    "label_shift_east_pixels": Value("int8"), "label_shift_north_pixels": Value("int8"),
    "valid_polygon_wkt": Value("string"), "building_polygons_wkt": List(Value("string")),
    "building_osm_ids": List(Value("int64")),
})


def examples():
    for tile in retained.itertuples(index=False):
        record = {name: getattr(tile, name) for name in features
                  if name not in {"image", "provider", "tile_scheme"}}
        record["hot_project_id"] = None if pd.isna(tile.hot_project_id) else int(tile.hot_project_id)
        record["osm_snapshot_at"] = (
            None if pd.isna(tile.osm_snapshot_at) else tile.osm_snapshot_at
        )
        record["image"] = {"bytes": image_bytes(tile), "path": None}
        record["provider"] = "esri"
        record["tile_scheme"] = "WebMercatorQuad"
        yield record


# Explicit fingerprint: generator closures refer to mutable notebook state and
# a read-only SQLite connection. Use a fresh build identifier to avoid reusing
# stale Arrow records after review; the expensive per-tile alignment is cached.
import uuid

dataset = Dataset.from_generator(
    examples, features=features, cache_dir=str(CACHE_ROOT / "highres-hot-project-arrow"),
    fingerprint=uuid.uuid4().hex,
)
dataset_splits = DatasetDict({
    split: dataset.select(np.flatnonzero(retained.split.to_numpy() == split).tolist())
    for split in ("train", "validation", "test")
    if retained.split.eq(split).any()
})
dataset_splits.save_to_disk(str(OUTPUT_ROOT))
print(dataset_splits)
display(pd.DataFrame([(field.name, str(field.type)) for field in dataset.data.schema], columns=["column", "Arrow type"]))

# %% [markdown]
# ## Verify the saved format and rasterization
#
# Check the physical schema after Arrow and Parquet round trips, not just the
# feature declarations. Inspect two records, including a partially masked one
# when available. WKT round trips must preserve fractional counts, and valid
# masks must use the notebook's top-left coordinate convention.

# %%
saved = load_from_disk(str(OUTPUT_ROOT))
for split in saved.values():
    schema = split.data.schema
    assert schema.remove_metadata() == features.arrow_schema.remove_metadata()
    assert schema.field("capture_date").type == pa.date32()
    assert schema.field("release_date").type == pa.date32()
    assert schema.field("osm_snapshot_at").type == pa.timestamp("s", tz="UTC")
    assert schema.field("building_osm_ids").type == pa.list_(pa.int64())
    assert schema.field("hot_project_id").type == pa.int32()
probe = rasterize_local([shapely.box(0, 0, 1 / TILE_PIXELS, 1 / TILE_PIXELS)])
assert probe.sum() == 1 and probe[0, 0] == 1
positions = sorted({0, int(np.argmax(retained.masked_fraction.to_numpy()))})
for candidate in (retained.is_hard_negative, retained.configured_split.eq("hard") & retained.building_count.gt(0)):
    if candidate.any():
        positions.append(int(np.flatnonzero(candidate)[0]))
positions = sorted(set(positions))
sample = dataset.select(positions)
parquet_buffer = io.BytesIO()
sample.to_parquet(parquet_buffer)
parquet_buffer.seek(0)
import pyarrow.parquet as pq

parquet_sample = pq.read_table(parquet_buffer)
assert parquet_sample.schema.field("capture_date").type == pa.date32()
# Parquet stores timestamps in milliseconds or finer: an exact second-valued
# UTC timestamp is promoted to ms on disk, without changing its instant.
assert parquet_sample.schema.field("osm_snapshot_at").type == pa.timestamp("ms", tz="UTC")
assert [row["osm_snapshot_at"] for row in parquet_sample.to_pylist()] == sample["osm_snapshot_at"]
for record in sample:
    valid = shapely.from_wkt(record["valid_polygon_wkt"])
    buildings = shapely.from_wkt(record["building_polygons_wkt"])
    assert len(buildings) == len(record["building_osm_ids"])
    assert TILE_SQUARE.covers(valid)
    assert np.isclose(fractional_building_count(buildings, valid), record["building_count"], rtol=1e-5, atol=1e-5)
    assert not record["is_hard_negative"] or record["building_count"] == 0
    assert np.isclose(1 - valid.area, record["masked_fraction"], atol=1e-6)
    assert isinstance(record["capture_date"], date) or record["capture_date"] is None
    assert record["osm_snapshot_at"] is None or record["osm_snapshot_at"].utcoffset().total_seconds() == 0
    with PILImage.open(io.BytesIO(record["image"]["bytes"])) as image:
        assert image.size == (TILE_PIXELS, TILE_PIXELS)
display(sample.remove_columns("image").to_pandas())
print("Saved Arrow types, Parquet date/timestamp types, WKT counts and mask orientation verified.")

# %% [markdown]
# ## Publish the new private dataset
#
# Run this cell after reviewing the local build. It publishes a separate
# `hot-z17-projects` dataset, leaving both old datasets and their builders intact.
# The typed date/timestamp fields and WKT geometry contract are carried in the
# Hugging Face Features metadata as well as the Parquet schema. Run the next
# cell to retire split patterns left in the dataset card by earlier publishes.

# %%


dataset_splits.push_to_hub(
    HF_DATASET_REPOSITORY, private=True,
    commit_message="Build project-masked, locally aligned native Esri z17 dataset with WKT labels",
)
huggingface_hub.batch_bucket_files(BUCKET_ID, add=[(REVIEW_PATH, EXCLUSIONS_BUCKET_PATH)])

# %% [markdown]
# ## Finalize the published split list
#
# A previous publication included a `hard` split. `push_to_hub` updates the
# Parquet files and `dataset_info.splits`, but can leave its `data/hard-*`
# pattern in the dataset card's `configs.data_files`. That makes a normal
# `load_dataset` fail while inferring split formats. This metadata-only cell is
# safe to rerun by itself after a completed publish; it preserves the card body
# and the generated dataset statistics.

# %%


expected_splits = ("train", "validation", "test")
hub_api = huggingface_hub.HfApi()
published_revision = hub_api.dataset_info(HF_DATASET_REPOSITORY).sha
card_path = huggingface_hub.hf_hub_download(
    HF_DATASET_REPOSITORY, "README.md", repo_type="dataset", revision=published_revision,
)
card = huggingface_hub.DatasetCard.load(card_path)
published_splits = {split["name"] for split in card.data.dataset_info["splits"]}
if published_splits != set(expected_splits):
    raise ValueError(f"Published dataset splits differ: {sorted(published_splits)}")
if len(card.data.configs) != 1 or card.data.configs[0]["config_name"] != "default":
    raise ValueError("Expected one default dataset-card configuration")
expected_data_files = [
    {"split": split, "path": f"data/{split}-*"} for split in expected_splits
]
if card.data.configs[0]["data_files"] != expected_data_files:
    card.data.configs[0]["data_files"] = expected_data_files
    updated_card = hub_api.upload_file(
        path_or_fileobj=str(card).encode(), path_in_repo="README.md",
        repo_id=HF_DATASET_REPOSITORY, repo_type="dataset",
        parent_commit=published_revision,
        commit_message="Remove retired hard split from dataset card",
    )
    print(f"Dataset card now lists {', '.join(expected_splits)}: {updated_card.oid}")
else:
    print(f"Dataset card already lists {', '.join(expected_splits)}")
