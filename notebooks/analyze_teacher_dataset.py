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
# # Analyze the z17 teacher dataset
#
# Analyze accepted tiles in `angusmcb/hot-z17-projects`, created by
# `build_highres_hot_project_dataset.ipynb`. Exclusion statistics are handled
# separately: the published dataset has already lost much of the rejected data.
#
# The independent viewer reads the source imagery and OSM building GeoPackages
# from the `angusmcb/ssd_rs` Hugging Face bucket. It includes excluded project
# areas and manually rejected tiles wherever the source GeoPackages contain them.
# It displays RGB and building overlay as **two separate 256×256 PNG outputs**,
# so each image has its own notebook copy menu. Save buttons also write them
# individually, with no axes, titles, border, resizing, or combined panel.
# Source polygons are shown at their original positions, before the dataset
# builder's label alignment and valid-mask filtering.
#
# Authenticate outside the notebook with `hf auth login` or `HF_TOKEN`.
# For just the viewer, run **Imports and configuration**, then the **Source
# GeoPackage viewer** cells; the accepted-dataset analysis is independent.
#
# On HPC use the CPU Jupyter compute-node workflow in `docs/hpc_use.md` (no GPU
# needed). Set `SSD_RS_REPOSITORY_ROOT=$HOME/ssd_rs` when the kernel starts in
# `$HOME`. Downloads/cache use persistent `$HOME/scratch/ssd_rs` on Slurm;
# reports and saved examples use backed-up `$HOME/reports`.

# %% [markdown]
# ## Imports and configuration

# %%
import io
import json
import math
import os
import sqlite3
from pathlib import Path

import geopandas as gpd
import huggingface_hub as hub
import ipywidgets as widgets
import numpy as np
import pandas as pd
import shapely
from affine import Affine
from datasets import Image as HFImage, load_dataset
from IPython.display import Image as DisplayImage, Markdown, clear_output, display
from PIL import Image as PILImage, ImageDraw
from pyproj import Geod
from rasterio.features import rasterize
from tqdm.auto import tqdm

REPOSITORY_ROOT = Path(os.environ.get(
    "SSD_RS_REPOSITORY_ROOT",
    next((str(p) for p in (Path.cwd(), *Path.cwd().parents)
          if (p / "pyproject.toml").exists()), str(Path.cwd())),
)).expanduser().resolve()
DATASET_REPOSITORY = "angusmcb/hot-z17-projects"
BUCKET_ID = "angusmcb/ssd_rs"
TILE_PIXELS = 256
SUPERSAMPLE = 4  # Same presence rasterization convention as the teacher trainer.
KEY = ["source_id", "release_id", "zoom", "tile_x", "tile_y"]
SPLITS = ["train", "validation", "test"]
GROUPS = ["Tiles >128px buildings", "Tiles 1–128px buildings",
          "Hard empty tiles", "Other empty tiles"]
on_hpc = bool(os.environ.get("SLURM_JOB_ID"))
bulk_root = Path.home() / "scratch/ssd_rs" if on_hpc else REPOSITORY_ROOT
CACHE_ROOT = Path(os.environ.get("SSD_RS_CACHE_DIR", bulk_root / "cache")).expanduser()
DATA_ROOT = Path(os.environ.get("SSD_RS_DATA_DIR", bulk_root / "data")).expanduser()
REPORT_ROOT = Path(os.environ.get(
    "SSD_RS_TEACHER_REPORT_DIR",
    (Path.home() if on_hpc else REPOSITORY_ROOT) / "reports/teacher-dataset",
)).expanduser()
INPUT_ROOT = DATA_ROOT / "sources/teacher-analysis"
for directory in (CACHE_ROOT, INPUT_ROOT, REPORT_ROOT):
    directory.mkdir(parents=True, exist_ok=True)
print(f"Downloads/cache: {CACHE_ROOT}\nInputs: {INPUT_ROOT}\nReports: {REPORT_ROOT}")

# %% [markdown]
# ## Inspect the Hub revision and size, then sync
#
# The first cell lists sizes without downloading imagery. The next cell loads
# the dataset at that exact commit using Hugging Face's incremental cache.
# Rerunning these cells refreshes it. Allow space for both compressed Parquet
# downloads and decoded Arrow storage. Geometry analysis does not decode RGB.

# %%
api = hub.HfApi()
info = api.dataset_info(DATASET_REPOSITORY, files_metadata=True)
dataset_revision = info.sha
files = pd.DataFrame([{"file": f.rfilename, "bytes": f.size or 0} for f in info.siblings])
display(files)
print(f"Revision: {dataset_revision}; repository files: {files.bytes.sum() / 2**30:.2f} GiB")

# %%
records = load_dataset(DATASET_REPOSITORY, revision=dataset_revision,
                       cache_dir=str(CACHE_ROOT / "teacher-dataset"))
records = records.cast_column("image", HFImage(decode=False))
published = pd.concat([
    dataset.remove_columns("image").to_pandas().assign(
        split=split, dataset_index=np.arange(len(dataset)),
    ) for split, dataset in records.items()
], ignore_index=True)
assert not published.duplicated(KEY).any(), "Duplicate source/release/tile identities"
assert published.zoom.eq(17).all(), "Expected native z17 tiles"
print(records)

# %% [markdown]
# ## Read project geometry
#
# Use the current generated areas and configuration for project sizes.
# Published tiles are counted exactly as downloaded; no additional exclusions
# are applied here. Project configuration may be newer than the Hub dataset,
# so the area summary and published tile summary have separate scopes.

# %%
AREA_PATH = INPUT_ROOT / "generated_teacher_areas.gpkg"
CONFIG_PATH = INPUT_ROOT / "projects_to_include.csv"
hub.download_bucket_files(BUCKET_ID,
    [("hot-osm-analysis/generated_teacher_areas.gpkg", AREA_PATH),
     ("config/projects_to_include.csv", CONFIG_PATH)], raise_on_missing_files=True)
projects = gpd.read_file(AREA_PATH, layer="projects")
assert projects.crs is not None and projects.crs.to_epsg() == 4326
projects["hot_project_id"] = pd.to_numeric(projects.hot_project_id, errors="coerce").astype("Int64")
project_config = pd.read_csv(CONFIG_PATH, keep_default_na=False)
assert not project_config.source_id.duplicated().any()
configuration_splits = project_config.set_index("source_id").split
assert set(projects.source_id) == set(configuration_splits.index), "Project areas/config differ; refresh generated_teacher_areas.gpkg"
projects["area_snapshot_split"] = projects.split
projects["split"] = projects.source_id.map(configuration_splits)
area_origin = "Current Hugging Face bucket project areas and configuration"
tiles = published.copy()
tiles["hard_source"] = tiles.is_hard_negative

# %% [markdown]
# ## Project sizes and all intersecting native tiles
#
# Areas use geodesic square kilometres (not Web Mercator area). Show both the
# sum of project areas and the dissolved union, since overlapping projects must
# not inflate the reported ground area. Hidden HOT projects with null numeric
# IDs still count as selected areas via `source_id`; hard sources are shown
# separately. Do not assume that the configuration contains exactly 33 projects.
# Geometric tile intersections count positive-area overlaps with the original
# AoI, regardless of imagery availability, raster coverage or split protection.
# A source/release/tile observation and a unique spatial tile are different totals.

# %%
geod = Geod(ellps="WGS84")
projects["area_km2"] = [abs(geod.geometry_area_perimeter(shapely.orient_polygons(g))[0]) / 1e6
                         for g in projects.geometry]
projects["report_excluded"] = projects.split.eq("exclude")
selected_projects = projects.loc[projects.split.ne("hard")].copy()
remaining_projects = selected_projects.loc[~selected_projects.report_excluded].copy()
project_table = projects.drop(columns="geometry")
display(project_table)
print(f"Selected non-hard areas: {len(selected_projects)}; remaining: {len(remaining_projects)}")
print(f"Remaining area range: {remaining_projects.area_km2.min():.3f}–{remaining_projects.area_km2.max():.3f} km²")
print(f"Sum: {remaining_projects.area_km2.sum():.3f} km²; union: "
      f"{abs(geod.geometry_area_perimeter(shapely.orient_polygons(remaining_projects.geometry.union_all()))[0]) / 1e6:.3f} km²")

# %%
world_half = 20_037_508.342789244
span = 2 * world_half / 2**17
intersection_rows = []
for project in tqdm(projects.loc[~projects.report_excluded].to_crs(3857).itertuples(),
                    desc="Original AoI tile intersections"):
    west, south, east, north = project.geometry.bounds
    xs = np.arange(max(0, math.floor((west + world_half) / span)),
                   min(2**17 - 1, math.floor((east + world_half) / span)) + 1)
    ys = np.arange(max(0, math.floor((world_half - north) / span)),
                   min(2**17 - 1, math.floor((world_half - south) / span)) + 1)
    # One grid row at a time keeps memory bounded for large project envelopes.
    for y in ys:
        left = -world_half + xs * span
        top = world_half - y * span
        boxes = shapely.box(left, top - span, left + span, top)
        overlaps = shapely.intersection(boxes, project.geometry)
        for x in xs[shapely.area(overlaps) > 0]:
            intersection_rows.append((project.source_id, project.esri_release_id, 17, int(x), int(y)))
intersections = pd.DataFrame(intersection_rows, columns=KEY)
ordinary_intersections = intersections.loc[intersections.source_id.isin(remaining_projects.source_id)]
print(f"Remaining non-hard AoIs: {len(ordinary_intersections):,} source/release/tile intersections; "
      f"{len(ordinary_intersections[['zoom', 'tile_x', 'tile_y']].drop_duplicates()):,} unique spatial tiles")

# %% [markdown]
# ## Rasterize native building presence and count labels
#
# Pixels mean the **union** of buildings within valid supervision at 256×256,
# using the trainer's 4× supersampling, max pooling and tiny-polygon centroid
# fallback. They are not summed polygon areas. Fractional buildings are the
# stored area fractions; also report unique OSM IDs to avoid tile-edge double
# counting. Unique IDs across different dated snapshots describe identities,
# not a simultaneous census. Only positive-area intersections enter ID totals.

# %%
def masks(row):
    valid_geometry = shapely.from_wkt(row.valid_polygon_wkt)
    valid = rasterize([(valid_geometry, 1)], out_shape=(TILE_PIXELS, TILE_PIXELS),
                      transform=Affine.scale(1 / TILE_PIXELS), dtype="uint8")
    presence = np.zeros_like(valid)
    supervised_ids = []
    for polygon, osm_id in zip(shapely.from_wkt(row.building_polygons_wkt), row.building_osm_ids):
        if polygon.is_empty or polygon.area <= 0:
            continue
        if polygon.intersection(valid_geometry).area > 0:
            supervised_ids.append(int(osm_id))
        high_pixels = TILE_PIXELS * SUPERSAMPLE
        x0, y0, x1, y1 = polygon.bounds
        left = max(0, math.floor(x0 * TILE_PIXELS))
        top = max(0, math.floor(y0 * TILE_PIXELS))
        right = min(TILE_PIXELS, math.ceil(x1 * TILE_PIXELS))
        bottom = min(TILE_PIXELS, math.ceil(y1 * TILE_PIXELS))
        if right <= left or bottom <= top:
            continue
        high_mask = rasterize([(polygon, 1)],
            out_shape=((bottom - top) * SUPERSAMPLE, (right - left) * SUPERSAMPLE),
            transform=Affine.scale(1 / high_pixels) * Affine.translation(left * SUPERSAMPLE, top * SUPERSAMPLE),
            dtype="uint8")
        window_valid = valid[top:bottom, left:right]
        high_mask *= window_valid.repeat(SUPERSAMPLE, 0).repeat(SUPERSAMPLE, 1)
        if high_mask.any():
            presence[top:bottom, left:right] |= high_mask.reshape(
                bottom - top, SUPERSAMPLE, right - left, SUPERSAMPLE).max(axis=(1, 3))
        else:
            column, line = math.floor(polygon.centroid.x * TILE_PIXELS), math.floor(polygon.centroid.y * TILE_PIXELS)
            if 0 <= column < TILE_PIXELS and 0 <= line < TILE_PIXELS and valid[line, column]:
                presence[line, column] = 1
    return valid, presence, supervised_ids

statistics = []
for row in tqdm(tiles.itertuples(index=False), total=len(tiles), desc="Building presence"):
    valid, presence, ids = masks(row)
    statistics.append((int(valid.sum()), int(presence.sum()), ids))
tiles[["valid_pixels", "building_pixels", "supervised_osm_ids"]] = pd.DataFrame(statistics, index=tiles.index)
tiles["category"] = np.select([
    tiles.building_pixels.gt(128), tiles.building_pixels.between(1, 128),
    tiles.building_pixels.eq(0) & tiles.hard_source,
], GROUPS[:3], default=GROUPS[3])

# %% [markdown]
# ## Accepted tile tables
#
# These are the records in the published dataset at the displayed revision.
# The empty hard stratum uses its stored `is_hard_negative` flag. Exclusion
# counts cannot be inferred from this already filtered dataset.

# %%
accepted = tiles.copy()


def split_table(frame, column):
    table = pd.crosstab(frame[column], frame.split).reindex(columns=SPLITS, fill_value=0)
    table["Total"] = table.sum(axis=1)
    table.loc["Total"] = table.sum()
    return table

accepted_tiles = split_table(accepted, "category").reindex(GROUPS + ["Total"], fill_value=0)
display(accepted_tiles)

# %%
building_rows = []
for split in [*SPLITS, "Total"]:
    subset = accepted if split == "Total" else accepted.loc[accepted.split.eq(split)]
    ids = {value for values in subset.supervised_osm_ids for value in values}
    building_rows.append({"Split": split,
        "Fractional buildings": subset.building_count.sum(),
        "Unique OSM building IDs": len(ids),
        "Tile-building intersections": sum(map(len, subset.supervised_osm_ids)),
        "Building presence pixels": int(subset.building_pixels.sum())})
building_table = pd.DataFrame(building_rows).set_index("Split")
display(building_table)
per_project = accepted.groupby("source_id").agg(
    accepted_tiles=("source_id", "size"), fractional_buildings=("building_count", "sum"),
    building_pixels=("building_pixels", "sum"), mean_masked_fraction=("masked_fraction", "mean"))
per_project = project_table.merge(per_project, on="source_id", how="left")
display(per_project)

# %% [markdown]
# ## Export accepted dataset tables and report text
#
# CSV files preserve unrounded totals. Exclusion statistics are deliberately
# outside this report. The viewer's saved examples also remain independent of
# which tiles survived dataset publication.

# %%
def markdown_table(frame):
    # No optional tabulate dependency needed.
    values = frame.reset_index().astype("string").fillna("Unavailable")
    lines = ["| " + " | ".join(values.columns) + " |",
             "| " + " | ".join(["---"] * len(values.columns)) + " |"]
    lines += ["| " + " | ".join(str(v).replace("|", "\\|").replace("\n", " ") for v in row) + " |"
              for row in values.itertuples(index=False, name=None)]
    return "\n".join(lines)


exports = {"projects": project_table, "accepted_tiles": accepted_tiles,
           "building_totals": building_table, "per_project": per_project}
for name, table in exports.items():
    table.to_csv(REPORT_ROOT / f"{name}.csv", index=True)
tiles.drop(columns=["building_polygons_wkt", "building_osm_ids", "supervised_osm_ids"]).to_parquet(
    REPORT_ROOT / "tile_statistics.parquet", index=False)
report_text = f"""# Teacher Dataset

Published dataset: `{DATASET_REPOSITORY}` at `{dataset_revision}`.
Project geometry: {area_origin}. Configuration: `{CONFIG_PATH}`.
Exclusion statistics are calculated separately, not inferred from accepted records.

The current configuration has {len(selected_projects)} non-hard project areas,
with {len(remaining_projects)} marked for inclusion. Their area range is
{remaining_projects.area_km2.min():.3f}–{remaining_projects.area_km2.max():.3f} km²,
with summed area {remaining_projects.area_km2.sum():.3f} km² and union area
{abs(geod.geometry_area_perimeter(shapely.orient_polygons(remaining_projects.geometry.union_all()))[0]) / 1e6:.3f} km².
They intersect {len(ordinary_intersections):,} source/release/native-tile observations
({len(ordinary_intersections[['zoom', 'tile_x', 'tile_y']].drop_duplicates()):,} unique spatial tiles).
These geometric counts precede imagery availability and dataset filtering.
Hard sources are additional areas, shown separately in projects.csv.

## Accepted tiles as published

{markdown_table(accepted_tiles)}

## Buildings

{markdown_table(building_table.round(3))}

Fractional counts sum area fractions under valid masks. Unique OSM IDs deduplicate tile-edge
intersections; Total unique IDs need not equal the sum of split counts. Different OSM dates
are not a simultaneous census. Pixel strata use 4× supersampling and valid masking.
"""
(REPORT_ROOT / "teacher_dataset.md").write_text(report_text)
display(Markdown(report_text))


# %% [markdown]
#

# %% [markdown]
# ## Source GeoPackage viewer
#
# These cells need only Imports and configuration. They use source GeoPackages
# rather than the filtered Arrow dataset. Review flags annotate the tiles; they
# never remove them. Manual tile filtering includes decisions within excluded
# projects too. Order by native tile coordinates or source building count
# (most/fewest first); counts include every source polygon intersecting the tile.
# Missing building layers sort last. Original OSM footprints may differ from the aligned labels
# used in the accepted dataset. A missing dated building layer is reported, not
# treated as an empty label set.

# %%
AREA_PATH = INPUT_ROOT / "generated_teacher_areas.gpkg"
IMAGERY_PATH = INPUT_ROOT / "esri_wayback_imagery.gpkg"
BUILDINGS_PATH = INPUT_ROOT / "osm_buildings.gpkg"
CONFIG_PATH = INPUT_ROOT / "projects_to_include.csv"
EXCLUSIONS_PATH = INPUT_ROOT / "hot_project_tile_exclusions.csv"
# Inspect bytes first; the GeoPackages can be reused across HPC allocations.
source_sizes = pd.DataFrame([
    {"file": entry.path, "bytes": entry.size}
    for entry in hub.list_bucket_tree(BUCKET_ID, prefix="hot-osm-analysis", recursive=True)
    if entry.path in {f"hot-osm-analysis/{p.name}" for p in (AREA_PATH, IMAGERY_PATH, BUILDINGS_PATH)}
])
display(source_sizes)
print(f"Source GeoPackages: {source_sizes.bytes.sum() / 2**30:.2f} GiB")

# %%
hub.download_bucket_files(BUCKET_ID,
    [(f"hot-osm-analysis/{p.name}", p) for p in (AREA_PATH, IMAGERY_PATH, BUILDINGS_PATH)]
    + [("config/projects_to_include.csv", CONFIG_PATH),
       ("config/hot_project_tile_exclusions.csv", EXCLUSIONS_PATH)],
    raise_on_missing_files=True)
viewer_projects = gpd.read_file(AREA_PATH, layer="projects")
assert viewer_projects.crs is not None and viewer_projects.crs.to_epsg() == 4326
viewer_config = pd.read_csv(CONFIG_PATH, keep_default_na=False).set_index("source_id")
viewer_projects["configured_split"] = viewer_projects.source_id.map(viewer_config.split)
assert viewer_projects.configured_split.notna().all(), "Project missing from current config"
viewer_projects = viewer_projects.to_crs(3857).set_index("source_id", drop=False)
viewer_exclusions = pd.read_csv(EXCLUSIONS_PATH, keep_default_na=False)
assert not viewer_exclusions.duplicated(KEY).any()
building_layers = set(gpd.list_layers(BUILDINGS_PATH).name)

# %%
def quote_identifier(value):
    return '"' + str(value).replace('"', '""') + '"'


imagery = sqlite3.connect(f"file:{IMAGERY_PATH.resolve()}?mode=ro", uri=True)
imagery.row_factory = sqlite3.Row
available_layers = {row[0] for row in imagery.execute(
    "SELECT table_name FROM gpkg_contents WHERE data_type='tiles' AND srs_id=3857")}
tile_metadata = {
    (row["table_name"], row["row_id_value"]): json.loads(row["metadata"])
    for row in imagery.execute(
        "SELECT r.table_name,r.row_id_value,m.metadata FROM gpkg_metadata_reference r "
        "JOIN gpkg_metadata m ON m.id=r.md_file_id "
        "WHERE r.reference_scope='row' AND m.mime_type='application/json'")
}
viewer_rows = []
for project in tqdm(viewer_projects.itertuples(index=False), total=len(viewer_projects), desc="Viewer source tiles"):
    release = project.esri_release_id
    if release not in available_layers:
        print(f"{project.source_id}: source imagery has no layer {release}")
        continue
    matrix = imagery.execute(
        "SELECT t.tile_width,t.tile_height,t.pixel_x_size,t.pixel_y_size,s.min_x,s.max_y "
        "FROM gpkg_tile_matrix t JOIN gpkg_tile_matrix_set s USING(table_name) "
        "WHERE t.table_name=? AND t.zoom_level=17", (release,),
    ).fetchone()
    if matrix is None:
        print(f"{project.source_id}: no native z17 imagery")
        continue
    assert (matrix["tile_width"], matrix["tile_height"]) == (256, 256)
    tile_width = matrix["pixel_x_size"] * TILE_PIXELS
    tile_height = matrix["pixel_y_size"] * TILE_PIXELS
    index = pd.read_sql_query(
        f"SELECT id,tile_column,tile_row FROM {quote_identifier(release)} WHERE zoom_level=17", imagery)
    west = matrix["min_x"] + index.tile_column.to_numpy() * tile_width
    north = matrix["max_y"] - index.tile_row.to_numpy() * tile_height
    boxes = shapely.box(west, north - tile_height, west + tile_width, north)
    positions = np.flatnonzero(shapely.intersects(boxes, project.geometry))
    positions = positions[shapely.area(shapely.intersection(boxes[positions], project.geometry)) > 0]
    # Read only geometries once per project; count intersections without decoding imagery.
    if project.source_id in building_layers:
        source_buildings = gpd.read_file(BUILDINGS_PATH, layer=project.source_id, columns=["geometry"])
        assert source_buildings.crs is not None and source_buildings.crs.to_epsg() == 4326
        source_buildings = source_buildings.to_crs(3857)
        matches = source_buildings.sindex.query(boxes[positions], predicate="intersects")
        building_counts = np.bincount(matches[0], minlength=len(positions))
    elif pd.notna(project.osm_snapshot_at) and str(project.osm_snapshot_at).strip():
        building_counts = np.full(len(positions), np.nan)
        print(f"{project.source_id}: missing dated building layer; counts unavailable")
    else:
        building_counts = np.zeros(len(positions), dtype=int)
    for position, building_count in zip(positions, building_counts):
        entry = index.iloc[position]
        metadata = tile_metadata.get((release, int(entry.id)), {})
        viewer_rows.append({"source_id": project.source_id, "release_id": release,
            "zoom": 17, "tile_x": int(entry.tile_column), "tile_y": int(entry.tile_row),
            "image_row_id": int(entry.id), "configured_split": project.configured_split,
            "source_building_count": building_count,
            "capture_date": metadata.get("capture_date"), "osm_snapshot_at": project.osm_snapshot_at,
            "west": west[position], "north": north[position], "width": tile_width, "height": tile_height})
viewer_tiles = pd.DataFrame(viewer_rows)
if viewer_tiles.empty:
    raise ValueError("No source z17 tiles intersect the project areas")
viewer_tiles = viewer_tiles.merge(viewer_exclusions[KEY + ["reason"]], on=KEY, how="left", validate="one_to_one")
print(f"{len(viewer_tiles):,} source/project tile observations available to browse (no exclusion filters applied).")

# %% [markdown]
# ## Load the builder's applied alignment for the viewer
#
# Run after the source-tile indexing cell. This reads only label/shift columns
# into Arrow, using the normal Hugging Face cache. Parquet downloads can still
# contain imagery bytes; the full dataset size is shown earlier in this notebook.
# These are the exact published aligned polygons, not a newly estimated shift.
# Excluded/unpublished tiles remain browsable with original labels, but have
# unknown alignment and sort last in alignment order. To use the viewer alone,
# run this cell too; accepted-dataset statistics are not required.

# %%
alignment_revision = hub.HfApi().dataset_info(DATASET_REPOSITORY).sha
alignment_columns = KEY + ["label_shift_east_pixels", "label_shift_north_pixels",
                           "valid_polygon_wkt", "building_polygons_wkt"]
alignment_records = load_dataset(DATASET_REPOSITORY, revision=alignment_revision,
    columns=alignment_columns, cache_dir=str(CACHE_ROOT / "teacher-dataset"))
viewer_alignment = pd.concat([split.to_pandas() for split in alignment_records.values()], ignore_index=True)
assert not viewer_alignment.duplicated(KEY).any()
viewer_alignment = viewer_alignment.rename(columns={
    "valid_polygon_wkt": "aligned_valid_polygon_wkt",
    "building_polygons_wkt": "aligned_building_polygons_wkt",
})
# Replace the alignment columns on rerun, preserving the source tile inventory.
viewer_tiles = viewer_tiles.drop(columns=[column for column in viewer_alignment if column not in KEY],
                                 errors="ignore").merge(viewer_alignment, on=KEY, how="left", validate="one_to_one")
viewer_tiles["alignment_pixels"] = np.hypot(viewer_tiles.label_shift_east_pixels,
                                          viewer_tiles.label_shift_north_pixels)
print(f"Applied alignment at {alignment_revision}: {viewer_tiles.alignment_pixels.notna().sum():,} "
      f"of {len(viewer_tiles):,} source tiles; unpublished tiles have no stored alignment.")


# %%
# Derive display annotations here so this cell also works with an already loaded tile table.
viewer_tiles["review_flag"] = np.select([
    viewer_tiles.configured_split.eq("exclude") & viewer_tiles.reason.notna(),
    viewer_tiles.configured_split.eq("exclude"), viewer_tiles.reason.notna(),
], ["Project excluded + manual tile exclusion", "Project excluded", "Manual tile exclusion"], default="Unflagged")


def source_tile_images(row, aligned=False):
    payload = imagery.execute(f"SELECT tile_data FROM {quote_identifier(row.release_id)} WHERE id=?",
                              (int(row.image_row_id),)).fetchone()[0]
    with PILImage.open(io.BytesIO(payload)) as image:
        rgb = image.convert("RGB")
    assert rgb.size == (TILE_PIXELS, TILE_PIXELS), "Expected a native 256×256 image"
    tile_box = shapely.box(row.west, row.north - row.height, row.west + row.width, row.north)
    if aligned:
        if "aligned_valid_polygon_wkt" not in row.index or pd.isna(row.aligned_valid_polygon_wkt):
            raise ValueError("No published alignment for this tile; choose Original labels.")
        valid = shapely.from_wkt(row.aligned_valid_polygon_wkt)
        # Stored aligned polygons are tile-local, with positive y pointing down.
        polygons = [polygon.intersection(valid) for polygon in
                    shapely.from_wkt(row.aligned_building_polygons_wkt)]
        from shapely.affinity import affine_transform
        buildings = gpd.GeoDataFrame(geometry=[affine_transform(polygon,
            [row.width, 0, 0, -row.height, row.west, row.north]) for polygon in polygons], crs=3857)
    elif row.source_id not in building_layers:
        if pd.notna(row.osm_snapshot_at) and str(row.osm_snapshot_at).strip():
            raise ValueError(f"No building layer for dated project {row.source_id}")
        buildings = gpd.GeoDataFrame(geometry=[], crs=3857)
    else:
        bounds = gpd.GeoSeries([tile_box], crs=3857).to_crs(4326).total_bounds
        buildings = gpd.read_file(BUILDINGS_PATH, layer=row.source_id, bbox=tuple(bounds))
        assert buildings.crs is not None and buildings.crs.to_epsg() == 4326
        if not buildings.empty:
            assert pd.to_datetime(buildings.osm_snapshot_at, utc=True).eq(
                pd.to_datetime(row.osm_snapshot_at, utc=True)).all(), "OSM dates differ from project snapshot"
        buildings = buildings.to_crs(3857)
        buildings = buildings.loc[buildings.intersects(tile_box)]
    overlay = rgb.copy()
    draw = ImageDraw.Draw(overlay)
    for geometry in buildings.geometry:
        for polygon in shapely.get_parts(geometry):
            if polygon.geom_type == "Polygon":
                for ring in (polygon.exterior, *polygon.interiors):
                    xy = np.asarray(ring.coords)
                    pixels = np.column_stack(((xy[:, 0] - row.west) / row.width * TILE_PIXELS,
                                              (row.north - xy[:, 1]) / row.height * TILE_PIXELS))
                    draw.line([tuple(point) for point in pixels], fill="lime", width=1)
    if aligned:
        for polygon in shapely.get_parts(valid):
            if polygon.geom_type == "Polygon":
                for ring in (polygon.exterior, *polygon.interiors):
                    draw.line([tuple(point) for point in np.asarray(ring.coords) * TILE_PIXELS],
                              fill="yellow", width=1)
    return rgb, overlay, len(buildings)


def png_bytes(image):
    buffer = io.BytesIO()
    image.save(buffer, format="PNG")
    return buffer.getvalue()


source_widget = widgets.Dropdown(options=["All", *sorted(viewer_tiles.source_id.unique())], description="Project")
split_widget = widgets.Dropdown(options=["All", *sorted(viewer_tiles.configured_split.unique())], description="Config split")
flag_widget = widgets.Dropdown(options=["All", "Project excluded", "Manual tile exclusion", "Unflagged"], description="Review flag")
order_widget = widgets.Dropdown(
    options=["Tile order", "Most buildings first", "Fewest buildings first",
             "Largest alignment first", "Smallest alignment first"], description="Order")
labels_widget = widgets.Dropdown(options=["Original labels", "Aligned labels"], description="Labels")
reason_widget = widgets.Text(description="Reason contains")
position_widget = widgets.IntSlider(min=0, max=0, continuous_update=False, description="Position")
previous_button = widgets.Button(description="Previous")
next_button = widgets.Button(description="Next")
caption_widget = widgets.Textarea(description="Caption", placeholder="Describe the visible imagery or mapping issue")
save_rgb_button = widgets.Button(description="Save RGB tile")
save_overlay_button = widgets.Button(description="Save overlay tile")
viewer_output = widgets.Output()
rgb_output = widgets.Output()
overlay_output = widgets.Output()
save_output = widgets.Output()
viewer_indices = []
current_images = None


def show_tile(*_):
    global current_images
    current_images = None
    for output in (viewer_output, rgb_output, overlay_output):
        output.clear_output(wait=True)
    if not viewer_indices:
        # Clear image outputs immediately when a filter has no matches.
        rgb_output.clear_output(); overlay_output.clear_output()
        with viewer_output:
            print("No matching source tiles.")
        return
    row = viewer_tiles.loc[viewer_indices[position_widget.value]]
    with viewer_output:
        print(f"{position_widget.value + 1}/{len(viewer_indices)} · {row.source_id} · {row.release_id} · {row.tile_x}/{row.tile_y}")
        print(f"Config: {row.configured_split} · {row.review_flag} · capture {row.capture_date} · OSM {row.osm_snapshot_at}")
        print(f"Tile review reason: {row.reason if pd.notna(row.reason) else '(none recorded)'}")
        try:
            rgb, overlay, building_count = source_tile_images(row, aligned=labels_widget.value == "Aligned labels")
        except (ValueError, sqlite3.Error) as error:
            rgb_output.clear_output(); overlay_output.clear_output()
            print(error)
            return
        print(f"{building_count} building polygons · {labels_widget.value}")
        if "alignment_pixels" in row.index and pd.notna(row.alignment_pixels):
            print(f"Applied alignment: {row.alignment_pixels:.2f} px · "
                  f"east {row.label_shift_east_pixels:g}, north {row.label_shift_north_pixels:g} px")
        else:
            print("Applied alignment unavailable: tile absent from the published dataset.")
    current_images = (rgb, overlay)
    # Separate display outputs ensure each image can be copied on its own.
    with rgb_output:
        display(DisplayImage(data=png_bytes(rgb), width=256, height=256))
    with overlay_output:
        display(DisplayImage(data=png_bytes(overlay), width=256, height=256))


def refresh_tiles(*_):
    global viewer_indices
    subset = viewer_tiles
    for widget, column in [(source_widget, "source_id"), (split_widget, "configured_split")]:
        if widget.value != "All":
            subset = subset.loc[subset[column].eq(widget.value)]
    if flag_widget.value == "Project excluded":
        subset = subset.loc[subset.configured_split.eq("exclude")]
    elif flag_widget.value == "Manual tile exclusion":
        subset = subset.loc[subset.reason.notna()]
    elif flag_widget.value == "Unflagged":
        subset = subset.loc[subset.configured_split.ne("exclude") & subset.reason.isna()]
    if reason_widget.value:
        subset = subset.loc[subset.reason.fillna("").str.contains(reason_widget.value, case=False, regex=False)]
    tile_order = ["source_id", "release_id", "tile_y", "tile_x"]
    if order_widget.value == "Tile order":
        ordered = subset.sort_values(tile_order)
    else:
        alignment_order = order_widget.value in {"Largest alignment first", "Smallest alignment first"}
        count_column = "alignment_pixels" if alignment_order else "source_building_count"
        if count_column not in subset:
            with viewer_output:
                clear_output(wait=True)
                print("Run the source indexing and applied-alignment cells before using this order.")
            return
        ordered = subset.sort_values(
            [count_column, *tile_order],
            ascending=[order_widget.value in {"Fewest buildings first", "Smallest alignment first"},
                       True, True, True, True], na_position="last")
    viewer_indices = ordered.index.tolist()
    position_widget.max = max(0, len(viewer_indices) - 1)
    position_widget.value = 0
    show_tile()


def save_tile(kind):
    with save_output:
        clear_output(wait=True)
        if current_images is None:
            print("No displayed tile to save.")
            return
        row = viewer_tiles.loc[viewer_indices[position_widget.value]]
        directory = REPORT_ROOT / "examples"
        directory.mkdir(exist_ok=True)
        label_kind = "aligned_overlay" if kind == "overlay" and labels_widget.value == "Aligned labels" else kind
        stem = f"{row.source_id}_{row.release_id}_z{row.zoom}_{row.tile_x}_{row.tile_y}_{label_kind}"
        path = directory / f"{stem}.png"
        current_images[0 if kind == "rgb" else 1].save(path)
        label_note = labels_widget.value
        if kind == "overlay" and labels_widget.value == "Aligned labels":
            label_note += (f" at dataset revision {alignment_revision}; "
                           f"shift east/north {row.label_shift_east_pixels:g}/{row.label_shift_north_pixels:g} px")
        (directory / f"{stem}.md").write_text(
            f"![{kind}]({path.name})\n\n{caption_widget.value}\n\n"
            f"Source: {row.source_id}; {row.release_id}; z{row.zoom}/{row.tile_x}/{row.tile_y}. "
            f"Capture: {row.capture_date}; OSM: {row.osm_snapshot_at}. "
            f"Config: {row.configured_split}; review: {row.reason}. Labels: {label_note}.\n")
        print(f"Saved {path} (256×256 PNG) and caption.")

for widget in [source_widget, split_widget, flag_widget, order_widget, labels_widget, reason_widget]:
    widget.observe(refresh_tiles, names="value")
position_widget.observe(show_tile, names="value")
previous_button.on_click(lambda _: setattr(position_widget, "value", max(0, position_widget.value - 1)))
next_button.on_click(lambda _: setattr(position_widget, "value", min(position_widget.max, position_widget.value + 1)))
save_rgb_button.on_click(lambda _: save_tile("rgb"))
save_overlay_button.on_click(lambda _: save_tile("overlay"))
display(widgets.VBox([widgets.HBox([source_widget, split_widget, flag_widget]),
                      widgets.HBox([order_widget, labels_widget]), reason_widget,
                      widgets.HBox([previous_button, position_widget, next_button]), viewer_output]))
display(widgets.HTML("<b>RGB tile — 256×256</b>"))
display(rgb_output)
display(widgets.HTML("<b>Building overlay — 256×256</b>"))
display(overlay_output)
display(caption_widget, widgets.HBox([save_rgb_button, save_overlay_button]), save_output)
refresh_tiles()
