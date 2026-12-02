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
# # Generate configured high-resolution teacher areas
#
# Read `config/projects_to_include.csv` from the `angusmcb/ssd_rs` Hugging
# Face bucket and resolve one project geometry per configured source. Write
# `generated_teacher_areas.gpkg`, then download the relevant native Esri
# Wayback tiles into one multi-layer `esri_wayback_imagery.gpkg` and reconstruct
# the configured OSM-date building footprints into one indexed layer per dated
# project in `osm_buildings.gpkg`. Undated `hard` sources carry empty labels.
#
# Both files are uploaded below `hot-osm-analysis/` in the bucket. A short
# follow-on section retains the useful Esri capture-date coverage analysis.

# %%
from __future__ import annotations

import hashlib
import json
import os
import urllib.request
from pathlib import Path
import warnings


import geopandas as gpd
import huggingface_hub
import old_imagery
import osmium
import pandas as pd
import pyogrio
import shapely
from IPython.display import display

BUCKET_ID = os.environ.get("SSD_RS_HF_BUCKET", "angusmcb/ssd_rs")
PROJECTS_BUCKET_PATH = "config/projects_to_include.csv"
OSM_HISTORY_BUCKET_PATH = "osm-history/regional-building-history.osh.pbf"
OSM_HISTORY_MANIFEST_BUCKET_PATH = f"{OSM_HISTORY_BUCKET_PATH}.manifest.json"
BUCKET_PREFIX = "hot-osm-analysis"
AREA_BUCKET_PATH = f"{BUCKET_PREFIX}/generated_teacher_areas.gpkg"
IMAGERY_BUCKET_PATH = f"{BUCKET_PREFIX}/esri_wayback_imagery.gpkg"
BUILDINGS_BUCKET_PATH = f"{BUCKET_PREFIX}/osm_buildings.gpkg"
HOT_API_ROOT = "https://tasking-manager-tm4-production-api.hotosm.org/api/v2"
MAX_TILE_DOWNLOADS = 20_000_000


def find_repository_root() -> Path:
    current = Path.cwd().resolve()
    for candidate in (current, *current.parents):
        if (candidate / "pyproject.toml").is_file() and (candidate / "src/ssd_rs").is_dir():
            return candidate
    return current


REPOSITORY_ROOT = find_repository_root()
if os.environ.get("SLURM_JOB_ID"):
    node_local_base = Path(os.environ.get("SLURM_TMPDIR", os.environ.get("TMPDIR", "/scratch")))
    if node_local_base == Path("/scratch"):
        node_local_base /= os.environ.get("USER", "ssd-rs")
    default_work_root = node_local_base / f"ssd-rs-highres-project-analysis-{os.environ['SLURM_JOB_ID']}"
else:
    default_work_root = REPOSITORY_ROOT / "work/highres-hot-project-analysis"
WORK_ROOT = (
    Path(
        os.environ.get(
            "SSD_RS_PROJECT_ANALYSIS_ROOT",
            default_work_root,
        )
    )
    .expanduser()
    .resolve()
)
INPUT_ROOT = WORK_ROOT / "inputs"
# Reuse downloaded tiles across Slurm allocations; node-local work is temporary.
default_cache_root = (
    Path.home() / "scratch/ssd_rs/cache"
    if os.environ.get("SLURM_JOB_ID")
    else REPOSITORY_ROOT / "cache"
)
CACHE_ROOT = (
    Path(
        os.environ.get(
            "SSD_RS_CACHE_DIR",
            default_cache_root,
        )
    )
    .expanduser()
    .resolve()
)
OUTPUT_ROOT = (
    Path(
        os.environ.get(
            "SSD_RS_PROJECT_ANALYSIS_OUTPUT",
            WORK_ROOT / "outputs",
        )
    )
    .expanduser()
    .resolve()
)
AREA_OUTPUT_PATH = OUTPUT_ROOT / Path(AREA_BUCKET_PATH).name
IMAGERY_OUTPUT_PATH = OUTPUT_ROOT / Path(IMAGERY_BUCKET_PATH).name
BUILDINGS_OUTPUT_PATH = OUTPUT_ROOT / Path(BUILDINGS_BUCKET_PATH).name
OLD_IMAGERY_CACHE = CACHE_ROOT / "old-imagery"
REFRESH_HOT = os.environ.get("SSD_RS_REFRESH_HOT", "false").lower() == "true"

for directory in (INPUT_ROOT, CACHE_ROOT, OUTPUT_ROOT, OLD_IMAGERY_CACHE):
    directory.mkdir(parents=True, exist_ok=True)

print(f"Hugging Face bucket: {BUCKET_ID}")
print(f"Work directory: {WORK_ROOT}")
print(f"Cache directory: {CACHE_ROOT}")
print(f"Area output: {AREA_OUTPUT_PATH}")
print(f"Imagery output: {IMAGERY_OUTPUT_PATH}")
print(f"OSM building output: {BUILDINGS_OUTPUT_PATH}")

# %% [markdown]
# ## Download and validate the project configuration
#
# Set `HF_TOKEN` in the environment or run `hf auth login` before this notebook
# so it can read from and write to the private bucket.


# %%
def download_bucket_file(bucket_path: str) -> Path:
    destination = INPUT_ROOT / bucket_path
    destination.parent.mkdir(parents=True, exist_ok=True)
    huggingface_hub.download_bucket_files(
        BUCKET_ID,
        [(bucket_path, destination)],
        raise_on_missing_files=True,
    )
    return destination


projects_path = INPUT_ROOT / PROJECTS_BUCKET_PATH
projects_path.unlink(missing_ok=True)  # Fetch this small, mutable configuration anew.
projects_path = download_bucket_file(PROJECTS_BUCKET_PATH)
print(f"Downloaded {PROJECTS_BUCKET_PATH}: sha256={hashlib.sha256(projects_path.read_bytes()).hexdigest()}")
projects = pd.read_csv(projects_path, dtype=str, keep_default_na=False)

required_columns = {
    "source_id",
    "source_kind",
    "hot_project_id",
    "polygon_path",
    "osm_snapshot_at",
    "esri_release_id",
    "zoom",
    "country",
    "split",
    "estimated",
    "notes",
    "z18_strategy",
    "z18_capture_date",
}
missing_columns = required_columns - set(projects.columns)
if missing_columns:
    raise ValueError(f"projects file is missing columns: {sorted(missing_columns)}")
if projects.source_id.duplicated().any():
    raise ValueError("projects file contains duplicate source_id values")
if not set(projects.source_kind).issubset({"hot", "polygon"}):
    raise ValueError("source_kind must be 'hot' or 'polygon'")
projects["split"] = projects.split.str.strip().str.lower()
invalid_splits = ~projects.split.isin({"train", "validation", "test", "hard", "exclude"})
if invalid_splits.any():
    invalid = projects.loc[invalid_splits, ["source_id", "split"]]
    raise ValueError(
        "unsupported project splits: "
        + ", ".join(f"{row.source_id}={row.split!r}" for row in invalid.itertuples())
    )
projects["z18_strategy"] = projects.z18_strategy.str.strip().str.lower()

projects["hot_project_id"] = pd.to_numeric(
    projects.hot_project_id.replace("", pd.NA), errors="raise"
).astype("Int64")
snapshot_text = projects.osm_snapshot_at.str.strip()
snapshot_text = snapshot_text.mask(snapshot_text.str.lower().isin({"", "null"}), pd.NA)
projects["osm_snapshot_at"] = pd.to_datetime(
    snapshot_text, format="ISO8601", utc=True, errors="raise"
)
if projects.loc[projects.split.ne("hard") & projects.split.ne("exclude"), "osm_snapshot_at"].isna().any():
    raise ValueError("Only hard or excluded sources may omit osm_snapshot_at")
projects["zoom"] = pd.to_numeric(projects.zoom, errors="raise").astype(int)
projects["estimated"] = projects.estimated.str.lower().map({"true": True, "false": False})
if projects.estimated.isna().any():
    raise ValueError("estimated must contain only true or false")
projects["z18_configuration_ready"] = (
    projects.z18_strategy.isin({"esri-release", "google-nearest"})
    | (projects.z18_strategy.eq("google-fixed") & projects.z18_capture_date.ne(""))
)

polygon_paths = sorted(
    path for path in projects.loc[projects.source_kind.eq("polygon"), "polygon_path"] if path
)
for polygon_path in polygon_paths:
    download_bucket_file(f"config/{polygon_path}")

history_path = download_bucket_file(OSM_HISTORY_BUCKET_PATH)
history_manifest_path = download_bucket_file(OSM_HISTORY_MANIFEST_BUCKET_PATH)
history_manifest = json.loads(history_manifest_path.read_text(encoding="utf-8"))
history_valid_through = pd.Timestamp(history_manifest["history_valid_through"])
if projects.osm_snapshot_at.max() > history_valid_through:
    raise ValueError(
        f"latest configured OSM snapshot is after history coverage {history_valid_through}"
    )

configuration_summary = pd.Series(
    {
        "sources": len(projects),
        "HOT sources": projects.source_kind.eq("hot").sum(),
        "polygon sources": projects.source_kind.eq("polygon").sum(),
        "countries": projects.country.nunique(),
        "configured releases": projects.esri_release_id.nunique(),
        "estimated sources": projects.estimated.sum(),
        "z18 Esri-release sources": projects.z18_strategy.eq("esri-release").sum(),
        "z18 nearest-Google sources": projects.z18_strategy.eq("google-nearest").sum(),
        "z18 fixed-Google sources": projects.z18_strategy.eq("google-fixed").sum(),
        "z18 rows ready": projects.z18_configuration_ready.sum(),
        "z18 rows not configured": (~projects.z18_configuration_ready).sum(),
    },
    name="count",
)
display(configuration_summary.to_frame())
display(projects)

# %% [markdown]
# ## Resolve configured projects
#
# HOT sources use the project area of interest and polygon sources use the
# dissolved geometry of every feature in the configured GeoJSON. The projects
# become the GeoPackage rows underpinning the imagery download and the compact
# capture-date analysis below.

# %%
def hot_project_json(project_id: int) -> dict:
    cache_path = CACHE_ROOT / "hot-projects" / f"{project_id}.json"
    if cache_path.is_file() and not REFRESH_HOT:
        return json.loads(cache_path.read_text(encoding="utf-8"))

    request = urllib.request.Request(
        f"{HOT_API_ROOT}/projects/{project_id}/?as_file=false&abbreviated=false",
        headers={"Accept-Language": "en", "User-Agent": "ssd-rs-project-analysis"},
    )
    with urllib.request.urlopen(request, timeout=300) as response:
        result = json.load(response)
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    cache_path.write_text(json.dumps(result), encoding="utf-8")
    return result


def hot_project_geometry(detail: dict, source_id: str):
    area_of_interest = detail.get("areaOfInterest")
    if not area_of_interest:
        raise ValueError(f"{source_id} HOT project has no area of interest")
    geometry = shapely.geometry.shape(area_of_interest)
    if geometry.is_empty:
        raise ValueError(f"{source_id} HOT project geometry is empty")
    return geometry


def polygon_project_geometry(source) -> tuple:
    path = INPUT_ROOT / "config" / str(source.polygon_path)
    areas = gpd.read_file(path).to_crs(4326)
    geometry = areas.geometry.union_all()
    if geometry.is_empty:
        raise ValueError(f"{source.source_id} has empty configured geometry")
    return geometry, len(areas)


def resolve_configured_projects(source_rows: pd.DataFrame) -> gpd.GeoDataFrame:
    project_rows = []
    for source in source_rows.itertuples(index=False):
        if source.source_kind == "hot":
            detail = hot_project_json(int(source.hot_project_id))
            geometry = hot_project_geometry(detail, str(source.source_id))
            area_count = len(detail["tasks"]["features"])
            project_name = detail.get("projectInfo", {}).get("name")
        else:
            geometry, area_count = polygon_project_geometry(source)
            project_name = str(source.source_id)

        project_rows.append(
            {
                "source_id": str(source.source_id),
                "source_kind": str(source.source_kind),
                "hot_project_id": source.hot_project_id,
                "project_name": project_name or "",
                "country": str(source.country),
                "split": str(source.split),
                "osm_snapshot_at": source.osm_snapshot_at,
                "esri_release_id": str(source.esri_release_id),
                "zoom": int(source.zoom),
                "z18_strategy": str(source.z18_strategy),
                "z18_capture_date": str(source.z18_capture_date),
                "z18_configuration_ready": bool(source.z18_configuration_ready),
                "area_count": area_count,
                "geometry": geometry,
            }
        )
        print(f"{source.source_id}: one project geometry from {area_count:,} dissolved features")

    configured_projects = gpd.GeoDataFrame(project_rows, geometry="geometry", crs=4326)
    if configured_projects.geometry.isna().any() or configured_projects.geometry.is_empty.any():
        raise ValueError("configured projects contain empty geometry")
    return configured_projects


configured_projects = resolve_configured_projects(projects)
display(
    configured_projects.groupby(["country", "split"], dropna=False)
    .size()
    .rename("configured_projects")
    .to_frame()
)
display(configured_projects.drop(columns="geometry"))

# %% [markdown]
# ## Write and upload the GeoPackage
#
# The single EPSG:4326 layer is named `projects` with one row per configured
# source. Re-running this cell replaces the local file and uploads it below
# `hot-osm-analysis/`.

# %%
AREA_OUTPUT_PATH.unlink(missing_ok=True)
configured_projects.to_file(AREA_OUTPUT_PATH, layer="projects", driver="GPKG")

huggingface_hub.batch_bucket_files(
    BUCKET_ID,
    add=[(AREA_OUTPUT_PATH, AREA_BUCKET_PATH)],
)

print(f"Wrote {len(configured_projects):,} configured projects to {AREA_OUTPUT_PATH}")
print(f"Uploaded to hf://buckets/{BUCKET_ID}/{AREA_BUCKET_PATH}")

# %% [markdown]
# ## Reconstruct and upload dated OSM buildings
#
# This is the point-in-time OSM reconstruction used by
# `build_highres_hot_building_dataset_raw`. For each configured project, the
# latest visible versions of closed building ways and their nodes at
# `osm_snapshot_at` define the footprints. Every footprint that intersects the
# project is retained whole; geometries are not cropped to the project boundary.
# The output has one EPSG:4326 layer per `source_id`, with a GeoPackage RTree
# spatial index created by GDAL for each layer.

# %%
def polygonal(geometry):
    parts = [
        part
        for part in shapely.get_parts(shapely.make_valid(geometry))
        if part.geom_type in {"Polygon", "MultiPolygon"} and not part.is_empty
    ]
    return shapely.union_all(parts) if parts else shapely.Polygon()


def load_osm_history(history_file: Path):
    ways = {}
    needed_nodes = set()
    for way in osmium.FileProcessor(history_file, osmium.osm.osm_entity_bits.WAY):
        building = dict(way.tags).get("building", "").strip()
        references = tuple(int(node.ref) for node in way.nodes)
        if (
            way.visible
            and building.lower() != "no"
            and building
            and len(references) >= 4
            and references[0] == references[-1]
        ):
            state = references
            needed_nodes.update(references)
        else:
            state = None
        ways.setdefault(int(way.id), []).append((int(way.timestamp.timestamp()), state))
    ways = {
        osm_id: tuple(history)
        for osm_id, history in ways.items()
        if any(state is not None for _, state in history)
    }

    nodes = {}
    for node in osmium.FileProcessor(history_file, osmium.osm.osm_entity_bits.NODE):
        node_id = int(node.id)
        if node_id not in needed_nodes:
            continue
        if node.visible:
            state = (node.location.x / 10_000_000, node.location.y / 10_000_000)
        else:
            state = None
        nodes.setdefault(node_id, []).append((int(node.timestamp.timestamp()), state))
    nodes = {node_id: tuple(history) for node_id, history in nodes.items()}

    way_ids = []
    envelopes = []
    for osm_id, history in ways.items():
        node_ids = {
            node_id for _, references in history if references is not None for node_id in references
        }
        coordinates = [
            coordinate
            for node_id in node_ids
            for _, coordinate in nodes.get(node_id, [])
            if coordinate is not None
        ]
        if coordinates:
            longitudes, latitudes = zip(*coordinates)
            way_ids.append(osm_id)
            envelopes.append(
                shapely.box(min(longitudes), min(latitudes), max(longitudes), max(latitudes))
            )
    print(f"Loaded {len(ways):,} way and {len(nodes):,} node histories")
    return ways, nodes, way_ids, shapely.STRtree(envelopes)


def state_at(history, cutoff):
    for timestamp, state in reversed(history):
        if timestamp <= cutoff:
            return state
    return None


def buildings_at(history_index, area, at) -> gpd.GeoDataFrame:
    ways, nodes, way_ids, spatial_index = history_index
    cutoff = int(pd.Timestamp(at).timestamp())

    rows = []
    for position in spatial_index.query(area, predicate="intersects"):
        osm_id = way_ids[int(position)]
        references = state_at(ways[osm_id], cutoff)
        if references is None:
            continue
        coordinates = [state_at(nodes[node_id], cutoff) for node_id in references]
        if any(coordinate is None for coordinate in coordinates):
            continue
        geometry = polygonal(shapely.Polygon(coordinates))
        if not geometry.is_empty and geometry.intersects(area):
            rows.append({"osm_id": osm_id, "geometry": geometry})
    return gpd.GeoDataFrame(rows, columns=["osm_id", "geometry"], geometry="geometry", crs=4326)


osm_history = load_osm_history(history_path)
BUILDINGS_OUTPUT_PATH.unlink(missing_ok=True)
building_counts = []
for project in configured_projects.loc[configured_projects.osm_snapshot_at.notna()].sort_values("source_id").itertuples(index=False):
    snapshot_at = pd.Timestamp(project.osm_snapshot_at)
    buildings = buildings_at(osm_history, project.geometry, snapshot_at)
    buildings["source_id"] = str(project.source_id)
    buildings["osm_snapshot_at"] = snapshot_at.isoformat()
    pyogrio.write_dataframe(
        buildings,
        BUILDINGS_OUTPUT_PATH,
        layer=str(project.source_id),
        driver="GPKG",
        geometry_type="Unknown",
        use_arrow=True,
        layer_options={"SPATIAL_INDEX": "YES"},
    )
    building_counts.append(
        {
            "source_id": str(project.source_id),
            "osm_snapshot_at": snapshot_at,
            "buildings": len(buildings),
        }
    )
    print(f"{project.source_id}: {len(buildings):,} buildings at {snapshot_at.isoformat()}")

building_counts = pd.DataFrame(building_counts)
display(building_counts)

huggingface_hub.batch_bucket_files(
    BUCKET_ID,
    add=[(BUILDINGS_OUTPUT_PATH, BUILDINGS_BUCKET_PATH)],
)

print(f"Wrote {len(building_counts):,} indexed project layers to {BUILDINGS_OUTPUT_PATH}")
print(f"Uploaded to hf://buckets/{BUCKET_ID}/{BUILDINGS_BUCKET_PATH}")

# %% [markdown]
# ## Download one imagery layer per Esri Wayback release
#
# Each release is downloaded only over the configured projects that reference it.
# `old-imagery` selects intersecting native tiles and writes their unchanged
# payloads directly into one multi-layer GeoPackage. Append mode publishes each
# completed layer atomically without decoding or recompressing image tiles.

# %%
release_plan = []
for release_id, release_projects in configured_projects.groupby("esri_release_id", sort=True):
    zooms = sorted(release_projects.zoom.unique())
    if len(zooms) != 1:
        raise ValueError(f"{release_id} is configured at multiple zooms: {zooms}")
    release_plan.append(
        {
            "release_id": release_id,
            "zoom": int(zooms[0]),
            "project_count": len(release_projects),
            "geometry": release_projects.geometry.union_all(),
        }
    )

release_plan = gpd.GeoDataFrame(release_plan, geometry="geometry", crs=4326)
display(release_plan.drop(columns="geometry"))

if release_plan.empty:
    raise ValueError("no Esri Wayback releases were configured")

IMAGERY_OUTPUT_PATH.unlink(missing_ok=True)
for release in release_plan.itertuples(index=False):

    print(
        f"Downloading {release.release_id} at z{release.zoom} "
        f"for {release.project_count:,} configured projects"
    )
    old_imagery.download_geopackage(
        release.geometry,
        release.zoom,
        output=IMAGERY_OUTPUT_PATH,
        provider="esri",
        esri_wayback_release_id=release.release_id,
        table_name=release.release_id,
        cache_dir=OLD_IMAGERY_CACHE,
        max_tiles=MAX_TILE_DOWNLOADS,
        include_metadata=True,
        build_overviews=True,
        mode="append",
    )

# %% [markdown]
# ## Upload the imagery GeoPackage
#
# Upload the completed multi-layer file below `hot-osm-analysis/`.

# %%
huggingface_hub.batch_bucket_files(
    BUCKET_ID,
    add=[(IMAGERY_OUTPUT_PATH, IMAGERY_BUCKET_PATH)],
)

print(f"Wrote {len(release_plan):,} imagery layers to {IMAGERY_OUTPUT_PATH}")
print(f"Uploaded to hf://buckets/{BUCKET_ID}/{IMAGERY_BUCKET_PATH}")

# %% [markdown]
# ## Resolve actual Esri capture dates
#
# Each release is queried over the configured project geometry plus the same
# 40 m metadata pad used by the raw dataset builder. Footprints are then
# clipped back to the exact project geometry and measured in equal-area
# EPSG:6933. `dated_coverage_fraction` can be below 1 where Esri publishes no
# capture-footprint metadata. `conflicting_date_fraction` identifies overlap
# between footprints carrying different capture dates.

# %%
AREA_CRS = "EPSG:6933"
QUERY_PADDING_M = 40.0

release_catalogue = old_imagery.esri_wayback_releases(cache_dir=OLD_IMAGERY_CACHE).set_index(
    "release_id"
)
unknown_releases = set(projects.esri_release_id) - set(release_catalogue.index)
if unknown_releases:
    raise ValueError(f"unknown configured Wayback releases: {sorted(unknown_releases)}")


def padded_query_geometry(geometry) -> shapely.Geometry:
    area = gpd.GeoSeries([geometry], crs=4326)
    metric_crs = area.estimate_utm_crs() or AREA_CRS
    return area.to_crs(metric_crs).buffer(QUERY_PADDING_M).to_crs(4326).iloc[0]


def unit_fraction(value: float) -> float:
    return min(1.0, max(0.0, float(value)))


def project_release_footprints(project, zoom: int) -> gpd.GeoDataFrame:
    with warnings.catch_warnings():
        warnings.filterwarnings(
            "ignore",
            message=r"organizePolygons\(\) received an unexpected geometry\.",
            category=RuntimeWarning,
        )
        footprints = old_imagery.esri_mosaic_as_of(
            padded_query_geometry(project.geometry),
            int(zoom),
            str(project.esri_release_id),
            cache_dir=OLD_IMAGERY_CACHE,
        )
    footprints = footprints.copy()
    footprints["geometry"] = footprints.geometry.intersection(project.geometry)
    footprints = footprints.loc[~footprints.geometry.is_empty].copy()
    footprints["capture_date"] = pd.to_datetime(footprints.capture_date).dt.normalize()
    return footprints


def capture_statistics_for_project(project) -> tuple[dict, list[dict]]:
    release = release_catalogue.loc[project.esri_release_id]
    release_date = pd.Timestamp(release.release_date).normalize()
    footprints = project_release_footprints(project, int(project.zoom))

    project_metric = gpd.GeoSeries([project.geometry], crs=4326).to_crs(AREA_CRS).iloc[0]
    project_area_km2 = project_metric.area / 1_000_000
    capture_rows = []
    dated_geometries = []
    for capture_date, dated in footprints.groupby("capture_date", sort=True):
        dated_metric = dated.to_crs(AREA_CRS)
        dated_geometry = dated_metric.geometry.union_all()
        dated_geometries.append(dated_geometry)
        area_km2 = dated_geometry.area / 1_000_000
        capture_rows.append(
            {
                "source_id": project.source_id,
                "hot_project_id": project.hot_project_id,
                "project_name": project.project_name,
                "country": project.country,
                "split": project.split,
                "esri_release_id": project.esri_release_id,
                "release_date": release_date.date().isoformat(),
                "zoom": int(project.zoom),
                "capture_date": pd.Timestamp(capture_date).date().isoformat(),
                "capture_to_release_days": (release_date - pd.Timestamp(capture_date)).days,
                "area_km2": area_km2,
                "project_area_fraction": unit_fraction(area_km2 / project_area_km2),
                "source_providers": " | ".join(
                    sorted(dated.source_provider.dropna().astype(str).unique())
                ),
                "source_descriptions": " | ".join(
                    sorted(dated.source_description.dropna().astype(str).unique())
                ),
            }
        )

    known_geometry = shapely.union_all(dated_geometries)
    known_area_km2 = 0.0 if known_geometry.is_empty else known_geometry.area / 1_000_000
    summed_date_area_km2 = sum(row["area_km2"] for row in capture_rows)
    capture_dates = [row["capture_date"] for row in capture_rows]
    dominant = max(capture_rows, key=lambda row: row["area_km2"]) if capture_rows else None
    conflicting_date_fraction = max(0.0, (summed_date_area_km2 - known_area_km2) / project_area_km2)
    if conflicting_date_fraction < 1e-6:
        conflicting_date_fraction = 0.0
    project_row = {
        "source_id": project.source_id,
        "source_kind": project.source_kind,
        "hot_project_id": project.hot_project_id,
        "project_name": project.project_name,
        "country": project.country,
        "split": project.split,
        "area_count": int(project.area_count),
        "osm_snapshot_at": (
            pd.Timestamp(project.osm_snapshot_at).isoformat()
            if pd.notna(project.osm_snapshot_at) else None
        ),
        "esri_release_id": project.esri_release_id,
        "release_date": release_date.date().isoformat(),
        "zoom": int(project.zoom),
        "project_area_km2": project_area_km2,
        "capture_date_count": len(capture_dates),
        "capture_dates": " | ".join(capture_dates),
        "earliest_capture_date": min(capture_dates) if capture_dates else pd.NA,
        "latest_capture_date": max(capture_dates) if capture_dates else pd.NA,
        "dominant_capture_date": dominant["capture_date"] if dominant else pd.NA,
        "dominant_capture_fraction": (dominant["project_area_fraction"] if dominant else 0.0),
        "dated_coverage_fraction": unit_fraction(known_area_km2 / project_area_km2),
        "conflicting_date_fraction": conflicting_date_fraction,
    }
    return project_row, capture_rows


project_rows = []
capture_rows = []
for project in configured_projects.itertuples(index=False):
    project_row, project_captures = capture_statistics_for_project(project)
    project_rows.append(project_row)
    capture_rows.extend(project_captures)
    print(
        f"{project.source_id}: {project_row['capture_date_count']} capture date(s); "
        f"{project_row['dated_coverage_fraction']:.1%} dated coverage"
    )

project_statistics = pd.DataFrame(project_rows).sort_values("source_id").reset_index(drop=True)
capture_statistics = (
    pd.DataFrame(capture_rows).sort_values(["source_id", "capture_date"]).reset_index(drop=True)
)

# %% [markdown]
# ## Project-level answer: actual capture dates
#
# The `capture_dates` column is the compact answer for every configured
# project. The detailed table after it shows how much configured ground each date
# covers.

# %%
project_columns = [
    "source_id",
    "hot_project_id",
    "project_name",
    "country",
    "split",
    "esri_release_id",
    "release_date",
    "capture_date_count",
    "capture_dates",
    "dominant_capture_date",
    "dominant_capture_fraction",
    "dated_coverage_fraction",
    "conflicting_date_fraction",
]
display(
    project_statistics[project_columns].style.format(
        {
            "dominant_capture_fraction": "{:.1%}",
            "dated_coverage_fraction": "{:.1%}",
            "conflicting_date_fraction": "{:.2%}",
        }
    )
)

display(capture_statistics.style.format({"area_km2": "{:,.2f}", "project_area_fraction": "{:.1%}"}))
#
