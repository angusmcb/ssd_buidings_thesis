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
# # Download Open Buildings Temporal presence for student areas
#
# Read `sample_areas/selected_areas.gpkg` from the private Hugging Face bucket,
# request Open Buildings Temporal presence from Earth Engine at 1 m, and upload
# one raster GeoPackage as `open-buildings-temporal-student-data.gpkg`.
# Each selected year has two inspectable raster layers, one per native UTM zone.
# Presence is rounded to uint8 percentages (0–100), as in
# `infer_student_esri_geopackage_presence.ipynb`. A second alpha band marks
# pixels outside the selected 500 m areas. Zero presence within an area is valid.
#
# The source has 0.5 m stored pixels and about 4 m effective resolution. A
# direct 1 m request uses Earth Engine's precomputed mean pyramid; the notebook
# does no local interpolation, reduceResolution, or clip. GeoPackage PNG tiles
# are written sparsely on a 500 m aligned grid: one 500 × 500 PNG tile per
# selected area. Downloads are cached under persistent scratch, independently
# of the GeoPackage, so the raster can be rebuilt without Earth Engine reads.

# %%
from concurrent.futures import ThreadPoolExecutor
from io import BytesIO
from itertools import islice
from pathlib import Path
import math
import os
import sqlite3
import time

import ee
import geopandas as gpd
import google.auth
import huggingface_hub
import numpy as np
import pandas as pd
import rasterio
from PIL import Image
from rasterio.windows import Window
from requests.adapters import HTTPAdapter

# %% [markdown]
# ## Configuration
#
# Edit `YEARS` to select the years to download. For a 1–2-area network pilot,
# set `MAX_AREAS` and `UPLOAD_TO_HF=False`; the pilot uses a separate local file.
# The complete eight-year inventory is about 83,000 one-megabyte Earth Engine
# responses before PNG compression. Run with sufficient scratch space and time.
# On Baobab, the existing `$HOME/google-auth.json` service-account key is used
# through Google Application Default Credentials. Hugging Face uses its saved
# token or `HF_TOKEN`.

# %%
YEARS = [2016, 2019, 2023]
BUCKET_ID = "angusmcb/ssd_rs"
AREA_BUCKET_PATH = "sample_areas/eligible_areas.gpkg"
OUTPUT_BUCKET_PATH = "open-buildings/open-buildings-temporal-student-data.gpkg"
EE_PROJECT = "earthengine-experiment"
PIXEL_SIZE_M = 1
TILE_SIZE = 500
WORKERS = 32  # Below Earth Engine's default 40 concurrent-request limit.
MAX_AREAS = None  # Set to 1 or 2 for a network pilot.
UPLOAD_TO_HF = True

IS_SLURM = bool(os.environ.get("SLURM_JOB_ID"))
PROJECT_ROOT = next(
    (path for path in (Path.cwd(), *Path.cwd().parents) if (path / "pyproject.toml").is_file()),
    Path.cwd(),
)
default_data_root = Path.home() / "scratch/ssd_rs/data" if IS_SLURM else PROJECT_ROOT / "data"
DATA_ROOT = Path(os.environ.get("SSD_RS_DATA_DIR", default_data_root)).expanduser().resolve()
default_cache_root = (
    Path.home() / "scratch/ssd_rs/cache"
    if IS_SLURM or (Path.home() / "scratch/ssd_rs").is_dir()
    else PROJECT_ROOT / "cache"
)
CACHE_ROOT = Path(os.environ.get("SSD_RS_CACHE_DIR", default_cache_root)).expanduser().resolve()
TILE_CACHE_ROOT = CACHE_ROOT / "open-buildings-temporal-student-v1"
AREA_PATH = DATA_ROOT / "inventories/sample_areas/eligible_areas.gpkg"
LEGACY_OUTPUT_PATH = DATA_ROOT / "sources/student-dataset/open-buildings-temporal-student-data.gpkg"
OUTPUT_PATH = DATA_ROOT / "sources/student-dataset/open-buildings-temporal-student-data-all-areas-500m.gpkg"
if MAX_AREAS is not None:
    OUTPUT_PATH = OUTPUT_PATH.with_name("open-buildings-temporal-student-data-500m-pilot.gpkg")
AREA_PATH.parent.mkdir(parents=True, exist_ok=True)
OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)
TILE_CACHE_ROOT.mkdir(parents=True, exist_ok=True)

if len(YEARS) != len(set(YEARS)) or not YEARS:
    raise ValueError("YEARS must be a nonempty list without duplicates")
huggingface_hub.download_bucket_files(
    BUCKET_ID, [(AREA_BUCKET_PATH, AREA_PATH)], raise_on_missing_files=True,
)

# %% [markdown]
# ## Read the two native UTM area layers
#
# The 500 m square edges define each 500 × 500 request. Raster tables use a
# 500 m aligned origin so each area becomes exactly one 500 × 500 PNG tile.

# %%
parts = []
for zone in (35, 36):
    samples = gpd.read_file(AREA_PATH, layer=f"samples_utm{zone}n")
    if samples.crs.to_epsg() != 32600 + zone:
        raise ValueError(f"Unexpected CRS for UTM zone {zone}: {samples.crs}")
    part = samples[["area_id", "mgrs_tile"]].copy()
    part["zone"] = zone
    part[["minx", "miny", "maxx", "maxy"]] = samples.geometry.bounds.astype(int)
    parts.append(part)
areas = pd.concat(parts, ignore_index=True)
if MAX_AREAS is not None:
    areas = areas.head(MAX_AREAS).copy()
if not areas.area_id.is_unique:
    raise ValueError("Area IDs must be unique across UTM layers")
if not ((areas.maxx - areas.minx == 500) & (areas.maxy - areas.miny == 500)).all():
    raise ValueError("Expected selected 500 m squares")
if not (areas[["minx", "miny", "maxx", "maxy"]] % 500 == 0).all().all():
    raise ValueError("Selected area edges must align to the 500 m tile grid")
if areas.duplicated(["zone", "minx", "miny"]).any():
    raise ValueError("Two selected areas occupy the same 500 m tile")

grids = {}
for zone, zone_areas in areas.groupby("zone"):
    left = math.floor(zone_areas.minx.min() / TILE_SIZE) * TILE_SIZE
    top = math.ceil(zone_areas.maxy.max() / TILE_SIZE) * TILE_SIZE
    right = math.ceil(zone_areas.maxx.max() / TILE_SIZE) * TILE_SIZE
    bottom = math.floor(zone_areas.miny.min() / TILE_SIZE) * TILE_SIZE
    grids[zone] = {"left": left, "top": top, "width": right - left, "height": top - bottom}
print(f"{len(areas):,} areas; {len(areas) * len(YEARS):,} area-year requests")

# %% [markdown]
# ## Find the exact Earth Engine assets
#
# Discover Open Buildings Temporal IDs only once per UTM zone. Pixel requests
# then reference explicit image IDs and select only the presence band.

# %%
server_key = Path.home() / "google-auth.json"
if "GOOGLE_APPLICATION_CREDENTIALS" not in os.environ and server_key.is_file():
    os.environ["GOOGLE_APPLICATION_CREDENTIALS"] = str(server_key)
credentials, _ = google.auth.default(scopes=[
    "https://www.googleapis.com/auth/earthengine",
    "https://www.googleapis.com/auth/cloud-platform",
])
ee.Initialize(
    credentials=credentials,
    project=EE_PROJECT,
    opt_url="https://earthengine-highvolume.googleapis.com",
)
ee.data._get_state().requests_session.mount(
    "https://", HTTPAdapter(pool_connections=WORKERS + 8, pool_maxsize=WORKERS + 8)
)

collection_id = "GOOGLE/Research/open-buildings-temporal/v1"
zone_points = {35: ee.Geometry.Point(27, 7), 36: ee.Geometry.Point(33, 7)}
assets = {}
for zone in grids:
    indexes = (
        ee.ImageCollection(collection_id)
        .filterBounds(zone_points[zone])
        .aggregate_array("system:index")
        .getInfo()
    )
    assets[zone] = {int(index.split("_")[-3]): f"{collection_id}/{index}" for index in indexes}
for zone, zone_assets in assets.items():
    missing = set(YEARS) - set(zone_assets)
    if missing:
        raise ValueError(f"No Open Buildings Temporal asset for zone {zone}, years {sorted(missing)}")
print({zone: sorted(zone_assets) for zone, zone_assets in assets.items()})

# %% [markdown]
# ## Reuse completed tiles from the earlier 256 px GeoPackage
#
# Run this revision after the old notebook has stopped writing. Completed
# areas from its local GeoPackage are copied into the persistent tile cache;
# the old file is left untouched. The new 500 px GeoPackage has a separate
# local path, while the final bucket filename remains the requested one.

# %%
def cache_path(zone, asset_id, left, top):
    asset_name = asset_id.rsplit("/", 1)[-1]
    return TILE_CACHE_ROOT / f"utm{zone}n" / asset_name / f"{left}_{top}.png"


def save_cached_tile(path, tile):
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(".png.part")
    buffer = BytesIO()
    Image.fromarray(tile, mode="LA").save(buffer, format="PNG")
    payload = buffer.getvalue()
    temporary.write_bytes(payload)
    os.replace(temporary, path)
    return payload


if LEGACY_OUTPUT_PATH.is_file():
    migrated = 0
    with sqlite3.connect(LEGACY_OUTPUT_PATH) as legacy:
        has_progress = legacy.execute(
            "SELECT 1 FROM sqlite_master WHERE type='table' AND name='obt_completed_areas'"
        ).fetchone()
        if has_progress:
            for year in YEARS:
                for zone, zone_areas in areas.groupby("zone"):
                    table = f"presence_{year}_utm{zone}n"
                    has_layer = legacy.execute(
                        "SELECT 1 FROM gpkg_contents WHERE table_name=?", (table,)
                    ).fetchone()
                    if not has_layer:
                        continue
                    area_by_id = zone_areas.set_index("area_id")
                    completed = legacy.execute(
                        "SELECT area_id, source_asset FROM obt_completed_areas WHERE year=? AND zone=?",
                        (year, zone),
                    ).fetchall()
                    with rasterio.open(f"GPKG:{LEGACY_OUTPUT_PATH}:{table}") as raster:
                        for area_id, source_asset in completed:
                            if area_id not in area_by_id.index or source_asset != assets[zone][year]:
                                continue
                            area = area_by_id.loc[area_id]
                            path = cache_path(zone, source_asset, int(area.minx), int(area.maxy))
                            if path.is_file():
                                continue
                            column = int(area.minx - raster.transform.c)
                            row = int(raster.transform.f - area.maxy)
                            tile = np.moveaxis(
                                raster.read([1, 2], window=Window(column, row, 500, 500)), 0, -1
                            )
                            if not np.all(tile[..., 1] == 255):
                                raise RuntimeError(f"Incomplete old raster area: {table}/{area_id}")
                            save_cached_tile(path, tile)
                            migrated += 1
    print(f"Cached {migrated:,} completed areas from {LEGACY_OUTPUT_PATH}")

# %% [markdown]
# ## Create the sparse raster layers
#
# GeoPackage table names are `presence_<year>_utm<zone>n`. Their grid is 1 m
# EPSG:32635 or EPSG:32636. The `obt_completed_areas` table records finished
# area-years in the same SQLite transaction as their PNG tiles, allowing a
# rerun to resume safely after interruption.

# %%
expected_tables = {f"presence_{year}_utm{zone}n" for year in YEARS for zone in grids}
if OUTPUT_PATH.exists():
    with sqlite3.connect(OUTPUT_PATH) as connection:
        existing_tables = {
            row[0] for row in connection.execute(
                "SELECT table_name FROM gpkg_contents WHERE data_type = 'tiles'"
            )
        }
    if existing_tables - expected_tables:
        raise ValueError("Output contains other years; use a new output path for this year selection")

image_structure = (
    '<GDALMultiDomainMetadata><Metadata domain="IMAGE_STRUCTURE">'
    '<MDI key="BAND_COUNT">2</MDI><MDI key="TILE_FORMAT">PNG</MDI>'
    '</Metadata></GDALMultiDomainMetadata>'
)
base_zooms = {}
for year in YEARS:
    for zone, grid in grids.items():
        table = f"presence_{year}_utm{zone}n"
        if OUTPUT_PATH.exists():
            with sqlite3.connect(OUTPUT_PATH) as connection:
                exists = connection.execute(
                    "SELECT 1 FROM gpkg_contents WHERE table_name = ?", (table,)
                ).fetchone()
        else:
            exists = None
        if not exists:
            with rasterio.open(
                OUTPUT_PATH, "w", driver="GPKG", RASTER_TABLE=table,
                APPEND_SUBDATASET="YES" if OUTPUT_PATH.exists() else "NO",
                TILING_SCHEME="CUSTOM", TILE_FORMAT="PNG", BLOCKSIZE=TILE_SIZE,
                METADATA_TABLES="YES", width=grid["width"], height=grid["height"],
                count=2, dtype="uint8", crs=f"EPSG:326{zone}",
                transform=rasterio.transform.from_origin(
                    grid["left"], grid["top"], PIXEL_SIZE_M, PIXEL_SIZE_M,
                ),
            ):
                pass
            with sqlite3.connect(OUTPUT_PATH) as connection:
                metadata_id = connection.execute(
                    "INSERT INTO gpkg_metadata (md_scope, md_standard_uri, mime_type, metadata) "
                    "VALUES ('dataset', 'http://gdal.org', 'text/xml', ?)",
                    (image_structure,),
                ).lastrowid
                connection.execute(
                    "INSERT INTO gpkg_metadata_reference "
                    "(reference_scope, table_name, column_name, row_id_value, timestamp, md_file_id, md_parent_id) "
                    "VALUES ('table', ?, NULL, NULL, strftime('%Y-%m-%dT%H:%M:%fZ', 'now'), ?, NULL)",
                    (table, metadata_id),
                )
        with rasterio.open(f"GPKG:{OUTPUT_PATH}:{table}") as dataset:
            if (dataset.width, dataset.height, dataset.crs.to_epsg(), dataset.count) != (
                grid["width"], grid["height"], 32600 + zone, 2
            ) or dataset.transform != rasterio.transform.from_origin(
                grid["left"], grid["top"], PIXEL_SIZE_M, PIXEL_SIZE_M
            ):
                raise ValueError(f"{table} does not match the current area inventory")
        with sqlite3.connect(OUTPUT_PATH) as connection:
            zoom, tile_width, tile_height = connection.execute(
                "SELECT zoom_level, tile_width, tile_height FROM gpkg_tile_matrix "
                "WHERE table_name=? ORDER BY zoom_level DESC LIMIT 1", (table,)
            ).fetchone()
            if (tile_width, tile_height) != (TILE_SIZE, TILE_SIZE):
                raise ValueError(f"{table} is not tiled at {TILE_SIZE} × {TILE_SIZE} pixels")
            base_zooms[table] = zoom

with sqlite3.connect(OUTPUT_PATH) as connection:
    connection.execute(
        "CREATE TABLE IF NOT EXISTS obt_completed_areas ("
        "year INTEGER NOT NULL, zone INTEGER NOT NULL, area_id TEXT NOT NULL, "
        "source_asset TEXT NOT NULL, PRIMARY KEY (year, zone, area_id))"
    )

# %% [markdown]
# ## Download presence and fill the raster tiles
#
# Each Earth Engine response is 500 × 500 float pixels (roughly 1 MB), below
# the interactive response limit. Workers stay below the 40-request default
# concurrency quota. `getPixels` reads the existing asset directly, with only
# `building_presence` selected. Cached PNG tiles bypass Earth Engine entirely.
# Each selected area is inserted as one PNG tile and committed with its ID.

# %%
def fetch_presence(job):
    area_id, zone, minx, miny, maxx, maxy, asset_id = job
    path = cache_path(zone, asset_id, int(minx), int(maxy))
    if path.is_file():
        return area_id, zone, int(minx), int(maxy), asset_id, path.read_bytes(), 0.0
    request = {
        "assetId": asset_id,
        "fileFormat": "NUMPY_NDARRAY",
        "bandIds": ["building_presence"],
        "grid": {
            "dimensions": {"width": 500, "height": 500},
            "affineTransform": {
                "scaleX": PIXEL_SIZE_M, "shearX": 0, "translateX": int(minx),
                "shearY": 0, "scaleY": -PIXEL_SIZE_M, "translateY": int(maxy),
            },
            "crsCode": f"EPSG:326{zone}",
        },
        "workloadTag": "ssd-rs-student-obt",
    }
    started = time.perf_counter()
    pixels = ee.data.getPixels(request)["building_presence"]
    request_seconds = time.perf_counter() - started
    percent = np.rint(np.clip(pixels, 0, 1) * 100).astype(np.uint8)
    tile = np.empty((TILE_SIZE, TILE_SIZE, 2), dtype=np.uint8)
    tile[..., 0] = percent
    tile[..., 1] = 255
    payload = save_cached_tile(path, tile)
    return area_id, zone, int(minx), int(maxy), asset_id, payload, request_seconds


def write_area(connection, table, grid, zoom, left, top, payload):
    tile_column = (left - grid["left"]) // TILE_SIZE
    tile_row = (grid["top"] - top) // TILE_SIZE
    connection.execute(
        f'INSERT OR REPLACE INTO "{table}" '
        '(zoom_level, tile_column, tile_row, tile_data) VALUES (?, ?, ?, ?)',
        (zoom, tile_column, tile_row, sqlite3.Binary(payload)),
    )


with ThreadPoolExecutor(max_workers=WORKERS) as pool, sqlite3.connect(OUTPUT_PATH) as connection:
    for year in YEARS:
        for zone, grid in grids.items():
            table = f"presence_{year}_utm{zone}n"
            zone_areas = areas.loc[areas.zone == zone]
            done = {
                row[0] for row in connection.execute(
                    "SELECT area_id FROM obt_completed_areas WHERE year=? AND zone=?", (year, zone)
                )
            }
            pending = zone_areas.loc[~zone_areas.area_id.isin(done)]
            jobs = iter(
                (row.area_id, zone, row.minx, row.miny, row.maxx, row.maxy, assets[zone][year])
                for row in pending.itertuples(index=False)
            )
            completed = len(done)
            while batch := list(islice(jobs, WORKERS * 4)):
                started = time.perf_counter()
                network_times = []
                cache_hits = 0
                for area_id, result_zone, left, top, asset_id, payload, request_seconds in pool.map(fetch_presence, batch):
                    cache_hits += request_seconds == 0
                    if request_seconds:
                        network_times.append(request_seconds)
                    write_area(connection, table, grid, base_zooms[table], left, top, payload)
                    connection.execute(
                        "INSERT INTO obt_completed_areas (year, zone, area_id, source_asset) "
                        "VALUES (?, ?, ?, ?)",
                        (year, result_zone, area_id, asset_id),
                    )
                    completed += 1
                connection.commit()
                elapsed = time.perf_counter() - started
                timing = (
                    f" | EE {np.mean(network_times):.2f} s/request"
                    if network_times else ""
                )
                print(
                    f"{table}: {completed:,}/{len(zone_areas):,} | "
                    f"{len(batch) / elapsed:.1f} areas/s | "
                    f"{cache_hits} cached{timing}",
                    end="\r", flush=True,
                )
            print(f"{table}: {completed:,}/{len(zone_areas):,} complete")

# %% [markdown]
# ## Upload
#
# Upload the completed GeoPackage to the private bucket.
#

# %%
if MAX_AREAS is not None and UPLOAD_TO_HF:
    raise ValueError("A limited-area pilot must not replace the full bucket artifact")
if UPLOAD_TO_HF:
    huggingface_hub.batch_bucket_files(BUCKET_ID, add=[(OUTPUT_PATH, OUTPUT_BUCKET_PATH)])
    print(f"Uploaded hf://buckets/{BUCKET_ID}/{OUTPUT_BUCKET_PATH}")
