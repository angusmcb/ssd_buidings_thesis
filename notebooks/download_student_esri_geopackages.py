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
# # 2. Download Esri imagery and capture-date GeoPackages
#
# Run `select_student_dataset_areas.ipynb` first. This notebook reads its
# native-UTM GeoPackage, downloads the selected Esri releases, and writes
# one raster GeoPackage plus one capture-footprint GeoPackage per release.
# Areas receive a small WGS84 buffer, then one ring of native Esri tiles is
# added around the selected tiles. `old-imagery` handles downloading, caching,
# and raster writing.

# %%
import csv
import os
import re
import shutil
import socket
import sqlite3
import tempfile
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
from itertools import islice
from pathlib import Path

import geopandas as gpd
import huggingface_hub
import morecantile
import old_imagery
import shapely
from pyproj import Transformer
from shapely.geometry import MultiPoint, box


# %% [markdown]
# ## Configuration
# Set the Esri release IDs to download in `RELEASE_IDS`.
# For local-only work, set `UPLOAD_TO_HF = False`.
# Existing bucket GeoPackages are skipped by default. Set
# `REBUILD_EXISTING_DATA = True` to regenerate them and replace their bucket files
# only after each new file is complete. `MAX_TILE_DOWNLOADS` is the library tile guard.
# On Slurm, bulk GeoPackages and the response cache use persistent BeeGFS scratch
# under `$HOME/scratch/ssd_rs`, with `SSD_RS_DATA_DIR` and `SSD_RS_CACHE_DIR` overrides.
# Esri inputs stay on persistent storage. The independent Sentinel migration
# cell below stages one SQLite shard at a time on node-local disk.

# %%
RELEASE_IDS: list[str] = [
    "WB_2026_R05", #5
    "WB_2025_R10", #2
    "WB_2024_R01", #7
    "WB_2023_R07", #4
    "WB_2021_R14", #1
    "WB_2020_R04", #3
#    "WB_2019_R03",
    "WB_2018_R01", #6
#    "WB_2017_R05",
#    "WB_2014_R19",
#    "WB_2014_R01",
]
ESRI_ZOOM = 17  # 17 or 18
EDGE_BUFFER_DEGREES = 1e-4
MAX_TILE_DOWNLOADS = 20_000_000

UPLOAD_TO_HF = True
REBUILD_EXISTING_DATA = True  # Rebuild configured releases and replace their bucket files.
BUCKET_ID = "angusmcb/ssd_rs"
AREA_PREFIX = "sample_areas"
MGRS_CONFIG_BUCKET_PATH = "config/s2_tiles_of_interest.csv"
IMAGERY_PREFIX = "z17-imagery"
#IMAGERY_PREFIX = "z17-imagery"
FOOTPRINT_PREFIX = "z17-student-capture-footprints"
#FOOTPRINT_PREFIX = "z17-footprints"

IS_SLURM = bool(os.environ.get("SLURM_JOB_ID"))
PROJECT_ROOT = next(
    (p for p in (Path.cwd(), *Path.cwd().parents) if (p / "pyproject.toml").is_file()), Path.cwd()
)
default_data_root = Path.home() / "scratch/ssd_rs/data" if IS_SLURM else PROJECT_ROOT / "data"
DATA_ROOT = Path(os.environ.get("SSD_RS_DATA_DIR", default_data_root)).expanduser().resolve()
default_cache_root = Path.home() / "scratch/ssd_rs/cache" if IS_SLURM else PROJECT_ROOT / "cache"
CACHE_ROOT = Path(os.environ.get("SSD_RS_CACHE_DIR", default_cache_root)).expanduser().resolve()
OLD_IMAGERY_CACHE = CACHE_ROOT / "old-imagery"
AREA_PATH = DATA_ROOT / "inventories/sample_areas/selected_areas.gpkg"
OUTPUT_ROOT = DATA_ROOT / "sources/student-esri"
# Bulk raster files and the HTTP cache must not share the small node-local disk.
# old-imagery writes atomically beside the output; upload that completed file directly.



# %% [markdown]
# ## Read the area GeoPackage and add one tile ring
# The small buffer protects geometry edges. The tile ring supplies real imagery
# around every selected tile for inference; it is not a distance approximation.

# %%
for directory in (AREA_PATH.parent, OUTPUT_ROOT):
    directory.mkdir(parents=True, exist_ok=True)
huggingface_hub.download_bucket_files(
    BUCKET_ID,
    [(f"{AREA_PREFIX}/selected_areas.gpkg", AREA_PATH)],
    raise_on_missing_files=True,
)


# %%
TILE_MATRIX = morecantile.tms.get("WebMercatorQuad")


def add_tile_ring(areas):
    selected_tiles = set()
    for area in areas:
        for tile in TILE_MATRIX.tiles(*area.bounds, [ESRI_ZOOM]):
            if box(*TILE_MATRIX.bounds(tile)).intersects(area):
                selected_tiles.add((tile.x, tile.y))

    download_tiles = {
        (column + dx, row + dy)
        for column, row in selected_tiles
        for dx in (-1, 0, 1)
        for dy in (-1, 0, 1)
    }
    print(f"Selected {len(selected_tiles):,} tiles; downloading {len(download_tiles):,} with one ring")
    # old-imagery maps each point to exactly one native tile. Polygon tile
    # outlines would also select tiles touching their outer boundary.
    return MultiPoint([
        (
            (bounds.left + bounds.right) / 2,
            (bounds.bottom + bounds.top) / 2,
        )
        for column, row in sorted(download_tiles)
        for bounds in [TILE_MATRIX.bounds(column, row, ESRI_ZOOM)]
    ])


areas = []
for sample_layer in ("samples_utm35n", "samples_utm36n"):
    samples = gpd.read_file(AREA_PATH, layer=sample_layer)
    # Densify vector edges before projection, without touching raster pixels.
    projected = samples.geometry.segmentize(100).to_crs(4326)
    areas.extend(area.buffer(EDGE_BUFFER_DEGREES) for area in projected)

AREA_GEOMETRY = shapely.union_all(areas)
IMAGERY_TILE_POINTS = add_tile_ring(areas)
print("Tile selector ready")

# %% [markdown]
# ## Optional: use every configured MGRS tile instead
# Run this cell to replace the sampled areas above with all 100 km MGRS tiles
# listed in the bucket's `config/s2_tiles_of_interest.csv`. Skip it to keep the
# sampled-area workflow. The MGRS squares are constructed in native UTM,
# transformed to WGS84, and given the same one-tile imagery ring.

# %%
# MGRS_CONFIG_PATH = DATA_ROOT / "inventories/s2_tiles_of_interest.csv"
# MGRS_CONFIG_PATH.parent.mkdir(parents=True, exist_ok=True)
# huggingface_hub.download_bucket_files(
#     BUCKET_ID,
#     [(MGRS_CONFIG_BUCKET_PATH, MGRS_CONFIG_PATH)],
#     raise_on_missing_files=True,
# )

# MGRS_COLUMN_SETS = ("ABCDEFGH", "JKLMNPQR", "STUVWXYZ")
# MGRS_ROWS = "ABCDEFGHJKLMNPQRSTUV"
# MGRS_BAND_MINIMUM_NORTHING = {"N": 0, "P": 800_000}


def mgrs_tile_geometry(name: str):
    name = name.strip().upper()
    if len(name) != 5 or not name[:2].isdigit():
        raise ValueError(f"Invalid 100 km MGRS tile: {name!r}")
    zone = int(name[:2])
    latitude_band, column_letter, row_letter = name[2:]
    if not 1 <= zone <= 60:
        raise ValueError(f"Unsupported MGRS tile: {name!r}")
    columns = MGRS_COLUMN_SETS[(zone - 1) % 3]
    if (
        latitude_band not in MGRS_BAND_MINIMUM_NORTHING
        or column_letter not in columns
        or row_letter not in MGRS_ROWS
    ):
        raise ValueError(f"Unsupported MGRS tile: {name!r}")

    left = (columns.index(column_letter) + 1) * 100_000
    row_origin = 0 if zone % 2 else 5
    bottom = ((MGRS_ROWS.index(row_letter) - row_origin) % len(MGRS_ROWS)) * 100_000
    while bottom + 100_000 <= MGRS_BAND_MINIMUM_NORTHING[latitude_band]:
        bottom += 2_000_000

    square = box(left, bottom, left + 100_000, bottom + 100_000).segmentize(1_000)
    transformer = Transformer.from_crs(f"EPSG:326{zone:02d}", 4326, always_xy=True)
    return shapely.transform(square, transformer.transform, interleaved=False)


# with MGRS_CONFIG_PATH.open(newline="") as stream:
#     reader = csv.DictReader(stream)
#     if reader.fieldnames != ["s2_tile"]:
#         raise ValueError(f"Expected one s2_tile column, found {reader.fieldnames}")
#     mgrs_names = [row["s2_tile"].strip().upper() for row in reader]
# if (
#     not mgrs_names
#     or any(not name for name in mgrs_names)
#     or len(mgrs_names) != len(set(mgrs_names))
# ):
#     raise ValueError("Configured MGRS tile names must be non-empty and unique")

#mgrs_areas = [mgrs_tile_geometry(name) for name in mgrs_names]
#AREA_GEOMETRY = IMAGERY_TILE_POINTS = shapely.union_all(mgrs_areas).buffer(2.5e-3)

#print(f"Using all {len(mgrs_names):,} configured MGRS tiles")


# %% [markdown]
# ## Download imagery
# `old-imagery` handles tile selection, caching, and raster GeoPackage writing.

# %%
EXISTING_IMAGERY_FILES = {
    item.path
    for item in huggingface_hub.list_bucket_tree(BUCKET_ID, prefix=IMAGERY_PREFIX, recursive=True)
    if isinstance(item, huggingface_hub.BucketFile)
}
print(f"Found {len(EXISTING_IMAGERY_FILES):,} existing files below {IMAGERY_PREFIX}/")

# %%

for release_id in RELEASE_IDS:
    relative = f"z{ESRI_ZOOM}/{release_id}"
    bucket_path = f"{IMAGERY_PREFIX}/{relative}-imagery.gpkg"
    if UPLOAD_TO_HF and not REBUILD_EXISTING_DATA and bucket_path in EXISTING_IMAGERY_FILES:
        print(f"Skipping {release_id}: already in bucket")
        continue

    print(f"Downloading {release_id}")
    imagery_path = OUTPUT_ROOT / f"{relative}-imagery.gpkg"
    imagery_path.parent.mkdir(parents=True, exist_ok=True)
    old_imagery.download_geopackage(
        IMAGERY_TILE_POINTS,
        ESRI_ZOOM,
        output=imagery_path,
        provider="esri",
        esri_wayback_release_id=release_id,
        table_name="esri_wayback",
        cache_dir=OLD_IMAGERY_CACHE,
        max_tiles=MAX_TILE_DOWNLOADS,
        include_metadata=False,
        build_overviews=False,
        mode="replace",
    )
    if UPLOAD_TO_HF:
        huggingface_hub.batch_bucket_files(
            BUCKET_ID,
            add=[
                (
                    imagery_path,
                    bucket_path,
                ),
            ],
        )

# %% [markdown]
# ## Download capture footprints

# %%
EXISTING_FOOTPRINT_FILES = {
    item.path
    for item in huggingface_hub.list_bucket_tree(BUCKET_ID, prefix=FOOTPRINT_PREFIX, recursive=True)
    if isinstance(item, huggingface_hub.BucketFile)
}
print(f"Found {len(EXISTING_FOOTPRINT_FILES):,} existing files below {FOOTPRINT_PREFIX}/")

# %%
for release_id in RELEASE_IDS:
    relative = f"z{ESRI_ZOOM}/{release_id}"
    bucket_path = f"{FOOTPRINT_PREFIX}/{relative}-capture-footprints.gpkg"
    if UPLOAD_TO_HF and not REBUILD_EXISTING_DATA and bucket_path in EXISTING_FOOTPRINT_FILES:
        print(f"Skipping {release_id} capture footprints: already in bucket")
        continue

    capture_path = OUTPUT_ROOT / f"{relative}-capture-footprints.gpkg"
    footprints = old_imagery.esri_mosaic_as_of(
        AREA_GEOMETRY,
        ESRI_ZOOM,
        release_id,
        max_footprints=100_000,
        cache_dir=OLD_IMAGERY_CACHE,
    )
    if capture_path.exists():
        capture_path.unlink()
    capture_path.parent.mkdir(parents=True, exist_ok=True)
    footprints.to_file(capture_path, layer="capture_footprints", driver="GPKG", index=False)
    if UPLOAD_TO_HF:
        huggingface_hub.batch_bucket_files(
            BUCKET_ID,
            add=[
                (
                    capture_path,
                    bucket_path,
                ),
            ],
        )
    print(f"Built {relative}: {len(footprints):,} dated footprints", flush=True)
    print(capture_path)

# %% [markdown]
# ## SQLite patch cache helpers
#
# Stage shards on node-local disk and publish them atomically before deleting
# imported TIFFs. These helpers are included here so the notebook is self-contained.

# %%
PATCH_UPSERT = """
INSERT INTO patches (area_id, asset_name, geotiff) VALUES (?, ?, ?)
ON CONFLICT (area_id, asset_name) DO UPDATE SET geotiff = excluded.geotiff
"""


@contextmanager
def patch_database(path: Path, *, readonly: bool = False):
    """Open a local shard; commit successful writes and always close it."""
    if readonly:
        connection = sqlite3.connect(path.resolve().as_uri() + "?mode=ro", uri=True)
    else:
        connection = sqlite3.connect(path)
    try:
        if not readonly:
            connection.execute("PRAGMA journal_mode=DELETE")
            connection.execute("PRAGMA synchronous=FULL")
            connection.execute("""
                CREATE TABLE IF NOT EXISTS patches (
                    area_id TEXT NOT NULL,
                    asset_name TEXT NOT NULL,
                    geotiff BLOB NOT NULL,
                    PRIMARY KEY (area_id, asset_name)
                ) WITHOUT ROWID
            """)
            connection.commit()
        yield connection
        if not readonly:
            connection.commit()
    except BaseException:
        if not readonly:
            connection.rollback()
        raise
    finally:
        connection.close()


@contextmanager
def _shard_lock(cache_root: Path, mgrs_tile: str):
    # Baobab disables cross-node flock; mkdir is atomic on shared BeeGFS.
    lock = cache_root / f"{mgrs_tile}.lock"
    try:
        lock.mkdir()
    except FileExistsError as error:
        raise RuntimeError(
            f"Sentinel shard {mgrs_tile} is already in use; see {lock}/owner.txt. "
            "After a killed allocation, remove this lock only once its owner has stopped."
        ) from error
    try:
        (lock / "owner.txt").write_text(
            f"host={socket.gethostname()}\npid={os.getpid()}\n"
            f"job={os.environ.get('SLURM_JOB_ID', '')}\n"
        )
        yield
    finally:
        (lock / "owner.txt").unlink(missing_ok=True)
        lock.rmdir()


@contextmanager
def staged_patch_shard(
    cache_root: Path, mgrs_tile: str, stage_root: Path, *, writable: bool = False
):
    """Yield a local SQLite path, holding a shard lock until copy-back finishes.

Committed batches are published even if the caller fails later. If publishing
fails, retain the local database and report its path; never replace the old
shard with an incomplete copy. Readers stage a copy but do not copy it back.
"""
    if not re.fullmatch(r"[0-9]{2}[A-Z]{3}", mgrs_tile):
        raise ValueError(f"Invalid MGRS tile: {mgrs_tile!r}")
    cache_root.mkdir(parents=True, exist_ok=True)
    stage_root.mkdir(parents=True, exist_ok=True)
    persistent = cache_root / f"{mgrs_tile}.sqlite"
    with _shard_lock(cache_root, mgrs_tile):
        if not persistent.exists() and not writable:
            raise FileNotFoundError(persistent)
        required = (persistent.stat().st_size if persistent.exists() else 0) + 64 * 1024**2
        if shutil.disk_usage(stage_root).free < required:
            raise OSError(f"Not enough node-local space to stage {persistent}")
        directory = Path(tempfile.mkdtemp(prefix=f"{mgrs_tile}-", dir=stage_root))
        local = directory / persistent.name
        try:
            if persistent.exists():
                shutil.copyfile(persistent, local)
        except BaseException:
            shutil.rmtree(directory)
            raise
        try:
            yield local
        finally:
            if writable and local.exists():
                try:
                    with patch_database(local, readonly=True) as connection:
                        result = connection.execute("PRAGMA quick_check").fetchone()[0]
                        if result != "ok":
                            raise sqlite3.DatabaseError(result)
                        connection.execute("SELECT area_id, asset_name, geotiff FROM patches LIMIT 0")
                    temporary = cache_root / f".{mgrs_tile}.sqlite.part"
                    with local.open("rb") as source, temporary.open("wb") as target:
                        shutil.copyfileobj(source, target, length=8 * 1024**2)
                        target.flush()
                        os.fsync(target.fileno())
                    os.replace(temporary, persistent)
                    descriptor = os.open(cache_root, os.O_RDONLY)
                    try:
                        os.fsync(descriptor)
                    finally:
                        os.close(descriptor)
                except BaseException as error:
                    raise RuntimeError(
                        f"Could not publish {persistent}; local recovery copy retained at {local}"
                    ) from error
            shutil.rmtree(directory)


def migrate_legacy_tile(legacy_tile: Path, cache_root: Path, stage_root: Path) -> int:
    """Move every completed TIFF in one tile, preserving its bytes and metadata.

Do not run the old TIFF writer during migration. Source files are removed only
after the complete shard has been committed, checked, fsynced and published.
An interrupted import can be rerun; already imported keys are replaced safely.
Unfinished .part files remain in the legacy tree.
"""
    paths = list(legacy_tile.glob("*/*.tif"))
    if not paths:
        return 0
    signatures = {}

    def import_row(path):
        with path.open("rb") as stream:
            before = os.fstat(stream.fileno())
            payload = stream.read()
            after = os.fstat(stream.fileno())
        signature = (before.st_ino, before.st_size, before.st_mtime_ns)
        if signature != (after.st_ino, after.st_size, after.st_mtime_ns):
            raise RuntimeError(f"Legacy patch changed during import: {path}")
        signatures[path] = signature
        return path.parent.name, path.stem, payload

    with staged_patch_shard(
        cache_root, legacy_tile.name, stage_root, writable=True
    ) as local, patch_database(local) as connection:
        with ThreadPoolExecutor(max_workers=32) as pool:
            remaining = iter(paths)
            while batch := list(islice(remaining, 256)):
                connection.executemany(PATCH_UPSERT, pool.map(import_row, batch))
                connection.commit()
    # This boundary is deliberately outside the staging context: copy-back
    # failure must leave every original TIFF available for recovery.
    def remove_imported(path):
        current = path.stat()
        if signatures[path] != (current.st_ino, current.st_size, current.st_mtime_ns):
            raise RuntimeError(f"Legacy patch changed; retained source file: {path}")
        path.unlink()

    with ThreadPoolExecutor(max_workers=16) as pool:
        remaining = iter(paths)
        while batch := list(islice(remaining, 1024)):
            list(pool.map(remove_imported, batch))
    for area in legacy_tile.iterdir():
        if area.is_dir():
            try:
                area.rmdir()
            except OSError:
                pass  # Retain any partial or unrelated files.
    try:
        legacy_tile.rmdir()
    except OSError:
        pass
    return len(paths)

# %% [markdown]
# ## Migrate the Sentinel-2 patch cache (run once)
#
# This independent cell consolidates **all** existing GEE Sentinel-2 patches
# used by `build_student_dataset.ipynb`. Each MGRS tile becomes one SQLite file;
# a single shard is built on node-local disk, copied back atomically to persistent
# scratch, then removed locally. TIFF bytes and georeferencing are preserved.
# Source TIFFs are deleted only after durable copy-back. Stop the old Sentinel
# TIFF downloader before running this cell. Rerunning resumes an interrupted
# migration; unfinished `.part` files remain available for inspection.

# %%
LEGACY_SENTINEL_CACHE_ROOT = CACHE_ROOT / "student-sentinel2-gee-l2a-12"
SENTINEL_CACHE_ROOT = CACHE_ROOT / "student-sentinel2-gee-l2a-12-sqlite"
node_temporary = (
    Path("/scratch") / os.environ["USER"] / os.environ["SLURM_JOB_ID"]
    if IS_SLURM and Path("/scratch").is_dir() else Path(tempfile.gettempdir())
)
SENTINEL_STAGE_ROOT = node_temporary / "student-sentinel2-sqlite"
for legacy_tile in sorted(LEGACY_SENTINEL_CACHE_ROOT.glob("[0-9][0-9]???")):
    migrated = migrate_legacy_tile(legacy_tile, SENTINEL_CACHE_ROOT, SENTINEL_STAGE_ROOT)
    print(f"{legacy_tile.name}: moved {migrated:,} patches", flush=True)
