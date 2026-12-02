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
# # 3. Build the student dataset
#
# Pair either inferred Esri building presence or annual Open Buildings Temporal
# presence with Sentinel-2 L2A imagery. The label is a uint8 percentage from
# 0 to 100 on an aligned 1 m grid. Esri records use their dated capture
# footprints; OBT records use each area/year and a September 30 reference date.
# Each input stack contains the newest 16 Sentinel-2 captures passing the
# existing MPC SCL quality inventory strictly before its reference date.
# The preceding area-selection notebook supplies an `area_id` made from the
# containing 1 km MGRS reference plus a quadrant suffix. Its location split is
# retained so repeated observations for one area cannot cross splits.
#
# Sentinel-2 pixels are read from Earth Engine's harmonized L2A collection.
# Each area uses captures from its exact MGRS tile and that tile's UTM zone,
# including in overlaps at zone boundaries. The requested 10 m grid stays in
# that CRS; 20 m and 60 m bands use nearest-neighbour replication. A different
# output CRS would make Earth Engine reproject the capture implicitly.
# MPC product IDs
# remain as quality-inventory provenance; GEE asset IDs identify the pixels.
# The result is a Hugging Face `DatasetDict` partitioned into train,
# validation, and test splits and optionally pushed to a private Dataset repository. Esri records
# also include an aligned JPEG of their original imagery.

# %%
from __future__ import annotations

import os
import random
import re
import shutil
import socket
import sqlite3
import threading
import tempfile
import time
import uuid
from concurrent.futures import FIRST_COMPLETED, ThreadPoolExecutor, wait
from contextlib import contextmanager
from collections import deque
from itertools import islice
from pathlib import Path

import geopandas as gpd
import ee
import huggingface_hub
import imagecodecs
import numpy as np
import pandas as pd
import rasterio
import xarray as xr
from datasets import Dataset, DatasetDict, Features, Image, Sequence, Value
from PIL import Image as PILImage
from rasterio.enums import ColorInterp, Resampling
from rasterio.io import MemoryFile
from rasterio.vrt import WarpedVRT
from requests.adapters import HTTPAdapter
from tqdm.auto import tqdm


# %% [markdown]
# ## Configuration
#
# Choose `LABEL_SOURCE` here. Set `MAX_RECORDS` to 1 or 2
# for a small network smoke test. Dataset names are immutable after publication;
# choose a new name for a rebuild that you intend to keep. On Slurm,
# inputs, Sentinel SQLite shards and Arrow build files use persistent BeeGFS scratch; the
# bucket sync prunes files removed from each source prefix.
# `SSD_RS_CACHE_DIR` remains an explicit persistent-cache override for local
# runs and the persistent Sentinel-2 frame cache.

# %%
HF_BUCKET = "angusmcb/ssd_rs"
L2A_BANDS = (
    "B01", "B02", "B03", "B04", "B05", "B06",
    "B07", "B08", "B8A", "B09", "B11", "B12",
)
EE_PROJECT = "earthengine-experiment"
HIGH_VOLUME_ENDPOINT = "https://earthengine-highvolume.googleapis.com"
LABEL_SOURCE = "esri"  # "esri" or "obt"
if LABEL_SOURCE not in {"esri", "obt"}:
    raise ValueError("LABEL_SOURCE must be 'esri' or 'obt'")
ESRI_ZOOM = 17
CLOUD_CLASSIFICATION_PREFIX = "z17-cloud-classification"
DATASET_AREA_SIZE_M = 500
CAPTURES_PER_RECORD = 16
SENTINEL_BAND_COUNT = len(L2A_BANDS)
SENTINEL_NATIVE_SIZE = DATASET_AREA_SIZE_M // 10
SENTINEL_STACK_SHAPE = (
    CAPTURES_PER_RECORD,
    SENTINEL_BAND_COUNT,
    SENTINEL_NATIVE_SIZE,
    SENTINEL_NATIVE_SIZE,
)
SENTINEL_ZSTD_LEVEL = 3
BUILDING_PRESENCE_PERCENT = 50
MINIMUM_BUILDING_PIXELS = 16
MAX_SHARED_CAPTURES = 6
DATASET_WORKERS = 8
# GDAL otherwise sizes its raster cache from host RAM, even inside a Slurm job.
if "GDAL_CACHEMAX" not in os.environ:
    rasterio.env.set_gdal_config("GDAL_CACHEMAX", 256 * 1024**2)
SENTINEL_WORKERS = 32
MAX_BAD_PERCENT = 0
MAX_RECORDS = None
VALIDATION_AREA_FRACTION = 0.05
TEST_AREA_FRACTION = 0.05
SPLIT_SELECTION_SEED = 20260913
ONLY_RELEASE = os.environ.get("SSD_RS_STUDENT_RELEASE") or None
UPLOAD_TO_HF = True
DATASET_NAME = (
    "sentinel2-l2a-16-gee" if LABEL_SOURCE == "esri" else "sentinel2-l2a-16-obt-gee"
)
HF_DATASET = f"angusmcb/{DATASET_NAME}"
EE_COLLECTION = "COPERNICUS/S2_SR_HARMONIZED"
EE_BANDS = tuple(
    "B" + band[1:].lstrip("0") if band != "B8A" else band for band in L2A_BANDS
)

QUALITY_ROOT = f"hf://buckets/{HF_BUCKET}/sentinel2-quality-masks/mpc-l2a-v1/latest"
QUALITY_METADATA_BUCKET_PATH = (
    "sentinel2-quality-masks/mpc-l2a-v1/latest/captures.parquet"
)
AREA_BUCKET_PATH = "sample_areas/selected_areas.gpkg"
CAPTURE_PREFIX = f"z{ESRI_ZOOM}-student-capture-footprints/z{ESRI_ZOOM}"
IMAGERY_PREFIX = f"z{ESRI_ZOOM}-imagery/z{ESRI_ZOOM}"
TEACHER_PREFIX = f"z{ESRI_ZOOM}-inference"
OBT_BUCKET_PATH = "open-buildings/open-buildings-temporal-student-data.gpkg"

PROJECT_ROOT = next(
    (path for path in (Path.cwd(), *Path.cwd().parents) if (path / "pyproject.toml").is_file()),
    Path.cwd(),
)
IS_SLURM = bool(os.environ.get("SLURM_JOB_ID"))
if IS_SLURM:
    os.environ.setdefault(
        "GOOGLE_APPLICATION_CREDENTIALS", str(Path.home() / "google-auth.json")
    )
default_cache = Path.home() / "scratch/ssd_rs/cache" if IS_SLURM else PROJECT_ROOT / "cache"
CACHE_ROOT = Path(os.environ.get("SSD_RS_CACHE_DIR", default_cache)).expanduser().resolve()
PERSISTENT_INPUT_ROOT = CACHE_ROOT / "student-dataset-inputs"
SENTINEL_CACHE_ROOT = CACHE_ROOT / "student-sentinel2-gee-l2a-12-sqlite"
# Stage one MGRS SQLite shard at a time; inputs and Arrow shards stay on BeeGFS.
node_temporary = (
    Path("/scratch") / os.environ["USER"] / os.environ["SLURM_JOB_ID"]
    if IS_SLURM and Path("/scratch").is_dir() else Path(tempfile.gettempdir())
)
SENTINEL_STAGE_ROOT = node_temporary / "student-sentinel2-sqlite"
INPUT_ROOT = PERSISTENT_INPUT_ROOT
DATASET_CACHE_ROOT = CACHE_ROOT / "huggingface" / "datasets" / DATASET_NAME
QUALITY_PATH = INPUT_ROOT / "sentinel2-quality" / "quality.zarr"
QUALITY_METADATA_PATH = INPUT_ROOT / "sentinel2-quality" / "captures.parquet"

# %%
print(f"Runtime: {'Slurm' if IS_SLURM else 'local'}")
print(f"Persistent cache: {CACHE_ROOT}")
print(f"Sentinel-2 SQLite shards: {SENTINEL_CACHE_ROOT}")
print(f"Node-local staging: {SENTINEL_STAGE_ROOT}")

# %% [markdown]
# ## Download the compact GeoPackages
#
# Download areas and quality data. Esri additionally needs dated footprints,
# imagery, cloud inventories, and inferred labels. OBT uses its annual raster
# GeoPackage instead. On Slurm, inputs use the persistent BeeGFS cache.

# %%
INPUT_ROOT.mkdir(parents=True, exist_ok=True)
area_path = INPUT_ROOT / "selected_areas.gpkg"
huggingface_hub.download_bucket_files(
    HF_BUCKET,
    [
        (AREA_BUCKET_PATH, area_path),
        (
            QUALITY_METADATA_BUCKET_PATH,
            INPUT_ROOT / "sentinel2-quality" / "captures.parquet",
        ),
    ],
    raise_on_missing_files=True,
)
if LABEL_SOURCE == "esri":
    huggingface_hub.sync_bucket(
        source=f"hf://buckets/{HF_BUCKET}/{CAPTURE_PREFIX}",
        dest=str(INPUT_ROOT / "capture-footprints"),
        include=["*-capture-footprints.gpkg"],
        delete=True,
    )
    huggingface_hub.sync_bucket(
        source=f"hf://buckets/{HF_BUCKET}/{IMAGERY_PREFIX}",
        dest=str(INPUT_ROOT / "original-imagery"),
        include=["*-imagery.gpkg"],
        delete=True,
    )
    huggingface_hub.sync_bucket(
        source=f"hf://buckets/{HF_BUCKET}/{TEACHER_PREFIX}",
        dest=str(INPUT_ROOT / "teachers"),
        include=["*-building-presence.gpkg"],
        delete=True,
    )
    huggingface_hub.sync_bucket(
        source=f"hf://buckets/{HF_BUCKET}/{CLOUD_CLASSIFICATION_PREFIX}",
        dest=str(INPUT_ROOT / "cloud-classification"),
        include=["*-imagery.gpkg", "**/*-imagery.gpkg"],
        delete=True,
    )
else:
    huggingface_hub.download_bucket_files(
        HF_BUCKET,
        [(OBT_BUCKET_PATH, INPUT_ROOT / "open-buildings-temporal.gpkg")],
        raise_on_missing_files=True,
    )
huggingface_hub.sync_bucket(
    source=f"{QUALITY_ROOT}/quality.zarr",
    dest=str(INPUT_ROOT / "sentinel2-quality" / "quality.zarr"),
    delete=True,
)


AREA_PATH = area_path

if LABEL_SOURCE == "esri":
    CAPTURE_PATHS = sorted((INPUT_ROOT / "capture-footprints").glob("*-capture-footprints.gpkg"))
    IMAGERY_PATHS = sorted((INPUT_ROOT / "original-imagery").glob("*-imagery.gpkg"))
    TEACHER_PATHS = sorted((INPUT_ROOT / "teachers").glob("*-building-presence.gpkg"))
    CLOUD_PATHS = sorted((INPUT_ROOT / "cloud-classification").rglob("*-imagery.gpkg"))
    print(
        f"Downloaded {len(CAPTURE_PATHS)} capture files, {len(IMAGERY_PATHS)} imagery files, "
        f"{len(TEACHER_PATHS)} teacher files, and {len(CLOUD_PATHS)} cloud inventories"
    )
    for paths, prefix in (
        (CAPTURE_PATHS, CAPTURE_PREFIX),
        (IMAGERY_PATHS, IMAGERY_PREFIX),
        (TEACHER_PATHS, TEACHER_PREFIX),
    ):
        if not paths:
            raise FileNotFoundError(f"No input GeoPackages downloaded from {HF_BUCKET}/{prefix}")
else:
    OBT_PATH = INPUT_ROOT / "open-buildings-temporal.gpkg"
    print(f"Downloaded annual OBT presence rasters: {OBT_PATH}")

quality_metadata = pd.read_parquet(
    QUALITY_METADATA_PATH,
    columns=["mpc_item_id", "capture_key", "mgrs_tile"],
)
capture_key_parts = quality_metadata.capture_key.str.split("|", expand=True)
if capture_key_parts.shape[1] != 4 or capture_key_parts.isna().any(axis=None):
    raise ValueError("Quality metadata contains malformed capture keys")
if not capture_key_parts[3].eq(quality_metadata.mgrs_tile).all():
    raise ValueError("Quality metadata capture keys disagree with their MGRS tiles")
quality_metadata["capture_id"] = capture_key_parts[[0, 1, 2]].agg("|".join, axis=1)
item_capture_counts = quality_metadata.groupby("mpc_item_id").capture_id.nunique()
if not item_capture_counts.le(1).all():
    conflicting_items = item_capture_counts.index[item_capture_counts.gt(1)].tolist()
    raise ValueError(f"MPC items map to multiple captures: {conflicting_items[:10]}")
capture_id_by_item_id = (
    quality_metadata.drop_duplicates("mpc_item_id", keep="last")
    .set_index("mpc_item_id")
    .capture_id
)
print(
    f"Loaded capture identity for {len(capture_id_by_item_id):,} Sentinel-2 products"
)


record_worker = threading.local()


@contextmanager
def record_raster(path):
    sources = getattr(record_worker, "rasters", None)
    if sources is None:
        with rasterio.open(path) as source:
            yield source
    else:
        if path not in sources:
            sources[path] = rasterio.open(path)
        yield sources[path]


@contextmanager
def record_database(path):
    connection = getattr(record_worker, "connection", None)
    if connection is None:
        with patch_database(path, readonly=True) as connection:
            yield connection
    else:
        yield connection


def label_crop(path: str, bounds, target_crs) -> np.ndarray | None:
    transform = rasterio.transform.from_origin(bounds[0], bounds[3], 1, 1)
    width = int(round(bounds[2] - bounds[0]))
    height = int(round(bounds[3] - bounds[1]))
    with record_raster(path) as src:
        if src.dtypes[0] != "uint8":
            raise TypeError(
                f"{path} has {src.dtypes[0]} building-presence values; expected uint8"
            )
        has_alpha = ColorInterp.alpha in src.colorinterp
        with WarpedVRT(
            src,
            crs=target_crs,
            transform=transform,
            width=width,
            height=height,
            resampling=Resampling.nearest,
            add_alpha=not has_alpha,
        ) as vrt:
            data = vrt.read(1, out_dtype="uint8")
            valid = vrt.dataset_mask() == 255
            if LABEL_SOURCE == "obt":
                valid &= vrt.read(2) == 255
    if not valid.all():
        return None
    minimum = int(data.min())
    maximum = int(data.max())
    if minimum < 0 or maximum > 100:
        raise ValueError(
            f"{path} has building-presence values outside 0..100 in sample {bounds}: "
            f"min={minimum}, max={maximum}"
        )
    return data

# %% [markdown]
# ## Match areas with the selected label source
#
# Esri records require one dated footprint and no cloud-classified image tile.
# OBT has one raster layer per year and UTM zone; every selected area contributes
# a record dated September 30 of that year.

# %%
area_layers = [
    gpd.read_file(AREA_PATH, layer=layer) for layer in ("samples_utm35n", "samples_utm36n")
]
for layer in area_layers:
    zone = layer.crs.to_epsg() - 32600
    if zone not in (35, 36) or not layer.mgrs_tile.str[:2].eq(f"{zone:02d}").all():
        raise ValueError("Area CRS must match its Sentinel-2 MGRS tile's UTM zone")
    layer["area_crs"] = layer.crs.to_string()
    layer["geometry_wgs84_wkt"] = layer.to_crs(4326).geometry.to_wkt()
    if not layer["split"].isin({"train", "validation", "test"}).all():
        raise ValueError("Area splits must be train, validation, or test")
    widths = layer.geometry.bounds.maxx - layer.geometry.bounds.minx
    heights = layer.geometry.bounds.maxy - layer.geometry.bounds.miny
    if not (widths.eq(DATASET_AREA_SIZE_M) & heights.eq(DATASET_AREA_SIZE_M)).all():
        raise ValueError(f"Dataset areas must be {DATASET_AREA_SIZE_M} m squares")
area_count = sum(map(len, area_layers))

if LABEL_SOURCE == "esri":
    teacher_by_release = {
        path.name.removesuffix("-imagery-building-presence.gpkg"): path for path in TEACHER_PATHS
    }
    imagery_by_release = {
        path.name.removesuffix("-imagery.gpkg"): path for path in IMAGERY_PATHS
    }
    cloud_by_release = {
        path.name.removesuffix("-imagery.gpkg"): path for path in CLOUD_PATHS
    }
    if len(cloud_by_release) != len(CLOUD_PATHS):
        raise ValueError("Cloud classification contains duplicate imagery GeoPackage names")
    parts = []
    coverage_summary = []
    for capture_path in CAPTURE_PATHS:
        release_id = capture_path.name.removesuffix("-capture-footprints.gpkg")
        teacher_path = teacher_by_release.get(release_id)
        imagery_path = imagery_by_release.get(release_id)
        if teacher_path is None or imagery_path is None:
            print(f"Skipping {release_id}: teacher or original imagery GeoPackage is missing")
            continue
        cloud_path = cloud_by_release.get(release_id)
        if cloud_path is None:
            raise FileNotFoundError(
                f"Missing cloud classification for {release_id} below "
                f"{HF_BUCKET}/{CLOUD_CLASSIFICATION_PREFIX}"
            )
        clouds = gpd.read_file(cloud_path, layer="cloud_tiles")
        if clouds.crs is None:
            raise ValueError(f"{cloud_path.name} has no coordinate reference system")
        footprints = gpd.read_file(capture_path, layer="capture_footprints")
        if "capture_date" not in footprints:
            raise KeyError(f"{capture_path.name} has no capture_date column")
        footprints["capture_date"] = pd.to_datetime(footprints.capture_date).dt.normalize()
        release_parts = []
        cloud_excluded = 0
        for areas in area_layers:
            if clouds.empty:
                cloudy_area_indices = areas.index[:0]
            else:
                local_clouds = clouds.to_crs(areas.crs)
                cloudy_area_indices = gpd.sjoin(
                    areas[["geometry"]],
                    local_clouds[["geometry"]],
                    how="inner",
                    predicate="intersects",
                ).index.unique()
            cloud_excluded += len(cloudy_area_indices)
            clear_areas = areas.loc[~areas.index.isin(cloudy_area_indices)]
            local_footprints = footprints.to_crs(areas.crs)
            matches = gpd.sjoin(
                clear_areas,
                local_footprints[["capture_date", "geometry"]],
                how="left",
                predicate="covered_by",
            )
            match_counts = matches.groupby(matches.index).index_right.count()
            accepted_indices = match_counts.index[match_counts == 1]
            matched = matches.loc[accepted_indices].drop(columns="index_right")
            matched = matched.loc[matched.capture_date.notna()].copy()
            matched["release_id"] = release_id
            matched["label_path"] = str(teacher_path)
            matched["imagery_path"] = str(imagery_path)
            release_parts.append(pd.DataFrame.from_records(matched.to_dict("records")))
        release_records = pd.concat(release_parts, ignore_index=True)
        parts.append(release_records)
        coverage_summary.append(
            {
                "release_id": release_id,
                "accepted": len(release_records),
                "cloud_intersections": cloud_excluded,
                "not_covered_once": area_count - cloud_excluded - len(release_records),
            }
        )

    if not parts:
        raise ValueError("No Esri releases have matching capture, teacher, and imagery GeoPackages")
    records = pd.concat(parts, ignore_index=True)
else:
    with sqlite3.connect(OBT_PATH) as connection:
        tables = [
            table for (table,) in connection.execute(
                "SELECT table_name FROM gpkg_contents WHERE data_type = 'tiles'"
            )
        ]
    year_zones = set()
    for table in tables:
        match = re.fullmatch(r"presence_(\d{4})_utm(35|36)n", table)
        if match:
            year_zones.add((int(match[1]), int(match[2])))
    years = sorted({year for year, _ in year_zones})
    if not years:
        raise ValueError(f"No annual OBT presence layers found in {OBT_PATH}")
    expected = {(year, zone) for year in years for zone in (35, 36)}
    if year_zones != expected:
        raise ValueError(f"Missing OBT year/zone layers: {sorted(expected - year_zones)}")
    parts = []
    coverage_summary = []
    for year in years:
        for areas in area_layers:
            zone = areas.crs.to_epsg() - 32600
            part = areas.copy()
            part["release_id"] = f"obt_{year}"
            part["capture_date"] = pd.Timestamp(year, 7, 1)
            part["label_path"] = f"GPKG:{OBT_PATH}:presence_{year}_utm{zone}n"
            parts.append(pd.DataFrame.from_records(part.to_dict("records")))
        coverage_summary.append({"year": year, "areas": area_count})
    records = pd.concat(parts, ignore_index=True)
if LABEL_SOURCE == "esri" and ONLY_RELEASE is not None:
    records = records.loc[records.release_id == ONLY_RELEASE].copy()
area_split_counts = records.groupby("area_id").split.nunique()
if not area_split_counts.eq(1).all():
    conflicting_area_ids = area_split_counts.index[area_split_counts.ne(1)].tolist()
    raise ValueError(f"Area IDs cross dataset splits: {conflicting_area_ids[:10]}")
records["record_id"] = [
    f"{row.area_id}__{row.release_id}__{row.capture_date:%Y-%m-%d}"
    for row in records.itertuples(index=False)
]
records = records.sort_values("record_id").reset_index(drop=True)

# %% [markdown]
# ## Defer label filtering
#
# Label reprojection is the expensive operation, so labels are cropped only
# once, during final Arrow generation after Sentinel-2 selection and caching.
# The generator drops NoData samples and temporarily stores each valid label's
# building-pixel count. After generation, remove an area only when none of its
# materialized labels has meaningful building support; if any date is positive,
# retain every materialized date for that area so construction and disappearance
# examples remain available to training.

# %% [markdown]
# ## Reduce holdouts without changing sampled areas
#
# Keep the existing area geometries and inputs. Retain about 5% of the selected
# 1 km parent groups in each evaluation split, moving surplus automatic holdouts
# to train. All manual-area groups keep their existing assignments, including
# identified test projects and their neighbouring selected quadrants. Mandatory
# manual holdouts can exceed the requested fraction. All dates stay together.
# Run this cell after creating `records`; it can also be rerun before Arrow
# generation without repeating downloads or Sentinel caching.
#

# %%
# Stable MGRS parent IDs omit the 500 m quadrant suffix.
area_splits = pd.concat(
    [layer[["area_id", "split", "manual_area_ids"]] for layer in area_layers],
    ignore_index=True,
).drop_duplicates().copy()
area_splits["parent_area_id"] = area_splits.area_id.str.rsplit("_", n=1).str[0]
parent_split_counts = area_splits.groupby("parent_area_id").split.nunique()
if not parent_split_counts.eq(1).all():
    raise ValueError("Selected quadrants of one 1 km parent must share a split")
parent_splits = area_splits.groupby("parent_area_id").agg(
    split=("split", "first"),
    manual=("manual_area_ids", lambda values: values.fillna("").ne("").any()),
)
split_random = np.random.default_rng(SPLIT_SELECTION_SEED)
for split, fraction in (
    ("validation", VALIDATION_AREA_FRACTION),
    ("test", TEST_AREA_FRACTION),
):
    target_count = round(len(parent_splits) * fraction)
    protected_count = int((parent_splits.split.eq(split) & parent_splits.manual).sum())
    automatic_parents = parent_splits.index[
        parent_splits.split.eq(split) & ~parent_splits.manual
    ].to_numpy(copy=True)
    split_random.shuffle(automatic_parents)
    keep_count = max(0, target_count - protected_count)
    parent_splits.loc[automatic_parents[keep_count:], "split"] = "train"
    if protected_count > target_count:
        print(f"Keeping {protected_count:,} manual {split} parent groups above the {fraction:.0%} target")
record_parents = records.area_id.str.rsplit("_", n=1).str[0]
records["split"] = record_parents.map(parent_splits.split)
print("Splits after reducing automatic holdouts (same areas and input rasters):")
print(records.split.value_counts().reindex(["train", "validation", "test"], fill_value=0))

# %%
if MAX_RECORDS is not None:
    records = records.head(MAX_RECORDS).copy()
print(f"Prepared {len(records):,} dated area/label records")
print(records.split.value_counts().reindex(["train", "validation", "test"], fill_value=0))
print(pd.DataFrame(coverage_summary).to_string(index=False))
records[["record_id", "mgrs_tile", "capture_date"]]

# %% [markdown]
# ## Select 16 cloud-free Sentinel-2 captures
#
# Use the quality value at each sampled area's centre. Select values equal to
# zero (`MAX_BAD_PERCENT = 0`) and strictly earlier than the reference date
# (September 30 for OBT). Products are deduplicated by satellite, datatake
# sensing start, and relative orbit before taking the newest 16. The MPC ids
# identify the quality-inventory products; available Earth Engine assets supply
# the pixels and are recorded separately.
#
# Read only the unique sampled quality pixels from Zarr before materializing
# their values. Repeated label dates share those pixels, and capture selection
# uses one time mask per record instead of a full time-by-record matrix.

# %% [markdown]
# ### Earth Engine pixel reads
#
# Pace requests across download threads and retry transient service errors.

# %%
class RateLimiter:
    """Spaces calls to at most ``queries_per_second`` across all worker threads.
    With the read quota as the binding constraint, pacing just under it beats a
    429/retry storm."""

    def __init__(self, queries_per_second: float):
        self.interval = 1.0 / queries_per_second
        self.lock = threading.Lock()
        self.next_time = time.monotonic()

    def wait(self) -> None:
        with self.lock:
            now = time.monotonic()
            self.next_time = max(self.next_time + self.interval, now)
            delay = self.next_time - now
        if delay > 0:
            time.sleep(delay)


def retry(function, *args, **kwargs):
    """Call ``function`` with exponential backoff on transient Earth Engine /
    network errors (429s, 5xx, quota, timeouts); re-raise anything else."""
    for attempt in range(6):
        try:
            return function(*args, **kwargs)
        except Exception as error:
            message = str(error).lower()
            transient = any(token in message for token in (
                "429", "500", "502", "503", "too many", "rate", "quota",
                "exhausted", "deadline", "unavailable", "internal",
                "timed out", "connection", "broken",
                # The high-volume endpoint can briefly return this 403 even
                # while the project remains registered; an immediate probe
                # succeeds.  Treat it as retryable, while still failing after
                # the normal bounded six-attempt backoff if registration is
                # genuinely absent.
                "not registered to use earth engine",
                "not signed up for earth engine",
                "project is not registered"))
            if attempt == 5 or not transient:
                raise
            time.sleep(min(60.0, 2.0 ** attempt) * (0.5 + random.random()))


def compute_pixels(expression: ee.Image, zone: int, left: float, top: float,
                   pixels: int, scale: float, band_ids: list[str] | None = None):
    """One rate-limited, retried ``computePixels`` read of ``expression`` on a
    ``pixels`` x ``pixels`` grid at ``scale`` m/px, anchored at tile corner
    ``(left, top)`` in the zone's UTM CRS. Returns a structured NumPy array
    (one field per band)."""
    request = {
        "expression": expression,
        "fileFormat": "NUMPY_NDARRAY",
        "grid": {
            "dimensions": {"width": pixels, "height": pixels},
            "affineTransform": {"scaleX": scale, "shearX": 0, "translateX": left,
                                "shearY": 0, "scaleY": -scale, "translateY": top},
            "crsCode": f"EPSG:326{zone}",
        },
    }
    if band_ids:
        request["bandIds"] = band_ids
    rate_limiter.wait()
    return retry(ee.data.computePixels, request)

# %%
def open_quality_tile(mgrs_tile: str) -> xr.Dataset:
    return xr.open_zarr(str(QUALITY_PATH), group=mgrs_tile, consolidated=False)


credentials = None
if os.environ.get("GOOGLE_APPLICATION_CREDENTIALS"):
    # Prefer the configured service account over an expired personal EE login.
    import google.auth

    credentials, _ = google.auth.default(scopes=[
        "https://www.googleapis.com/auth/earthengine",
        "https://www.googleapis.com/auth/cloud-platform",
    ])
    ee.Initialize(credentials=credentials, project=EE_PROJECT, opt_url=HIGH_VOLUME_ENDPOINT)
else:
    try:
        ee.Initialize(project=EE_PROJECT, opt_url=HIGH_VOLUME_ENDPOINT)
    except Exception:
        import google.auth

        credentials, _ = google.auth.default(scopes=[
            "https://www.googleapis.com/auth/earthengine",
            "https://www.googleapis.com/auth/cloud-platform",
        ])
        ee.Initialize(credentials=credentials, project=EE_PROJECT, opt_url=HIGH_VOLUME_ENDPOINT)

rate_limiter = RateLimiter(90.0)
try:
    ee.data._get_state().requests_session.mount(
        "https://", HTTPAdapter(
            pool_connections=SENTINEL_WORKERS + 16, pool_maxsize=SENTINEL_WORKERS + 16
        )
    )
except Exception as error:
    print("Earth Engine session pool not widened:", error)


def gee_assets_for_tile(mgrs_tile: str, times: pd.DatetimeIndex) -> dict[str, str]:
    images = (
        ee.ImageCollection(EE_COLLECTION)
        .filterDate(
            times.min().date().isoformat(),
            (times.max() + pd.Timedelta(days=1)).date().isoformat(),
        )
        .filter(ee.Filter.eq("MGRS_TILE", mgrs_tile))
        .filter(ee.Filter.notNull(["system:index", "PRODUCT_ID", "NODATA_PIXEL_PERCENTAGE"]))
    )
    rows = images.reduceColumns(
        ee.Reducer.toList(3), ["system:index", "PRODUCT_ID", "NODATA_PIXEL_PERCENTAGE"]
    ).get("list").getInfo()
    selected = {}
    for asset_index, product_id, nodata_percent in rows:
        match = re.fullmatch(
            r"(S2[ABC])_MSIL2A_(\d{8}T\d{6})_N(\d{4})_(R\d{3})_T(\d{2}[A-Z]{3})_(\d{8}T\d{6})",
            product_id,
        )
        if match is None or match[5] != mgrs_tile:
            continue
        capture_id = f"{match[1]}|{match[2]}|{match[4]}"
        # A datatake can have several granules for one tile. Prefer coverage
        # within the newest baseline before using generation time as a tie-break.
        rank = (int(match[3]), -float(nodata_percent), match[6], asset_index)
        if capture_id not in selected or rank > selected[capture_id][0]:
            selected[capture_id] = (rank, f"{EE_COLLECTION}/{asset_index}")
    return {capture_id: asset_id for capture_id, (_, asset_id) in selected.items()}


selected_captures = {}
skipped_records = []
for mgrs_tile, tile_records in records.groupby("mgrs_tile", sort=True):
    quality = open_quality_tile(mgrs_tile)
    try:
        centers = [geometry.centroid for geometry in tile_records.geometry]
        x_indices = np.abs(
            np.asarray(quality.x.values)[:, None]
            - np.asarray([point.x for point in centers])[None, :]
        ).argmin(axis=0)
        y_indices = np.abs(
            np.asarray(quality.y.values)[:, None]
            - np.asarray([point.y for point in centers])[None, :]
        ).argmin(axis=0)
        times = pd.DatetimeIndex(pd.to_datetime(quality.time.values))
        newest_first = np.argsort(times.values)[::-1]
        # Repeated label dates often use the same quality pixel. Read each point
        # once from Zarr, selecting before .values materializes the data.
        sample_indices, sample_columns = np.unique(
            np.column_stack([y_indices, x_indices]), axis=0, return_inverse=True
        )
        quality_values = quality.bad_pct_1km.isel(
            y=xr.DataArray(sample_indices[:, 0], dims="point"),
            x=xr.DataArray(sample_indices[:, 1], dims="point"),
        ).transpose("time", "point").values
        reference_dates = pd.to_datetime(tile_records.capture_date).to_numpy()
        item_ids = np.asarray(quality.mpc_item_id.values).astype(str)
        item_capture_ids = capture_id_by_item_id.reindex(item_ids)
        if item_capture_ids.isna().any():
            missing_items = item_ids[item_capture_ids.isna().to_numpy()].tolist()
            raise KeyError(
                f"Quality metadata is missing MPC items for {mgrs_tile}: {missing_items[:10]}"
            )
        capture_ids = item_capture_ids.to_numpy(dtype=str)
        gee_assets = gee_assets_for_tile(mgrs_tile, times)
        available_items = np.isin(capture_ids[newest_first], list(gee_assets))
        for column, row in enumerate(tile_records.itertuples(index=False)):
            # Keep only one capture-selection mask at a time, rather than a
            # time-by-record matrix covering every label date in the tile.
            accepted = (
                (quality_values[newest_first, sample_columns[column]] <= MAX_BAD_PERCENT)
                & (times.values[newest_first] < reference_dates[column])
                & available_items
            )
            candidates = newest_first[np.flatnonzero(accepted)]
            unique_captures = ~pd.Index(capture_ids[candidates]).duplicated()
            chosen = candidates[unique_captures][:CAPTURES_PER_RECORD]
            if len(chosen) < CAPTURES_PER_RECORD:
                skipped_records.append(
                    {
                        "record_id": row.record_id,
                        "release_id": row.release_id,
                        "reference_date": pd.Timestamp(row.capture_date),
                        "available_captures": len(chosen),
                    }
                )
                continue
            selected_captures[row.record_id] = {
                "datetimes": times[chosen],
                "capture_ids": capture_ids[chosen].tolist(),
                "mpc_item_ids": item_ids[chosen].tolist(),
                "gee_asset_ids": [gee_assets[capture_id] for capture_id in capture_ids[chosen]],
            }
    finally:
        quality.close()

if any(
    len(capture["capture_ids"]) != len(set(capture["capture_ids"]))
    for capture in selected_captures.values()
):
    raise RuntimeError("A selected Sentinel-2 stack contains a duplicate capture")
records = records.loc[records.record_id.isin(selected_captures)].reset_index(drop=True)
print(f"Selected {CAPTURES_PER_RECORD} captures for {len(records):,} records")
if skipped_records:
    skipped_by_release = (
        pd.DataFrame(skipped_records)
        .groupby("release_id")
        .agg(
            skipped_records=("record_id", "size"),
            earliest_reference_date=("reference_date", "min"),
            latest_reference_date=("reference_date", "max"),
            maximum_available_captures=("available_captures", "max"),
        )
    )
    print(
        f"Skipped {len(skipped_records):,} records with fewer than "
        f"{CAPTURES_PER_RECORD} cloud-free earlier captures:"
    )
    print(skipped_by_release.to_string())

# %% [markdown]
# ## Remove near-duplicate temporal records
#
# A location can be represented by several dated label sources. Process
# those records from earliest to latest and keep a record only when its selected
# Sentinel-2 set shares at most `MAX_SHARED_CAPTURES` datatakes with every record
# already retained for the same `area_id`. This chronological greedy rule is
# deterministic, preserves the earliest observation, and guarantees the
# pairwise overlap limit before any Sentinel-2 pixels are downloaded.

# %%
def thin_records_by_capture_overlap(
    candidate_records: pd.DataFrame,
    captures_by_record: dict,
    maximum_shared_captures: int,
) -> tuple[pd.DataFrame, list[dict]]:
    kept_record_ids = set()
    overlap_skips = []
    ordered = candidate_records.sort_values(
        ["area_id", "capture_date", "record_id"]
    )
    for area_id, area_records in ordered.groupby("area_id", sort=True):
        retained = []
        for row in area_records.itertuples(index=False):
            capture_ids = set(captures_by_record[row.record_id]["capture_ids"])
            overlaps = [
                (retained_record_id, len(capture_ids & retained_capture_ids))
                for retained_record_id, retained_capture_ids in retained
            ]
            closest_record_id, shared_captures = max(
                overlaps,
                key=lambda pair: (pair[1], pair[0]),
                default=(None, 0),
            )
            if shared_captures > maximum_shared_captures:
                overlap_skips.append(
                    {
                        "area_id": area_id,
                        "record_id": row.record_id,
                        "reference_date": pd.Timestamp(row.capture_date),
                        "closest_retained_record_id": closest_record_id,
                        "shared_captures": shared_captures,
                    }
                )
                continue
            kept_record_ids.add(row.record_id)
            retained.append((row.record_id, capture_ids))

    thinned = candidate_records.loc[
        candidate_records.record_id.isin(kept_record_ids)
    ].reset_index(drop=True)
    return thinned, overlap_skips


records, overlap_skipped_records = thin_records_by_capture_overlap(
    records,
    selected_captures,
    MAX_SHARED_CAPTURES,
)
retained_record_ids = set(records.record_id)
selected_captures = {
    record_id: capture
    for record_id, capture in selected_captures.items()
    if record_id in retained_record_ids
}
print(
    f"Retained {len(records):,} records after requiring at most "
    f"{MAX_SHARED_CAPTURES} shared captures within each area"
)
print(records.split.value_counts().reindex(["train", "validation", "test"], fill_value=0))
if overlap_skipped_records:
    print(f"Skipped {len(overlap_skipped_records):,} overlapping records")
    pd.DataFrame(overlap_skipped_records).head(20)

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


def read_patch(connection: sqlite3.Connection, area_id: str, asset_id: str) -> bytes | None:
    row = connection.execute(
        "SELECT geotiff FROM patches WHERE area_id = ? AND asset_name = ?",
        (area_id, asset_id.rsplit("/", 1)[-1]),
    ).fetchone()
    return None if row is None else row[0]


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


# %% [markdown]
# ## Cache the Sentinel-2 squares
#
# Stage one MGRS SQLite shard on node-local disk, download its missing or invalid
# squares, then close and copy the shard back atomically before removing the
# local copy. Each row stores one 12-band uint16 GeoTIFF on the area's 10 m UTM
# grid, keyed by `(area_id, Earth Engine asset name)`. No new per-patch files
# are created on BeeGFS. Existing frames are decoded to detect damaged payloads.
# Missing B02 coverage uses the Earth Engine mask, so valid zero reflectance is
# allowed. Records needing incomplete squares are excluded. SQLite/disk failures
# fail immediately; only Earth Engine requests are retried.

# %%
sentinel_jobs = {}
tile_capture_pairs = set()
for row in records.itertuples(index=False):
    crs = rasterio.crs.CRS.from_user_input(row.area_crs)
    bounds = tuple(int(round(value / 10) * 10) for value in row.geometry.bounds)
    transform = rasterio.transform.from_origin(bounds[0], bounds[3], 10, 10)
    tile_jobs = sentinel_jobs.setdefault(row.mgrs_tile, {})
    for gee_asset_id in selected_captures[row.record_id]["gee_asset_ids"]:
        tile_jobs[(row.area_id, gee_asset_id)] = {
            "area_id": row.area_id,
            "gee_asset_id": gee_asset_id,
            "crs": crs,
            "bounds": bounds,
            "transform": transform,
        }
        tile_capture_pairs.add((row.mgrs_tile, gee_asset_id))

sentinel_job_count = sum(len(jobs) for jobs in sentinel_jobs.values())
whole_tile_native_bytes = (
    4 * 10_980**2 + 6 * 5_490**2 + 2 * 1_830**2
) * np.dtype("uint16").itemsize
print(
    f"Dataset requests {len(records) * CAPTURES_PER_RECORD:,} frames, collapsing to "
    f"{sentinel_job_count:,} unique 500 m area/capture squares "
    f"in {len(sentinel_jobs):,} SQLite shards."
)
print(
    f"Whole-tile caching would require {len(tile_capture_pairs):,} MGRS tile/capture pairs "
    f"(about {len(tile_capture_pairs) * whole_tile_native_bytes / 1e12:,.1f} TB uncompressed "
    "at native band resolutions)."
)

# %%
def cached_frame_is_valid(payload: bytes) -> bool:
    try:
        with MemoryFile(payload) as memory, memory.open() as source:
            if (
                (source.count, source.height, source.width) != SENTINEL_STACK_SHAPE[1:]
                or source.dtypes != ("uint16",) * SENTINEL_BAND_COUNT
            ):
                return False
            source.read()
            return True
    except rasterio.errors.RasterioIOError:
        return False


def cache_sentinel_frame(job: dict) -> bytes | None:
    image = ee.Image(job["gee_asset_id"]).select(list(EE_BANDS), list(L2A_BANDS))
    coverage = image.select("B02").mask().unmask(0).rename("B02_valid").toUint16()
    pixels = compute_pixels(
        image.addBands(coverage),
        job["crs"].to_epsg() - 32600,
        job["bounds"][0], job["bounds"][3], SENTINEL_NATIVE_SIZE, 10,
    )
    stack = np.stack([pixels[band] for band in L2A_BANDS])
    if stack.shape != SENTINEL_STACK_SHAPE[1:] or stack.dtype != np.uint16:
        raise ValueError(f"Unexpected GEE frame shape or dtype: {stack.shape}, {stack.dtype}")
    if not np.all(pixels["B02_valid"]):
        return None
    with MemoryFile() as memory:
        with memory.open(
            driver="GTiff", width=stack.shape[2], height=stack.shape[1],
            count=stack.shape[0], dtype=stack.dtype, crs=job["crs"],
            transform=job["transform"], compress="zstd", predictor=2,
        ) as output:
            output.write(stack)
        return memory.read()


uncovered_frames = set()
with tqdm(total=sentinel_job_count, desc="Checking or caching Sentinel-2 squares") as progress:
    for mgrs_tile, tile_jobs in sorted(sentinel_jobs.items()):
        with staged_patch_shard(
            SENTINEL_CACHE_ROOT, mgrs_tile, SENTINEL_STAGE_ROOT, writable=True
        ) as local_shard, patch_database(local_shard) as connection:
            jobs_to_prepare = iter(tile_jobs.values())
            writes_since_commit = 0
            with ThreadPoolExecutor(max_workers=SENTINEL_WORKERS) as pool:
                pending = {}
                while True:
                    # Refill as results arrive; a slow request cannot hold up
                    # the next batch of downloads. Keep pending TIFFs bounded.
                    while len(pending) < 4 * SENTINEL_WORKERS:
                        job = next(jobs_to_prepare, None)
                        if job is None:
                            break
                        payload = read_patch(connection, job["area_id"], job["gee_asset_id"])
                        if payload and cached_frame_is_valid(payload):
                            progress.update(1)
                        else:
                            pending[pool.submit(cache_sentinel_frame, job)] = job
                    if not pending:
                        break
                    completed, _ = wait(pending, return_when=FIRST_COMPLETED)
                    # Only the notebook thread writes SQLite; workers return TIFF bytes.
                    for future in completed:
                        job = pending.pop(future)
                        payload = future.result()
                        if payload is None:
                            uncovered_frames.add((job["area_id"], job["gee_asset_id"]))
                        else:
                            connection.execute(
                                PATCH_UPSERT,
                                (job["area_id"], job["gee_asset_id"].rsplit("/", 1)[-1], payload),
                            )
                            writes_since_commit += 1
                        progress.update(1)
                        if writes_since_commit >= 4 * SENTINEL_WORKERS:
                            connection.commit()
                            writes_since_commit = 0
            connection.commit()
if uncovered_frames:
    incomplete_record_ids = {
        row.record_id
        for row in records.itertuples(index=False)
        if any(
            (row.area_id, asset_id) in uncovered_frames
            for asset_id in selected_captures[row.record_id]["gee_asset_ids"]
        )
    }
    records = records.loc[~records.record_id.isin(incomplete_record_ids)].reset_index(drop=True)
    print(
        f"Skipped {len(incomplete_record_ids):,} records using "
        f"{len(uncovered_frames):,} Sentinel-2 squares with incomplete B02 coverage"
    )
    print(pd.DataFrame(sorted(uncovered_frames), columns=["area_id", "gee_asset_id"]).to_string(index=False))
print(f"Cached complete Sentinel-2 stacks for {len(records):,} records below {SENTINEL_CACHE_ROOT}")

# %% [markdown]
# ## Encode rasters as Hugging Face examples
#
# One MGRS SQLite shard is staged locally at a time. Its 16 frames per record
# are decoded directly from TIFF blobs into one
# contiguous `(time, band, y, x)` uint16 array, then compressed losslessly as a
# single Zstandard level-3 binary value. Its fixed shape is
# `SENTINEL_STACK_SHAPE`; the Arrow column stores only the compressed bytes.
# Each label is a uint8 array containing values from 0 to 100, reprojected
# with nearest-neighbour sampling to an aligned 1 m grid over the same bounds
# and CRS. The Hugging Face `Image` feature stores that array as a grayscale
# PNG. `geometry` stores the area's WGS84 WKT while `bounds` and `crs` retain
# the exact metric raster grid. Samples containing any alpha/nodata pixels are
# excluded during label scoring. Esri records also contain a reference JPEG;
# OBT records leave that column empty. Raster preparation runs concurrently
# across a small CPU worker pool.

# %% [markdown]
# ## Stage original Esri imagery on the compute node
#
# Small GeoPackage reads are slow on BeeGFS. Copy only the releases used by
# the retained records; keep the shared originals and read identical local bytes.
#

# %%
if IS_SLURM and LABEL_SOURCE == "esri":
    imagery_stage_root = node_temporary / "student-original-imagery"
    imagery_stage_root.mkdir(parents=True, exist_ok=True)
    imagery_sources = [
        Path(path) for path in sorted(set(records.imagery_path) | set(records.label_path))
    ]
    imagery_bytes = sum(path.stat().st_size for path in imagery_sources)
    largest_shard_bytes = max(path.stat().st_size for path in SENTINEL_CACHE_ROOT.glob("*.sqlite"))
    if shutil.disk_usage(imagery_stage_root).free < imagery_bytes + largest_shard_bytes + 4 * 1024**3:
        raise OSError("Node-local disk cannot hold original imagery plus one Sentinel shard")
    local_imagery_paths = {}
    for source in imagery_sources:
        destination = imagery_stage_root / source.name
        print(f"Staging original imagery: {source.name}", flush=True)
        shutil.copyfile(source, destination)
        if destination.stat().st_size != source.stat().st_size:
            raise OSError(f"Incomplete imagery copy: {destination}")
        local_imagery_paths[str(source)] = str(destination)
    records["imagery_path"] = records.imagery_path.map(local_imagery_paths)
    records["label_path"] = records.label_path.map(local_imagery_paths)
    print(f"Staged {len(imagery_sources)} imagery files ({imagery_bytes / 1024**3:.1f} GiB)")


# %%
def original_image_jpeg(path: str, bounds, target_crs) -> PILImage.Image:
    transform = rasterio.transform.from_origin(bounds[0], bounds[3], 1, 1)
    width = int(round(bounds[2] - bounds[0]))
    height = int(round(bounds[3] - bounds[1]))
    with record_raster(path) as src:
        if src.count < 3:
            raise ValueError(f"{path} has {src.count} bands; expected RGB imagery")
        with WarpedVRT(
            src,
            crs=target_crs,
            transform=transform,
            width=width,
            height=height,
            resampling=Resampling.bilinear,
            nodata=0,
        ) as vrt:
            rgb = np.moveaxis(vrt.read([1, 2, 3], out_dtype="uint8"), 0, -1)
    image = PILImage.fromarray(rgb)
    image.format = "JPEG"
    return image


def sentinel_stack_zstd(shard_path: Path, area_id: str, asset_ids: list[str]) -> bytes:
    if len(asset_ids) != CAPTURES_PER_RECORD:
        raise ValueError(f"Expected {CAPTURES_PER_RECORD} Sentinel-2 frames; got {len(asset_ids)}")
    stack = np.empty(SENTINEL_STACK_SHAPE, dtype=np.uint16)
    with record_database(shard_path) as connection:
        for index, asset_id in enumerate(asset_ids):
            payload = read_patch(connection, area_id, asset_id)
            if payload is None:
                raise FileNotFoundError(f"Missing cached Sentinel frame: {area_id}, {asset_id}")
            with MemoryFile(payload) as memory, memory.open() as source:
                if source.dtypes != ("uint16",) * SENTINEL_BAND_COUNT:
                    raise TypeError(f"Unexpected band dtypes for {area_id}, {asset_id}")
                if (source.count, source.height, source.width) != SENTINEL_STACK_SHAPE[1:]:
                    raise ValueError(f"Unexpected frame shape for {area_id}, {asset_id}")
                source.read(out=stack[index])
    return imagecodecs.zstd_encode(stack, level=SENTINEL_ZSTD_LEVEL)


build_profile = {
    "sentinel_stack_seconds": 0.0,
    "label_crop_seconds": 0.0,
    "original_image_seconds": 0.0,
    "no_data_records": 0,
}


def encode_record(row, shard_path: Path):
    zone_crs = rasterio.crs.CRS.from_user_input(row.area_crs)
    bounds = tuple(int(round(value / 10) * 10) for value in row.geometry.bounds)
    started = time.monotonic()
    label = label_crop(row.label_path, bounds, zone_crs)
    label_crop_seconds = time.monotonic() - started
    if label is None:
        return None, 0.0, label_crop_seconds, 0.0
    positive_pixels = int(np.count_nonzero(label > 34))
    teacher_building_pixels = int(
        np.count_nonzero(label >= BUILDING_PRESENCE_PERCENT)
    )
    capture = selected_captures[row.record_id]
    started = time.monotonic()
    sentinel_stack = sentinel_stack_zstd(shard_path, row.area_id, capture["gee_asset_ids"])
    sentinel_stack_seconds = time.monotonic() - started
    original_image = None
    original_image_seconds = 0.0
    if LABEL_SOURCE == "esri":
        started = time.monotonic()
        original_image = original_image_jpeg(row.imagery_path, bounds, zone_crs)
        original_image_seconds = time.monotonic() - started
    return (
        {
            "record_id": row.record_id,
            "area_id": row.area_id,
            "split": row.split,
            "geometry": row.geometry_wgs84_wkt,
            "mgrs_tile": row.mgrs_tile,
            "source_id": row.release_id,
            "reference_date": np.datetime64(row.capture_date, "ms"),
            "bounds": list(bounds),
            "crs": zone_crs.to_string(),
            "sentinel2_datetimes": [
                np.datetime64(value.to_datetime64(), "ms") for value in capture["datetimes"]
            ],
            "sentinel2_capture_ids": capture["capture_ids"],
            "mpc_item_ids": capture["mpc_item_ids"],
            "gee_asset_ids": capture["gee_asset_ids"],
            "sentinel2_frames": sentinel_stack,
            "building_presence": label,
            "teacher_building_pixels": teacher_building_pixels,
            "positive_pixels": positive_pixels,
            "original_image": original_image,
        },
        sentinel_stack_seconds,
        label_crop_seconds,
        original_image_seconds,
    )


def example_rows(split: str):
    # Each split visits its tiles in order, staging only one read-only shard.
    for mgrs_tile, tile_records in records.loc[records.split == split].groupby("mgrs_tile"):
        rows = iter(tile_records.itertuples(index=False))
        with staged_patch_shard(
            SENTINEL_CACHE_ROOT, mgrs_tile, SENTINEL_STAGE_ROOT
        ) as local_shard:
            readers = []

            def initialize_reader():
                record_worker.rasters = {}
                record_worker.connection = sqlite3.connect(
                    local_shard.resolve().as_uri() + "?mode=ro", uri=True,
                    check_same_thread=False,
                )
                readers.append((record_worker.rasters, record_worker.connection))

            try:
                with ThreadPoolExecutor(
                    max_workers=DATASET_WORKERS, initializer=initialize_reader
                ) as pool:
                    pending = deque(
                        pool.submit(encode_record, row, local_shard)
                        for row in islice(rows, 2 * DATASET_WORKERS)
                    )
                    while pending:
                        example, sentinel_seconds, label_seconds, image_seconds = pending.popleft().result()
                        row = next(rows, None)
                        if row is not None:
                            pending.append(pool.submit(encode_record, row, local_shard))
                        build_profile["sentinel_stack_seconds"] += sentinel_seconds
                        build_profile["label_crop_seconds"] += label_seconds
                        build_profile["original_image_seconds"] += image_seconds
                        if example is None:
                            build_profile["no_data_records"] += 1
                            continue
                        yield example
            finally:
                for sources, connection in readers:
                    for source in sources.values():
                        source.close()
                    connection.close()


features = Features(
    {
        "record_id": Value("string"),
        "area_id": Value("string"),
        "split": Value("string"),
        "geometry": Value("string"),
        "mgrs_tile": Value("string"),
        "source_id": Value("string"),
        "reference_date": Value("timestamp[ms]"),
        "bounds": Sequence(Value("int32"), length=4),
        "crs": Value("string"),
        "sentinel2_datetimes": Sequence(Value("timestamp[ms]"), length=CAPTURES_PER_RECORD),
        "sentinel2_capture_ids": Sequence(Value("string"), length=CAPTURES_PER_RECORD),
        "mpc_item_ids": Sequence(Value("string"), length=CAPTURES_PER_RECORD),
        "gee_asset_ids": Sequence(Value("string"), length=CAPTURES_PER_RECORD),
        "sentinel2_frames": Value("binary"),
        "building_presence": Image(),
        "teacher_building_pixels": Value("int32"),
        "positive_pixels": Value("int32"),
        "original_image": Image(),
    }
)

# %% [markdown]
# ## Build the dataset

# %%
dataset = DatasetDict(
    {
        split: Dataset.from_generator(
            example_rows,
            # gen_kwargs selects our rows; split labels the resulting HF Dataset.
            gen_kwargs={"split": split},
            split=split,
            features=features,
            # Bound pending raster examples before Arrow writes them.
            writer_batch_size=16,
            keep_in_memory=False,
            cache_dir=str(DATASET_CACHE_ROOT),
            # Source GeoPackages can change without changing the generator code.
            fingerprint=uuid.uuid4().hex,
        )
        for split in ("train", "validation", "test")
    }
)

materialized_area_ids = set()
retained_area_ids = set()
for split_dataset in dataset.values():
    for row in split_dataset.select_columns(
        ["area_id", "teacher_building_pixels"]
    ):
        materialized_area_ids.add(row["area_id"])
        if row["teacher_building_pixels"] >= MINIMUM_BUILDING_PIXELS:
            retained_area_ids.add(row["area_id"])

materialized_record_count = sum(len(split_dataset) for split_dataset in dataset.values())
dataset = DatasetDict(
    {
        split: split_dataset.select(
            [
                index
                for index, area_id in enumerate(split_dataset["area_id"])
                if area_id in retained_area_ids
            ]
        ).remove_columns("teacher_building_pixels")
        for split, split_dataset in dataset.items()
    }
)
retained_record_count = sum(len(split_dataset) for split_dataset in dataset.values())
print(f"Excluded {build_profile['no_data_records']:,} samples with NoData label pixels")
print(
    f"Excluded {len(materialized_area_ids - retained_area_ids):,} consistently empty areas "
    f"({materialized_record_count - retained_record_count:,} dated records); retained "
    f"{len(retained_area_ids):,} areas with meaningful building support in at least one label"
)

# %% [markdown]
# ## Upload the finished dataset
#
# Publish the materialized Arrow dataset as a private Hugging Face Dataset.

# %%
if UPLOAD_TO_HF:
    upload_gate = os.environ.get("SSD_RS_STUDENT_UPLOAD_GATE")
    if upload_gate:
        print(f"Waiting for upload authorization file: {upload_gate}", flush=True)
        while not Path(upload_gate).exists():
            time.sleep(30)
    # Image values are encoded in Arrow, so no shard embedding pass is needed.
    dataset.push_to_hub(HF_DATASET, private=True, embed_external_files=False)
    print(f"Uploaded https://huggingface.co/datasets/{HF_DATASET}")

# %%
dataset
