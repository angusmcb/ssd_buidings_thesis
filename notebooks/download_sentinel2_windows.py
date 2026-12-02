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
# # Download reusable Sentinel-2 windows for multiple target dates
#
# Select the newest **four** acceptable captures strictly before each target
# date, over the preceding 365 days, independently for every **1 km** cell in
# all configured MGRS tiles. Accept rounded SCL bad percentages <=1 (cloud,
# shadow and cirrus). This is the study's integer rule, approximately raw
# percentages below 1.5%, not an exact unrounded 1% ceiling.
#
# Dates share one imagery cache: each compressed SQLite record holds **one
# window / exact source product**, independent of target date. Missing captures
# are requested from EE in batches of up to four and stored at native 10/20/60 m
# resolution. The 1.6 km read side matches the current model's 320 m cores and
# 160 m halo. Nothing is uploaded and no inference or Slurm job is launched.
#
# All download and cache code lives in this notebook; no `ssd_rs` imports or
# container rebuild are needed. Run on an HPC **CPU compute kernel**. The
# startup cell finds the tile CSV from the working directory or `$HOME/ssd_rs`.
# Run the planning cells first, inspect the volume and short-window report, then
# run the small check and download cells. Only one download notebook should
# write this cache at a time. Rerunning skips existing observations. Old whole
# tile downloads are neither needed nor deleted.

# %%
from concurrent.futures import ThreadPoolExecutor, as_completed
from contextlib import closing, contextmanager
from dataclasses import dataclass
from datetime import date
from io import BytesIO
import json
import os
from pathlib import Path
import random
import shutil
import sqlite3
import tempfile
import threading
import time

import ee
import requests
import rasterio
import google.auth
import huggingface_hub
import imagecodecs
import numpy as np
import pandas as pd
import zarr
from IPython.display import display
from requests.adapters import HTTPAdapter
from tqdm.auto import tqdm

PROJECT_ROOT = next((path for path in (Path.cwd(), *Path.cwd().parents, Path.home() / "ssd_rs")
                     if (path / "config/s2_tiles_of_interest.csv").is_file()), None)
if PROJECT_ROOT is None:
    raise FileNotFoundError("Open from the project checkout, or set PROJECT_ROOT to its HPC path")

# %% [markdown]
# ## Dates, tiles and storage
#
# Add dates to `TARGET_DATES`, or use e.g.
# `pd.date_range("2025-01-31", "2026-06-30", freq="ME").strftime("%Y-%m-%d").tolist()`.
# The precomputed MPC quality grid is authoritative for cloud acceptance.
# Match EE to the same satellite/sensing time/orbit/MGRS acquisition, allowing
# different processing versions. Plans record both quality and imagery products.
# The existing inventory ends in August 2026. New plans use a separate
# `-mpc-acquisition` root; earlier selections and imagery stay reusable. Full 100 km squares are retained, including their
# portions outside South Sudan and overlapping UTM zones.
#
# Large reproducible cache files default to HPC scratch. Compact selection plans
# stay under backed-up HOME/runs, outside the cache. One SQLite database per
# MGRS tile contains all its windows and dates (106 files for 106 tiles).
# Stage it once on node-local scratch and publish after the whole tile.
# Two 20 km processing blocks stay in flight; they do not create separate files.
# Commits group 16 windows. A normal interrupt also publishes completed work;
# a hard job kill can lose the current tile's unpublished work. Allow space for
# the whole tile locally (roughly 8–12 GB for one date).
# Do not remove an existing `.lock` until its job has ended.

# %%
TARGET_DATES = ["2026-06-30"]
IMAGERY_SOURCE = "earth_engine"  # "mpc" reads exact MPC L2A COG windows, including 2016.
REQUIRED_CAPTURES = 4
LOOKBACK_DAYS = 365
MAX_BAD_PERCENT = 1
MAX_HALO_HOLE_PIXELS = 25  # About 0.1% of a 160 x 160 read; never inside the core.
MAX_HALO_PADDING_PIXELS = 16  # At most 160 m on either axis, filled only in RAM.
# EE defaults to 40 concurrent requests; leave room for metadata/other clients.
DOWNLOAD_WORKERS = 32
REQUESTS_PER_SECOND = 90
COMMIT_WINDOWS = 16  # Measured on cpu203: 32-window write 3.33 s -> 0.50 s.
PREFETCH_SHARDS = 2  # Current + next; bound queued compressed payloads in RAM.
HF_BUCKET = "angusmcb/ssd_rs"
QUALITY_PREFIX = "sentinel2-quality-masks/mpc-l2a-v1/latest"
EE_PROJECT = "earthengine-experiment"

ON_HPC = bool(os.environ.get("SLURM_JOB_ID")) or (
    os.uname().sysname == "Linux" and (Path.home() / "scratch").is_dir()
)
BULK_ROOT = Path.home() / "scratch/ssd_rs" if ON_HPC else PROJECT_ROOT
CACHE_ROOT = Path(os.environ.get("SSD_RS_CACHE_DIR", BULK_ROOT / "cache")).expanduser()
QUALITY_DIR = CACHE_ROOT / "sentinel2-quality-masks/mpc-l2a-v1/latest"
PIXEL_CACHE = CACHE_ROOT / "sentinel2-window-native-v1"
PLAN_ROOT = Path(os.environ.get(
    "SSD_RS_INFERENCE_PLAN_DIR",
    Path.home() / "runs/sentinel2-window-downloads" if ON_HPC
    else PROJECT_ROOT / "data/inventories/sentinel2-window-downloads",
)).expanduser() / (f"newest{REQUIRED_CAPTURES}-{LOOKBACK_DAYS}d-rounded{MAX_BAD_PERCENT}pct-mpc-acquisition"
                      + ("-direct" if IMAGERY_SOURCE == "mpc" else ""))
local_scratch = (Path("/scratch") / os.environ.get("USER", "") / os.environ.get("SLURM_JOB_ID", ""))
STAGE_ROOT = Path(os.environ.get("SLURM_TMPDIR", os.environ.get("TMPDIR", tempfile.gettempdir())))
if ON_HPC and local_scratch.is_dir():
    STAGE_ROOT = local_scratch
STAGE_ROOT = STAGE_ROOT / "sentinel2-window-native"
MGRS_TILES = sorted(pd.read_csv(PROJECT_ROOT / "config/s2_tiles_of_interest.csv")["s2_tile"].unique())
TARGET_DATES = sorted({date.fromisoformat(str(day)).isoformat() for day in TARGET_DATES})
assert TARGET_DATES and REQUIRED_CAPTURES == 4 and MAX_BAD_PERCENT == 1
assert IMAGERY_SOURCE in {"earth_engine", "mpc"}
assert PREFETCH_SHARDS >= 1 and COMMIT_WINDOWS >= 1
assert max(TARGET_DATES) <= date.today().isoformat()
print(f"{len(MGRS_TILES)} tiles; target dates: {TARGET_DATES}")
print("Plans:", PLAN_ROOT, "\nPixels:", PIXEL_CACHE, "\nNode staging:", STAGE_ROOT)

# %% [markdown]
# ## Request pacing and capture metadata
#
# These helpers are defined here so this notebook can run with the standard
# Python dependencies alone. They share one request limiter across worker
# threads and retry only transient service/network errors.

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
                "429", "500", "502", "503", "504", "too many", "rate", "quota",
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

L2A_BANDS = (
    "B01", "B02", "B03", "B04", "B05", "B06",
    "B07", "B08", "B8A", "B09", "B11", "B12",
)

COLLECTION = "COPERNICUS/S2_SR_HARMONIZED"
NATIVE_BANDS = {
    10: ("B02", "B03", "B04", "B08"),
    20: ("B05", "B06", "B07", "B8A", "B11", "B12"),
    60: ("B01", "B09"),
}
EE_BANDS = ["B" + band[1:].lstrip("0") if band != "B8A" else band for band in L2A_BANDS]


@dataclass(frozen=True)
class Window:
    tile: str
    minx: int
    miny: int

    @property
    def epsg(self):
        return 32600 + int(self.tile[:2])

    @property
    def key(self):
        return f"{self.tile}_{self.minx}_{self.miny}_1000_read1600"

    @property
    def near_tile_edge(self):
        return self.minx % 100000 in (0, 99000) or self.miny % 100000 in (0, 99000)

    @property
    def read_bounds(self):
        # Match Area.read_bounds: four 320 m model cores + 160 m context.
        return self.minx - 160, self.miny - 440, self.minx + 1440, self.miny + 1160


def earth_engine_catalog(tile, start, end):
    """Small tile-level metadata query; end is an exclusive UTC date."""
    collection = (ee.ImageCollection(COLLECTION).filter(ee.Filter.eq("MGRS_TILE", tile))
                  .filterDate(str(start), str(end))
                  .filter(ee.Filter.notNull(["system:index", "PRODUCT_ID"])))
    return retry(lambda: collection.reduceColumns(
        ee.Reducer.toList(2), ["system:index", "PRODUCT_ID"]).get("list").getInfo())


def mpc_item(asset, product):
    """Fetch the exact inventory item once; spectral assets remain remote COGs."""
    with mpc_metadata_lock:
        if asset not in mpc_items:
            def read():
                limiter.wait()
                response = mpc_session.get(
                    f"https://planetarycomputer.microsoft.com/api/stac/v1/collections/sentinel-2-l2a/items/{asset}",
                    timeout=60)
                response.raise_for_status()
                return response.json()
            mpc_items[asset] = retry(read)
        item = mpc_items[asset]
    if item['properties']['s2:product_uri'].removesuffix('.SAFE') != product:
        raise ValueError(f"MPC product changed since quality inventory: {asset}")
    return item


def mpc_signed_href(href):
    """Reuse a collection token; never persist signed URLs in plans or metadata."""
    with mpc_metadata_lock:
        if not mpc_token or mpc_token['expiry'] <= pd.Timestamp.now(tz='UTC') + pd.Timedelta(minutes=5):
            def read():
                response = mpc_session.get('https://planetarycomputer.microsoft.com/api/sas/v1/token/sentinel-2-l2a', timeout=30)
                response.raise_for_status()
                return response.json()
            result = retry(read)
            mpc_token.update(token=result['token'], expiry=pd.Timestamp(result['msft:expiry']))
        token = mpc_token['token']
    return href + ('&' if '?' in href else '?') + token


def mpc_tile_sources(tile, group, expected_products, start, end):
    """Same-pass, same-zone neighbouring MPC products, with exact identities."""
    # Native coordinates come from the same quality inventory as selection.
    left, right = int(group['x'][0])-1500, int(group['x'][-1])+1500
    bottom, top = int(group['y'][-1])-1500, int(group['y'][0])+1500
    nearby = []
    for other in quality.group_keys():
        if other[:2] != tile[:2]:
            continue
        x,y = quality[other]['x'], quality[other]['y']
        if int(x[0])-10500 < right and int(x[-1])+10500 > left and int(y[-1])-10500 < top and int(y[0])+10500 > bottom:
            nearby.append(other)
    inventory = captures.loc[captures.mgrs_tile.isin(nearby) & (captures.datetime >= start) & (captures.datetime < end)].copy()
    # Keep the processing baseline in the neighbour identity, as EE datatakes do.
    inventory['pass_id'] = inventory.product_id.str.replace(r'_T[A-Z0-9]{5}_\d{8}T\d{6}$', '', regex=True)
    by_asset = inventory.set_index('capture_id')
    result = {}
    for asset, product in expected_products.items():
        item = mpc_item(asset, product)
        if asset not in by_asset.index:
            raise ValueError(f"MPC source absent from quality inventory: {asset}")
        companions = inventory.loc[inventory.pass_id == by_asset.loc[asset,'pass_id']]
        result[asset] = {'item':item, 'sources':list(zip(companions.capture_id,companions.product_id))}
    return result


def mpc_native_read(window, item):
    """Read native COG windows and expand only in RAM; no GDAL resampling."""
    from math import floor, ceil
    from collections import OrderedDict
    left,bottom,right,top = window.read_bounds
    xs = left + (np.arange(160)+.5)*10
    ys = top - (np.arange(160)+.5)*10
    common, masks, grids = {}, {}, {}
    if not hasattr(mpc_readers, 'datasets'):
        mpc_readers.datasets = OrderedDict()
    datasets = mpc_readers.datasets
    product = item['properties']['s2:product_uri'].removesuffix('.SAFE')
    baseline = int(product.split('_')[3][1:])
    # Balance the per-thread GDAL environment on every call; readers stay cached.
    with rasterio.Env(GDAL_CACHEMAX=512*1024**2,
                      GDAL_DISABLE_READDIR_ON_OPEN='EMPTY_DIR', GDAL_PAM_ENABLED='NO',
                      GDAL_HTTP_MAX_RETRY='3', GDAL_HTTP_RETRY_DELAY='1'):
        for scale,names in NATIVE_BANDS.items():
            for band in names:
                url = mpc_signed_href(item['assets'][band]['href'])
                def read():
                    if url in datasets:
                        source = datasets.pop(url)
                    else:
                        limiter.wait()
                        source = rasterio.open(url)
                    datasets[url] = source
                    while len(datasets)>192:  # Retain 16 captures; changing four-view sets otherwise thrash.
                        _, old = datasets.popitem(last=False)
                        old.close()
                    transform = source.transform
                    projection = {'crs':str(source.crs),'transform':[transform.a,transform.b,transform.c,transform.d,transform.e,transform.f]}
                    if (str(source.crs)!=f'EPSG:{window.epsg}' or transform.a!=scale or transform.e!=-scale or transform.b or transform.d):
                        raise ValueError(f'Unexpected native MPC grid: {item["id"]}/{band}')
                    if str(scale) in grids and grids[str(scale)] != projection:
                        raise ValueError(f'Inconsistent native MPC band grids: {item["id"]}/{band}')
                    columns = np.floor((xs-transform.c)/scale).astype(int)
                    rows = np.floor((transform.f-ys)/scale).astype(int)
                    c0,c1,r0,r1 = int(columns.min()),int(columns.max())+1,int(rows.min()),int(rows.max())+1
                    read_window = rasterio.windows.Window(c0,r0,c1-c0,r1-r0)
                    if c0>=0 and r0>=0 and c1<=source.width and r1<=source.height:
                        # Direct reads reuse decoded COG blocks; boundless mode
                        # constructs a temporary VRT even inside the source.
                        raw = source.read(1,window=read_window)
                    else:
                        raw = source.read(1,window=read_window,boundless=True,fill_value=0)
                    return raw,projection,columns-c0,rows-r0
                try:
                    raw,projection,columns,rows = retry(read)
                except rasterio.errors.RasterioError as error:
                    # Rasterio errors may include SAS query strings; do not expose them.
                    raise RuntimeError(f'MPC COG read failed for {item["id"]}/{band} ({type(error).__name__})') from None
                grids[str(scale)] = projection
                valid = raw != 0
                # Deterministic radiometric offset matches EE harmonized DN values.
                values = np.maximum(raw.astype(np.int32)-1000,0).astype(np.uint16) if baseline>=400 else raw
                common[band] = values[rows[:,None],columns[None,:]]
                masks[band] = valid[rows[:,None],columns[None,:]]
    return common,masks,grids


def download_mpc_observations(window, requested, projections, limiter, timings=None):
    """Same cache contract as EE, using the exact precomputed-quality products."""
    records,rejected = [],[]
    for asset,product in requested:
        begun = time.perf_counter()
        common,masks,grids = mpc_native_read(window,projections[asset]['item'])
        used = [(asset,product)]
        valid = np.logical_and.reduce(list(masks.values()))
        try:
            halo_padding_metadata(valid)
        except ValueError:
            for other,other_product in projections[asset]['sources']:
                if other==asset:
                    continue
                values,other_masks,other_grids = mpc_native_read(window,mpc_item(other,other_product))
                for scale in NATIVE_BANDS:
                    a,b = grids[str(scale)],other_grids[str(scale)]
                    if (a['crs']!=b['crs'] or (a['transform'][2]-b['transform'][2])%scale or (a['transform'][5]-b['transform'][5])%scale):
                        raise ValueError(f'MPC halo grid mismatch: {asset}, {other}')
                filled = False
                for band in L2A_BANDS:
                    take = ~masks[band] & other_masks[band]
                    filled |= bool(take.any())
                    common[band][take] = values[band][take]
                    masks[band] |= other_masks[band]
                if filled:
                    used.append((other,other_product))
                valid = np.logical_and.reduce(list(masks.values()))
                try:
                    halo_padding_metadata(valid)
                    break
                except ValueError:
                    pass
        try:
            padding = halo_padding_metadata(valid)
            native,metadata = compact_native(common,window,grids)
        except ValueError as error:
            rejected.append({'asset_id':asset,'product_id':product,'reason':str(error)})
            continue
        if padding:
            native['halo_invalid'] = np.packbits(valid==0)
            metadata.update(padding)
        metadata.update(collection='planetarycomputer/sentinel-2-l2a',sources=used,
                        radiometry='S2_SR_HARMONIZED',processing_offset=-1000 if int(product.split('_')[3][1:])>=400 else 0)
        records.append((window.key,product,asset,json.dumps(metadata),encode_native(native)))
        if timings is not None:
            timings['requests'] += 1  # Capture reads, not an HTTP-request count.
            timings['ee_seconds'] += time.perf_counter()-begun  # Existing report field measures source I/O.
    if rejected:
        raise CaptureCoverageError(rejected,records)
    return records


def native_projections(assets, expected_products):
    """Fetch native grids once per tile's needed assets, rather than per window."""
    result = {}
    for offset in range(0, len(assets), 64):
        batch = assets[offset:offset + 64]
        expressions = {
            f"{index}_{scale}": ee.Image(f"{COLLECTION}/{asset}").select(
                "B" + names[0][1:].lstrip("0")).projection()
            for index, asset in enumerate(batch) for scale, names in NATIVE_BANDS.items()
        }
        expressions.update({f"product_{index}": ee.Image(f"{COLLECTION}/{asset}").get("PRODUCT_ID")
                            for index, asset in enumerate(batch)})
        values = retry(lambda: ee.Dictionary(expressions).getInfo())
        for index, asset in enumerate(batch):
            if values[f"product_{index}"] != expected_products[asset]:
                raise ValueError(f"EE product changed since selection: {asset}; create a revised plan")
            result[asset] = {str(scale): values[f"{index}_{scale}"] for scale in NATIVE_BANDS}
    return result


def halo_catalog(tile, group, start, end):
    """Freeze neighbouring granules once per tile/date range, not per window."""
    x, y = group["x"][:], group["y"][:]
    region = ee.Geometry.Rectangle([int(x[0])-1500, int(y[-1])-1500,
                                    int(x[-1])+1500, int(y[0])+1500],
                                   proj=f"EPSG:{32600 + int(tile[:2])}", geodesic=False)
    collection = (ee.ImageCollection(COLLECTION).filterDate(start, end).filterBounds(region)
                  .filter(ee.Filter.stringStartsWith("MGRS_TILE", tile[:2]))
                  .filter(ee.Filter.notNull(["system:index", "PRODUCT_ID", "DATATAKE_IDENTIFIER"])))
    rows = retry(lambda: collection.reduceColumns(ee.Reducer.toList(3),
                 ["system:index", "PRODUCT_ID", "DATATAKE_IDENTIFIER"]).get("list").getInfo())
    return pd.DataFrame(rows, columns=["asset_id", "product_id", "datatake"])


def tile_sources(tile, group, expected_products, start, end):
    """Prefetch exact products/grids for this tile, including same-pass halos."""
    if IMAGERY_SOURCE == "mpc":
        return mpc_tile_sources(tile, group, expected_products, start, end)
    path = PLAN_ROOT / "halo-catalogs" / f"{tile}_{start}_{end}.parquet"
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists():
        catalog = pd.read_parquet(path)
    else:
        catalog = halo_catalog(tile, group, start, end).sort_values("asset_id")
        temporary = path.with_suffix(".parquet.part")
        catalog.to_parquet(temporary, index=False)
        temporary.replace(path)
    # A spatial neighbour query can omit a primary asset present in the tile
    # catalogue. Resolve its exact identity directly; never substitute a product.
    missing = sorted(set(expected_products) - set(catalog.asset_id))
    added = []
    for offset in range(0, len(missing), 64):
        assets = missing[offset:offset + 64]
        values = retry(lambda: ee.Dictionary({
            asset: ee.Image(f"{COLLECTION}/{asset}").toDictionary(
                ["PRODUCT_ID", "DATATAKE_IDENTIFIER"]) for asset in assets}).getInfo())
        for asset in assets:
            properties = values[asset]
            if properties.get("PRODUCT_ID") != expected_products[asset] or not properties.get("DATATAKE_IDENTIFIER"):
                raise ValueError(f"Source changed or unavailable: {asset}; revise the frozen catalogue")
            added.append({"asset_id": asset, "product_id": properties["PRODUCT_ID"],
                          "datatake": properties["DATATAKE_IDENTIFIER"]})
    if added:
        catalog = pd.concat([catalog, pd.DataFrame(added)], ignore_index=True)
    indexed = catalog.set_index("asset_id")
    companions = {}
    for asset, product in expected_products.items():
        if asset not in indexed.index or indexed.loc[asset, "product_id"] != product:
            raise ValueError(f"Source changed or unavailable: {asset}; revise the frozen catalogue")
        candidates = catalog.loc[catalog.datatake == indexed.loc[asset, "datatake"]]
        companions[asset] = list(zip(candidates.asset_id, candidates.product_id))
    source_products = dict(pair for rows in companions.values() for pair in rows)
    # Validate every constituent product, including its native CRS and lattice.
    grids = native_projections(list(source_products), source_products)
    for asset, sources in companions.items():
        primary = grids[asset]
        for neighbor, _ in sources:
            for scale in NATIVE_BANDS:
                a, b = primary[str(scale)], grids[neighbor][str(scale)]
                if (a["crs"] != b["crs"] or a["transform"][:2] != b["transform"][:2]
                        or a["transform"][3:5] != b["transform"][3:5]
                        or (a["transform"][2] - b["transform"][2]) % scale
                        or (a["transform"][5] - b["transform"][5]) % scale):
                    raise ValueError(f"Halo granule grid mismatch: {asset}, {neighbor}")
        primary["sources"] = sources
    if added:
        temporary = path.with_suffix(".parquet.part")
        catalog.to_parquet(temporary, index=False)
        temporary.replace(path)
    return {asset: grids[asset] for asset in expected_products}


# %% [markdown]
# ## Pack native pixels and reconstruct tensors
#
# EE returns one common 10 m grid. Keep each repeated native sample only once
# before compression; expanding the cache back to 10 m happens in RAM.

# %%
def compact_native(common, window, projections):
    """Select each native sample once from an aligned nearest-neighbour EE read.

    Never interpolate or persist the expanded 10 m representation. Each native
    cell must be represented by at least one output pixel centre.
    """
    left, bottom, right, top = window.read_bounds
    xs = left + (np.arange((right - left) // 10) + 0.5) * 10
    ys = top - (np.arange((top - bottom) // 10) + 0.5) * 10
    native, grids = {}, {}
    for scale, names in NATIVE_BANDS.items():
        projection = projections[str(scale)]
        transform = projection["transform"]
        if (projection["crs"] != f"EPSG:{window.epsg}"
                or transform[:2] != [scale, 0] or transform[3:5] != [0, -scale]
                or transform[2] % 10 or transform[5] % 10):
            raise ValueError(f"Unexpected native grid for {window.key}: {projection}")
        columns = np.floor((xs - transform[2]) / scale).astype(int)
        rows = np.floor((transform[5] - ys) / scale).astype(int)
        unique_columns, take_columns = np.unique(columns, return_index=True)
        unique_rows, take_rows = np.unique(rows, return_index=True)
        if (np.any(np.diff(unique_columns) != 1) or np.any(np.diff(unique_rows) != 1)):
            raise ValueError("The common grid skipped native samples")
        packed = np.stack([common[band][np.ix_(take_rows, take_columns)] for band in names])
        # Protect the no-interpolation assumption at the cache boundary.
        reconstructed = packed[:, rows - unique_rows[0]][:, :, columns - unique_columns[0]]
        if not np.array_equal(reconstructed, np.stack([common[band] for band in names])):
            raise ValueError("EE read is not an exact repetition of native pixels")
        native[f"scale_{scale}"] = packed
        grids[str(scale)] = {"left": transform[2] + int(unique_columns[0]) * scale,
                             "top": transform[5] - int(unique_rows[0]) * scale}
    return native, {"epsg": window.epsg, "read_bounds": window.read_bounds, "grids": grids}


def encode_native(native):
    buffer = BytesIO()
    np.savez(buffer, **native)
    return imagecodecs.zstd_encode(buffer.getvalue(), level=3)


def decode_native(payload):
    with np.load(BytesIO(imagecodecs.zstd_decode(payload)), allow_pickle=False) as archive:
        return {name: archive[name] for name in archive.files}


def observation_tensor(payload, metadata):
    """Reconstruct the 12-band 10 m tensor in RAM for the existing GPU reader."""
    import torch

    native = decode_native(payload)
    left, bottom, right, top = metadata["read_bounds"]
    xs = left + (np.arange((right - left) // 10) + .5) * 10
    ys = top - (np.arange((top - bottom) // 10) + .5) * 10
    bands = {}
    for scale, names in NATIVE_BANDS.items():
        grid = metadata["grids"][str(scale)]
        columns = torch.from_numpy(np.floor((xs - grid["left"]) / scale).astype(np.int64))
        rows = torch.from_numpy(np.floor((grid["top"] - ys) / scale).astype(np.int64))
        values = torch.from_numpy(native[f"scale_{scale}"].astype(np.int32))
        expanded = values.index_select(-2, rows).index_select(-1, columns)
        bands.update(zip(names, expanded))
    tensor = torch.stack([bands[band] for band in L2A_BANDS])
    if "halo_invalid" in native:
        from scipy.ndimage import distance_transform_edt

        height, width = tensor.shape[-2:]
        invalid = np.unpackbits(native["halo_invalid"], count=height * width).reshape(height, width).astype(bool)
        nearest = distance_transform_edt(invalid, return_distances=False, return_indices=True)
        mask = torch.from_numpy(invalid)
        tensor[:, mask] = tensor[:, torch.from_numpy(nearest[0][invalid]),
                                 torch.from_numpy(nearest[1][invalid])]
    return tensor


# %% [markdown]
# ## Download a batch of up to four captures
#
# The 1 km core must be fully valid and cloud-acceptable. Missing halo pixels
# are accepted up to 160 m padding on either axis, with <=25 missing pixels
# labelled small holes. Native values and a packed invalid mask are cached;
# observation_tensor fills context from the nearest fully valid pixel in RAM.
# Cached images must always be loaded through observation_tensor for inference.

# %%
class CaptureCoverageError(ValueError):
    """Keep usable captures when one member of a request needs replacement."""
    def __init__(self, rejected, records):
        self.rejected, self.records = rejected, records
        super().__init__("; ".join(f"{row['product_id']}: {row['reason']}" for row in rejected))


def halo_padding_metadata(valid):
    """Permit bounded missing context, while requiring a fully valid 1 km core."""
    from scipy.ndimage import distance_transform_edt

    invalid = ~np.asarray(valid, dtype=bool)
    if np.any(invalid[16:116, 16:116]):
        raise ValueError("Incomplete spectral coverage inside the 1 km core")
    missing = int(invalid.sum())
    if not missing:
        return {}
    nearest = distance_transform_edt(invalid, return_distances=False, return_indices=True)
    positions = np.indices(invalid.shape)
    max_distance = int(np.abs(nearest[:, invalid] - positions[:, invalid]).max())
    if max_distance > MAX_HALO_PADDING_PIXELS:
        raise ValueError(f"Halo needs more than {MAX_HALO_PADDING_PIXELS * 10} m padding on an axis")
    return {"halo_padding": {"method": "nearest_valid",
                             "kind": "small_holes" if missing <= MAX_HALO_HOLE_PIXELS else "padding",
                             "missing_pixels": missing,
                             "max_axis_distance_pixels": max_distance}}


def download_observations(window, captures, projections, limiter, timings=None, use_neighbors=None):
    """Download up to four missing captures in one request, returning cache rows.

    captures is [(asset_id, exact_product_id), ...]. A bad core or excessive
    missing context raises. Accepted missing halo pixels carry a packed mask;
    native values stay unchanged and observation_tensor pads only in RAM.
    """
    if not 1 <= len(captures) <= 4:
        raise ValueError("Download batches must contain one to four captures")
    if IMAGERY_SOURCE == "mpc":
        return download_mpc_observations(window, captures, projections, limiter, timings)
    prepare_started = time.perf_counter()
    if use_neighbors is None:
        use_neighbors = window.near_tile_edge
    images = []
    for index, (asset, _) in enumerate(captures):
        primary = ee.Image(f"{COLLECTION}/{asset}")
        sources = projections[asset].get("sources", [(asset, dict(captures)[asset])])
        image = primary
        if use_neighbors and len(sources) > 1:
            neighbors = [ee.Image(f"{COLLECTION}/{other}") for other, _ in sources if other != asset]
            # Preserve valid primary pixels; fill only its masked pixels.
            image = ee.ImageCollection.fromImages(neighbors).mosaic().blend(primary)
        spectrum = image.select(EE_BANDS, list(L2A_BANDS)).toUint16()
        valid = image.select(EE_BANDS).mask().reduce(ee.Reducer.min()).toUint8().unmask(0)
        image = spectrum.addBands(valid.rename("valid"))
        images.append(image.rename([f"capture_{index}_{band}" for band in [*L2A_BANDS, "valid"]]))
    left, bottom, right, top = window.read_bounds
    request = {
        "expression": ee.Image.cat(images).unmask(0), "fileFormat": "NUMPY_NDARRAY",
        "grid": {"dimensions": {"width": (right - left) // 10, "height": (top - bottom) // 10},
                 "affineTransform": {"scaleX": 10, "shearX": 0, "translateX": left,
                                     "shearY": 0, "scaleY": -10, "translateY": top},
                 "crsCode": f"EPSG:{window.epsg}"},
    }

    if timings is not None:
        timings["prepare_seconds"] += time.perf_counter() - prepare_started

    def read():
        before = time.perf_counter()
        limiter.wait()
        requested = time.perf_counter()
        try:
            return ee.data.computePixels(request)
        finally:
            if timings is not None:
                timings["requests"] += 1
                timings["pacing_seconds"] += requested - before
                timings["ee_seconds"] += time.perf_counter() - requested

    common = retry(read)
    packing_started = time.perf_counter()
    if isinstance(common, bytes):
        common = np.load(BytesIO(common), allow_pickle=False)
    # Try neighbours only if the core/padding rule fails. Tiny halo holes and
    # bounded missing context need no second network request.
    if not use_neighbors:
        for index, (asset, _) in enumerate(captures):
            try:
                halo_padding_metadata(common[f"capture_{index}_valid"])
            except ValueError:
                if len(projections[asset].get("sources", [])) > 1:
                    return download_observations(window, captures, projections, limiter,
                                                 timings=timings, use_neighbors=True)
    records, rejected = [], []
    for index, (asset, product) in enumerate(captures):
        values = {band: common[f"capture_{index}_{band}"] for band in L2A_BANDS}
        valid = common[f"capture_{index}_valid"]
        try:
            padding = halo_padding_metadata(valid)
        except ValueError as error:
            rejected.append({"asset_id": asset, "product_id": product, "reason": str(error)})
            continue
        # Cloud selection follows the precomputed MPC grid. Do not reject a
        # different EE processing version for having a different cloud mask.
        try:
            native, metadata = compact_native(values, window, projections[asset])
        except ValueError as error:
            if str(error) != "EE read is not an exact repetition of native pixels":
                raise
            # Reject this source and let the existing selector try an older one;
            # never relax the native-pixel check or discard good batch members.
            rejected.append({"asset_id": asset, "product_id": product, "reason": str(error)})
            continue
        if padding:
            native["halo_invalid"] = np.packbits(valid == 0)
            metadata.update(padding)
        metadata["collection"] = COLLECTION
        metadata["sources"] = (projections[asset].get("sources", [(asset, product)])
                               if use_neighbors else [(asset, product)])
        records.append((window.key, product, asset, json.dumps(metadata), encode_native(native)))
    if timings is not None:
        timings["packing_seconds"] += time.perf_counter() - packing_started
    if rejected:
        raise CaptureCoverageError(rejected, records)
    return records


# %% [markdown]
# ## SQLite cache and node-local staging
#
# Only the main thread writes the database. Close it before atomically
# publishing to shared storage; retain the local copy if publication fails.

# %%
@contextmanager
def observation_database(path):
    connection = sqlite3.connect(path)
    try:
        connection.execute("PRAGMA journal_mode=DELETE")
        connection.execute("PRAGMA synchronous=FULL")
        connection.execute("""CREATE TABLE IF NOT EXISTS observations (
            window_id TEXT NOT NULL, product_id TEXT NOT NULL, asset_id TEXT NOT NULL,
            metadata TEXT NOT NULL, payload BLOB NOT NULL,
            PRIMARY KEY (window_id, product_id)
        ) WITHOUT ROWID""")
        # A narrow covering index avoids reading BLOB-bearing B-tree pages over
        # BeeGFS just to check keys (15.1 s for a measured 310 MB shard).
        connection.execute("CREATE INDEX IF NOT EXISTS observation_keys "
                           "ON observations(window_id, product_id)")
        connection.commit()
        try:
            yield connection
        finally:
            # Normal interruption retains completed windows in the current batch.
            connection.commit()
    finally:
        connection.close()


def cached_observations(path):
    """Read cached window/product keys using the compact covering index."""
    if not Path(path).exists():
        return set()
    with closing(sqlite3.connect(Path(path).resolve().as_uri() + "?mode=ro", uri=True)) as connection:
        return set(connection.execute("SELECT window_id, product_id FROM observations"))



@contextmanager
def staged_shard(destination, stage_root, timings=None):
    """Single writer, node-local SQLite, atomic publication of committed rows.

    Publish even after an interrupted download. If publication fails, preserve
    the local copy and report its path; it may hold expensive uncopied work.
    """
    if timings is None:
        timings = {}
    destination, stage_root = Path(destination), Path(stage_root)
    destination.parent.mkdir(parents=True, exist_ok=True)
    stage_root.mkdir(parents=True, exist_ok=True)
    lock = destination.with_suffix(".lock")
    lock.mkdir()  # Atomic on BeeGFS; an existing lock must be investigated.
    (lock / "owner.txt").write_text(f"host={os.uname().nodename}\npid={os.getpid()}\n"
                                    f"job={os.environ.get('SLURM_JOB_ID', '')}\n")
    directory = Path(tempfile.mkdtemp(prefix=destination.stem + "-", dir=stage_root))
    local = directory / destination.name
    published = False
    try:
        before = time.perf_counter()
        if destination.exists():
            shutil.copyfile(destination, local)
        timings["stage_seconds"] = time.perf_counter() - before
        yield local
    finally:
        try:
            if local.exists():
                before = time.perf_counter()
                with closing(sqlite3.connect(local)) as connection:
                    if connection.execute("PRAGMA quick_check").fetchone()[0] != "ok":
                        raise sqlite3.DatabaseError("Staged database failed quick_check")
                timings["quick_check_seconds"] = time.perf_counter() - before
                before = time.perf_counter()
                temporary = destination.with_suffix(".sqlite.part")
                with local.open("rb") as source, temporary.open("wb") as target:
                    shutil.copyfileobj(source, target, length=8 * 1024**2)
                    target.flush()
                    os.fsync(target.fileno())
                os.replace(temporary, destination)
                descriptor = os.open(destination.parent, os.O_RDONLY)
                try:
                    os.fsync(descriptor)
                finally:
                    os.close(descriptor)
                timings["publish_seconds"] = time.perf_counter() - before
            published = True
        except BaseException as error:
            raise RuntimeError(f"Publication failed; retain recovery copy {local}") from error
        finally:
            (lock / "owner.txt").unlink()
            lock.rmdir()
            if published:
                shutil.rmtree(directory)


# %% [markdown]
# ## Read the nominal tile grid (and optional legacy MPC quality)
#
# Reuse the established MPC quality percentages and nominal MGRS coordinates.
# Missing local metadata are fetched using the established inventory cache.

# %%
QUALITY_DIR.mkdir(parents=True, exist_ok=True)
if not (QUALITY_DIR / "captures.parquet").exists():
    huggingface_hub.download_bucket_files(
        HF_BUCKET, [(f"{QUALITY_PREFIX}/captures.parquet", QUALITY_DIR / "captures.parquet")],
        raise_on_missing_files=True,
    )
if not (QUALITY_DIR / "quality.zarr").exists():
    huggingface_hub.sync_bucket(
        source=f"hf://buckets/{HF_BUCKET}/{QUALITY_PREFIX}/quality.zarr",
        dest=str(QUALITY_DIR / "quality.zarr"),
    )
captures = pd.read_parquet(QUALITY_DIR / "captures.parquet")
captures["capture_id"] = captures["mpc_item_id"]
captures["product_id"] = captures["s2:product_uri"].str.removesuffix(".SAFE")
captures["datetime"] = pd.to_datetime(captures["datetime"], utc=True).dt.tz_localize(None)
quality = zarr.open_group(str(QUALITY_DIR / "quality.zarr"), mode="r")
missing_tiles = set(MGRS_TILES) - set(quality.group_keys())
if missing_tiles:
    raise ValueError(f"Quality grids are missing tiles: {sorted(missing_tiles)}")
if pd.Timestamp(max(TARGET_DATES)) > captures.datetime.max().normalize():
    raise ValueError(f"Quality inventory ends at {captures.datetime.max()}; refresh it first")
print("Inventory:", captures.datetime.min(), "to", captures.datetime.max())

# %% [markdown]
# ## Connect to Earth Engine and freeze available source products
#
# Use the existing EE login or `GOOGLE_APPLICATION_CREDENTIALS` (on Baobab,
# typically `$HOME/google-auth.json`). No credentials are copied into outputs.
# A tile-level EE catalogue fixes the imagery products. Prefer exact MPC
# products when available; otherwise allow a different processing version of
# the same acquisition. No EE cloud grid is calculated or used for selection.

# %%
if IMAGERY_SOURCE == "earth_engine":
    if ON_HPC and "GOOGLE_APPLICATION_CREDENTIALS" not in os.environ:
        credential_file = Path.home() / "google-auth.json"
        if credential_file.exists():
            os.environ["GOOGLE_APPLICATION_CREDENTIALS"] = str(credential_file)
    try:
        ee.Initialize(project=EE_PROJECT)
    except ee.EEException:
        credentials, _ = google.auth.default(scopes=["https://www.googleapis.com/auth/earthengine"])
        ee.Initialize(credentials=credentials, project=EE_PROJECT)
    ee.data.setDeadline(120000)
    # Keep connections reusable with 32 workers (requests defaults to a pool of 10).
    # This is the requests session used by the installed Earth Engine Python client.
    ee.data._get_state().requests_session.mount(
        "https://", HTTPAdapter(pool_connections=DOWNLOAD_WORKERS + 8,
                                pool_maxsize=DOWNLOAD_WORKERS + 8))
mpc_session = requests.Session()
mpc_items, mpc_token = {}, {}
mpc_metadata_lock = threading.Lock()
mpc_readers = threading.local()
limiter = RateLimiter(REQUESTS_PER_SECOND)
PLAN_ROOT.mkdir(parents=True, exist_ok=True)

# %% [markdown]
# ## Select four captures for each date and window
#
# A plan contains every core, including those with fewer than four suitable
# captures. Only complete four-capture rows enter the download queue. Plans are
# written once per date/tile and reused on rerun. If pixel validation finds
# genuine missing coverage, the downloader substitutes the next most recent
# acceptable capture and updates the plan, preserving its first pre-repair copy
# as `<tile>.before-halo-repair.parquet`. Other selection changes (e.g. a quality
# refresh) should use a new `SSD_RS_INFERENCE_PLAN_DIR`.
#
# Precomputed quality remains tied to its MPC product. EE imagery may use a
# different processing version of the same acquisition; both IDs are recorded.
# One plan row holds four exact EE asset/product identities and their times.
# Window IDs include the fixed read geometry; they do not include target date.

# %%
def acquisition_keys(products):
    """Retain satellite, level, sensing time, orbit and tile, excluding processing version."""
    return (products.str.replace(r"_N\d{4}_", "_", regex=True)
            .str.replace(r"_\d{8}T\d{6}$", "", regex=True))


def match_quality_products(inventory, catalog):
    """Keep the MPC quality identity, attaching exact EE imagery identities."""
    ordered = inventory.copy()
    ordered["quality_product_id"] = ordered.product_id
    exact = catalog.drop_duplicates("product_id").set_index("product_id").asset_id
    ordered["asset_id"] = ordered.product_id.map(exact)
    versions = catalog.assign(acquisition=acquisition_keys(catalog.product_id))
    versions = versions.sort_values("product_id").drop_duplicates("acquisition", keep="last")
    fallback = acquisition_keys(ordered.product_id).map(versions.set_index("acquisition").asset_id)
    ordered["asset_id"] = ordered.asset_id.fillna(fallback)
    ordered["product_id"] = ordered.asset_id.map(catalog.drop_duplicates("asset_id").set_index("asset_id").product_id)
    return ordered


def fallback_source_products(inventory, catalog):
    """Prepare every EE processing version that coverage fallback can select."""
    acquisitions = set(acquisition_keys(inventory.product_id))
    candidates = catalog.loc[acquisition_keys(catalog.product_id).isin(acquisitions)]
    return dict(zip(candidates.asset_id, candidates.product_id))


def select_tile_windows(tile, group, inventory, catalog, target_day):
    """Vectorized local selection; quality arrays remain ordinary notebook data."""
    ids = np.asarray(group["capture_id"][:]).astype(str)
    indexed = inventory.set_index("capture_id")
    if not indexed.index.is_unique or not set(ids).issubset(indexed.index):
        raise ValueError(f"{tile}: quality grids and capture inventory do not join uniquely")
    ordered = match_quality_products(indexed.loc[ids], catalog)
    bad = np.asarray(group["bad_pct_1km"][:]).reshape(len(ids), len(group["x"][:]) * len(group["y"][:]))
    x, y = np.asarray(group["x"][:]), np.asarray(group["y"][:])
    if not (np.all(np.diff(x) == 1000) and np.all(np.diff(y) == -1000)):
        raise ValueError(f"{tile}: expected ordered 1 km native UTM coordinates")
    target = pd.Timestamp(target_day)
    eligible = ((ordered.datetime < target)
                & (ordered.datetime >= target - pd.Timedelta(days=LOOKBACK_DAYS)))
    available = eligible & ordered.asset_id.notna()
    # One physical acquisition gets one slot, even if EE has multiple versions.
    ordered["acquisition"] = acquisition_keys(ordered.quality_product_id)
    unique = ordered.loc[available].sort_values("product_id").drop_duplicates("acquisition", keep="last").index
    available &= ordered.index.isin(unique)
    chosen = np.full((bad.shape[1], REQUIRED_CAPTURES), -1, dtype=int)
    depth = np.zeros(bad.shape[1], dtype=int)
    for position in np.flatnonzero(available)[np.argsort(
            ordered.datetime.to_numpy()[available])[::-1]]:
        windows = np.flatnonzero((bad[position] <= MAX_BAD_PERCENT) & (depth < REQUIRED_CAPTURES))
        chosen[windows, depth[windows]] = position
        depth[windows] += 1
    rows, columns = np.indices((len(y), len(x)))
    plan = pd.DataFrame({"tile": tile, "target_date": target_day,
                         "minx": np.tile(x - 500, len(y)).astype(int),
                         "miny": np.repeat(y - 500, len(x)).astype(int),
                         "selected_count": depth})
    plan["window_id"] = [Window(tile, int(a), int(b)).key for a, b in zip(plan.minx, plan.miny)]
    plan["shard"] = [f"{tile}_{r // 20:02d}_{c // 20:02d}"
                     for r, c in zip(rows.ravel(), columns.ravel())]
    for rank in range(REQUIRED_CAPTURES):
        positions = chosen[:, rank]
        for source, name in [("asset_id", "asset"), ("product_id", "product"),
                             ("quality_product_id", "quality_product"), ("datetime", "sensing")]:
            if ordered.empty:
                plan[f"{name}_{rank}"] = pd.NaT if source == "datetime" else None
                continue
            selected = ordered[source].to_numpy()[np.maximum(positions, 0)].copy()
            # Object arrays retain nullable IDs and timestamps for short rows.
            selected = selected.astype(object) if source != "datetime" else pd.to_datetime(selected)
            plan[f"{name}_{rank}"] = pd.Series(selected).where(positions >= 0)
    return plan, int((eligible & ordered.asset_id.isna()).sum())


def fetch_window_stacks(window, stacks, cached_products, projections, limiter,
                        group, inventory, catalog):
    """Retain four newest usable views; replace genuinely incomplete captures."""
    fields = ["selected_count", *[f"{name}_{rank}" for rank in range(4)
                                  for name in ("asset", "product", "quality_product", "sensing")]]
    current = {day: row.copy() for day, row in stacks.items()}
    records, rejected = {}, []
    excluded = set()
    timings = {name: 0.0 for name in (
        "requests", "prepare_seconds", "pacing_seconds", "ee_seconds", "packing_seconds")}
    while True:
        wanted = dict((row[f"product_{rank}"], row[f"asset_{rank}"])
                      for row in current.values() for rank in range(int(row.selected_count)))
        missing = [(asset, product) for product, asset in wanted.items()
                   if product not in cached_products and product not in records]
        if not missing:
            updates = {day: row[fields].to_dict() for day, row in current.items()
                       if tuple(row[f"product_{i}"] for i in range(4))
                       != tuple(stacks[day][f"product_{i}"] for i in range(4))}
            return list(records.values()), timings, updates, rejected
        try:
            received = download_observations(window, missing[:4], projections, limiter, timings)
        except CaptureCoverageError as error:
            received = error.records
            rejected.extend(error.rejected)
            excluded.update(row["product_id"] for row in error.rejected)
            column = int(np.flatnonzero(group["x"] == window.minx + 500)[0])
            row_index = int(np.flatnonzero(group["y"] == window.miny + 500)[0])
            one_cell = {"capture_id": group["capture_id"],
                        "x": group["x"][column:column+1], "y": group["y"][row_index:row_index+1],
                        "bad_pct_1km": group["bad_pct_1km"][:, row_index:row_index+1, column:column+1]}
            remaining = catalog.loc[~catalog.product_id.isin(excluded)]
            for day in current:
                replacement, _ = select_tile_windows(window.tile, one_cell, inventory, remaining, day)
                current[day].loc[fields] = replacement.iloc[0][fields]
        for record in received:
            records[record[1]] = record


catalogs = {}
plan_paths = []
summary_rows = []
start = (pd.Timestamp(min(TARGET_DATES)) - pd.Timedelta(days=LOOKBACK_DAYS)).date().isoformat()
end = max(TARGET_DATES)
for tile in tqdm(MGRS_TILES, desc="Plan tiles"):
    catalog_path = PLAN_ROOT / "catalogs" / f"{tile}_{start}_{end}.parquet"
    catalog_path.parent.mkdir(parents=True, exist_ok=True)
    if catalog_path.exists():
        catalog = pd.read_parquet(catalog_path)
    else:
        if IMAGERY_SOURCE == "mpc":
            selected_inventory = captures.loc[captures.mgrs_tile.eq(tile) & (captures.datetime >= start) & (captures.datetime < end)]
            available, unavailable = [], []
            for row in selected_inventory.itertuples():
                try:
                    item = mpc_item(row.capture_id, row.product_id)
                except requests.HTTPError as error:
                    if error.response.status_code != 404:
                        raise
                    unavailable.append({'asset_id':row.capture_id,'reason':'MPC item unavailable (404)'})
                    continue
                if not set(L2A_BANDS).issubset(item['assets']):
                    unavailable.append({'asset_id':row.capture_id,'reason':'Required spectral bands missing'})
                    continue
                available.append((row.capture_id,row.product_id))
            catalog = pd.DataFrame(available,columns=['asset_id','product_id'])
            pd.DataFrame(unavailable,columns=['asset_id','reason']).to_parquet(
                catalog_path.with_name(catalog_path.stem + '.unavailable.parquet'),index=False)
        else:
            catalog = pd.DataFrame(earth_engine_catalog(tile, start, end), columns=["asset_id", "product_id"])
        catalog = catalog.sort_values("asset_id", ascending=False).drop_duplicates("product_id")
        catalog.to_parquet(catalog_path, index=False)
    catalogs[tile] = catalog
    for target_day in TARGET_DATES:
        path = PLAN_ROOT / target_day / f"{tile}.parquet"
        path.parent.mkdir(parents=True, exist_ok=True)
        if path.exists():
            plan = pd.read_parquet(path)
            unavailable = None  # Already frozen; original IDs stay authoritative.
        else:
            group = {
                "capture_id": quality[tile]["mpc_item_id"][:],
                **{name: quality[tile][name][:] for name in ("x", "y", "bad_pct_1km")}}
            plan, unavailable = select_tile_windows(
                tile, group, captures.loc[captures.mgrs_tile == tile], catalog, target_day)
            temporary = path.with_suffix(".parquet.part")
            plan.to_parquet(temporary, index=False)
            temporary.replace(path)
        plan_paths.append(path)
        summary_rows.append({"tile": tile, "target_date": target_day,
                             "complete_windows": int((plan.selected_count == 4).sum()),
                             "short_windows": int((plan.selected_count < 4).sum()),
                             "quality_products_unavailable_in_EE": unavailable})
summary = pd.DataFrame(summary_rows)
display(summary.groupby("target_date")[["complete_windows", "short_windows"]].sum())
display(summary.loc[summary.short_windows > 0])
summary.to_parquet(PLAN_ROOT / "latest-summary.parquet", index=False)

# %% [markdown]
# ## Count shared imagery and estimate the download
#
# Work one tile at a time so a national, multi-date plan is not all held in RAM.
# The same window/product selected by several dates appears just once below.
# Approximately 0.215 MB compressed per observation was measured in the two
# pilot areas; this is a provisional capacity figure. The request estimate is
# an upper bound before existing cache hits, batching and exact union packing.

# %%
def tile_observations(paths):
    frames = []
    for path in paths:
        plan = pd.read_parquet(path)
        complete = plan.loc[plan.selected_count == REQUIRED_CAPTURES]
        for rank in range(REQUIRED_CAPTURES):
            frame = complete[["window_id", "shard", "tile", "minx", "miny",
                              f"asset_{rank}", f"product_{rank}"]].rename(
                columns={f"asset_{rank}": "asset_id", f"product_{rank}": "product_id"})
            frames.append(frame)
    return pd.concat(frames, ignore_index=True).drop_duplicates(["window_id", "product_id"])


volume_rows = []
for tile in MGRS_TILES:
    paths = [path for path in plan_paths if path.stem == tile]
    needed = tile_observations(paths)
    volume_rows.append({"tile": tile, "unique_observations": len(needed),
                        "shards": needed.shard.nunique(),
                        "requests_before_cache": sum((len(rows) + 3) // 4
                                                     for _, rows in needed.groupby("window_id"))})
volume = pd.DataFrame(volume_rows)
separate_observations = int(summary.complete_windows.sum()) * REQUIRED_CAPTURES
unique_observations = int(volume.unique_observations.sum())
print(f"{unique_observations:,} unique window/capture records vs {separate_observations:,} across dates")
print(f"Reuse across dates: {separate_observations - unique_observations:,} observations")
print(f"Provisional compressed cache: {unique_observations * 0.215 / 1e6:.2f} TB; "
      f"{len(volume):,} MGRS database files")
print(f"At most {volume.requests_before_cache.sum():,} pixel requests before cache hits")
print(f"Decoded responses: at most {unique_observations * 160 * 160 * 25 / 1e12:.2f} TB, "
      "including spectral-validity masks; not measured wire traffic")
print(f"Cache filesystem free: {shutil.disk_usage(CACHE_ROOT).free / 1e12:.2f} TB "
      "(check your own byte AND inode quota separately)")
print("Complete windows only enter downloads. Inspect any shortages above before proceeding.")

# %% [markdown]
# ## Small read check (one window; at most 2.7 MB of returned pixels)
#
# This validates EE native grids and source identity before the long download.
# It is also a readable example of loading a cached observation for inference.
# It does not download an entire tile. The resulting rows are kept for reuse.

# %%
smoke_path = next((path for path in plan_paths if path.stem == "36NUL"), plan_paths[0])
smoke_candidates = pd.read_parquet(smoke_path).query("selected_count == 4")
if smoke_candidates.empty:
    raise ValueError("No complete stack in the small-check tile; inspect the short-window report")
# Prefer the pilot's Juba neighbourhood, away from a tile corner.
nearest = ((smoke_candidates.minx - 345000)**2 + (smoke_candidates.miny - 536000)**2).idxmin()
smoke_plan = smoke_candidates.loc[nearest]
smoke_window = Window(smoke_plan.tile, int(smoke_plan.minx), int(smoke_plan.miny))
smoke_captures = [(smoke_plan[f"asset_{rank}"], smoke_plan[f"product_{rank}"]) for rank in range(4)]
smoke_destination = PIXEL_CACHE / smoke_plan.tile / f"{smoke_plan.tile}.sqlite"
if ON_HPC and not os.environ.get("SLURM_JOB_ID"):
    raise RuntimeError("Use a Slurm compute kernel for pixel downloads, not the login node")
with staged_shard(smoke_destination, STAGE_ROOT) as local:
    with observation_database(local) as connection:
        existing = {row[0] for row in connection.execute(
            "SELECT product_id FROM observations WHERE window_id=?", (smoke_window.key,))}
        missing = [capture for capture in smoke_captures if capture[1] not in existing]
        if missing:
            projections = native_projections([asset for asset, _ in missing], dict(missing))
            records = download_observations(smoke_window, missing, projections, limiter)
            connection.executemany("INSERT INTO observations VALUES (?, ?, ?, ?, ?)", records)
            connection.commit()
        metadata, payload = connection.execute(
            "SELECT metadata, payload FROM observations WHERE window_id=? AND product_id=?",
            (smoke_window.key, smoke_captures[0][1]),
        ).fetchone()
        tensor = observation_tensor(payload, json.loads(metadata))
        assert tensor.shape == (12, 160, 160)
        print(smoke_window.key, tensor.shape, f"{len(payload) / 1e6:.3f} MB compressed observation")

# %% [markdown]
# ## Download all selected tiles and dates
#
# **This cell starts the full pixel download.** Up to 32 workers share a
# 90 requests/second limiter; only this main thread writes SQLite. The inner
# progress bar counts **windows**, usually four captures in one request for
# one target date. EE's default concurrency quota is 40, separately from its
# 100 requests/second rate quota; multi-second requests cannot sustain 100/s
# with 40 in flight. Only one archive writer should consume the shared quota.
# One MGRS tile is processed across every requested date in a single local
# database, then copied back atomically. Two 20 km blocks keep the queue fed.
# Existing window/product keys are skipped, including keys
# downloaded for dates no longer listed above. A new date never deletes older
# imagery. Do not run this alongside another archive writer sharing EE quota.
#
# Neighbouring granules from the same datatake fill masked halo pixels, keeping
# valid primary pixels and all native grids unchanged. Exact constituent source
# IDs/products are retained in the cache and frozen halo catalogue. An actual
# core gap or excessive missing halo is excluded for that window and replaced
# by the next most recent cloud-acceptable capture. Small holes and bounded
# halo gaps are masked on disk and padded in RAM; good captures are retained.
# Rejected sources are listed in `capture_rejections.parquet`; unresolved
# windows stay in `download_failures.parquet`. No source version is substituted
# silently. Plans alone are not completion flags.
#
# Per-block output includes request/packing and SQLite times; tile output
# reports staging, validation and publication once per MGRS. Overall windows/s uses total
# elapsed time so prefetch bursts do not inflate the rate. Individual shard
# elapsed times overlap and must not be summed. Worker timings cover completed
# windows, include the EE client's retries, and are not wall-time shares.
# The 32-worker end-to-end rate is not benchmarked. The endpoint stays unchanged.
# [EE quotas](https://developers.google.com/earth-engine/guides/usage).

# %%
if ON_HPC and not os.environ.get("SLURM_JOB_ID"):
    raise RuntimeError("Use a Slurm compute kernel for pixel downloads, not the login node")
failures, rejection_rows, throughput_rows, tile_timing_rows = [], [], [], []
downloaded = reused = processed_windows = 0
run_started = time.perf_counter()
with ThreadPoolExecutor(max_workers=DOWNLOAD_WORKERS) as pool:
    for tile in tqdm(MGRS_TILES, desc="Download tiles"):
        paths = {path.parent.name: path for path in plan_paths if path.stem == tile}
        plans = {day: pd.read_parquet(path).set_index("window_id", drop=False)
                 for day, path in paths.items()}
        needed = tile_observations(list(paths.values()))
        if needed.empty:
            continue
        destination = PIXEL_CACHE / tile / f"{tile}.sqlite"
        existing = cached_observations(destination)
        if existing is not None and all(
                key in existing for key in zip(needed.window_id, needed.product_id)):
            reused += len(needed)
            continue
        tile_metadata_started = time.perf_counter()
        print(f"{tile}: preparing source products and halo neighbours once for the whole tile…")
        catalog = catalogs[tile]
        inventory = captures.loc[captures.mgrs_tile == tile]
        quality_group = {name: np.asarray(quality[tile][name][:])
                         for name in ("x", "y", "bad_pct_1km")}
        quality_group["capture_id"] = np.asarray(quality[tile]["mpc_item_id"][:])
        # Include older acquisitions AND their alternative processing versions;
        # a rejected preferred version must not expose an unprepared asset.
        eligible = inventory.loc[(inventory.datetime >= pd.Timestamp(start))
                                 & (inventory.datetime < pd.Timestamp(end))]
        expected = fallback_source_products(eligible, catalog)
        expected.update(dict(zip(needed.asset_id, needed.product_id)))
        projection_cache = tile_sources(tile, quality_group, expected, start, end)
        print(f"{tile}: source metadata ready in {time.perf_counter()-tile_metadata_started:.1f}s")
        shard_iterator = iter(needed.groupby("shard", sort=True))
        queue, exhausted = [], False
        tile_phase = {}
        # One database stays local throughout this MGRS tile. Processing blocks
        # only bound the queue; they never stage or publish separate databases.
        with staged_shard(destination, STAGE_ROOT, tile_phase) as local, observation_database(local) as connection:
            existing = set(connection.execute("SELECT window_id, product_id FROM observations"))
            by_window = {}
            for window_id, product in existing:
                by_window.setdefault(window_id, set()).add(product)
            while queue or not exhausted:
                while len(queue) < PREFETCH_SHARDS and not exhausted:
                    try:
                        shard, shard_rows = next(shard_iterator)
                    except StopIteration:
                        exhausted = True
                        break
                    begun = time.perf_counter()
                    if all(key in existing for key in zip(shard_rows.window_id, shard_rows.product_id)):
                        reused += len(shard_rows)
                        continue
                    missing = shard_rows.loc[[key not in existing for key in
                                             zip(shard_rows.window_id, shard_rows.product_id)]]
                    reused += len(shard_rows) - len(missing)
                    futures = {}
                    for window_id, rows in missing.groupby("window_id", sort=False):
                        first = rows.iloc[0]
                        window = Window(tile, int(first.minx), int(first.miny))
                        stacks = {day: frame.loc[window_id].copy() for day, frame in plans.items()
                                  if window_id in frame.index and frame.loc[window_id, "selected_count"] == 4}
                        future = pool.submit(fetch_window_stacks, window, stacks,
                                             by_window.get(window_id, set()), projection_cache,
                                             limiter, quality_group, inventory, catalog)
                        futures[future] = window_id
                    queue.append({"shard": shard, "begun": begun, "futures": futures})
                if not queue:
                    continue
                state = queue.pop(0)
                shard = state["shard"]
                drain_started = time.perf_counter()
                shard_timings = {name: 0.0 for name in (
                    "requests", "prepare_seconds", "pacing_seconds", "ee_seconds", "packing_seconds")}
                sqlite_seconds = 0.0
                completed_windows = shard_observations = 0
                plan_updates = {}
                for future in tqdm(as_completed(state["futures"]), total=len(state["futures"]),
                                   desc=shard, unit="window", leave=False):
                    window_id = state["futures"][future]
                    try:
                        records, timings, updates, rejected = future.result()
                    except Exception as error:
                        failures.append({"tile": tile, "shard": shard, "window_id": window_id,
                                         "error": str(error)})
                        continue
                    before_write = time.perf_counter()
                    connection.executemany("INSERT INTO observations VALUES (?, ?, ?, ?, ?)", records)
                    completed_windows += 1
                    if completed_windows % COMMIT_WINDOWS == 0:
                        connection.commit()
                    sqlite_seconds += time.perf_counter() - before_write
                    existing.update((record[0], record[1]) for record in records)
                    downloaded += len(records)
                    shard_observations += len(records)
                    processed_windows += 1
                    for name in shard_timings:
                        shard_timings[name] += timings[name]
                    for day, fields in updates.items():
                        plan_updates.setdefault(day, {})[window_id] = fields
                        if fields["selected_count"] < 4:
                            failures.append({"tile": tile, "shard": shard, "window_id": window_id,
                                             "error": f"Only {fields['selected_count']}/4 usable captures for {day}"})
                    rejection_rows.extend({"tile": tile, "window_id": window_id, **row} for row in rejected)
                before_write = time.perf_counter()
                connection.commit()
                sqlite_seconds += time.perf_counter() - before_write
                for day, changes in plan_updates.items():
                    path = paths[day]
                    backup = path.with_name(path.stem + ".before-halo-repair.parquet")
                    if not backup.exists():
                        shutil.copyfile(path, backup)
                    for window_id, fields in changes.items():
                        for column, value in fields.items():
                            plans[day].loc[window_id, column] = value
                    temporary = path.with_suffix(".parquet.part")
                    plans[day].reset_index(drop=True).to_parquet(temporary, index=False)
                    temporary.replace(path)
                elapsed = time.perf_counter() - state["begun"]
                mean_ee = shard_timings["ee_seconds"] / max(1, shard_timings["requests"])
                overall_rate = processed_windows / (time.perf_counter() - run_started)
                throughput_rows.append({"tile": tile, "shard": shard, "workers": DOWNLOAD_WORKERS,
                                        "elapsed_seconds": elapsed, "completed_windows": completed_windows,
                                        "new_observations": shard_observations, "sqlite_seconds": sqlite_seconds,
                                        "drain_seconds": time.perf_counter()-drain_started,
                                        "overall_windows_per_second": overall_rate,
                                        **shard_timings})
                pd.DataFrame(throughput_rows).to_parquet(PLAN_ROOT / "download_throughput.parquet", index=False)
                pd.DataFrame(rejection_rows, columns=["tile", "window_id", "asset_id", "product_id", "reason"]).to_parquet(
                    PLAN_ROOT / "capture_rejections.parquet", index=False)
                pd.DataFrame(failures, columns=["tile", "shard", "window_id", "error"]).to_parquet(
                    PLAN_ROOT / "download_failures.parquet", index=False)
                print(f"{shard}: overall {overall_rate:.1f} windows/s; source {mean_ee:.2f}s/read; "
                      f"SQLite {sqlite_seconds:.2f}s; "
                      f"{sum(map(len,plan_updates.values()))} stacks repaired")
        tile_timing_rows.append({"tile": tile, **tile_phase})
        pd.DataFrame(tile_timing_rows).to_parquet(PLAN_ROOT / "tile_io_timings.parquet", index=False)
        print(f"{tile}: tile published; stage {tile_phase.get('stage_seconds',0):.2f}s; "
              f"check {tile_phase.get('quick_check_seconds',0):.2f}s; "
              f"publish {tile_phase.get('publish_seconds',0):.2f}s")
pd.DataFrame(failures, columns=["tile", "shard", "window_id", "error"]).to_parquet(
    PLAN_ROOT / "download_failures.parquet", index=False)
print(f"Finished: {downloaded:,} new / {reused:,} reused observations; {len(failures)} unresolved windows")
if failures:
    display(pd.DataFrame(failures))
    raise RuntimeError("Unresolved windows remain; see download_failures.parquet and cache readiness")


# %% [markdown]
# ## Check what is actually cached
#
# This checks keys, not just database-file existence. Each complete target-date
# stack must have all four exact products present. The report stays outside the
# cache and can be used before launching inference. Short selection windows
# remain explicit rather than being counted as downloaded or ready.

# %%
readiness = []
for tile in tqdm(MGRS_TILES, desc="Verify cached keys"):
    tile_database = PIXEL_CACHE / tile / f"{tile}.sqlite"
    tile_paths = [path for path in plan_paths if path.stem == tile]
    complete = any((pd.read_parquet(path, columns=["selected_count"]).selected_count == 4).any()
                   for path in tile_paths)
    available = cached_observations(tile_database) if complete else set()
    for path in tile_paths:
        plan = pd.read_parquet(path)
        ready = np.ones(len(plan), dtype=bool)
        for rank in range(4):
            ready &= np.array([key in available for key in zip(plan.window_id, plan[f"product_{rank}"])])
        readiness.append({"tile": tile, "target_date": path.parent.name,
                          "ready_windows": int(ready.sum()),
                          "short_selection": int((plan.selected_count < 4).sum()),
                          "pending_windows": int(((plan.selected_count == 4) & ~ready).sum())})
readiness = pd.DataFrame(readiness)
readiness.to_parquet(PLAN_ROOT / "cache_readiness.parquet", index=False)
display(readiness.groupby("target_date")[["ready_windows", "short_selection", "pending_windows"]].sum())
if readiness.ready_windows.sum() == 0:
    raise RuntimeError("No ready windows: inspect quality/source coverage; this is not a successful download")


# %% [markdown]
# ## Optional: retry short stacks after enabling halo padding
#
# Let the existing download finish before running this cell. Editing this file
# does not update the executing kernel. Reload the updated configuration/helper
# definitions and planning cells, run this cell once, then rerun download and
# readiness. Run this cell manually before the download stage, rather than
# using Run All to reach it.
# It restores only short stacks whose original pre-repair selection had four
# captures. Successful stacks and cached pixels stay reusable. Genuine core
# gaps can still fail and remain explicit. Do not run a second cache writer.

# %%
if list(PIXEL_CACHE.glob("*/*.lock")):
    raise RuntimeError("A pixel-cache writer is active; let it finish before restoring short stacks")
retry_rows = []
selection_columns = ["selected_count", *[f"{name}_{rank}" for rank in range(4)
                                         for name in ("asset", "product", "quality_product", "sensing")]]
for path in plan_paths:
    backup = path.with_name(path.stem + ".before-halo-repair.parquet")
    if not backup.exists():
        continue
    current = pd.read_parquet(path).set_index("window_id", drop=False)
    original = pd.read_parquet(backup).set_index("window_id", drop=False)
    retry_windows = current.index[(current.selected_count < 4)
                                  & original.selected_count.reindex(current.index).eq(4)]
    if len(retry_windows):
        current.loc[retry_windows, selection_columns] = original.loc[retry_windows, selection_columns]
        temporary = path.with_suffix(".parquet.part")
        current.reset_index(drop=True).to_parquet(temporary, index=False)
        temporary.replace(path)
        retry_rows.append({"tile": path.stem, "target_date": path.parent.name,
                           "restored_windows": len(retry_windows)})
print(f"Restored {sum(row['restored_windows'] for row in retry_rows):,} short stacks; rerun download and readiness")
if retry_rows:
    display(pd.DataFrame(retry_rows))
