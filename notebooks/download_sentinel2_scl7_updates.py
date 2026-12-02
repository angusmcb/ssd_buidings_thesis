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
#     display_name: Python3
#     language: python
#     name: python3
# ---

# %% [markdown]
# # Download the class-7 revised Sentinel-2 selections
#
# Resume the coverage-updated 2016/2019/2026 plans and rejection history from download job13917091, based on verified quality job13903474. Add missing exact products to the existing native SQLite cache. No inference or public publication. Coverage failures may revise these candidate plans; every rejection is retained. Source helpers below are copied from the established download notebook, so this notebook has no project imports.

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
import imagecodecs
import numpy as np
import pandas as pd
import zarr
from IPython.display import display
from requests.adapters import HTTPAdapter
from tqdm.auto import tqdm

import logging
import resource

HOME = Path.home()
ROOT = Path.cwd()
QUALITY_REPORT = HOME/'runs/quality-scl7-rebuild/13903474'
QUALITY_SOURCE = HOME/'scratch/ssd_rs/cache/sentinel2-quality-masks/mpc-l2a-v2-scl7-2016-2019-2026'
PIXEL_CACHE = HOME/'scratch/ssd_rs/cache/sentinel2-window-native-v1'
RUN = Path(os.environ.get('SSD_RS_DOWNLOAD_REPORT', HOME/'runs/sentinel2-scl7-downloads'))
PREVIOUS_RUN = HOME/'runs/sentinel2-scl7-downloads/13917091'
STAGE_ROOT = Path(os.environ.get('SSD_RS_DOWNLOAD_LOCAL', ROOT/'work/sentinel2-scl7-downloads'))
TARGET_DATES = ['2019-06-30','2026-06-30','2016-06-30']
ORIGINAL_PLANS = {
 '2016-06-30': HOME/'runs/sentinel2-window-downloads/target-2016-06-30/newest4-365d-rounded1pct-mpc-acquisition-direct',
 '2019-06-30': HOME/'runs/sentinel2-window-downloads/target-2019-06-30/newest4-365d-rounded1pct-mpc-acquisition',
 '2026-06-30': HOME/'runs/sentinel2-window-downloads/newest4-365d-rounded1pct',
}
REQUIRED_CAPTURES, LOOKBACK_DAYS, MAX_BAD_PERCENT = 4,365,1
MAX_HALO_HOLE_PIXELS, MAX_HALO_PADDING_PIXELS = 25,16
DOWNLOAD_WORKERS, REQUESTS_PER_SECOND = 32,90
COMMIT_WINDOWS = 16
EE_PROJECT = 'earthengine-experiment'
L2A_BANDS = ('B01','B02','B03','B04','B05','B06','B07','B08','B8A','B09','B11','B12')
NATIVE_BANDS = {10:('B02','B03','B04','B08'),20:('B05','B06','B07','B8A','B11','B12'),60:('B01','B09')}
EE_BANDS = ['B'+band[1:].lstrip('0') if band!='B8A' else band for band in L2A_BANDS]
COLLECTION = 'COPERNICUS/S2_SR_HARMONIZED'
for directory in [RUN,STAGE_ROOT]: directory.mkdir(parents=True,exist_ok=True)
logger=logging.getLogger('scl7-downloads');logger.setLevel(logging.INFO)
logger.addHandler(logging.FileHandler(RUN/'progress.log'))
def progress(*items):
 message=' '.join(map(str,items));print(message,flush=True);logger.info(message)



# %% [markdown]
# ## Native readers, validity checks and SQLite staging
#
# The established downloader helpers keep native10/20/60m grids, harmonized DN values, exact source identities and bounded halo padding. One writer publishes each tile atomically after all three dates. Known rejections seed fallback selection.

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
    for attempt in range(12):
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
                # the bounded retry budget if registration is
                # genuinely absent.
                "not registered to use earth engine",
                "not signed up for earth engine",
                "project is not registered"))
            if attempt == 11 or not transient:
                raise
            time.sleep(min(60.0, (2.0 ** attempt) * (0.5 + random.random())))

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
    excluded = set(known_rejections.get(window.key, set()))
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


# %% [markdown]
# ## Read the frozen experiment and stage quality metadata
#
# Candidate plans are copied to this backed-up download run. Existing plans here are retained for resume; source quality and comparison plans are never overwritten. Original and newly discovered rejections stay available separately.

# %%

if not os.environ.get('SLURM_JOB_ID'):
 raise RuntimeError('Run spectral downloads on a Slurm compute node, not a login node')
soft,hard=resource.getrlimit(resource.RLIMIT_NOFILE)
if soft<8192: resource.setrlimit(resource.RLIMIT_NOFILE,(min(8192,hard),hard))
assert resource.getrlimit(resource.RLIMIT_NOFILE)[0]>=8192
locks=list(PIXEL_CACHE.glob('*/*.lock'))
if locks: raise RuntimeError(f'Existing cache writer locks: {locks}; investigate before continuing')
verified=json.loads((QUALITY_REPORT/'summary.json').read_text())
assert verified['tiles']==106 and verified['acquisitions']==31311 and verified['tile_date_comparisons']==318
assert not verified['spectral_downloads_started']
QUALITY_DIR=STAGE_ROOT/'quality'
QUALITY_DIR.mkdir(exist_ok=True)
if not (QUALITY_DIR/'quality.zarr').exists():
 shutil.copytree(QUALITY_SOURCE/'quality.zarr',QUALITY_DIR/'quality.zarr')
if not (QUALITY_DIR/'captures.parquet').exists():
 shutil.copyfile(QUALITY_SOURCE/'captures.parquet',QUALITY_DIR/'captures.parquet')
quality=zarr.open_group(QUALITY_DIR/'quality.zarr',mode='r')
captures=pd.read_parquet(QUALITY_DIR/'captures.parquet')
captures['capture_id']=captures.mpc_item_id
captures['product_id']=captures['s2:product_uri'].str.removesuffix('.SAFE')
captures['datetime']=pd.to_datetime(captures.datetime,utc=True).dt.tz_localize(None)
MGRS_TILES=sorted(quality.group_keys());assert len(MGRS_TILES)==106
MGRS_TILES=['36NWP']+[tile for tile in MGRS_TILES if tile!='36NWP']
for day in TARGET_DATES:
 folder=RUN/day;folder.mkdir(exist_ok=True)
 for tile in MGRS_TILES:
  source_plan=PREVIOUS_RUN/day/f'{tile}.parquet'
  destination=folder/f'{tile}.parquet'
  if not destination.exists(): shutil.copyfile(source_plan,destination)
  start=(pd.Timestamp(day)-pd.Timedelta(days=LOOKBACK_DAYS)).date().isoformat()
  assert (ORIGINAL_PLANS[day]/'catalogs'/f'{tile}_{start}_{day}.parquet').is_file()
# Every original log remains untouched. This run's records append on rerun.
rejection_path=RUN/'capture_rejections.parquet'
previous_rejections=PREVIOUS_RUN/'capture_rejections.parquet'
rejection_rows=pd.read_parquet(rejection_path if rejection_path.exists() else previous_rejections).to_dict('records')
retained_rejections={day:pd.read_parquet(root/'capture_rejections.parquet') for day,root in ORIGINAL_PLANS.items()}
for tile in MGRS_TILES:
 for day in TARGET_DATES:
  plan=pd.read_parquet(RUN/day/f'{tile}.parquet')
  assert len(plan)==10000 and plan.window_id.is_unique
size=sum(p.stat().st_size for p in PIXEL_CACHE.glob('*/*.sqlite'))
progress('PREFLIGHT',len(MGRS_TILES),'tiles; existing cache bytes',size,'estimated additions GiB',259.36)
progress('Only spectral downloads/cache additions; no inference or publication')


# %% [markdown]
# ## Connect to the existing Earth Engine account
#
# 2019 and2026 keep the frozen EE source products;2016 keeps exact MPC COG products. Shared request pacing is90calls/s and32threads, below EE concurrent-request quota. No credentials enter scratch or reports.

# %%

os.environ.setdefault('GOOGLE_APPLICATION_CREDENTIALS',str(HOME/'google-auth.json'))
credentials,_=google.auth.default(scopes=['https://www.googleapis.com/auth/earthengine'])
ee.Initialize(credentials=credentials,project=EE_PROJECT)
ee.data.setDeadline(120000)
ee.data._get_state().requests_session.mount('https://',HTTPAdapter(pool_connections=DOWNLOAD_WORKERS+8,pool_maxsize=DOWNLOAD_WORKERS+8))
assert ee.Number(1).getInfo()==1
mpc_session=requests.Session();mpc_items,mpc_token={},{}
mpc_metadata_lock=threading.Lock();mpc_readers=threading.local()
limiter=RateLimiter(REQUESTS_PER_SECOND)
progress('Earth Engine authentication checked; MPC uses public signed COG access')


# %% [markdown]
# ## Download missing observations
#
# This cell starts downloads. Each tile database is staged once for all dates. Only the main thread writes SQLite. Initial complete stacks alone enter downloads; coverage failures select older class-7-acceptable captures and may leave explicit short stacks. A hard node loss can lose the current tile’s unpublished rows; committed previous tiles remain reusable. Do not start another imagery writer.

# %%

failures=[];timing_rows=[];downloaded=0;run_started=time.perf_counter()
fields=['selected_count',*[f'{name}_{rank}' for rank in range(4) for name in ('asset','product','quality_product','sensing')]]
for tile in MGRS_TILES:
 paths=[RUN/day/f'{tile}.parquet' for day in TARGET_DATES]
 needed=tile_observations(paths)
 destination=PIXEL_CACHE/tile/f'{tile}.sqlite'
 available=cached_observations(destination)
 missing_count=sum(key not in available for key in zip(needed.window_id,needed.product_id))
 if missing_count==0:
  progress('REUSED TILE',tile);continue
 # Budget one local database, journal/payload headroom and metadata. Shared .part
 # publication is on the destination filesystem, not a second local copy.
 required=destination.stat().st_size+missing_count*1024**2+5*1024**3
 if shutil.disk_usage(STAGE_ROOT).free<required:
  raise RuntimeError(f'{tile}: insufficient node-local space; need {required}bytes')
 group={name:np.asarray(quality[tile][name][:]) for name in ('x','y','bad_pct_1km')}
 group['capture_id']=np.asarray(quality[tile]['mpc_item_id'][:])
 inventory=captures.loc[captures.mgrs_tile.eq(tile)]
 tile_timings={};progress('STAGING',tile,'missing candidate observations',missing_count)
 # The atomic tile lock and publication protocol are unchanged from the
 # established downloader. All three dates share this one local copy.
 with staged_shard(destination,STAGE_ROOT,tile_timings) as local:
  with observation_database(local) as connection:
   available=set(connection.execute('SELECT window_id,product_id FROM observations'))
   by_window={}
   for window_id,product in available: by_window.setdefault(window_id,set()).add(product)
   for day in TARGET_DATES:
    IMAGERY_SOURCE='mpc' if day=='2016-06-30' else 'earth_engine'
    PLAN_ROOT=RUN/'source-metadata'/day;PLAN_ROOT.mkdir(parents=True,exist_ok=True)
    start=(pd.Timestamp(day)-pd.Timedelta(days=LOOKBACK_DAYS)).date().isoformat();end=day
    catalog=pd.read_parquet(ORIGINAL_PLANS[day]/'catalogs'/f'{tile}_{start}_{end}.parquet')
    # Reuse frozen neighbouring EE catalogues where available; the helper only
    # fetches absent metadata, never silently substitutes an exact product.
    old_halo=ORIGINAL_PLANS[day]/'halo-catalogs'/f'{tile}_{start}_{end}.parquet'
    new_halo=PLAN_ROOT/'halo-catalogs'/old_halo.name
    if old_halo.exists() and not new_halo.exists():
     new_halo.parent.mkdir(exist_ok=True);shutil.copyfile(old_halo,new_halo)
    path=RUN/day/f'{tile}.parquet'
    plan=pd.read_parquet(path).set_index('window_id',drop=False)
    wanted=tile_observations([path]);missing=wanted.loc[[key not in available for key in zip(wanted.window_id,wanted.product_id)]]
    if missing.empty: progress('REUSED DATE',tile,day);continue
    known=retained_rejections[day].loc[retained_rejections[day].tile.eq(tile)]
    known_rejections={key:set(rows.product_id) for key,rows in known.groupby('window_id')}
    for row in rejection_rows:
     if row['tile']==tile and row['target_date']==day:
      known_rejections.setdefault(row['window_id'],set()).add(row['product_id'])
    eligible=inventory.loc[inventory.datetime.ge(start)&inventory.datetime.lt(end)]
    expected=fallback_source_products(eligible,catalog)
    expected.update(dict(zip(missing.asset_id,missing.product_id)))
    progress('SOURCE METADATA',tile,day,len(expected),'products; missing',len(missing))
    projections=tile_sources(tile,group,expected,start,end)
    # Two genuine first-window downloads (one EE, one MPC) provide native-grid
    # boundary checks before the thread pool. Their rows immediately enter the
    # same cache and are not downloaded again. Each is <=4 observations/~2.7MB
    # returned arrays; MPC may read larger compressed COG blocks over HTTP.
    pilot_done=RUN/f'pilot-{IMAGERY_SOURCE}.json'
    if not pilot_done.exists():
     first=missing.iloc[0];window=Window(tile,int(first.minx),int(first.miny));begun=time.perf_counter()
     records,timings,updates,rejected=fetch_window_stacks(window,{day:plan.loc[window.key].copy()},by_window.get(window.key,set()),projections,limiter,group,inventory,catalog)
     connection.executemany('INSERT INTO observations VALUES(?,?,?,?,?)',records);connection.commit()
     for record in records:
      available.add((record[0],record[1]));by_window.setdefault(record[0],set()).add(record[1])
      tensor=observation_tensor(record[4],json.loads(record[3]));assert tuple(tensor.shape)==(12,160,160)
     for _,changes in updates.items():
      for column,value in changes.items(): plan.loc[window.key,column]=value
     rejection_rows.extend(dict(tile=tile,target_date=day,window_id=window.key,**row) for row in rejected)
     downloaded+=len(records)
     temporary=path.with_suffix('.parquet.part');plan.reset_index(drop=True).to_parquet(temporary,index=False);temporary.replace(path)
     pilot_done.write_text(json.dumps(dict(tile=tile,day=day,window_id=window.key,observations=len(records),seconds=time.perf_counter()-begun,compressed_bytes=sum(len(r[4]) for r in records)),indent=2))
     pd.DataFrame(rejection_rows,columns=['tile','target_date','window_id','asset_id','product_id','reason']).drop_duplicates().to_parquet(rejection_path,index=False)
     progress('PILOT PASSED',tile,day,window.key,'new records',len(records))
     wanted=tile_observations([path]);missing=wanted.loc[[key not in available for key in zip(wanted.window_id,wanted.product_id)]]
    # One processing block at a time bounds pending payloads and keeps the
    # researcher-visible progress tied to durable, committed window batches.
    with ThreadPoolExecutor(max_workers=DOWNLOAD_WORKERS) as pool:
     for shard,rows in missing.groupby('shard',sort=True):
      begun=time.perf_counter();futures={};new_rows=0
      for window_id,window_rows in rows.groupby('window_id',sort=False):
       first=window_rows.iloc[0];window=Window(tile,int(first.minx),int(first.miny))
       future=pool.submit(fetch_window_stacks,window,{day:plan.loc[window_id].copy()},by_window.get(window_id,set()),projections,limiter,group,inventory,catalog)
       futures[future]=window_id
      completed=0
      for future in as_completed(futures):
       window_id=futures[future]
       try: records,timings,updates,rejected=future.result()
       except Exception as error:
        failures.append(dict(tile=tile,target_date=day,window_id=window_id,error=str(error)[:1000]));continue
       connection.executemany('INSERT INTO observations VALUES(?,?,?,?,?)',records)
       for record in records:
        available.add((record[0],record[1]));by_window.setdefault(record[0],set()).add(record[1])
       new_rows+=len(records);downloaded+=len(records);completed+=1
       if completed%COMMIT_WINDOWS==0: connection.commit()
       for _,changes in updates.items():
        for column,value in changes.items(): plan.loc[window_id,column]=value
       rejection_rows.extend(dict(tile=tile,target_date=day,window_id=window_id,**row) for row in rejected)
      connection.commit()
      temporary=path.with_suffix('.parquet.part');plan.reset_index(drop=True).to_parquet(temporary,index=False);temporary.replace(path)
      pd.DataFrame(rejection_rows,columns=['tile','target_date','window_id','asset_id','product_id','reason']).drop_duplicates().to_parquet(rejection_path,index=False)
      pd.DataFrame(failures,columns=['tile','target_date','window_id','error']).to_parquet(RUN/'download_failures.parquet',index=False)
      timing_rows.append(dict(tile=tile,target_date=day,shard=shard,seconds=time.perf_counter()-begun,new_observations=new_rows,completed_windows=completed))
      pd.DataFrame(timing_rows).to_csv(RUN/'download-progress.csv',index=False)
      progress('COMMITTED',tile,day,shard,'observations',new_rows,'seconds',round(time.perf_counter()-begun,1),'total new',downloaded)
    progress('DATE DOWNLOADED',tile,day)
  # staged_shard validates and atomically publishes after the connection closes.
 progress('PUBLISHED TILE',tile,json.dumps(tile_timings))
 # Avoid carrying a whole country's MPC item dictionaries between tiles.
 mpc_items.clear()
progress('DOWNLOAD LOOP ENDED','new observations',downloaded,'network failures',len(failures))


# %% [markdown]
# ## Verify the updated cache
#
# Every complete final stack must have all four exact product keys. Short stacks remain explicit; pending complete stacks cause failure. Inference requires these updated, coverage-validated plans.

# %%

readiness=[]
for tile in MGRS_TILES:
 available=cached_observations(PIXEL_CACHE/tile/f'{tile}.sqlite')
 for day in TARGET_DATES:
  plan=pd.read_parquet(RUN/day/f'{tile}.parquet');ready=plan.selected_count.eq(4).to_numpy(copy=True)
  for rank in range(4): ready&=np.array([key in available for key in zip(plan.window_id,plan[f'product_{rank}'])])
  readiness.append(dict(tile=tile,target_date=day,ready_windows=int(ready.sum()),short_selection=int(plan.selected_count.lt(4).sum()),pending_windows=int((plan.selected_count.eq(4)&~ready).sum())))
readiness=pd.DataFrame(readiness);readiness.to_parquet(RUN/'cache_readiness.parquet',index=False)
totals=readiness.groupby('target_date').sum(numeric_only=True).reset_index();totals.to_csv(RUN/'readiness-totals.csv',index=False)
display(totals)
if readiness.pending_windows.sum(): raise RuntimeError('Complete planned stacks still have missing observations; inspect readiness and failures')
summary=dict(tiles=106,date_tile_comparisons=len(readiness),new_observations=downloaded,elapsed_seconds=time.perf_counter()-run_started,readiness=totals.to_dict(orient='records'),quality_report=str(QUALITY_REPORT),plan_root=str(RUN),pixel_cache=str(PIXEL_CACHE),rejection_records=len(rejection_rows),network_failure_records=len(failures),inference_started=False,publication_performed=False)
(RUN/'summary.json').write_text(json.dumps(summary,indent=2));progress('VERIFIED DOWNLOADS',json.dumps(summary))

