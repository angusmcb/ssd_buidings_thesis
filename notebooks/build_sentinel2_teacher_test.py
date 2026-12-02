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
# # Expand the matched Sentinel-2 dataset with HOT validation projects
#
# Preserve the published Sentinel-2 `test` split exactly, and add `validation`
# from every other selected HOT project in the pinned teacher's train/validation
# splits. Reuse their original images, shifted OSM polygons and valid masks.
# Apply the teacher's current source/release/native-tile manual exclusions.
# Select HOT sources by `source_id`, since some numeric project IDs are null.
# Separate hard-negative and extra-OSM sources are outside this HOT expansion.
#
# Aweil and Juba West remain test projects. No tile from either project may
# enter validation. The existing 3,063 test records / 2,962 teacher windows are
# loaded from their published revision rather than regenerated. New records
# have validation-prefixed IDs; `teacher_index` is local to each dataset split.
# A Wayback publication date or OSM snapshot date never substitutes for capture.
#
# Query the **same release and zoom** with old-imagery's mosaic-footprint API.
# Rasterize dates onto the teacher's native pixel centres. A mixed-date tile
# gets **one record per capture date**, each with its own stack and mask. Masks
# must be disjoint; unknown, ambiguous or missing dates stay unresolved. Do not
# use a nearest date or the latest date for the whole tile. Mosaic metadata is
# provider evidence, not independent verification of each imagery pixel.
#
# For each dated part select the newest four distinct L2A acquisitions strictly
# before its date, within 365 days. This follows causal national inference and
# the trained model's four-view order; the original 16-view training builder
# had no lookback cap. Keep the cap explicit when comparing protocols. Do not
# use future captures to improve coverage. Capture dates are calendar days, so
# exclude the entire Esri day, whose acquisition time is unknown.
#
# Run planning cells first, then the bounded one-part pixel check, then the full
# build. The separate final publication cell uploads validation and updates the
# card; run it only after reviewing coverage. No Slurm submission occurs. Authenticate
# with HF_TOKEN / `hf auth login` and existing Earth Engine credentials. Use a
# CPU compute kernel for the build. The notebook runs with the installed
# dependencies alone; no repository checkout or project imports are needed.

# %%
from io import BytesIO
import json
import math
import os
import re
from pathlib import Path

import ee
import geopandas as gpd
import huggingface_hub as hub
import imagecodecs
import numpy as np
import old_imagery
import pandas as pd
import pyarrow.parquet as pq
import shapely
import xarray as xr
from affine import Affine
from datasets import Dataset, DatasetDict, Features, Image, List, Value, concatenate_datasets, load_dataset
from diskcache import Cache
from IPython.display import display
from rasterio.features import rasterize
from shapely.affinity import affine_transform
from tqdm.auto import tqdm

TEACHER_DATASET = 'angusmcb/hot-z17-projects'
TEACHER_REVISION = '12e792c0c8c1d6789f34283e2b6d3a19bcc5708b'
MATCHED_DATASET = 'angusmcb/sentinel2-teacher-test-by-date-600m'
MATCHED_TEST_REVISION = '5908552413c3186a4ffbd26e206894099299a0ab'
TEST_SOURCES = {'hot-58879-v1', 'hot-39969-v1'}
EXCLUSIONS_BUCKET_PATH = 'config/hot_project_tile_exclusions.csv'
# Include every dataset used by the evaluated checkpoint, including ancestors.
STUDENT_DATASETS = ['angusmcb/sentinel2-l2a-16-gee']
HF_BUCKET = 'angusmcb/ssd_rs'
QUALITY_PREFIX = 'sentinel2-quality-masks/mpc-l2a-v1/latest'
EE_COLLECTION = 'COPERNICUS/S2_SR_HARMONIZED'
EE_PROJECT = 'earthengine-experiment'
REQUIRED_CAPTURES = 4
LOOKBACK_DAYS = 365
MAX_BAD_PERCENT = 0  # Same rounded integer cloud rule as the student builder.
READ_SIDE_M = 600  # 60 native 10 m pixels; roughly 150 m context around the Esri tile.
MAX_INVALID_PIXELS = 2  # Union of invalid 10 m locations across all bands and four captures.
DOWNLOAD_WORKERS = 4  # Overlap the four captures of one record; keep requests bounded.
TEACHER_PIXELS = 256
METRIC_HALO_PIXELS = 4  # Match teacher unshifted test metrics; check checkpoint.
NATIVE_BANDS = {
    10: ['B2', 'B3', 'B4', 'B8'],
    20: ['B5', 'B6', 'B7', 'B8A', 'B11', 'B12'],
    60: ['B1', 'B9'],
}
BAND_ORDER = ['B1', 'B2', 'B3', 'B4', 'B5', 'B6',
              'B7', 'B8', 'B8A', 'B9', 'B11', 'B12']
KEY = ['source_id', 'release_id', 'zoom', 'tile_x', 'tile_y']
CACHE_ROOT = Path(os.environ.get('SSD_RS_CACHE_DIR', Path.home() / 'scratch/ssd_rs/cache')).expanduser()
DATA_ROOT = Path(os.environ.get('SSD_RS_DATA_DIR', Path.home() / 'scratch/ssd_rs/data')).expanduser()
REPORT_ROOT = Path.home() / 'reports/sentinel2-teacher-validation-by-date-600m'
OUTPUT_ROOT = DATA_ROOT / 'datasets/sentinel2-teacher-validation-test-by-date-600m'
QUALITY_DIR = CACHE_ROOT / 'sentinel2-quality-masks/mpc-l2a-v1/latest'
for directory in (REPORT_ROOT, QUALITY_DIR, OUTPUT_ROOT.parent):
    directory.mkdir(parents=True, exist_ok=True)
# Library caches are disposable; completed datasets and audit reports are not.
pixel_cache = Cache(CACHE_ROOT / 'sentinel2-teacher-test-600m-native-masks', size_limit=20 * 2**30)

# %% [markdown]
# ## Load selected HOT tiles and current manual exclusions
#
# The pinned teacher Parquets total about 346 MB. The preserved matched test
# is about 520 MB; normal Hub caching avoids repeat downloads.
# Exclusions use the exact source, release, zoom and native tile coordinates,
# matching `train_highres_model`. Save the CSV used beside the coverage report.
# Test remains protected even if the current review CSV contains test decisions.

# %%
existing_test = load_dataset(MATCHED_DATASET, revision=MATCHED_TEST_REVISION, split='test')
existing_test = existing_test.cast_column('image', Image(decode=False))
assert set(existing_test.unique('source_id')) == TEST_SOURCES
teacher_splits = load_dataset(TEACHER_DATASET, revision=TEACHER_REVISION)
assert set(teacher_splits['test'].unique('source_id')) == TEST_SOURCES
teacher_records = concatenate_datasets([
    teacher_splits[split].cast_column('image', Image(decode=False))
    for split in ('train', 'validation')
])
metadata = teacher_records.remove_columns('image').to_pandas()
metadata['original_split'] = (['train'] * len(teacher_splits['train'])
                              + ['validation'] * len(teacher_splits['validation']))
exclusions_path = REPORT_ROOT / 'hot_project_tile_exclusions.csv'
hub.download_bucket_files(HF_BUCKET, [(EXCLUSIONS_BUCKET_PATH, exclusions_path)],
                          raise_on_missing_files=True)
exclusions = pd.read_csv(exclusions_path, keep_default_na=False,
                         dtype={'source_id': str, 'release_id': str})


def validation_selection(metadata, exclusions, test_sources):
    hot = metadata.source_id.str.startswith('hot-')
    protected = metadata.source_id.isin(test_sources)
    excluded = pd.MultiIndex.from_frame(metadata[KEY]).isin(
        pd.MultiIndex.from_frame(exclusions[KEY]))
    return hot & ~protected & ~excluded


keep = validation_selection(metadata, exclusions, TEST_SOURCES)
selection_report = metadata[KEY + ['original_split']].copy()
selection_report['selected_validation'] = keep
selection_report.to_parquet(REPORT_ROOT / 'teacher-selection.parquet', index=False)
teacher_records = teacher_records.select(np.flatnonzero(keep))
teacher = teacher_records.remove_columns('image').to_pandas()
teacher['teacher_index'] = np.arange(len(teacher))
assert not teacher.empty and not teacher.duplicated(KEY).any()
assert teacher.zoom.eq(17).all() and teacher.provider.eq('esri').all()
assert teacher.tile_scheme.eq('WebMercatorQuad').all()
assert not set(teacher.source_id) & TEST_SOURCES
print(f'{len(teacher):,} validation tiles from {teacher.source_id.nunique()} HOT projects')
print('Excluded HOT tiles:', int((metadata.source_id.str.startswith('hot-')
                                 & ~metadata.source_id.isin(TEST_SOURCES) & ~keep).sum()))
display(teacher.groupby('source_id').size().rename('teacher_validation_tiles'))

def tile_bounds(tile_x, tile_y, zoom=17):
    span = 40_075_016.68557849 / 2**zoom
    west = -20_037_508.342789244 + tile_x * span
    north = 20_037_508.342789244 - tile_y * span
    return west, north - span, west + span, north


def world_geometry(local, bounds):
    west, south, east, north = bounds
    return affine_transform(local, [east - west, 0, 0, south - north, west, north])


teacher_bounds = [tile_bounds(row.tile_x, row.tile_y) for row in teacher.itertuples()]
valid_world = [world_geometry(shapely.from_wkt(wkt), bounds)
               for wkt, bounds in zip(teacher.valid_polygon_wkt, teacher_bounds)]
areas = gpd.GeoDataFrame(teacher, geometry=valid_world, crs=3857)
display(teacher.groupby(['source_id', 'release_id', 'capture_date'], dropna=False).size())

# %% [markdown]
# ## Audit the evaluated student's training and validation geography
#
# Read only geometry columns with Parquet HTTP ranges, not imagery. Pin the
# current revisions in the report. Replace these with actual training revisions
# when known: current splits cannot certify unrecorded historical ancestry.
# All selected HOT validation tiles remain in the coverage denominator.
# Overlap flags distinguish this teacher cohort from a clean student holdout;
# validation assignment alone does not establish independence. Both score-area and input-context
# overlaps are reported. Here the primary flag uses any positive-area overlap
# with the original valid teacher region; context overlap is a separate flag.

# %%
api = hub.HfApi()
filesystem = hub.HfFileSystem()
student_revisions = {}
exposed_geometries = []
for repository in STUDENT_DATASETS:
    info = api.dataset_info(repository)
    student_revisions[repository] = info.sha
    for file in info.siblings:
        if not file.rfilename.endswith('.parquet'):
            continue
        if not Path(file.rfilename).name.startswith(('train-', 'validation-')):
            continue
        remote = f'datasets/{repository}@{info.sha}/{file.rfilename}'
        with filesystem.open(remote, 'rb', block_size=65536) as stream:
            geometry_wkts = pq.read_table(stream, columns=['geometry'])['geometry'].to_pylist()
        exposed_geometries.extend(shapely.from_wkt(geometry_wkts))
assert exposed_geometries, 'No student training/validation geometry found'
exposed = gpd.GeoSeries(exposed_geometries, crs=4326).to_crs(3857).union_all()
areas['student_score_overlap'] = [g.intersection(exposed).area > 0 for g in areas.geometry]
print('Teacher rows overlapping student train/validation:', areas.student_score_overlap.sum())

# %% [markdown]
# ## Resolve capture dates on the original teacher grid
#
# Request unsimplified footprints so simplification cannot move date seams.
# Every valid native pixel belongs to exactly one date or the unresolved mask.
# Different dates that cover one pixel are ambiguous, even if centre metadata
# has a date. Repeated footprints with the same date are unioned. Missing
# footprint dates stay unresolved. Do not fall back to the tile-centre date.
# Keep the original WKT labels and mask unchanged; part masks are additional
# date-selection masks. The metric edge halo is applied later to both models.

# %%
def date_masks(valid_wkt, bounds, footprints, pixels=256):
    west, south, east, north = bounds
    transform = Affine((east-west)/pixels, 0, west, 0, (south-north)/pixels, north)
    local_transform = Affine.scale(1 / pixels)
    valid = rasterize([(shapely.from_wkt(valid_wkt), 1)], out_shape=(pixels, pixels),
                      transform=local_transform, dtype='uint8').astype(bool)
    masks = {}
    for day, group in footprints.dropna(subset=['capture_date']).groupby('capture_date'):
        geometry = group.geometry.union_all()
        mask = rasterize([(geometry, 1)], out_shape=(pixels, pixels),
                         transform=transform, dtype='uint8').astype(bool) & valid
        if mask.any():
            masks[pd.Timestamp(day).date().isoformat()] = mask
    # Undated source geometry overlapping a dated pixel is also ambiguous.
    undated = footprints.loc[footprints.capture_date.isna()]
    unknown = np.zeros_like(valid)
    if not undated.empty:
        unknown = rasterize([(undated.geometry.union_all(), 1)], out_shape=(pixels, pixels),
                            transform=transform, dtype='uint8').astype(bool)
    count = sum(m.astype(np.uint16) for m in masks.values()) if masks else np.zeros_like(valid)
    masks = {day: mask & (count == 1) & ~unknown for day, mask in masks.items()}
    masks = {day: mask for day, mask in masks.items() if mask.any()}
    resolved = np.logical_or.reduce(list(masks.values())) if masks else np.zeros_like(valid)
    return masks, valid & ~resolved


footprints_by_release = {}
for release, group in areas.groupby('release_id'):
    aoi = gpd.GeoSeries([group.geometry.union_all()], crs=3857).to_crs(4326).iloc[0]
    footprints = old_imagery.esri_mosaic_as_of(
        aoi, 17, release, simplify=False, max_footprints=100_000,
        cache_dir=CACHE_ROOT / 'old-imagery',
    )
    assert footprints.crs.to_epsg() == 4326
    assert footprints.release_id.eq(release).all() and footprints.zoom.eq(17).all()
    footprints['capture_date'] = pd.to_datetime(footprints.capture_date).dt.normalize()
    footprints = footprints.to_crs(3857)
    footprints.to_file(REPORT_ROOT / f'{release}-dates.gpkg', layer='capture_dates', driver='GPKG')
    footprints_by_release[release] = footprints

part_masks = {}
unresolved_masks = {}
part_rows = []
for row, bounds in zip(areas.itertuples(), teacher_bounds):
    footprints = footprints_by_release[row.release_id]
    local = footprints.loc[footprints.intersects(shapely.box(*bounds))]
    masks, unresolved = date_masks(row.valid_polygon_wkt, bounds, local, TEACHER_PIXELS)
    unresolved_masks[row.teacher_index] = unresolved
    for day, mask in masks.items():
        part_id = f'validation:{row.teacher_index}:{day}'
        part_masks[part_id] = mask
        part_rows.append(dict(part_id=part_id, teacher_index=row.teacher_index,
                              capture_date=day, dated_pixels=int(mask.sum())))
parts = pd.DataFrame(part_rows, columns=['part_id', 'teacher_index', 'capture_date', 'dated_pixels'])
assert not parts.empty, 'No dated teacher pixels; inspect mosaic metadata'
teacher['unresolved_date_pixels'] = [int(unresolved_masks[i].sum()) for i in teacher.teacher_index]
display(parts.groupby('capture_date').agg(parts=('part_id', 'size'), pixels=('dated_pixels', 'sum')))
print('Tiles with unresolved date pixels:', teacher.unresolved_date_pixels.gt(0).sum())

# %% [markdown]
# ## Fetch the existing quality inventory and choose native UTM windows
#
# Quality is authoritative MPC SCL metadata. Accept every intersected 1 km cell
# in the **whole input window**, not just the tile centre. This is conservative
# around partial cells and more restrictive than the training builder's centre
# lookup. Rounded zero is not proof of literally zero cloud pixels. Missing SCL
# (255) never qualifies. Use the quality grid's UTM zone, including zone seams;
# select one nominal MGRS tile containing the whole window, or report a gap.

# %%
if not (QUALITY_DIR / 'captures.parquet').exists():
    hub.download_bucket_files(HF_BUCKET,
        [(f'{QUALITY_PREFIX}/captures.parquet', QUALITY_DIR / 'captures.parquet')],
        raise_on_missing_files=True)
if not (QUALITY_DIR / 'quality.zarr').exists():
    hub.sync_bucket(source=f'hf://buckets/{HF_BUCKET}/{QUALITY_PREFIX}/quality.zarr',
                    dest=str(QUALITY_DIR / 'quality.zarr'))
inventory = pd.read_parquet(QUALITY_DIR / 'captures.parquet')
inventory['datetime'] = pd.to_datetime(inventory.datetime, utc=True).dt.tz_localize(None)
quality_tiles = {}
for tile in sorted(inventory.mgrs_tile.unique()):
    quality_tiles[tile] = xr.open_zarr(str(QUALITY_DIR / 'quality.zarr'), group=tile, consolidated=False)
nominal_tiles = {
    tile: shapely.box(float(q.x.min()) - 500, float(q.y.min()) - 500,
                      float(q.x.max()) + 500, float(q.y.max()) + 500)
    for tile, q in quality_tiles.items()
}

windows = {}
for row in tqdm(areas.itertuples(), total=len(areas), desc='Native windows'):
    # Window must cover the entire image, even when its valid region is small.
    image = gpd.GeoSeries([shapely.box(*teacher_bounds[row.teacher_index])], crs=3857)
    projected = {}
    for tile, quality in quality_tiles.items():
        epsg = 32600 + int(tile[:2])  # Current study is north of the equator.
        if epsg not in projected:
            projected[epsg] = image.to_crs(epsg).iloc[0]
        extent = projected[epsg]
        cx, cy = extent.centroid.coords[0]
        left = math.floor((cx - READ_SIDE_M / 2) / 10) * 10
        top = math.ceil((cy + READ_SIDE_M / 2) / 10) * 10
        bounds = (left, top - READ_SIDE_M, left + READ_SIDE_M, top)
        nominal = nominal_tiles[tile]
        if not nominal.covers(shapely.box(*bounds)) or not shapely.box(*bounds).covers(extent):
            continue
        context = gpd.GeoSeries([shapely.box(*bounds)], crs=epsg).to_crs(3857).iloc[0]
        windows[row.teacher_index] = dict(mgrs_tile=tile, epsg=epsg, bounds=bounds,
                                         student_context_overlap=context.intersection(exposed).area > 0)
        break
print(f'{len(windows):,}/{len(teacher):,} tiles have a complete nominal MGRS window')

# %% [markdown]
# ## Select distinct acquisitions before each local Esri date
#
# Match MPC quality and EE pixels by satellite, sensing timestamp, orbit and
# MGRS tile. Prefer an identical processing product; otherwise use the newest EE
# processing version of the **same acquisition**, recording both products.
# No synthetic duplicate frames or automatic cloud/lookback relaxation.

# %%
def product_identity(product):
    """Physical acquisition key and processing rank from an L2A product ID."""
    match = re.fullmatch(
        r'(S2[ABC])_MSIL2A_(\d{8}T\d{6})_N(\d{4})_(R\d{3})_T(\d{2}[A-Z]{3})_(\d{8}T\d{6})',
        str(product).removesuffix('.SAFE'),
    )
    if match is None:
        raise ValueError(f'Unrecognised Sentinel-2 L2A product ID: {product}')
    platform, sensing, baseline, orbit, tile, created = match.groups()
    return (platform, sensing, orbit, tile), int(baseline), created


def choose_captures(candidates, day, count=4, lookback_days=365):
    cutoff = pd.Timestamp(day)
    accepted = candidates.loc[(candidates.datetime < cutoff)
                              & (candidates.datetime >= cutoff - pd.Timedelta(days=lookback_days))]
    return accepted.sort_values(['datetime', 'quality_product'], ascending=False).drop_duplicates(
        'acquisition', keep='first').head(count)


# Slurm uses the existing service-account key, rather than an interactive EE login.
import google.auth

os.environ.setdefault('GOOGLE_APPLICATION_CREDENTIALS', str(Path.home() / 'google-auth.json'))
credentials, _ = google.auth.default(scopes=[
    'https://www.googleapis.com/auth/earthengine',
    'https://www.googleapis.com/auth/cloud-platform',
])
ee.Initialize(credentials=credentials, project=EE_PROJECT,
              opt_url='https://earthengine-highvolume.googleapis.com')
candidates_by_window = {}
for tile in sorted({w['mgrs_tile'] for w in windows.values()}):
    tile_parts = parts.loc[parts.teacher_index.map(lambda i: windows.get(i, {}).get('mgrs_tile') == tile)]
    if tile_parts.empty:
        continue
    first = pd.Timestamp(tile_parts.capture_date.min()) - pd.Timedelta(days=LOOKBACK_DAYS)
    last = pd.Timestamp(tile_parts.capture_date.max())
    collection = (ee.ImageCollection(EE_COLLECTION).filter(ee.Filter.eq('MGRS_TILE', tile))
                  .filterDate(first.date().isoformat(), last.date().isoformat())
                  .filter(ee.Filter.notNull(['system:index', 'PRODUCT_ID'])))
    catalog = collection.reduceColumns(ee.Reducer.toList(2), ['system:index', 'PRODUCT_ID']).get('list').getInfo()
    by_acquisition = {}
    for asset_index, product in catalog:
        key, baseline, created = product_identity(product)
        by_acquisition.setdefault(key, []).append((baseline, created, product,
                                                   f'{EE_COLLECTION}/{asset_index}'))
    quality = quality_tiles[tile]
    products = np.asarray(quality.mpc_item_id.values).astype(str)
    metadata = inventory.loc[inventory.mgrs_tile.eq(tile)].drop_duplicates('mpc_item_id').set_index('mpc_item_id')
    metadata = metadata.loc[products]
    times = pd.DatetimeIndex(pd.to_datetime(quality.time.values))
    assert len(times) == len(metadata)
    for index, window in windows.items():
        if window['mgrs_tile'] != tile:
            continue
        left, bottom, right, top = window['bounds']
        xi = np.flatnonzero((quality.x.values + 500 > left) & (quality.x.values - 500 < right))
        yi = np.flatnonzero((quality.y.values + 500 > bottom) & (quality.y.values - 500 < top))
        bad = quality.bad_pct_1km.isel(x=xi, y=yi).transpose('time', 'y', 'x').values.max(axis=(1, 2))
        rows = []
        for position in np.flatnonzero(bad <= MAX_BAD_PERCENT):
            product = str(metadata.iloc[position]['s2:product_uri']).removesuffix('.SAFE')
            key, _, _ = product_identity(product)
            alternatives = by_acquisition.get(key, [])
            if not alternatives:
                continue
            exact = [entry for entry in alternatives if entry[2] == product]
            chosen = max(exact or alternatives)
            rows.append(dict(datetime=times[position], acquisition=key, quality_product=product,
                             mpc_item_id=products[position], ee_product=chosen[2], ee_asset=chosen[3]))
        candidates_by_window[index] = pd.DataFrame(rows, columns=[
            'datetime', 'acquisition', 'quality_product', 'mpc_item_id', 'ee_product', 'ee_asset'])

selected = {}
for row in parts.itertuples():
    candidates = candidates_by_window.get(row.teacher_index)
    if candidates is not None:
        selected[row.part_id] = choose_captures(candidates, row.capture_date,
                                                REQUIRED_CAPTURES, LOOKBACK_DAYS)
parts['available_captures'] = [len(selected.get(key, [])) for key in parts.part_id]
parts['status'] = np.where(parts.available_captures.eq(REQUIRED_CAPTURES), 'planned', 'short_stack')
parts.loc[~parts.teacher_index.isin(windows), 'status'] = 'no_mgrs_window'
parts['newest_gap_days'] = [
    (pd.Timestamp(day) - selected[key].datetime.max()).total_seconds() / 86400
    if key in selected and len(selected[key]) else np.nan
    for key, day in zip(parts.part_id, parts.capture_date)]
parts['oldest_gap_days'] = [
    (pd.Timestamp(day) - selected[key].datetime.min()).total_seconds() / 86400
    if key in selected and len(selected[key]) else np.nan
    for key, day in zip(parts.part_id, parts.capture_date)]
parts.to_parquet(REPORT_ROOT / 'date-parts.parquet', index=False)
display(parts.groupby(['capture_date', 'status']).size())
display(parts[['newest_gap_days', 'oldest_gap_days']].describe())
# Approximate volume before grid-enclosing edge samples and compression.
native_frame_bytes = 2 * READ_SIDE_M**2 * sum(len(bands)/scale**2 for scale, bands in NATIVE_BANDS.items())
planned_count = parts.status.eq('planned').sum()
print(f'Uncompressed native pixels: approximately {planned_count * REQUIRED_CAPTURES * native_frame_bytes / 1e9:.2f} GB')
print(f'One-part smoke check: four captures, about {REQUIRED_CAPTURES * native_frame_bytes * 2 / 1e6:.2f} MB returned arrays, plus metadata.')

# %% [markdown]
# ## Read and cache native pixels (definitions only)
#
# Request 10/20/60 m groups on each source band's own projection and lattice.
# Store each native sample once as a losslessly compressed NPZ; no spectral
# resampling or expanded coarse bands on disk. Harmonized zero is valid; -1
# identifies masked source pixels. Retain per-band native masks beside zero
# placeholders; valid zeros remain valid. Accept at most two distinct invalid
# 10 m locations across the record's four captures and all bands. A missing
# 20/60 m sample counts as every affected 10 m location within the input. Fill
# accepted gaps from the nearest valid sample of that band only in RAM.
# Keep their mask and exclude the affected cells from evaluation for both models.
# Four capture downloads overlap within a record. Native projections are cached
# once per asset/resolution instead of fetched again for every window. Library
# exceptions remain visible; rerunning uses successfully cached observations.

# %%
from functools import lru_cache


@lru_cache(maxsize=None)
def native_projection(asset, scale):
    return ee.Image(asset).select(NATIVE_BANDS[scale][0]).projection().getInfo()


@pixel_cache.memoize()
def native_capture(asset, epsg, bounds):
    left, bottom, right, top = bounds
    arrays, grids = {}, {}
    image = ee.Image(asset)
    for scale, bands in NATIVE_BANDS.items():
        projection = native_projection(asset, scale)
        transform = projection['transform']
        if (projection['crs'] != f'EPSG:{epsg}' or transform[:2] != [scale, 0]
                or transform[3:5] != [0, -scale]):
            raise ValueError(f'Unexpected native source grid: {projection}')
        c0, c1 = math.floor((left-transform[2])/scale), math.ceil((right-transform[2])/scale)
        r0, r1 = math.floor((transform[5]-top)/scale), math.ceil((transform[5]-bottom)/scale)
        x0, y0 = transform[2] + c0*scale, transform[5] - r0*scale
        request = dict(expression=image.select(bands).toInt32().unmask(-1, sameFootprint=False),
                       fileFormat='NUMPY_NDARRAY', bandIds=bands,
                       grid=dict(dimensions=dict(width=c1-c0, height=r1-r0), crsCode=f'EPSG:{epsg}',
                                 affineTransform=dict(scaleX=scale, shearX=0, translateX=x0,
                                                      shearY=0, scaleY=-scale, translateY=y0)))
        common = ee.data.computePixels(request)
        values = np.stack([common[band] for band in bands])
        invalid = (values < 0) | (values > 65535)
        # Zero is only a storage placeholder at masked samples. Their separate
        # native masks distinguish them from valid zeros; valid DN are unchanged.
        arrays[f'scale_{scale}'] = np.where(invalid, 0, values).astype(np.uint16)
        arrays[f'invalid_{scale}'] = invalid
        grids[str(scale)] = dict(left=x0, top=y0)
    buffer = BytesIO()
    np.savez(buffer, **arrays)
    return imagecodecs.zstd_encode(buffer.getvalue(), level=3), json.dumps(grids)


def native_observation(payload, grids_json, bounds):
    """Expand native values and per-band masks to the requested 10 m grid in RAM."""
    grids = json.loads(grids_json)
    left, bottom, right, top = bounds
    xs = left + (np.arange((right-left)//10)+0.5)*10
    ys = top - (np.arange((top-bottom)//10)+0.5)*10
    values_by_band, masks_by_band = {}, {}
    with np.load(BytesIO(imagecodecs.zstd_decode(payload)), allow_pickle=False) as native:
        for scale, bands in NATIVE_BANDS.items():
            grid = grids[str(scale)]
            columns = np.floor((xs-grid['left'])/scale).astype(int)
            rows = np.floor((grid['top']-ys)/scale).astype(int)
            values_by_band.update(zip(bands, native[f'scale_{scale}'][:, rows][:, :, columns]))
            masks_by_band.update(zip(bands, native[f'invalid_{scale}'][:, rows][:, :, columns]))
    return (np.stack([values_by_band[band] for band in BAND_ORDER]),
            np.stack([masks_by_band[band] for band in BAND_ORDER]))


def native_tensor(payload, grids_json, bounds):
    """Return (12,60,60) DN; fill only missing band samples, only in memory."""
    from scipy.ndimage import distance_transform_edt

    values, invalid = native_observation(payload, grids_json, bounds)
    missing_count = int(invalid.any(axis=0).sum())
    if missing_count > MAX_INVALID_PIXELS:
        raise ValueError(f'Capture has {missing_count} invalid 10 m locations; limit is {MAX_INVALID_PIXELS}')
    for band in range(len(values)):
        mask = invalid[band]
        if mask.any():
            nearest = distance_transform_edt(mask, return_distances=False, return_indices=True)
            values[band, mask] = values[band][tuple(nearest[:, mask])]
    return values


def evaluation_mask(date_mask, invalid, epsg, bounds, tile_x, tile_y, zoom=17):
    """Exclude missing input cells from the native teacher scoring grid."""
    from rasterio.warp import reproject, Resampling

    left, bottom, right, top = bounds
    west, south, east, north = tile_bounds(tile_x, tile_y, zoom)
    height, width = date_mask.shape
    projected_invalid = np.zeros((height, width), dtype=np.uint8)
    reproject(invalid.astype(np.uint8), projected_invalid,
              src_transform=Affine(10, 0, left, 0, -10, top), src_crs=f'EPSG:{epsg}',
              dst_transform=Affine((east-west)/width, 0, west, 0, (south-north)/height, north),
              dst_crs='EPSG:3857', resampling=Resampling.nearest)
    return date_mask & ~projected_invalid.astype(bool)

# %% [markdown]
# ## One-part pixel check
#
# This is the only small network pixel test: one teacher tile/date, four views.
# Read the shape and date gaps before running the complete build.

# %%
assert planned_count, 'No complete stacks; inspect the date/coverage report'
example = parts.loc[parts.status.eq('planned')].iloc[0]
window = windows[example.teacher_index]
example_frames = []
example_invalid = np.zeros((READ_SIDE_M//10, READ_SIDE_M//10), dtype=bool)
for capture in selected[example.part_id].itertuples():
    payload, grids = native_capture(capture.ee_asset, window['epsg'], window['bounds'])
    _, invalid = native_observation(payload, grids, window['bounds'])
    example_invalid |= invalid.any(axis=0)
    example_frames.append(native_tensor(payload, grids, window['bounds']))
assert example_invalid.sum() <= MAX_INVALID_PIXELS, 'Smoke-check record exceeds the invalid-pixel budget'
example_stack = np.stack(example_frames)
assert example_stack.shape == (REQUIRED_CAPTURES, 12, READ_SIDE_M//10, READ_SIDE_M//10)
print(example.part_id, example_stack.shape, example_stack.dtype)

# %% [markdown]
# ## Build one validation record per window and capture date
#
# Each dated part is its own record, with one `capture_date`, `date_mask`, status
# and four-frame stack. A window spanning two Esri dates therefore produces two
# records. `teacher_index` links them to the same original teacher tile;
# `teacher_capture_date` preserves the old tile-centre metadata, which can be
# null or differ from this record's date. Other original teacher columns,
# including image, building polygons and original valid polygon, are retained.
#
# The date mask selects only this record's pixels within the original valid
# area. Masks of records sharing a teacher tile are disjoint. Failed/short
# records remain explicit with empty imagery payloads. Unknown-date pixels have
# no dated record; they remain counted in the all-teacher coverage inventory.
# The original test run resolved all valid pixels into 3,063 dated records from
# 2,962 teacher windows. Validation coverage must be measured separately; older
# imagery may lack four preceding L2A captures. This new directory preserves the
# earlier datasets. The 600 m native-mask cache has its own namespace. The
# temporal/cloud selection rules are unchanged, now evaluated over 600 m.
# `invalid_pixel_mask` marks affected 10 m locations across the four captures.
# `evaluation_mask` retains this date's pixels except those locations; use it
# for scoring both models. `date_mask` continues to record the original date
# support. A ready stack may therefore have slightly less scored pixel area.

# %%
assert all(window['bounds'][2] - window['bounds'][0] == READ_SIDE_M
           and window['bounds'][3] - window['bounds'][1] == READ_SIDE_M
           for window in windows.values()), 'Rerun native-window and capture selection cells for the new input size'
features = Features({**teacher_records.features,
    'record_id': Value('string'), 'capture_date': Value('date32'),
    'teacher_capture_date': teacher_records.features['capture_date'],
    'teacher_index': Value('int32'), 'teacher_revision': Value('string'),
    'epsg': Value('int32'), 'read_bounds': List(Value('int32')),
    'student_score_overlap': Value('bool'), 'student_context_overlap': Value('bool'),
    'date_mask': Image(), 'evaluation_mask': Image(), 'invalid_pixel_mask': Image(),
    'status': Value('string'), 'error': Value('string'),
    'datetimes': List(Value('timestamp[ms]')), 'quality_products': List(Value('string')),
    'ee_products': List(Value('string')), 'ee_assets': List(Value('string')),
    'native_frames': List(Value('binary')), 'native_grids': List(Value('string')),
})


def validation_rows():
    from concurrent.futures import ThreadPoolExecutor
    from PIL import Image as PILImage

    with ThreadPoolExecutor(max_workers=DOWNLOAD_WORKERS) as downloads:
        for index, original in enumerate(tqdm(teacher_records, desc='Teacher windows to dated records')):
            window = windows.get(index)
            for part in parts.loc[parts.teacher_index.eq(index)].itertuples():
                captures = selected.get(part.part_id)
                frames, grids, error = [], [], ''
                input_invalid = np.zeros((READ_SIDE_M//10, READ_SIDE_M//10), dtype=bool)
                status = part.status
                if status == 'planned':
                    pending = [downloads.submit(native_capture, capture.ee_asset,
                                                window['epsg'], window['bounds'])
                               for capture in captures.itertuples()]
                    try:
                        # Read futures in acquisition order, preserving the trained input order.
                        for future in pending:
                            payload, grid = future.result()
                            _, invalid = native_observation(payload, grid, window['bounds'])
                            input_invalid |= invalid.any(axis=0)
                            if input_invalid.sum() > MAX_INVALID_PIXELS:
                                raise ValueError(
                                    f'Record has {int(input_invalid.sum())} invalid 10 m locations; '
                                    f'limit is {MAX_INVALID_PIXELS}')
                            frames.append(payload)
                            grids.append(grid)
                        status = 'ready'
                    except Exception as exception:
                        for future in pending:
                            future.cancel()
                        status, error = 'pixel_error', str(exception)
                        frames, grids = [], []
                score_mask = np.zeros_like(part_masks[part.part_id])
                if status == 'ready':
                    score_mask = evaluation_mask(
                        part_masks[part.part_id], input_invalid, window['epsg'], window['bounds'],
                        original['tile_x'], original['tile_y'], original['zoom'])
                row = dict(original)
                row.update(
                    record_id=part.part_id, capture_date=pd.Timestamp(part.capture_date).date(),
                    teacher_capture_date=original['capture_date'],
                    teacher_index=index, teacher_revision=TEACHER_REVISION,
                    epsg=None if window is None else window['epsg'],
                    read_bounds=[] if window is None else list(window['bounds']),
                    student_score_overlap=bool(areas.iloc[index].student_score_overlap),
                    student_context_overlap=False if window is None else window['student_context_overlap'],
                    date_mask=PILImage.fromarray(part_masks[part.part_id].astype('uint8') * 255),
                    evaluation_mask=PILImage.fromarray(score_mask.astype('uint8') * 255),
                    invalid_pixel_mask=PILImage.fromarray(input_invalid.astype('uint8') * 255),
                    status=status, error=error,
                    datetimes=[] if captures is None else captures.datetime.tolist(),
                    quality_products=[] if captures is None else captures.quality_product.tolist(),
                    ee_products=[] if captures is None else captures.ee_product.tolist(),
                    ee_assets=[] if captures is None else captures.ee_asset.tolist(),
                    native_frames=frames, native_grids=grids)
                yield row

# Each rerun gets a fresh Arrow build and explicit fingerprint. This avoids
# hashing live notebook globals (including the diskcache download wrapper),
# which can recurse in dill. Native pixel downloads still reuse their cache.
import tempfile
# Honor TMPDIR: the Slurm Jupyter launcher sets it to node-local scratch.
# Keep only the finished dataset and resumable downloads on shared storage.
arrow_build = Path(tempfile.mkdtemp(prefix='teacher-test-arrow-'))
print(f'Temporary Arrow build: {arrow_build}')
matched = Dataset.from_generator(validation_rows, features=features, cache_dir=str(arrow_build),
                                fingerprint=arrow_build.name,
                                keep_in_memory=False, writer_batch_size=8)
assert len(matched) == len(parts)
assert matched.select_columns(['record_id', 'teacher_index']).to_dict() == (
    parts.rename(columns={'part_id': 'record_id'})[['record_id', 'teacher_index']].to_dict('list')
)
assert len(set(matched['record_id'])) == len(matched)
expanded = DatasetDict(validation=matched, test=existing_test)
expanded.save_to_disk(str(OUTPUT_ROOT))
print(f'{len(matched):,} dated records from {len(teacher_records):,} teacher windows')

# %% [markdown]
# ## Coverage and temporal-gap report
#
# Keep record coverage and teacher-window coverage separate. One failed date
# record does not invalidate a ready record of the same window. A *complete
# teacher window* requires all its date records to be ready and no unresolved
# date pixels. The denominator still includes every original teacher window,
# even if it had no dated records. Report ready pixel area without double
# counting shared windows: date masks are disjoint by construction.
#
# The clean comparison additionally excludes score-area or input-context
# overlap with student training/validation. Evaluate both models on the same
# records, native reference labels and masks. Report coverage by project/date;
# do not choose thresholds or temporal rules from test-model performance.
# Accepted gaps do not make a stack incomplete, but their excluded teacher
# pixels reduce ready pixel coverage. Report their counts separately.

# %%
# Read only reporting columns, not imagery or native spectral payloads.
record_report = []
for row in matched.select_columns([
        'record_id', 'teacher_index', 'source_id', 'capture_date', 'date_mask',
        'evaluation_mask', 'invalid_pixel_mask', 'status', 'error']):
    pixels = int(np.asarray(row['date_mask']).astype(bool).sum())
    record_report.append(dict(
        record_id=row['record_id'], teacher_index=row['teacher_index'], source_id=row['source_id'],
        capture_date=row['capture_date'], status=row['status'], pixels=pixels,
        evaluation_pixels=int(np.asarray(row['evaluation_mask']).astype(bool).sum()),
        invalid_input_pixels=int(np.asarray(row['invalid_pixel_mask']).astype(bool).sum()),
        error=row['error']))
record_report = pd.DataFrame(record_report)
record_report['ready_pixels'] = np.where(record_report.status.eq('ready'), record_report.evaluation_pixels, 0)
window_results = record_report.groupby('teacher_index').agg(
    records=('record_id', 'size'), ready_pixels=('ready_pixels', 'sum'),
    all_records_ready=('status', lambda values: values.eq('ready').all()))
coverage = areas[KEY + ['teacher_index', 'student_score_overlap']].copy()
coverage['student_context_overlap'] = [
    windows.get(i, {}).get('student_context_overlap', False) for i in coverage.teacher_index]
coverage = coverage.merge(window_results, left_on='teacher_index', right_index=True, how='left')
coverage['records'] = coverage.records.fillna(0).astype(int)
coverage['ready_pixels'] = coverage.ready_pixels.fillna(0).astype(int)
coverage['unresolved_date_pixels'] = coverage.teacher_index.map(
    teacher.set_index('teacher_index').unresolved_date_pixels)
coverage['valid_pixels'] = (coverage.teacher_index.map(
    parts.groupby('teacher_index').dated_pixels.sum()).fillna(0).astype(int)
    + coverage.unresolved_date_pixels)
coverage['complete'] = (coverage.records.gt(0) & coverage.all_records_ready.eq(True)
                        & coverage.unresolved_date_pixels.eq(0))
coverage['ready_pixel_fraction'] = coverage.ready_pixels / coverage.valid_pixels
coverage['clean_complete'] = (coverage.complete & ~coverage.student_score_overlap
                              & ~coverage.student_context_overlap)
coverage.to_parquet(REPORT_ROOT / 'coverage.parquet', index=False)
record_report.to_parquet(REPORT_ROOT / 'record-results.parquet', index=False)
display(coverage.groupby('source_id').agg(tiles=('teacher_index', 'size'),
    records=('records', 'sum'), complete=('complete', 'sum'), clean_complete=('clean_complete', 'sum'),
    valid_pixels=('valid_pixels', 'sum'), ready_pixels=('ready_pixels', 'sum')))
display(record_report.groupby(['source_id', 'capture_date', 'status']).agg(
    records=('record_id', 'size'), date_pixels=('pixels', 'sum'),
    evaluation_pixels=('evaluation_pixels', 'sum'), invalid_input_pixels=('invalid_input_pixels', 'sum')))
print('Accepted records with gaps:', int((record_report.status.eq('ready')
                                        & record_report.invalid_input_pixels.gt(0)).sum()))
print(f'Ready dated records: {record_report.status.eq("ready").sum():,}/{len(record_report):,}; '
      f'teacher-window coverage: {coverage.complete.mean():.2%}; '
      f'valid-pixel coverage: {coverage.ready_pixels.sum()/coverage.valid_pixels.sum():.2%}')
(REPORT_ROOT / 'protocol.json').write_text(json.dumps(dict(
    teacher_dataset=TEACHER_DATASET, teacher_revision=TEACHER_REVISION,
    output_split='validation', preserved_test_revision=MATCHED_TEST_REVISION,
    exclusions_bucket_path=EXCLUSIONS_BUCKET_PATH,
    selected_hot_sources=sorted(teacher.source_id.unique()),
    record_unit='teacher_window_and_capture_date',
    student_revisions=student_revisions, captures=REQUIRED_CAPTURES,
    lookback_days=LOOKBACK_DAYS, max_bad_percent=MAX_BAD_PERCENT,
    read_side_m=READ_SIDE_M, max_invalid_pixels=MAX_INVALID_PIXELS,
    invalid_pixel_unit='distinct 10m locations across all bands and captures',
    invalid_fill='nearest valid sample of the same band in memory only',
    metric_halo_pixels=METRIC_HALO_PIXELS,
    quality_prefix=QUALITY_PREFIX, band_order=BAND_ORDER,
), indent=2))
print('Dataset:', OUTPUT_ROOT, '\nCoverage and protocol:', REPORT_ROOT)

# %% [markdown]
# ## Using this dataset for a matched comparison
#
# This is a matched evaluation format, not a drop-in 16×12×50×50 training record.
# The new validation areas include teacher-training geography. Student overlap
# flags still matter: this split alone does not certify a clean model holdout.
# Each row has one capture date. For a row with `status == 'ready'`, reconstruct
# its four `native_frames` with `native_tensor`, convert DN / 10000 and
# bilinearly resize **in RAM/on the GPU** from 10 m to 4 m using the checkpoint's
# preprocessing. Run the frozen student; crop/tile with its usual halo if
# necessary. Records of the same window share the input extent, but contribute
# only on their own `evaluation_mask` (date support minus invalid input cells).
# `native_tensor` fills only the missing band samples, in memory. Do not
# interpret failed/short records as empty
# buildings, and do not discard a ready sibling because another date failed.
#
# Map student probabilities **in memory** from their UTM output grid to the
# original teacher Web Mercator grid before thresholding. Preserve the image's
# full affine bounds; normalized tile WKT has y increasing downward. Never
# resize the teacher reference labels onto an assumed 1 m grid. Pixel sizes of
# z17 images vary on the ground. Reuse `add_masks` from the teacher notebook for
# its exact 4× supersampling, union/max pooling and tiny-polygon fallback.
# The stored WKT already includes the builder's label shift: do not apply it twice.
#
# For both models score the same native reference labels, original valid mask,
# record's `evaluation_mask`, and 4-pixel metric halo (or the reviewed checkpoint's
# halo). Unshifted metrics are primary; any registration sensitivity must use
# equal physical search distances and identical support for both models.
# Use validation-selected thresholds. Aggregate confusion counts once per
# pixel, and cluster uncertainty by teacher window/project rather than treating
# its dated records as independent spatial samples. Current-revision overlap
# checks cannot establish historical training ancestry. To compare both
# student label-source models, add both source datasets above.

# %%
# Upload only validation: the Hub keeps the existing test Parquet files.
# Inspect the saved coverage report first, especially short/failed/undated areas.
# Older Esri imagery is retained as unavailable when no causal L2A stack exists.
validation_info = matched.select_columns(['source_id', 'status']).to_pandas()
display(validation_info.groupby(['source_id', 'status']).size())

# %% [markdown]
# ## Publish the reviewed validation expansion
#
# This cell writes to the existing private dataset. The test split stays at its
# original revision/content. Pin that revision above for reproducible evaluation.

# %%
# Scientific input-budget rejections remain unavailable, like short stacks.
# Retry operational errors (for example EE throttling) before publishing.
def publication_failures(report):
    budget_rejection = report.error.fillna('').str.fullmatch(
        r'Record has [0-9]+ invalid 10 m locations; limit is 2')
    return report.loc[report.status.eq('pixel_error') & ~budget_rejection]


assert record_report.status.eq('ready').any(), 'No usable validation records'
assert publication_failures(record_report).empty, 'Resolve pixel download errors before publishing'
publication_api = hub.HfApi()

def test_file_identities(revision):
    info = publication_api.dataset_info(MATCHED_DATASET, revision=revision, files_metadata=True)
    return {file.rfilename: (file.blob_id, file.lfs) for file in info.siblings
            if file.rfilename.startswith('data/test-')}

published_test_files = test_file_identities(MATCHED_TEST_REVISION)
assert published_test_files and test_file_identities('main') == published_test_files
matched.push_to_hub(MATCHED_DATASET, split='validation', private=True,
                    commit_message='Add dated Sentinel-2 validation for selected HOT projects')
assert test_file_identities('main') == published_test_files, 'Published test files changed'
card = hub.DatasetCard.load(MATCHED_DATASET)
card.text = card.text.replace('A test-only Sentinel-2 companion', 'A Sentinel-2 companion', 1)
card.text = card.text.replace('# Matched Esri teacher / Sentinel-2 test set (600 m)',
                              '# Matched Esri teacher / Sentinel-2 validation and test (600 m)', 1)
expansion_heading = '## HOT validation expansion'
if expansion_heading in card.text:
    card.text = card.text.split(expansion_heading)[0].rstrip()
card.text += f"""

{expansion_heading}

`validation` adds {len(matched):,} dated records from {len(teacher):,} windows
across {teacher.source_id.nunique()} other selected HOT projects, from the
teacher's train/validation splits at `{TEACHER_REVISION}`. Current manual
source/release/native-tile exclusions were applied before date planning.
Hard-negative and extra-OSM sources are not included. All original test
records remain unchanged from `{MATCHED_TEST_REVISION}`.

The same footprint date masks, strictly preceding four-capture / 365-day rule,
600 m native inputs and two-invalid-location budget apply. Inspect `status`:
only `ready` records have usable inputs. Short or failed records remain in the
split; unknown-date pixels remain in the builder's coverage report. Older
imagery is never assigned a release date or future Sentinel-2 stack.

Current coverage: {int(record_report.status.eq('ready').sum()):,} ready records;
{int(record_report.status.eq('no_mgrs_window').sum()):,} without an eligible
quality-grid window; {int(record_report.status.eq('pixel_error').sum()):,}
rejected by the native-input budget. Operational download errors block upload.
The existing quality inventory is centred on South Sudan: six selected HOT
projects in Chad/Ethiopia lack inventory coverage. A further 47 South Sudan
windows straddle a nominal MGRS boundary that this builder requires the full
600 m context to fit inside. These are inventory/window-selection limitations,
not evidence that Sentinel-2 imagery is absent. Input-budget rejections keep
the strict maximum of two invalid 10 m locations across every band/capture;
no older replacement captures are searched after native-pixel rejection.

`record_id` is validation-prefixed; group `teacher_index` within each split.
These areas include teacher training data and may overlap student training;
use the saved overlap flags when interpreting validation metrics.
"""
card.push_to_hub(MATCHED_DATASET, commit_message='Document HOT validation expansion')
published_info = publication_api.dataset_info(MATCHED_DATASET)
(REPORT_ROOT / 'publication.json').write_text(json.dumps(dict(
    dataset=MATCHED_DATASET, revision=published_info.sha,
    validation_records=len(matched), validation_teacher_windows=len(teacher),
    validation_projects=int(teacher.source_id.nunique()),
    status_counts=record_report.status.value_counts().to_dict(),
    preserved_test_revision=MATCHED_TEST_REVISION,
    test_files_unchanged=test_file_identities('main') == published_test_files,
), indent=2))
print('PUBLISHED', MATCHED_DATASET, published_info.sha)
