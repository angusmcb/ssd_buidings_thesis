# ---
# jupyter:
#   jupytext:
#     formats: ipynb,py:percent
#     text_representation:
#       extension: .py
#       format_name: percent
#       format_version: '1.3'
#   kernelspec:
#     display_name: Python 3
#     language: python
#     name: python3
# ---

# %% [markdown]
# # Rebuild SCL quality with class 7 and compare capture selections
# Freeze the existing acquisition inventory and imagery catalogues (MPC in 2016,
# EE in 2019/2026). Re-read native SCL COGs for all three 365-day lookbacks, counting
# classes 3/7/8/9/10 as bad. Keep the original integer rounding and <=1% rule.
# The new cache is separate and covers these two lookbacks, not all years.
# Recompute the original rule as a control and preserve known per-cell capture
# rejections. Report the class-7 effect separately from historical repair drift
# against the saved selections; overwritten rejection history is not recoverable.
# This notebook does not download spectral imagery, run inference or publish.

# %%
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
from contextlib import closing
from math import ceil, floor
import hashlib
import json
import logging
import os
import shutil
import sqlite3
import tempfile
import threading
import time

import numpy as np
import pandas as pd
import rasterio
from rasterio.windows import from_bounds
import requests
from requests.adapters import HTTPAdapter
from urllib3.util.retry import Retry
import xarray as xr
import zarr

HOME = Path.home()
ROOT = Path.cwd().parent if Path.cwd().name == 'notebooks' else Path.cwd()
SOURCE = Path(os.environ.get('SSD_RS_QUALITY_SOURCE', HOME/'scratch/ssd_rs/cache/sentinel2-quality-masks/mpc-l2a-v1/latest'))
OUTPUT = Path(os.environ.get('SSD_RS_QUALITY_OUTPUT', HOME/'scratch/ssd_rs/cache/sentinel2-quality-masks/mpc-l2a-v2-scl7-2016-2019-2026'))
REPORT = Path(os.environ.get('SSD_RS_QUALITY_REPORT', HOME/'runs/quality-scl7-rebuild'))
LOCAL = Path(os.environ.get('SSD_RS_QUALITY_LOCAL', ROOT/'work/quality-scl7-rebuild'))
PIXEL_CACHE = HOME/'scratch/ssd_rs/cache/sentinel2-window-native-v1'
DATES = ['2016-06-30','2019-06-30','2026-06-30']
REQUIRED_CAPTURES, LOOKBACK_DAYS, MAX_BAD_PERCENT = 4, 365, 1
PLAN_ROOTS = {
    '2016-06-30': HOME/'runs/sentinel2-window-downloads/target-2016-06-30/newest4-365d-rounded1pct-mpc-acquisition-direct',
    '2019-06-30': HOME/'runs/sentinel2-window-downloads/target-2019-06-30/newest4-365d-rounded1pct-mpc-acquisition',
    '2026-06-30': HOME/'runs/sentinel2-window-downloads/newest4-365d-rounded1pct',
}
ORIGINAL_EXPORT = HOME/'exports/sentinel2-student-presence/04a9e3e531cb9bdfbc64d2fc6f70bd72ee0543da/whole1km-read1408-nearest-valid-fp16'
WORKERS = int(os.environ.get('SLURM_CPUS_PER_TASK','4'))
RULE = dict(bad_classes=[3,7,8,9,10], old_bad_classes=[3,8,9,10], missing=255,
            rounding='nearest integer percent', maximum_bad_percent=1, target_dates=DATES, lookback_days=365)
for directory in [OUTPUT, REPORT, LOCAL, OUTPUT/'capture-checkpoints']:
    directory.mkdir(parents=True,exist_ok=True)
# Reuse the previous run's derived masks; never change its groups or checkpoints.
previous = HOME/'scratch/ssd_rs/cache/sentinel2-quality-masks/mpc-l2a-v2-scl7-2019-2026/capture-checkpoints'
if previous.exists():
    for checkpoint in previous.glob('*/*.npz'):
        destination = OUTPUT/'capture-checkpoints'/checkpoint.parent.name/checkpoint.name
        if not destination.exists():
            destination.parent.mkdir(exist_ok=True)
            shutil.copyfile(checkpoint,destination)
logger = logging.getLogger('quality-scl7')
logger.setLevel(logging.INFO)
logger.addHandler(logging.FileHandler(REPORT/'progress.log'))
def progress(*items):
    message=' '.join(map(str,items)); print(message,flush=True); logger.info(message)

# %% [markdown]
# ## Freeze the relevant inventory and preflight every comparison input
# Source metadata are staged locally; no production cache writer is opened.

# %%
local_source = LOCAL/'source'
if not (local_source/'quality.zarr').exists():
    shutil.copytree(SOURCE,local_source)
captures = pd.read_parquet(local_source/'captures.parquet')
captures['capture_id'] = captures.mpc_item_id
captures['product_id'] = captures['s2:product_uri'].str.removesuffix('.SAFE')
captures['datetime'] = pd.to_datetime(captures.datetime,utc=True).dt.tz_localize(None)
keep = np.zeros(len(captures),dtype=bool)
for day in DATES:
    keep |= captures.datetime.ge(pd.Timestamp(day)-pd.Timedelta(days=LOOKBACK_DAYS)) & captures.datetime.lt(day)
captures = captures.loc[keep].sort_values(['mgrs_tile','datetime','mpc_item_id']).reset_index(drop=True)
MGRS_TILES = sorted(captures.mgrs_tile.unique())
# Start with the diagnosed tile so its result is available early.
MGRS_TILES = ['36NWP'] + [tile for tile in MGRS_TILES if tile!='36NWP']
assert len(MGRS_TILES)==106 and len(captures)==31311
old_quality = zarr.open_group(local_source/'quality.zarr',mode='r')
rejections = {}
for day,plan_root in PLAN_ROOTS.items():
    rejections[day] = pd.read_parquet(plan_root/'capture_rejections.parquet')
    for tile in MGRS_TILES:
        start=(pd.Timestamp(day)-pd.Timedelta(days=365)).date().isoformat()
        assert (plan_root/'catalogs'/f'{tile}_{start}_{day}.parquet').is_file()
        baseline = (plan_root/day/f'{tile}.parquet' if day=='2016-06-30'
                    else ORIGINAL_EXPORT/day/tile/'selection.parquet')
        assert baseline.is_file()
        assert (PIXEL_CACHE/tile/f'{tile}.sqlite').is_file()
rule_path=OUTPUT/'rule.json'
if rule_path.exists(): assert json.loads(rule_path.read_text())==RULE
else: rule_path.write_text(json.dumps(RULE,indent=2))
captures.to_parquet(OUTPUT/'captures.parquet',index=False)
progress('Frozen',len(captures),'SCL acquisitions across',len(MGRS_TILES),'tiles; no new STAC discovery')

# %% [markdown]
# ## Rebuild native SCL counts
# Download one small SCL COG per worker onto node-local storage. Exact counts
# are reduced to the same nominal 100 km / 100×100 grid as the existing cache.
# Reconstructed old percentages must equal the original cache before accepting
# the new values. Per-capture checkpoints retain expensive completed work.

# %%
thread_state = threading.local()
token_lock = threading.Lock()
access = {}
def session():
    if not hasattr(thread_state,'session'):
        client=requests.Session()
        retry=Retry(total=5,backoff_factor=1,status_forcelist=[429,500,502,503,504],allowed_methods=['GET'])
        client.mount('https://',HTTPAdapter(max_retries=retry))
        thread_state.session=client
    return thread_state.session

def signed_url(href):
    with token_lock:
        if not access or access['expiry'] <= pd.Timestamp.now(tz='UTC')+pd.Timedelta(minutes=5):
            response=session().get('https://planetarycomputer.microsoft.com/api/sas/v1/token/sentinel-2-l2a',timeout=60)
            response.raise_for_status(); data=response.json()
            access.update(token=data['token'],expiry=pd.Timestamp(data['msft:expiry']))
        return href+('?' if '?' not in href else '&')+access['token']

def aggregate_scl(values,valid):
    assert values.shape==(5000,5000)
    blocks=lambda a:a.reshape(100,50,100,50).transpose(0,2,1,3)
    complete=blocks(valid & (values!=0)).all(axis=(2,3))
    old_count=blocks(np.isin(values,[3,8,9,10])).sum(axis=(2,3))
    class7_count=blocks(values==7).sum(axis=(2,3))
    arrays=[]
    for count in [old_count,old_count+class7_count,class7_count]:
        array=np.full((100,100),255,dtype='uint8')
        array[complete]=np.rint(100*count[complete]/2500).astype('uint8')
        arrays.append(array)
    return np.stack(arrays)

def read_capture_once(row):
    folder=OUTPUT/'capture-checkpoints'/row.mgrs_tile; folder.mkdir(exist_ok=True)
    checkpoint=folder/f'{row.mpc_item_id}.npz'
    if checkpoint.exists():
        with np.load(checkpoint) as saved: return saved['quality'],int(saved['source_bytes'])
    with tempfile.NamedTemporaryFile(dir=LOCAL,suffix='.scl.tif') as temporary:
        with session().get(signed_url(row.scl_href),stream=True,timeout=(30,180)) as response:
            response.raise_for_status()
            for chunk in response.iter_content(1024*1024): temporary.write(chunk)
        temporary.flush(); source_bytes=temporary.tell()
        with rasterio.Env(GDAL_CACHEMAX=64*1024**2),rasterio.open(temporary.name) as source:
            left=ceil(source.bounds.left/100000)*100000; top=floor(source.bounds.top/100000)*100000
            assert floor(source.bounds.right/100000)*100000-left==100000
            assert top-ceil(source.bounds.bottom/100000)*100000==100000
            window=from_bounds(left,top-100000,left+100000,top,source.transform).round_offsets().round_lengths()
            data=source.read(1,window=window,masked=True)
            quality=aggregate_scl(data.filled(0),~np.ma.getmaskarray(data))
    temporary_checkpoint=checkpoint.with_suffix('.part.npz')
    np.savez_compressed(temporary_checkpoint,quality=quality,source_bytes=source_bytes)
    temporary_checkpoint.replace(checkpoint)
    return quality,source_bytes

def rebuild_capture(row):
    for attempt in range(3):
        try:
            return read_capture_once(row)
        except requests.RequestException as error:
            status = getattr(getattr(error, 'response', None), 'status_code', None)
            if status in (400, 404) or attempt == 2:
                # Signed Azure URLs must not enter saved logs/tracebacks.
                raise RuntimeError(f'SCL {row.mpc_item_id}: {type(error).__name__}, HTTP {status}') from None
            if status in (401,403):
                with token_lock: access.clear()
            time.sleep(2**attempt)

# %% [markdown]
# ## Use the original capture selector
# The selector below is the same acquisition/product matching and newest-first
# logic as the downloader, with the window identity written explicitly.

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
    plan["window_id"] = [f"{tile}_{int(a)}_{int(b)}_1000_read1600" for a, b in zip(plan.minx, plan.miny)]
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

# %%
def select_with_rejections(tile,group,inventory,catalog,day):
    plan,_=select_tile_windows(tile,group,inventory,catalog,day)
    lookup={key:index for index,key in enumerate(plan.window_id)}
    rejected=rejections[day].loc[rejections[day].tile.eq(tile)]
    for window_id,rows in rejected.groupby('window_id'):
        if window_id not in lookup: continue
        index=lookup[window_id]; y,x=divmod(index,100)
        one=dict(capture_id=group['capture_id'],x=group['x'][x:x+1],y=group['y'][y:y+1],
                 bad_pct_1km=group['bad_pct_1km'][:,y:y+1,x:x+1])
        remaining=catalog.loc[~catalog.product_id.isin(rows.product_id)]
        replacement,_=select_tile_windows(tile,one,inventory,remaining,day)
        static={'tile','target_date','minx','miny','window_id','shard'}
        for column in replacement.columns:
            if column not in static: plan.loc[index,column]=replacement.iloc[0][column]
    return plan

def compare_selections(tile,day,group,inventory,new_plan,control,raw_control):
    baseline=(PLAN_ROOTS[day]/day/f'{tile}.parquet' if day=='2016-06-30'
              else ORIGINAL_EXPORT/day/tile/'selection.parquet')
    original=pd.read_parquet(baseline).set_index('window_id')
    new_plan=new_plan.set_index('window_id').reindex(original.index)
    control=control.set_index('window_id').reindex(original.index)
    raw_control=raw_control.set_index('window_id').reindex(original.index)
    columns=[f'product_{rank}' for rank in range(4)]
    same=lambda a,b:pd.Series((a[columns].fillna('').to_numpy()==b[columns].fillna('').to_numpy()).all(axis=1),index=a.index)&a.selected_count.eq(b.selected_count)
    assert new_plan.minx.notna().all() and control.minx.notna().all()
    # Validate the selector against the original, unrepaired plan when preserved.
    # Both quality policies then use the SAME retained rejection records. We do
    # not invent lost rejection reasons to force a match to repaired selections.
    before=PLAN_ROOTS[day]/day/f'{tile}.before-halo-repair.parquet'
    checked=0
    if before.exists():
        unrepaired=pd.read_parquet(before).set_index('window_id').reindex(original.index)
        matches=same(unrepaired,raw_control)
        if not matches.all():
            pd.concat({'unrepaired':unrepaired.loc[~matches],'raw_control':raw_control.loc[~matches]},axis=1).to_parquet(REPORT/f'{tile}-{day}-selector-mismatch.parquet')
            raise ValueError(f'{tile} {day}: original selector does not reproduce pre-repair plan')
        checked=len(matches)
    history_drift=~same(original,control)
    quality_changed=~same(control,new_plan)
    changed=~same(original,new_plan)
    complete=new_plan.selected_count.eq(4)
    assert not (complete & control.selected_count.lt(4)).any(), 'Stricter quality unexpectedly improved coverage'
    changes=pd.DataFrame(dict(minx=original.minx,miny=original.miny,old_count=original.selected_count,
                              control_count=control.selected_count,new_count=new_plan.selected_count,
                              stack_changed=changed,quality_changed=quality_changed,history_drift=history_drift))
    # Covering-index read only; never scan imagery payloads or write the cache.
    database=PIXEL_CACHE/tile/f'{tile}.sqlite'
    with closing(sqlite3.connect(database.resolve().as_uri()+'?mode=ro',uri=True)) as connection:
        available=set(connection.execute('SELECT window_id,product_id FROM observations'))
    missing=[]; required=set()
    for row in new_plan.loc[complete].itertuples():
        for rank in range(4):
            product=getattr(row,f'product_{rank}');key=(row.Index,product)
            required.add(key)
            if key not in available:
                missing.append(dict(window_id=row.Index,product_id=product,asset_id=getattr(row,f'asset_{rank}')))
    folder=REPORT/'selections'/day;folder.mkdir(parents=True,exist_ok=True)
    control.reset_index().to_parquet(folder/f'{tile}.old-rule.parquet',index=False)
    if history_drift.any():
        pd.concat({'saved':original.loc[history_drift],'old_rule':control.loc[history_drift]},axis=1).to_parquet(folder/f'{tile}.history-drift.parquet')
    new_plan.reset_index().to_parquet(folder/f'{tile}.parquet',index=False)
    changes.to_parquet(folder/f'{tile}.changes.parquet')
    pd.DataFrame(missing,columns=['window_id','product_id','asset_id']).drop_duplicates().to_parquet(folder/f'{tile}.missing-observations.parquet',index=False)
    result=dict(tile=tile,target_date=day,cells=len(original),old_complete=int(original.selected_count.eq(4).sum()),
                new_complete=int(complete.sum()),new_short=int((~complete).sum()),changed_cells=int(changed.sum()),
                changed_complete_cells=int((changed&complete).sum()),lost_complete_cells=int((original.selected_count.eq(4)&~complete).sum()),
                required_observations=len(required),missing_observations=len(missing),selector_mismatches=0)
    result.update(quality_changed_cells=int(quality_changed.sum()),history_drift_cells=int(history_drift.sum()),
                  quality_changed_without_history_drift=int((quality_changed&~history_drift).sum()),
                  quality_changed_with_history_drift=int((quality_changed&history_drift).sum()),
                  quality_lost_complete_cells=int((control.selected_count.eq(4)&~complete).sum()),
                  recovered_complete_cells=int((original.selected_count.lt(4)&complete).sum()),
                  selector_checked_cells=checked)
    (folder/f'{tile}.summary.json').write_text(json.dumps(result,indent=2))
    return result

# %% [markdown]
# ## Rebuild each tile and compare all three dates
# A reconstructed-old-quality equality check separates changes in the rule from
# accidental changes in SCL geometry. Pre-repair plans validate the selector;
# historical repair drift is reported separately and never attributed to class 7.
# Rebuilt groups are published atomically inside this new cache only.

# %%
zarr.open_group(OUTPUT/'quality.zarr',mode='a',zarr_format=3)
all_summaries=[]
for tile in MGRS_TILES:
    inventory=captures.loc[captures.mgrs_tile.eq(tile)].reset_index(drop=True)
    ids=inventory.capture_id.to_numpy().astype(str)
    old_group=old_quality[tile]
    old_ids=np.asarray(old_group['mpc_item_id'][:]).astype(str)
    old_lookup={key:i for i,key in enumerate(old_ids)}
    positions=np.array([old_lookup[key] for key in ids])
    x=np.asarray(old_group['x'][:]);y=np.asarray(old_group['y'][:])
    original_values=np.asarray(old_group['bad_pct_1km'][:])[positions]
    target=OUTPUT/'quality.zarr'/tile
    if target.exists():
        saved=zarr.open_group(target,mode='r')
        assert np.array_equal(saved['mpc_item_id'][:],ids)
        rebuilt=np.stack([saved[name][:] for name in ['old_bad_pct_1km','bad_pct_1km','unclassified_pct_1km']],axis=1)
        source_bytes=int(saved.attrs['source_bytes'])
    else:
        results=[]
        with ThreadPoolExecutor(max_workers=WORKERS) as pool:
            for index,result in enumerate(pool.map(rebuild_capture,inventory.itertuples(index=False))):
                assert np.array_equal(result[0][0],original_values[index]), f'{tile} {ids[index]} old quality differs'
                results.append(result)
                if (index+1)%10==0:progress(tile,'SCL',index+1,'/',len(ids))
        rebuilt=np.stack([result[0] for result in results]);source_bytes=sum(result[1] for result in results)
        assert np.all((rebuilt[:,1]>=rebuilt[:,0])|(rebuilt[:,0]==255))
        variables={name:(('time','y','x'),rebuilt[:,i]) for i,name in enumerate(['old_bad_pct_1km','bad_pct_1km','unclassified_pct_1km'])}
        dataset=xr.Dataset(variables,coords=dict(time=inventory.datetime.to_numpy(dtype='datetime64[ms]'),
                           y=y,x=x,mpc_item_id=('time',ids)),attrs=dict(rule=RULE,source_bytes=source_bytes))
        temporary=OUTPUT/f'{tile}.partial.zarr'
        if temporary.exists():shutil.rmtree(temporary) # Job-owned incomplete group; capture checkpoints remain.
        dataset.to_zarr(temporary,mode='w',consolidated=False)
        check=zarr.open_group(temporary,mode='r')
        assert np.array_equal(check['bad_pct_1km'][:],rebuilt[:,1])
        temporary.replace(target)
    assert np.array_equal(rebuilt[:,0],original_values)
    group=dict(capture_id=ids,x=x,y=y,bad_pct_1km=rebuilt[:,1])
    control_group=dict(group,bad_pct_1km=rebuilt[:,0])
    for day in DATES:
        start=(pd.Timestamp(day)-pd.Timedelta(days=365)).date().isoformat()
        catalog=pd.read_parquet(PLAN_ROOTS[day]/'catalogs'/f'{tile}_{start}_{day}.parquet')
        new_plan=select_with_rejections(tile,group,inventory,catalog,day)
        control=select_with_rejections(tile,control_group,inventory,catalog,day)
        raw_control,_=select_tile_windows(tile,control_group,inventory,catalog,day)
        summary=compare_selections(tile,day,group,inventory,new_plan,control,raw_control)
        all_summaries.append(summary)
        pd.DataFrame(all_summaries).to_csv(REPORT/'comparison-progress.csv',index=False)
        progress('COMPARED',json.dumps(summary))
    progress('Completed tile',tile,'source SCL bytes',source_bytes)

# %% [markdown]
# ## Summarise the changed workload
# Missing observations are exact window/product cache misses, not estimates from
# changed cells. Spectral transfer size remains an empirical estimate until read.

# %%
comparison=pd.DataFrame(all_summaries)
comparison.to_parquet(REPORT/'comparison.parquet',index=False)
totals=comparison.groupby('target_date').sum(numeric_only=True).reset_index()
totals['estimated_new_compressed_gib']=totals.missing_observations*215000/2**30
totals.to_csv(REPORT/'totals.csv',index=False)
assert len(comparison)==318 and comparison.selector_mismatches.sum()==0
summary=dict(rule=RULE,tiles=106,acquisitions=len(captures),tile_date_comparisons=len(comparison),
             comparison=totals.to_dict(orient='records'),quality_cache=str(OUTPUT),spectral_downloads_started=False,inference_started=False,
             baseline_2016='Frozen MPC download plan; no published inference',
             interpretation='Quality effect compares new and old rules with identical retained rejection records. History drift compares old rule with saved repaired selections. New candidate observations still require core/halo validation during future downloads; lost rejection history is not reconstructed.')
(REPORT/'summary.json').write_text(json.dumps(summary,indent=2))
progress('VERIFIED COMPARISON',json.dumps(summary))
display(totals)
