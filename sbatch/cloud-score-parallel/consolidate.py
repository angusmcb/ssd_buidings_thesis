from pathlib import Path
from contextlib import closing
import json,os,sqlite3,sys,shutil
import numpy as np,pandas as pd,zarr
HOME=Path.home()
MODE=sys.argv[1];ROOT=Path(sys.argv[2]);SOURCE=Path(sys.argv[3])
CLOUD_QUALITY=HOME/'scratch/ssd_rs/cache/sentinel2-quality-masks/mpc-l2a-v4-cs060-demand-2016-2019-2026'
QUALITY_SOURCE=HOME/'scratch/ssd_rs/cache/sentinel2-quality-masks/mpc-l2a-v2-scl7-2016-2019-2026'
PIXEL_CACHE=HOME/'scratch/ssd_rs/cache/sentinel2-window-native-v1'
old_quality=zarr.open_group(QUALITY_SOURCE/'quality.zarr',mode='r')
captures=pd.read_parquet(QUALITY_SOURCE/'captures.parquet')
captures['product_id']=captures['s2:product_uri'].str.removesuffix('.SAFE')
ORIGINAL_PLANS={
 '2016-06-30':HOME/'runs/sentinel2-window-downloads/target-2016-06-30/newest4-365d-rounded1pct-mpc-acquisition-direct',
 '2019-06-30':HOME/'runs/sentinel2-window-downloads/target-2019-06-30/newest4-365d-rounded1pct-mpc-acquisition',
 '2026-06-30':HOME/'runs/sentinel2-window-downloads/newest4-365d-rounded1pct',
}
def verify_tile(tile,plan_root):
 """Verify saved QA and exact cached keys once, without reading imagery payloads."""
 qa=zarr.open_group(CLOUD_QUALITY/'quality.zarr'/tile,mode='r')
 ids=np.asarray(qa['mpc_item_id'][:]).astype(str)
 inventory=captures.set_index('mpc_item_id').loc[ids].reset_index().reset_index()
 positions_by_product=inventory.set_index('product_id')['index']
 checked=np.asarray(qa['cs_checked'][:]);valid=np.asarray(qa['cs_valid_pixel_count'][:]);bad=np.asarray(qa['cs_bad_pixel_count'][:])
 old=old_quality[tile];assert np.array_equal(ids,np.asarray(old['mpc_item_id'][:]).astype(str))
 old_bad=np.asarray(old['old_bad_pct_1km'][:]);x,y=np.asarray(qa['x'][:]),np.asarray(qa['y'][:])
 database=PIXEL_CACHE/tile/f'{tile}.sqlite'
 assert not database.with_suffix('.lock').exists(),f'{tile}: writer still active'
 with closing(sqlite3.connect(database.resolve().as_uri()+'?mode=ro',uri=True)) as connection:
  available=set(connection.execute('SELECT window_id,product_id FROM observations INDEXED BY observation_keys'))
 rows=[]
 for day in ['2016-06-30','2019-06-30','2026-06-30']:
  plan=pd.read_parquet(plan_root/day/f'{tile}.parquet');assert len(plan)==10000 and plan.window_id.is_unique
  ready=plan.selected_count.eq(4).to_numpy(copy=True);qa_selections=0
  for rank in range(4):
   ready&=np.array([key in available for key in zip(plan.window_id,plan[f'product_{rank}'])])
   selected=plan.loc[plan.selected_count.gt(rank)]
   positions=selected[f'quality_product_{rank}'].map(positions_by_product)
   assert positions.notna().all(),f'{tile} {day}: unknown quality source'
   positions=positions.to_numpy(dtype=int)
   columns=((selected.minx.to_numpy()+500-x[0])/1000).astype(int)
   lines=((y[0]-selected.miny.to_numpy()-500)/1000).astype(int)
   assert checked[positions,lines,columns].all(),f'{tile} {day}: untested selected QA'
   assert np.all(valid[positions,lines,columns]==10000),f'{tile} {day}: missing selected QA'
   assert np.all(np.rint(bad[positions,lines,columns].astype('float64')/100)<=1),f'{tile} {day}: CS gate failed'
   assert np.all(old_bad[positions,lines,columns]<=1),f'{tile} {day}: old SCL gate failed'
   qa_selections+=len(selected)
  complete=plan.loc[plan.selected_count.eq(4),[f'product_{rank}' for rank in range(4)]]
  assert complete.nunique(axis=1).eq(4).all()
  physical=complete.apply(lambda values:values.str.replace(r'_N\d{4}_','_',regex=True).str.replace(r'_\d{8}T\d{6}$','',regex=True))
  assert physical.nunique(axis=1).eq(4).all()
  pending=int((plan.selected_count.eq(4)&~ready).sum());assert pending==0,f'{tile} {day}: {pending} pending complete windows'
  rows.append(dict(tile=tile,target_date=day,ready_windows=int(ready.sum()),short_selection=int(plan.selected_count.lt(4).sum()),pending_windows=pending,QA_verified_selections=qa_selections))
 if tile=='36NWP':
  known=pd.read_parquet(plan_root/'2019-06-30/36NWP.parquet').set_index('window_id').loc['36NWP_588000_866000_1000_read1600']
  assert all('20190614T075611' not in str(known[f'product_{rank}']) for rank in range(4))
 stat=database.stat()
 return dict(tile=tile,readiness=rows,sqlite_keys_read=len(available),imagery_payloads_read=0,cache_writes=0,database_identity=dict(size=stat.st_size,mtime_ns=stat.st_mtime_ns,inode=stat.st_ino))

primary=HOME/'runs/sentinel2-cloud-score-downloads/13973604'
manifest=json.loads((SOURCE/'assignments.json').read_text())
handoff=json.loads((ROOT/'handoff.json').read_text())
completed=handoff['completed_tiles']
verification=ROOT/'cache-verification';verification.mkdir(exist_ok=True)
if MODE=='--verify-primary':
 for tile in completed:
  result=verify_tile(tile,primary)
  (verification/f'{tile}.json').write_text(json.dumps(result,indent=2))
  print('VERIFIED PRIMARY',tile,flush=True)
else:
 sources={tile:primary for tile in completed};summaries=[]
 for rank in range(4):
  worker=ROOT/f'worker-{rank}'
  assigned=json.loads((worker/'assigned-tiles.json').read_text())
  expected=[tile for tile in manifest['partitions'][rank] if tile not in completed]
  assert assigned==expected
  summary=json.loads((worker/'summary.json').read_text());assert summary['worker_rank']==rank
  assert summary['tiles']==len(assigned) and summary['date_tile_comparisons']==3*len(assigned)
  assert not set(assigned).intersection(sources)
  summaries.append(summary);sources.update({tile:worker for tile in assigned})
 assert len(sources)==106 and set(sources)==set(manifest['tiles'])
 readiness=[];comparisons=[];statuses=[];rejections=[];failures=[];pilots=[]
 for tile,source in sources.items():
  saved=json.loads((source/'cache-verification'/f'{tile}.json').read_text()) if tile not in completed else json.loads((verification/f'{tile}.json').read_text())
  database=PIXEL_CACHE/tile/f'{tile}.sqlite';stat=database.stat()
  assert saved['database_identity']==dict(size=stat.st_size,mtime_ns=stat.st_mtime_ns,inode=stat.st_ino),f'{tile}: canonical database changed after verification'
  readiness.extend(saved['readiness'])
  if tile not in completed:shutil.copyfile(source/'cache-verification'/f'{tile}.json',verification/f'{tile}.json')
  for day in ['2016-06-30','2019-06-30','2026-06-30']:
   folder=ROOT/day;folder.mkdir(exist_ok=True)
   shutil.copyfile(source/day/f'{tile}.parquet',folder/f'{tile}.parquet')
  statuses.append(pd.read_csv(source/'quality-metadata'/f'{tile}.csv'))
 source_tiles={source:[tile for tile,root in sources.items() if root==source] for source in set(sources.values())}
 for source,tiles in source_tiles.items():
  frame=pd.read_csv(source/'selection-comparison.csv');comparisons.append(frame.loc[frame.tile.isin(tiles)])
  frame=pd.read_parquet(source/'capture_rejections.parquet');rejections.append(frame.loc[frame.tile.isin(tiles)])
  failure_file=source/'download_failures.parquet'
  if failure_file.exists():
   frame=pd.read_parquet(failure_file);failures.append(frame.loc[frame.tile.isin(tiles)])
  for path in source.glob('pilot-*.json'):
   record=json.loads(path.read_text())
   if isinstance(record,dict) and 'observations' in record:pilots.append(dict(source=str(source),**record))
 # Keep the original rejection histories as well as all subsequent repairs.
 for day,folder in ORIGINAL_PLANS.items():
  frame=pd.read_parquet(folder/'capture_rejections.parquet')
  if 'target_date' not in frame:frame['target_date']=day
  rejections.append(frame)
 readiness=pd.DataFrame(readiness);assert len(readiness)==318 and readiness.pending_windows.sum()==0
 readiness.to_parquet(ROOT/'cache_readiness.parquet',index=False)
 totals=readiness.groupby('target_date').sum(numeric_only=True).reset_index();totals.to_csv(ROOT/'readiness-totals.csv',index=False)
 status=pd.concat(statuses,ignore_index=True);assert len(status)==31311
 assert not status.duplicated(['tile','capture_id']).any()
 status.to_parquet(ROOT/'quality-status.parquet',index=False)
 status.groupby('status').size().rename('captures').to_csv(ROOT/'quality-status-totals.csv')
 comparison=pd.concat(comparisons,ignore_index=True);assert len(comparison)==318
 comparison.to_csv(ROOT/'selection-comparison.csv',index=False)
 comparison.groupby('target_date').sum(numeric_only=True).to_csv(ROOT/'selection-totals.csv')
 rejected=pd.concat(rejections,ignore_index=True).drop_duplicates();rejected.to_parquet(ROOT/'capture_rejections.parquet',index=False)
 failures=pd.concat(failures,ignore_index=True) if failures else pd.DataFrame(columns=['tile','target_date','window_id','error'])
 failures.to_parquet(ROOT/'download_failures.parquet',index=False)
 assert any(p['day']=='2016-06-30' for p in pilots) and any(p['day']!='2016-06-30' for p in pilots)
 (ROOT/'pilot-records.json').write_text(json.dumps(pilots,indent=2))
 (ROOT/'source-roots.json').write_text(json.dumps({tile:str(source) for tile,source in sources.items()},indent=2))
 summary=dict(tiles=106,date_tile_comparisons=318,quality_captures=31311,screening='newest-first-on-demand',parallel_workers=4,new_observations=handoff['durable_new_observations']+sum(s['new_observations'] for s in summaries),primary_new_observations=handoff['durable_new_observations'],worker_new_observations=[s['new_observations'] for s in summaries],readiness=totals.to_dict('records'),plan_root=str(ROOT),pixel_cache=str(PIXEL_CACHE),quality_cache=str(CLOUD_QUALITY),network_failure_records=len(failures),rejection_records=len(rejected),inference_started=False,publication_performed=False)
 (ROOT/'summary.json').write_text(json.dumps(summary,indent=2))
 print(json.dumps(summary,indent=2),flush=True)
