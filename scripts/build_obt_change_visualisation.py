"""Native Open Buildings Temporal comparisons using the shared change renderer."""
from concurrent.futures import ThreadPoolExecutor
from contextlib import ExitStack
import argparse
import hashlib
import json
import os
from pathlib import Path
import time

import numpy as np
import rasterio
from rasterio.features import geometry_mask
from rasterio.windows import Window
from rasterio.warp import transform_bounds
from shapely.geometry import box, shape, mapping
from shapely.ops import transform
from pyproj import Transformer

from scripts.build_stac_change_visualisation import build_archive

CATALOGUE = 'https://developers.google.com/earth-engine/datasets/catalog/GOOGLE_Research_open-buildings-temporal_v1'
PERIODS = ((2016, 2019), (2019, 2023))
PARAMETERS = dict(
    source='Google Open Buildings 2.5D Temporal v1',
    threshold='strict native float32 >0.35; no percent quantization',
    native_pixel_metres=0.5, effective_resolution_metres=4,
    alignment='none for precomputed tiles',
    nodata='jointly observed within the previous 106-tile map footprint; missing stays transparent',
    denominator='either-date building union',
    aggregation='sum unfiltered signed change and union before colour',
    speckle_filter='3x3 signed-change median at z17 display only; unfiltered overview counts',
    style='normalized', ratio='clip((gain-loss)/max(union,1),-1,1)',
    alpha='clip(union/sqrt(total pixels),0,1); independent of change ratio',
    colours=['#C17755', '#918E82', '#1DA09A'],
    display='native threshold then z17 nearest in memory then 2x2 sums; zoom6..17',
)


def native_triple(records, footprint, output, block_size=4096, native_region=None):
    """Read each native source once, retaining two unfiltered comparisons."""
    key = f"{records[0]['crs'].split(':')[1]}_{records[0]['bounds'][0]:g}_{records[0]['bounds'][3]:g}"
    destinations = [output/f'{a}-{b}'/'native'/f'{key}.tif' for a,b in PERIODS]
    reports = [path.with_suffix('.json') for path in destinations]
    if all(path.exists() for path in destinations+reports):
        return [json.loads(path.read_text()) for path in reports]
    started = time.monotonic()
    region = native_region if native_region is not None else transform(
        Transformer.from_crs(4326, records[0]['crs'], always_xy=True).transform, footprint)
    totals = [dict(loss_pixels=0, gain_pixels=0, union_pixels=0, processed_pixels=0,
                   jointly_observed_pixels=0, active_bounds=[]) for _ in PERIODS]
    with ExitStack() as stack:
        sources = [stack.enter_context(rasterio.open(r['uri'].replace('gs://', 'https://storage.googleapis.com/')))
                   for r in records]
        source = sources[0]
        assert all((s.shape,s.transform,s.crs)==(source.shape,source.transform,source.crs) for s in sources)
        assert source.res == (0.5,0.5) and all(s.count==3 for s in sources)
        profile = dict(driver='GTiff', width=source.width, height=source.height, count=2,
                       dtype='int8', nodata=127, crs=source.crs, transform=source.transform,
                       tiled=True, blockxsize=512, blockysize=512, compress='deflate',
                       sparse_ok=True, BIGTIFF='YES')
        outputs=[]
        for path in destinations:
            path.parent.mkdir(parents=True, exist_ok=True)
            outputs.append(stack.enter_context(rasterio.open(path.with_suffix('.part.tif'), 'w', **profile)))
        for row in range(0,source.height,block_size):
            for col in range(0,source.width,block_size):
                width,height=min(block_size,source.width-col),min(block_size,source.height-row)
                window=Window(col,row,width,height)
                rectangle=box(*source.window_bounds(window))
                if not region.intersects(rectangle): continue
                inside = (np.ones((height,width),dtype=bool) if region.covers(rectangle) else
                          geometry_mask([mapping(region.intersection(rectangle))],(height,width),
                                        source.window_transform(window),invert=True))
                values = [s.read(3,window=window) for s in sources]
                valid = [np.isfinite(v)&(v>=0)&(v<=1)&inside for v in values]
                buildings = [v>np.float32(.35) for v in values]
                for index, (before, after) in enumerate(((0,1),(1,2))):
                    observed=valid[before]&valid[after]
                    union=observed&(buildings[before]|buildings[after])
                    signed=buildings[after].astype('int8')-buildings[before].astype('int8')
                    signed[~observed]=127
                    evidence=np.where(observed,union.astype('int8'),127).astype('int8')
                    outputs[index].write(np.stack([signed,evidence]),window=window)
                    total=totals[index]
                    total['processed_pixels']+=int(inside.sum())
                    total['jointly_observed_pixels']+=int(observed.sum())
                    total['loss_pixels']+=int((signed==-1).sum())
                    total['gain_pixels']+=int((signed==1).sum())
                    total['union_pixels']+=int(union.sum())
                    for y in range(0,height,512):
                        for x in range(0,width,512):
                            if union[y:y+512,x:x+512].any():
                                bounds=source.window_bounds(Window(col+x,row+y,min(512,width-x),min(512,height-y)))
                                total['active_bounds'].append(transform_bounds(source.crs,4326,*bounds))
        geographic=transform_bounds(source.crs,4326,*source.bounds)
    for path,report,total in zip(destinations,reports,totals):
        path.with_suffix('.part.tif').replace(path)
        total.update(tile=key, geographic=geographic, alignment=dict(dx=0,dy=0,method='none for precomputed tiles'),
                     seconds=time.monotonic()-started, native_pixel_area_m2=.25,
                     source_uris=[r['uri'] for r in records])
        temporary=report.with_suffix('.part.json');temporary.write_text(json.dumps(total));temporary.replace(report)
    print('NATIVE COMPLETE',key,round(time.monotonic()-started,2),flush=True)
    return totals


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('mode',choices=['native','render'])
    parser.add_argument('--inventory',type=Path,required=True)
    parser.add_argument('--footprint',type=Path,required=True)
    parser.add_argument('--output',type=Path,required=True)
    parser.add_argument('--workers',type=int,default=4)
    parser.add_argument('--period',choices=['2016-2019','2019-2023'])
    args=parser.parse_args()
    records=json.loads(args.inventory.read_text())
    footprint=shape(json.loads(args.footprint.read_text()))
    groups={}
    for record in records:
        groups.setdefault((record['crs'],tuple(record['bounds'])),{})[record['year']]=record
    assert len(groups)==8777 and all(set(group)=={2016,2019,2023} for group in groups.values())
    identity=dict(catalogue=CATALOGUE,parameters=PARAMETERS,
                  inventory_sha256=hashlib.sha256(args.inventory.read_bytes()).hexdigest(),
                  footprint_sha256=hashlib.sha256(args.footprint.read_bytes()).hexdigest())
    if args.mode=='native':
        rank=int(os.environ.get('SLURM_PROCID',0));ranks=int(os.environ.get('SLURM_NTASKS',1))
        ordered=sorted(groups)
        selected=[groups[key] for key in ordered[rank::ranks]]
        projected={crs:transform(Transformer.from_crs(4326,crs,always_xy=True).transform,footprint)
                   for crs in {key[0] for key in groups}}
        for a,b in PERIODS:
            directory=args.output/f'{a}-{b}';directory.mkdir(parents=True,exist_ok=True)
            config=directory/f'identity-rank-{rank}.json'
            if config.exists():assert json.loads(config.read_text())==identity
            config.write_text(json.dumps(identity,indent=2))
        print('NATIVE START',rank,ranks,len(selected),'triples',flush=True)
        with rasterio.Env(GDAL_CACHEMAX=128*1024**2,GDAL_DISABLE_READDIR_ON_OPEN='EMPTY_DIR',
                          GDAL_HTTP_MULTIRANGE='YES',GDAL_HTTP_CONNECTTIMEOUT='15',GDAL_HTTP_TIMEOUT='90',
                          GDAL_HTTP_MAX_RETRY='2'):
            with ThreadPoolExecutor(max_workers=args.workers) as pool:
                for _ in pool.map(lambda group:native_triple([group[y] for y in [2016,2019,2023]],footprint,args.output,
                                                          native_region=projected[group[2016]['crs']]),selected):pass
        (args.output/f'native-rank-{rank}-complete.json').write_text(json.dumps(dict(rank=rank,triples=len(selected),identity=identity)))
    else:
        assert args.period
        output=args.output/args.period;native=output/'native'
        results=[json.loads(path.read_text()) for path in sorted(native.glob('*.json'))]
        assert len(results)==len(groups)
        for config in output.glob('identity-rank-*.json'):assert json.loads(config.read_text())==identity
        before,after=map(int,args.period.split('-'))
        inputs=dict(**identity,assets=[r for r in records if r['year'] in [before,after]])
        inputs['parameters']=dict(PARAMETERS,before=f'{before}-06-30',after=f'{after}-06-30')
        (output/'inputs.json').write_text(json.dumps(inputs,indent=2))
        started=time.monotonic()
        archive,summary=build_archive(results,native,output,args.workers,'normalized',args.period,CATALOGUE)
        summary.update(status='VERIFIED',period=args.period,source_pairs=len(groups),parameters=inputs['parameters'],
                       loss_pixels=sum(r['loss_pixels'] for r in results),gain_pixels=sum(r['gain_pixels'] for r in results),
                       native_pixel_area_m2=.25,native_results_count=len(results),seconds=time.monotonic()-started)
        (output/'summary.json').write_text(json.dumps(summary,indent=2))
        print('ARCHIVE VERIFIED',archive,summary['tiles'],flush=True)


if __name__=='__main__':main()
