"""National notebook-style change maps from the published presence STAC collection.

Precomputed tiles use unaligned binary subtraction. The z17 display receives
a 3x3 median, while overviews sum the unfiltered change/union evidence before
applying the colour ramp and union / sqrt(total pixels) opacity. Alignment is
reserved for the separate on-the-fly full-resolution view.
"""
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
from collections import defaultdict, OrderedDict
from io import BytesIO
import argparse
import hashlib
from functools import partial
import json
import threading
import time
from urllib.parse import urljoin

import huggingface_hub as hf
import morecantile
import numpy as np
from PIL import Image
from matplotlib.colors import LinearSegmentedColormap
import rasterio
from rasterio.enums import Resampling
from rasterio.transform import from_bounds, array_bounds, Affine
from rasterio.windows import Window
from rasterio.warp import reproject, transform_bounds
import requests
from scipy.ndimage import median_filter
from shapely.geometry import box as geometry_box
from shapely.strtree import STRtree

CATALOGUE = 'https://huggingface.co/buckets/angusmcb/buildings/resolve/building_presence_stac/collection.json'
PALETTE = LinearSegmentedColormap.from_list('change', ['#C17755', '#918E82', '#1DA09A'], N=257)
MIN_ZOOM, MAX_ZOOM = 0, 17
TMS = morecantile.tms.get('WebMercatorQuad')


def rgba_image(values, zoom, style):
    change, buildings = values
    ratio = np.clip(change / np.maximum(buildings, 1), -1, 1)
    scale = 2 ** (MAX_ZOOM - zoom)
    support = np.clip(buildings / scale, 0, 1)
    if style == 'subdued':
        context = np.zeros((*change.shape, 4), dtype='uint8')
        context[..., :3] = [145, 142, 130]
        context[..., 3] = (support * .2 * 255).astype('uint8')
        foreground = PALETTE(ratio / 2 + .5,
                             alpha=support * np.clip(2 * np.abs(ratio), 0, 1), bytes=True)
        return Image.alpha_composite(Image.fromarray(context), Image.fromarray(foreground))
    alpha = support if style == 'normalized' else (buildings > 0).astype('float32')
    return Image.fromarray(PALETTE(ratio / 2 + .5, alpha=alpha, bytes=True))


def encode(values, zoom, style):
    image = rgba_image(values, zoom, style)
    if not image.getchannel('A').getbbox():
        return None
    stream = BytesIO()
    image.save(stream, format='WEBP', lossless=True, quality=100, method=4, exact=True)
    return stream.getvalue()


def native_change(before_path, after_path, destination, alignment, block_size=2048,
                  include_active_bounds=True):
    """Only jointly observed samples contribute; missing coverage is never loss/gain."""
    loss = gain = union_total = processed = observed = 0
    active_bounds = []
    dx, dy = alignment['dx'], alignment['dy']
    with rasterio.open(before_path) as before, rasterio.open(after_path) as after:
        assert (before.shape, before.transform, before.crs) == (after.shape, after.transform, after.crs)
        assert before.res == (1, 1) and before.nodata == after.nodata == 255
        profile = dict(driver='GTiff', width=after.width, height=after.height, count=2,
                       dtype='int8', nodata=127, crs=after.crs, transform=after.transform,
                       tiled=True, blockxsize=512, blockysize=512, compress='deflate',
                       sparse_ok=True, BIGTIFF='YES')
        temporary = destination.with_suffix('.part.tif')
        with rasterio.open(temporary, 'w', **profile) as output:
            output.descriptions = ('signed_binary_change_gt35', 'either_date_building_union_gt35')
            for row in range(0, after.height, block_size):
                height = min(block_size, after.height-row)
                for col in range(0, after.width, block_size):
                    width = min(block_size, after.width-col)
                    window = Window(col, row, width, height)
                    current = after.read(1, window=window)
                    shifted_window = Window(col-dx, row-dy, width, height)
                    outside = col-dx < 0 or row-dy < 0 or col-dx+width > before.width or row-dy+height > before.height
                    previous = before.read(1, window=shifted_window, boundless=outside, fill_value=255)
                    valid = (current <= 100) & (previous <= 100)
                    processed += width*height
                    observed += int(valid.sum())
                    if not valid.any():
                        continue
                    previous_buildings = previous > 35
                    current_buildings = current > 35
                    union = valid & (previous_buildings | current_buildings)
                    signed = current_buildings.astype('int8')-previous_buildings.astype('int8')
                    signed[~valid] = 127
                    evidence = np.where(valid, union.astype('int8'), 127).astype('int8')
                    output.write(np.stack([signed, evidence]), window=window)
                    loss += int((signed == -1).sum())
                    gain += int((signed == 1).sum())
                    union_total += int(union.sum())
                    if include_active_bounds:
                        for y in range(0, height, 256):
                            for x in range(0, width, 256):
                                if union[y:y+256, x:x+256].any():
                                    box = after.window_bounds(Window(col+x, row+y, min(256,width-x), min(256,height-y)))
                                    active_bounds.append(transform_bounds(after.crs, 4326, *box))
                if row//block_size % 10 == 0:
                    print(destination.stem, 'native rows', row+height, '/', after.height, flush=True)
        temporary.replace(destination)
        assert processed == after.width*after.height
        return dict(loss_pixels=loss, gain_pixels=gain, union_pixels=union_total,
                    processed_pixels=processed, jointly_observed_pixels=observed,
                    active_bounds=active_bounds, geographic=transform_bounds(after.crs,4326,*after.bounds))


def analyse_pair(pair, output, include_active_bounds=True):
    tile, before, after = pair
    record = output / f'{tile}.json'
    destination = output / f'{tile}.tif'
    if record.exists() and destination.exists():
        result = json.loads(record.read_text())
        assert result['alignment']['dx'] == result['alignment']['dy'] == 0, 'Use a fresh output directory for unaligned tiles'
        if not include_active_bounds:
            result.pop('active_bounds', None)
        return result
    started = time.monotonic()
    alignment = dict(dx=0, dy=0, method='none for precomputed tiles')
    result = native_change(before, after, destination, alignment,
                           include_active_bounds=include_active_bounds)
    result.update(tile=tile, alignment=alignment, seconds=time.monotonic()-started)
    record.write_text(json.dumps(result))
    print('NATIVE COMPLETE', tile, result['seconds'], flush=True)
    return result


def intersects(a, b):
    return a[0] < b[2] and a[2] > b[0] and a[1] < b[3] and a[3] > b[1]


def legacy_tile_batches(results, native, workers, completed, transform_tolerance=0.125, prepare=None):
    """Original per-tile reader, retained for numerical regression comparisons."""
    geometry = {r['tile']: r['geographic'] for r in results}
    candidates = defaultdict(set)
    for result in results:
        for box in result['active_bounds']:
            for tile in TMS.tiles(*box, zooms=[MAX_ZOOM]):
                candidates[tile.x,tile.y].add(result['tile'])
    names = list(geometry)
    footprints = [geometry_box(*geometry[name]) for name in names]
    spatial_index = STRtree(footprints)
    for (x,y), owners in candidates.items():
        # Include a one-pixel halo so the detail median sees neighbouring tiles.
        transform = from_bounds(*TMS.xy_bounds(x,y,MAX_ZOOM),256,256) * Affine.translation(-1,-1)
        box = transform_bounds('EPSG:3857','EPSG:4326',*array_bounds(258,258,transform))
        owners.update(names[index] for index in spatial_index.query(geometry_box(*box), predicate='intersects'))
    pending = [item for item in sorted(candidates.items()) if item[0] not in completed]
    state = threading.local()
    handles = []
    lock = threading.Lock()

    def render(item):
        (x,y), owners = item
        if not hasattr(state,'sources'):
            state.sources = OrderedDict()
            with lock:
                handles.append(state.sources)
        values = np.full((2,258,258),127,dtype='int8')
        transform = from_bounds(*TMS.xy_bounds(x,y,MAX_ZOOM),256,256) * Affine.translation(-1,-1)
        for name in sorted(owners):
            if name not in state.sources:
                if len(state.sources) >= 8:
                    _, expired = state.sources.popitem(last=False)
                    expired.close()
                state.sources[name] = rasterio.open(native/f'{name}.tif')
            state.sources.move_to_end(name)
            sampled = np.full_like(values,127)
            reproject(rasterio.band(state.sources[name],(1,2)),sampled,
                      dst_transform=transform,dst_crs='EPSG:3857',
                      src_nodata=127,dst_nodata=127,resampling=Resampling.nearest,
                      tolerance=transform_tolerance)
            fill = (values[0]==127)&(sampled[0]!=127)
            values[:,fill] = sampled[:,fill]
        values[:,values[0]==127] = 0
        detail_change = median_filter(values[0],size=3)[1:-1,1:-1]
        record = (x,y,values[:,1:-1,1:-1].astype('int32'),detail_change)
        return prepare(*record) if prepare else record

    try:
        with rasterio.Env(GDAL_CACHEMAX=256*1024**2), ThreadPoolExecutor(max_workers=workers) as pool:
            for start in range(0,len(pending),128):
                yield list(pool.map(render,pending[start:start+128]))
    finally:
        for sources in handles:
            for source in sources.values():
                source.close()


def build_archive(results, native, output, workers, style, period, catalogue=CATALOGUE,
                  mosaic_engine='gti', block_tiles=8, min_zoom=0,
                  shard_index=0, shard_count=1, detail_only=False, source_id=None):
    from scripts.change_archive import initialize, pack_detail, write_details, complete_overviews, package_archive
    if workers < 1 or not 0 <= min_zoom <= 17 or not 0 <= shard_index < shard_count:
        raise ValueError('Invalid worker count, minimum zoom or shard partition')
    if shard_count > 1 and (not detail_only or mosaic_engine != 'gti'):
        raise ValueError('Multiple shards require GTI detail-only rendering')
    output, native = Path(output), Path(native)
    output.mkdir(parents=True,exist_ok=True)
    database = output/'change.mbtiles'
    geometry = {r['tile']: r['geographic'] for r in results}
    bounds = [min(b[0] for b in geometry.values()), min(b[1] for b in geometry.values()),
              max(b[2] for b in geometry.values()), max(b[3] for b in geometry.values())]
    if source_id is None:
        source_id = hashlib.sha256(json.dumps(sorted((r['tile'],r['geographic'],
            (native/f"{r['tile']}.tif").stat().st_size) for r in results)).encode()).hexdigest()
    identity = json.dumps(dict(version=2,source=source_id,period=period,style=style,
                               catalogue=catalogue,engine=mosaic_engine,min_zoom=min_zoom),sort_keys=True)
    metadata = dict(name=f'South Sudan building change {period}',format='webp',type='overlay',version='1',
                    bounds=','.join(map(str,bounds)),minzoom=str(min_zoom),maxzoom='17',
                    description='Rust loss; grey neutral; teal gain. Model predictions, not confirmed building change.',
                    source_catalogue=catalogue,rendering=style,render_identity=identity,
                    build_stage='detail' if detail_only else 'complete',shard_index=shard_index,
                    shard_count=shard_count,partition_block_tiles=block_tiles if shard_count>1 else '')
    connection = initialize(database,metadata)
    encoder = partial(encode,style=style)
    prepare = partial(pack_detail,encode=encoder)
    try:
        if mosaic_engine == 'gti':
            from scripts.change_gti import iter_gti_batches
            batches = iter_gti_batches(results,native,output,connection,workers,
                block_tiles=block_tiles,prepare=prepare,shard_index=shard_index,shard_count=shard_count)
        elif mosaic_engine == 'python':
            completed = set(connection.execute('SELECT x,y FROM rendered'))
            batches = legacy_tile_batches(results,native,workers,completed,prepare=prepare)
        else:
            raise ValueError(f'Unknown mosaic engine: {mosaic_engine}')
        write_details(connection,batches)
        if detail_only:
            return database,dict(bounds=bounds,shard_index=shard_index,shard_count=shard_count)
        complete_overviews(connection,workers,encoder,min_zoom=min_zoom)
    finally:
        connection.close()
    archive = output/f'south-sudan-{period}.pmtiles'
    summary = package_archive(database,archive)
    return archive,dict(summary,bounds=bounds)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--source-root',type=Path,required=True)
    parser.add_argument('--before',required=True)
    parser.add_argument('--after',required=True)
    parser.add_argument('--output',type=Path,required=True)
    parser.add_argument('--workers',type=int,default=4)
    parser.add_argument('--mosaic-engine',choices=['gti','python'],default='gti',
                        help='GDAL virtual mosaic (default), or the legacy regression reader')
    parser.add_argument('--block-tiles',type=int,default=8,
                        help='Width of each GTI read in 256-pixel display tiles')
    parser.add_argument('--min-zoom',type=int,default=0)
    parser.add_argument('--prepare-only',action='store_true',help='Write native evidence for subsequent parallel spatial shards')
    parser.add_argument('--no-publish',action='store_true',help='Build and verify without publication')
    parser.add_argument('--limit',type=int,help='Bounded pilot only; publication disabled')
    args = parser.parse_args()
    if args.workers < 1 or args.block_tiles < 1 or not 0 <= args.min_zoom <= 17:
        parser.error('workers/block-tiles must be positive and min-zoom must be 0..17')
    style = 'normalized'
    started = time.monotonic()
    args.output.mkdir(parents=True,exist_ok=True)
    native = args.output/'native'
    native.mkdir(exist_ok=True)
    collection = json.loads((args.source_root/'collection.json').read_text())
    # The root and each Item are exactly the locally verified files published to HF.
    selected = {day:{} for day in (args.before,args.after)}
    inputs = []
    for link in collection['links']:
        if link['rel']!='item':
            continue
        item_path = args.source_root/link['href']
        item = json.loads(item_path.read_text())
        day = item['properties']['datetime'][:10]
        if day not in selected:
            continue
        tile = item['properties']['mgrs:tile']
        path = item_path.parent/item['assets']['presence']['href']
        assert path.is_file()
        selected[day][tile] = path
        inputs.append(dict(tile=tile,date=day,asset=urljoin(urljoin(CATALOGUE,link['href']),item['assets']['presence']['href']),bytes=path.stat().st_size))
    assert selected[args.before] and selected[args.before].keys()==selected[args.after].keys()
    names = sorted(selected[args.before])
    if args.limit:
        names = names[:args.limit]
    period = f'{args.before[:4]}-{args.after[:4]}'
    parameters = dict(before=args.before,after=args.after,threshold='strict >35 percent',
                      mosaic_engine=args.mosaic_engine,
                      warp_transform=('1e-12 source pixels' if args.mosaic_engine=='gti' else 'legacy 0.125 source pixels'),
                      alignment='none for precomputed tiles; +/-10m MSE only in the on-the-fly full-resolution view',
                      nodata='jointly observed; missing coverage stays transparent',
                      denominator='either-date building union',aggregation='sum signed change and union before colour',
                      minimum_support_cutoff=None,speckle_filter='3x3 signed-change median at z17 display only; unfiltered overview counts',style=style,
                      ratio='clip((gain-loss)/max(union,1),-1,1)',
                      alpha='clip(union/sqrt(total pixels),0,1); independent of change ratio',
                      colours=['#C17755','#918E82','#1DA09A'],min_zoom=args.min_zoom,
                      display=f'z17 nearest then 2x2 sums; zoom{args.min_zoom}..17',
                      display_cell_factor='2**(17-zoom) z17 samples; alpha normalized to 0..1')
    input_document = dict(catalogue=CATALOGUE,parameters=parameters,assets=inputs)
    identity_path = args.output/'inputs.json'
    if identity_path.exists():
        assert json.loads(identity_path.read_text())==input_document,'Output belongs to a different configuration'
    identity_path.write_text(json.dumps(input_document,indent=2))
    if not args.limit:
        assert len(names)==106
        if not args.no_publish and not args.prepare_only:
            print('Publication account',hf.whoami()['name'],flush=True)
    pairs = [(name,selected[args.before][name],selected[args.after][name]) for name in names]
    print('START',period,len(pairs),'pairs',style,flush=True)
    # A full Juba tile establishes progress and runtime before concurrent processing.
    pilot = next((pair for pair in pairs if pair[0]=='36NUL'), pairs[0])
    with rasterio.Env(GDAL_CACHEMAX=256*1024**2):
        results = [analyse_pair(pilot,native,include_active_bounds=args.mosaic_engine=='python')]
    print('FULL TILE PILOT COMPLETE',pilot[0],results[0]['seconds'],flush=True)
    with rasterio.Env(GDAL_CACHEMAX=256*1024**2), ThreadPoolExecutor(max_workers=args.workers) as pool:
        results.extend(pool.map(lambda pair: analyse_pair(pair,native,include_active_bounds=args.mosaic_engine=='python'),
                                [pair for pair in pairs if pair!=pilot]))
    (args.output/'native-results.json').write_text(json.dumps(results,indent=2))
    if args.prepare_only:
        print('PREPARED',period,len(results),'native tiles',flush=True)
        return
    archive,summary = build_archive(results,native,args.output,args.workers,style,period,
                                    mosaic_engine=args.mosaic_engine,block_tiles=args.block_tiles,
                                    min_zoom=args.min_zoom,source_id=hashlib.sha256(identity_path.read_bytes()).hexdigest())
    summary.update(status='VERIFIED',period=period,source_pairs=len(names),parameters=parameters,
                   loss_pixels=sum(r['loss_pixels'] for r in results),gain_pixels=sum(r['gain_pixels'] for r in results),
                   processed_pixels=sum(r['processed_pixels'] for r in results),seconds=time.monotonic()-started,
                   native_tiles=[{key:value for key,value in r.items() if key!='active_bounds'} for r in results])
    (args.output/'summary.json').write_text(json.dumps(summary,indent=2))
    if not args.limit and not args.no_publish:
        prefix = f'change_visualisation/{period}'
        files = [archive,args.output/'summary.json',identity_path]
        hf.batch_bucket_files('angusmcb/buildings',add=[(file,f'{prefix}/{file.name}') for file in files])
        # Inventory equality and a bounded public range check precede success.
        remote = {file.path:file for file in hf.list_bucket_tree('angusmcb/buildings',prefix=prefix,recursive=True) if isinstance(file,hf.BucketFile)}
        for file in files:
            assert remote[f'{prefix}/{file.name}'].size==file.stat().st_size
        url = f'https://huggingface.co/buckets/angusmcb/buildings/resolve/{prefix}/{archive.name}'
        response = requests.get(url,headers={'Range':'bytes=0-126'},timeout=90)
        response.raise_for_status()
        assert response.status_code==206 and len(response.content)==127 and response.content[:7]==b'PMTiles'
        (args.output/'published.json').write_text(json.dumps(dict(url=url,files=len(files),verified=True),indent=2))
        print('PUBLISHED VERIFIED',url,flush=True)
    print('COMPLETE',json.dumps(summary),flush=True)


if __name__=='__main__':
    main()
