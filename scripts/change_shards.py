"""Render disjoint GTI shards, then merge, build overviews and package once.

Prepare inputs with build_stac_change_visualisation --prepare-only. Each render
process needs its own node-local output directory and the same prepared inputs.
The finish process needs all completed shard databases on node-local storage.
"""
import argparse
from functools import partial
import hashlib
import json
from pathlib import Path
import sqlite3

from scripts.build_stac_change_visualisation import build_archive, encode
from scripts.change_archive import merge_shards, complete_overviews, package_archive


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('stage',choices=['render','finish'])
    parser.add_argument('--prepared',type=Path,required=True)
    parser.add_argument('--output',type=Path,required=True,help='Node-local shard root or finishing directory')
    parser.add_argument('--shards',type=Path,help='Root containing shard-0000/change.mbtiles etc.; finish only')
    parser.add_argument('--shard-count',type=int,required=True)
    parser.add_argument('--shard-index',type=int)
    parser.add_argument('--workers',type=int,default=4)
    parser.add_argument('--block-tiles',type=int,default=8)
    args = parser.parse_args()
    if args.shard_count < 1 or args.workers < 1:
        parser.error('shard-count and workers must be positive')
    document = json.loads((args.prepared/'inputs.json').read_text())
    parameters = document['parameters']
    if parameters['mosaic_engine'] != 'gti':
        parser.error('Prepare with the GTI engine')
    source_id = hashlib.sha256((args.prepared/'inputs.json').read_bytes()).hexdigest()
    results = json.loads((args.prepared/'native-results.json').read_text())
    period = f"{parameters['before'][:4]}-{parameters['after'][:4]}"
    args.output.mkdir(parents=True,exist_ok=True)
    if args.stage == 'render':
        if args.shard_index is None:
            parser.error('render requires --shard-index')
        build_archive(results,args.prepared/'native',args.output/f'shard-{args.shard_index:04d}',
            args.workers,parameters['style'],period,catalogue=document['catalogue'],
            block_tiles=args.block_tiles,min_zoom=parameters['min_zoom'],
            shard_index=args.shard_index,shard_count=args.shard_count,detail_only=True,source_id=source_id)
        return
    if args.shards is None:
        parser.error('finish requires --shards')
    shards = [args.shards/f'shard-{index:04d}'/'change.mbtiles' for index in range(args.shard_count)]
    # Check against the prepared input identity before touching a potentially expensive merged DB.
    for shard in shards:
        if not shard.is_file():
            raise ValueError(f'Missing shard: {shard}')
        with sqlite3.connect(shard.resolve().as_uri()+'?mode=ro',uri=True) as connection:
            identity = json.loads(dict(connection.execute('SELECT name,value FROM metadata'))['render_identity'])
            if identity['source'] != source_id:
                raise ValueError(f'Shard does not match prepared inputs: {shard}')
    database = args.output/'change.mbtiles'
    connection = merge_shards(shards,database)
    try:
        complete_overviews(connection,args.workers,partial(encode,style=parameters['style']),parameters['min_zoom'])
    finally:
        connection.close()
    archive = args.output/f'south-sudan-{period}.pmtiles'
    summary = package_archive(database,archive)
    summary.update(status='VERIFIED',period=period,source_pairs=len(results),parameters=parameters,
                   loss_pixels=sum(r['loss_pixels'] for r in results),
                   gain_pixels=sum(r['gain_pixels'] for r in results),
                   processed_pixels=sum(r['processed_pixels'] for r in results),native_tiles=results)
    (args.output/'summary.json').write_text(json.dumps(summary,indent=2))
    (args.output/'inputs.json').write_bytes((args.prepared/'inputs.json').read_bytes())
    print('VERIFIED',archive,flush=True)


if __name__ == '__main__':
    main()
