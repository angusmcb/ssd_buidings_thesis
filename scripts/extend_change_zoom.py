"""Add zooms0–5 from saved z6 evidence, preserving existing encoded tiles."""
from pathlib import Path
from io import BytesIO
import argparse
import hashlib
import json
import sqlite3
import zlib
import numpy as np
from PIL import Image
import huggingface_hub as hf
from pmtiles.reader import Reader, MmapSource, all_tiles
from pmtiles.writer import write
from pmtiles.tile import zxy_to_tileid
from scripts.build_stac_change_visualisation import encode


def extend(database, original, destination, style):
    with sqlite3.connect(f'file:{database}?mode=ro',uri=True) as connection:
        current={(x,y):np.frombuffer(zlib.decompress(blob),dtype='int32').reshape(2,256,256).astype('int64')
                 for x,y,blob in connection.execute('SELECT x,y,values_blob FROM evidence WHERE zoom=6')}
    original_totals=sum((a.sum(axis=(1,2)) for a in current.values()),start=np.zeros(2,dtype='int64'))
    extra=[]
    for zoom in range(5,-1,-1):
        parents={}
        for x,y in sorted({(x//2,y//2) for x,y in current}):
            canvas=np.zeros((2,512,512),dtype='int64')
            for dy in range(2):
                for dx in range(2):
                    child=current.get((2*x+dx,2*y+dy))
                    if child is not None:
                        canvas[:,dy*256:(dy+1)*256,dx*256:(dx+1)*256]=child
            values=canvas.reshape(2,256,2,256,2).sum(axis=(2,4),dtype='int64')
            parents[x,y]=values
            data=encode(values,zoom,style)
            if data:
                with Image.open(BytesIO(data)) as image:
                    image.load()
                    assert image.size==(256,256) and image.getchannel('A').getbbox()
                extra.append((zxy_to_tileid(zoom,x,y),data))
        np.testing.assert_array_equal(sum((a.sum(axis=(1,2)) for a in parents.values()),start=np.zeros(2,dtype='int64')),original_totals)
        current=parents
        print('Added zoom',zoom,'nonempty evidence tiles',len(parents),flush=True)
    assert set(current)=={(0,0)}
    digest=hashlib.sha256();count=0
    with original.open('rb') as stream,write(str(destination)) as writer:
        source=MmapSource(stream);reader=Reader(source);header=reader.header();metadata=reader.metadata()
        metadata['minzoom']='0'
        for tileid,data in sorted(extra):
            writer.write_tile(tileid,data)
        for (zoom,x,y),data in all_tiles(source):
            writer.write_tile(zxy_to_tileid(zoom,x,y),data)
            digest.update(data);count+=1
        writer.finalize(header,metadata)
    actual=hashlib.sha256();old_count=zero_count=0
    with destination.open('rb') as stream:
        source=MmapSource(stream);header=Reader(source).header()
        assert header['min_zoom']==0 and header['max_zoom']==17
        for (zoom,x,y),data in all_tiles(source):
            if zoom>=6:
                actual.update(data);old_count+=1
            if zoom==0:
                zero_count+=1;assert (x,y)==(0,0)
        assert old_count==count and actual.digest()==digest.digest() and zero_count==1
        assert header['addressed_tiles_count']==count+len(extra)
    return dict(old_tiles=count,added_tiles=len(extra),tiles=count+len(extra),bytes=destination.stat().st_size,
                minzoom=0,maxzoom=17,old_encoded_tiles_preserved=True,pooled_totals=original_totals.tolist())


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--original',type=Path,required=True)
    parser.add_argument('--output',type=Path,required=True)
    parser.add_argument('--bucket-prefix',default='change_visualisation',help='Separate archive family in the existing buildings bucket')
    args=parser.parse_args();args.output.mkdir(parents=True,exist_ok=True)
    summary=json.loads((args.original/'summary.json').read_text())
    period=summary['period'];filename=f'south-sudan-{period}.pmtiles'
    result=extend(args.original/'change.mbtiles',args.original/filename,args.output/filename,summary['parameters']['style'])
    summary.update({key:result[key] for key in ['tiles','bytes']})
    summary['parameters']['display']='z17 nearest then 2x2 sums; zoom0..17'
    summary['extension']=result
    inputs=json.loads((args.original/'inputs.json').read_text())
    inputs['parameters']=summary['parameters']
    for name,value in [('summary.json',summary),('inputs.json',inputs),('verification.json',result)]:
        (args.output/name).write_text(json.dumps(value,indent=2))
    prefix=f'{args.bucket_prefix}/{period}'
    hf.batch_bucket_files('angusmcb/buildings',add=[(args.output/name,f'{prefix}/{name}') for name in [filename,'summary.json','inputs.json']])
    print('PUBLISHED',period,json.dumps(result),flush=True)


if __name__=='__main__':
    main()
