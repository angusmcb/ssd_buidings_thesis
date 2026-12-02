"""Bounded parallel encoding, count pyramids, shard merging and one-pass packaging."""
from concurrent.futures import ThreadPoolExecutor
from io import BytesIO
import hashlib
from pathlib import Path
import sqlite3
import struct
import zlib

import numpy as np
from PIL import Image
from pmtiles.convert import mbtiles_to_pmtiles
from pmtiles.reader import Reader, MmapSource, all_tiles
from pmtiles.tile import TileType

SCHEMA = '''
CREATE TABLE IF NOT EXISTS metadata(name TEXT PRIMARY KEY,value TEXT);
CREATE TABLE IF NOT EXISTS tiles(zoom_level INTEGER,tile_column INTEGER,tile_row INTEGER,tile_data BLOB,
 PRIMARY KEY(zoom_level,tile_column,tile_row));
CREATE TABLE IF NOT EXISTS evidence(zoom INTEGER,x INTEGER,y INTEGER,values_blob BLOB,PRIMARY KEY(zoom,x,y));
CREATE TABLE IF NOT EXISTS rendered(x INTEGER,y INTEGER,PRIMARY KEY(x,y));
CREATE TABLE IF NOT EXISTS completed_zooms(zoom INTEGER PRIMARY KEY);
'''


def validate_image(data):
    if data is None:
        return
    with Image.open(BytesIO(data)) as image:
        image.load()
        if image.format != 'WEBP' or image.size != (256,256) or not image.convert('RGBA').getchannel('A').getbbox():
            raise ValueError('Invalid or fully transparent encoded display tile')


def pack_detail(x,y,values,filtered,encode):
    if not values[1].any():
        return x,y,None,None
    values = values.astype('int32',copy=False)
    evidence = zlib.compress(values.tobytes())
    display = values.copy()
    display[0] = filtered
    data = encode(display,17)
    validate_image(data)
    return x,y,evidence,data


def initialize(database, metadata):
    connection = sqlite3.connect(database,timeout=60)
    connection.executescript(SCHEMA)
    previous = dict(connection.execute('SELECT name,value FROM metadata'))
    for key in ['render_identity','build_stage','shard_index','shard_count','partition_block_tiles']:
        if key in previous and previous[key] != str(metadata.get(key,'')):
            connection.close()
            raise ValueError(f'Output belongs to a different build: {key}')
    if 'render_identity' not in previous and connection.execute('SELECT 1 FROM rendered LIMIT 1').fetchone():
        connection.close()
        raise ValueError('Use a fresh directory for the optimized archive format')
    connection.executemany('INSERT OR REPLACE INTO metadata VALUES (?,?)',[(k,str(v)) for k,v in metadata.items()])
    connection.commit()
    return connection


def write_details(connection,batches):
    processed = 0
    try:
        for batch in batches:
            evidence,images,rendered = [],[],[]
            for x,y,blob,data in batch:
                if blob is not None:
                    evidence.append((17,x,y,blob))
                if data is not None:
                    images.append((17,x,(1<<17)-1-y,data))
                rendered.append((x,y))
            connection.executemany('INSERT OR REPLACE INTO evidence VALUES (?,?,?,?)',evidence)
            connection.executemany('INSERT OR REPLACE INTO tiles VALUES (?,?,?,?)',images)
            connection.executemany('INSERT OR IGNORE INTO rendered VALUES (?,?)',rendered)
            connection.commit()
            processed += len(batch)
            print('DETAIL',processed,'tiles',flush=True)
        connection.execute("INSERT OR REPLACE INTO metadata VALUES ('detail_complete','1')")
        connection.commit()
    finally:
        batches.close()


def evidence_dtype(zoom):
    # z6 can sum at most 2**22 z17 samples. Coarser levels need int64.
    return np.dtype('int32' if zoom >= 6 else 'int64')


def complete_overviews(connection,workers,encode,min_zoom=0):
    if not 0 <= min_zoom <= 17 or workers < 1:
        raise ValueError('Invalid minimum zoom or worker count')

    def calculate(item):
        zoom,x,y,children = item
        dtype = evidence_dtype(zoom)
        canvas = np.zeros((2,512,512),dtype=dtype)
        for (dx,dy),blob in children:
            canvas[:,dy*256:(dy+1)*256,dx*256:(dx+1)*256] = np.frombuffer(
                zlib.decompress(blob),dtype=evidence_dtype(zoom+1)).reshape(2,256,256)
        values = canvas.reshape(2,256,2,256,2).sum(axis=(2,4),dtype=dtype)
        if not values[1].any():
            return x,y,None,None
        data = encode(values,zoom)
        validate_image(data)
        return x,y,zlib.compress(values.tobytes()),data

    with ThreadPoolExecutor(max_workers=workers) as pool:
        for zoom in range(16,min_zoom-1,-1):
            if connection.execute('SELECT 1 FROM completed_zooms WHERE zoom=?',(zoom,)).fetchone():
                continue
            # SQL groups on node-local storage; no country-sized Python parent set.
            cursor = connection.execute('SELECT x/2,y/2 FROM evidence WHERE zoom=? '
                                        'GROUP BY x/2,y/2 ORDER BY x/2,y/2',(zoom+1,))
            processed = 0
            while parents := cursor.fetchmany(128):
                work = []
                for x,y in parents:
                    children = []
                    for dy in range(2):
                        for dx in range(2):
                            child = connection.execute('SELECT values_blob FROM evidence WHERE zoom=? AND x=? AND y=?',
                                                       (zoom+1,2*x+dx,2*y+dy)).fetchone()
                            if child:
                                children.append(((dx,dy),child[0]))
                    work.append((zoom,x,y,children))
                for x,y,blob,data in pool.map(calculate,work):
                    if blob is not None:
                        connection.execute('INSERT OR REPLACE INTO evidence VALUES (?,?,?,?)',(zoom,x,y,blob))
                    if data is not None:
                        connection.execute('INSERT OR REPLACE INTO tiles VALUES (?,?,?,?)',(zoom,x,(1<<zoom)-1-y,data))
                connection.commit()
                processed += len(parents)
            cursor.close()
            connection.execute('INSERT INTO completed_zooms VALUES (?)',(zoom,))
            connection.commit()
            print('OVERVIEW COMPLETE',zoom,processed,flush=True)


def payload_signature(rows):
    total,count = 0,0
    for zoom,x,y,data in rows:
        digest = hashlib.sha256(struct.pack('<BII',zoom,x,y)+data).digest()
        total = (total+int.from_bytes(digest,'big')) % (1<<256)
        count += 1
    return count,f'{total:064x}'


def package_archive(database,archive):
    database,archive = Path(database),Path(archive)
    with sqlite3.connect(database) as connection:
        expected = payload_signature((z,x,(1<<z)-1-y,data) for z,x,y,data in connection.execute(
            'SELECT zoom_level,tile_column,tile_row,tile_data FROM tiles'))
    if not expected[0]:
        raise ValueError('No non-transparent display tiles to package')
    temporary = archive.with_name(archive.stem+'.part.pmtiles')
    mbtiles_to_pmtiles(str(database),str(temporary),maxzoom=17)
    with temporary.open('rb') as file:
        source = MmapSource(file)
        header = Reader(source).header()
        actual = payload_signature((z,x,y,data) for (z,x,y),data in all_tiles(source))
        if header['tile_type'] != TileType.WEBP or actual != expected or header['addressed_tiles_count'] != expected[0]:
            raise ValueError('Packaged archive does not match the validated database tiles')
    temporary.replace(archive)
    return dict(tiles=expected[0],bytes=archive.stat().st_size,
                minzoom=header['min_zoom'],maxzoom=header['max_zoom'],payload_signature=actual[1])


def merge_shards(shards,database):
    """Merge only complete, matching, disjoint z17 shards. Preserve finished merges on resume."""
    shards = list(map(Path,shards))
    configurations = []
    for index,path in enumerate(shards):
        if not path.is_file():
            raise ValueError(f'Missing shard: {path}')
        with sqlite3.connect(path.resolve().as_uri()+'?mode=ro',uri=True) as source:
            metadata = dict(source.execute('SELECT name,value FROM metadata'))
            if metadata.get('detail_complete') != '1' or metadata.get('build_stage') != 'detail':
                raise ValueError(f'Incomplete shard: {path}')
            if metadata.get('shard_index') != str(index) or metadata.get('shard_count') != str(len(shards)):
                raise ValueError(f'Invalid shard partition: {path}')
            if source.execute('SELECT 1 FROM evidence WHERE zoom!=17 LIMIT 1').fetchone():
                raise ValueError(f'Shard contains overviews: {path}')
            configurations.append(metadata)
    if not shards:
        raise ValueError('At least one shard is required')
    first = configurations[0]
    for metadata in configurations[1:]:
        if any(metadata.get(k) != first.get(k) for k in ['render_identity','partition_block_tiles','shard_count']):
            raise ValueError('Shards belong to different inputs or partitions')
    merged = dict(first,build_stage='merged',shard_index='all')
    connection = initialize(database,merged)
    if connection.execute("SELECT 1 FROM metadata WHERE name='merge_complete' AND value='1'").fetchone():
        return connection
    # A failed merge can be repeated; expensive overview work starts only after this flag is committed.
    for table in ['evidence','tiles','rendered','completed_zooms']:
        connection.execute(f'DELETE FROM {table}')
    connection.commit()
    try:
        for path in shards:
            connection.execute('ATTACH DATABASE ? AS incoming',(str(path),))
            try:
                for table in ['evidence','tiles','rendered']:
                    connection.execute(f'INSERT INTO {table} SELECT * FROM incoming.{table}')
                connection.commit()
            finally:
                connection.rollback()
                connection.execute('DETACH DATABASE incoming')
        connection.execute("INSERT OR REPLACE INTO metadata VALUES ('merge_complete','1')")
        connection.commit()
    except Exception:
        connection.close()
        raise
    return connection
