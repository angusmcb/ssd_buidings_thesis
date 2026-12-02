"""Stream Web Mercator change blocks through a small GDAL raster tile index."""
from concurrent.futures import ThreadPoolExecutor
from itertools import islice
import math
import os
from pathlib import Path
import threading
import xml.etree.ElementTree as ET

import geopandas as gpd
import morecantile
import rasterio
from rasterio.transform import from_origin
from rasterio.vrt import WarpedVRT
from rasterio.shutil import copy as raster_copy
from rasterio.warp import transform_bounds
from rasterio.windows import Window
from scipy.ndimage import median_filter
from shapely.geometry import box

TMS = morecantile.tms.get('WebMercatorQuad')


def create_change_gti(results, native, destination, zoom=17):
    """Index paired native change/union rasters; alphabetically first valid source wins.

    The GTI grid is snapped to the global display grid. One extra display tile on
    each side accommodates every block's median-filter halo without boundless IO.
    """
    native, destination = Path(native).resolve(), Path(destination).resolve()
    with rasterio.Env() as environment:
        if 'GTI' not in environment.drivers():
            raise RuntimeError('The GTI renderer needs GDAL >=3.9 built with the GTI driver')
    resolution = TMS.matrix(zoom).cellSize
    origin = TMS.xy_bounds(0, 0, zoom)
    virtual_sources = destination.parent / (destination.stem + '.sources')
    virtual_sources.mkdir(parents=True, exist_ok=True)
    rows = []
    for result in sorted(results, key=lambda r: r['tile']):
        path = (native / f"{result['tile']}.tif").resolve()
        with rasterio.open(path) as source:
            if source.count != 2 or source.dtypes != ('int8', 'int8') or source.nodata != 127:
                raise ValueError(f'Expected paired Int8 change/union with nodata 127: {path}')
            bounds = transform_bounds(source.crs, 'EPSG:3857', *source.bounds, densify_pts=21)
            left = origin.left + math.floor((bounds[0]-origin.left)/resolution)*resolution
            top = origin.top - math.floor((origin.top-bounds[3])/resolution)*resolution
            width = math.ceil((bounds[2]-left)/resolution)
            height = math.ceil((top-bounds[1])/resolution)
            virtual = virtual_sources / f"{result['tile']}.vrt"
            # GTI's automatic warp uses an approximate transformer. Explicit VRTs
            # avoid read-block-dependent nearest-neighbour choices at pixel edges.
            # Only VRT descriptions are written; native pixels stay on their grids.
            with WarpedVRT(source, crs='EPSG:3857', transform=from_origin(left,top,resolution,resolution),
                           width=width, height=height, nodata=127, tolerance=1e-12,
                           resampling=rasterio.enums.Resampling.nearest) as warped:
                raster_copy(warped, virtual, driver='VRT')
            # Keep the metadata-only mosaic usable after Slurm scratch is moved.
            document = ET.parse(virtual)
            source_element = document.find('.//SourceDataset')
            source_element.set('relativeToVRT', '1')
            source_element.text = Path(os.path.relpath(path, virtual.parent)).as_posix()
            document.write(virtual, encoding='utf-8', xml_declaration=True)
        rows.append(dict(tile=result['tile'], location=virtual.relative_to(destination.parent).as_posix(),
                         geometry=box(*bounds)))
    if not rows:
        raise ValueError('At least one native change raster is required')
    frame = gpd.GeoDataFrame(rows, crs=3857)
    tile_metres = 256 * resolution
    # Tiny floating-point noise at exact tile edges must not add another tile.
    def tile_rectangle(bounds):
        left, bottom, right, top = bounds
        return (math.floor((left-origin.left)/tile_metres + 1e-8),
                math.floor((origin.top-top)/tile_metres + 1e-8),
                math.ceil((right-origin.left)/tile_metres - 1e-8)-1,
                math.ceil((origin.top-bottom)/tile_metres - 1e-8)-1)
    rectangles = [tile_rectangle(geometry.bounds) for geometry in frame.geometry]
    limit = 2**zoom - 1
    rectangles = [(max(0,a), max(0,b), min(limit,c), min(limit,d)) for a,b,c,d in rectangles]
    rectangles = [(a,b,c,d) for a,b,c,d in rectangles if a <= c and b <= d]
    if not rectangles:
        raise ValueError('Sources do not intersect the Web Mercator tile grid')
    # Tile-grid metadata also makes window reads independent of source UTM zones.
    min_x, min_y = min(r[0] for r in rectangles)-1, min(r[1] for r in rectangles)-1
    max_x, max_y = max(r[2] for r in rectangles)+1, max(r[3] for r in rectangles)+1
    upper = TMS.xy_bounds(min_x, min_y, zoom)
    lower = TMS.xy_bounds(max_x, max_y, zoom)
    metadata = dict(RESX=str(resolution), RESY=str(resolution), BAND_COUNT='2',
                    DATA_TYPE='Int8', NODATA='127', SRS='EPSG:3857', RESAMPLING='nearest',
                    SORT_FIELD='tile', SORT_FIELD_ASC='NO',
                    MINX=str(upper.left), MINY=str(lower.bottom),
                    MAXX=str(lower.right), MAXY=str(upper.top))
    destination.parent.mkdir(parents=True, exist_ok=True)
    temporary = destination.with_name(destination.stem + '.part.gpkg')
    temporary.unlink(missing_ok=True)
    frame.to_file(temporary, layer='tiles', driver='GPKG', engine='pyogrio',
                  layer_metadata=metadata, dataset_metadata={'TILE_INDEX_LAYER': 'tiles'})
    temporary.replace(destination)
    return rectangles


def block_coordinates(rectangles, block_tiles):
    """Merge <=106 source intervals per block row, streaming without a global tile set."""
    if block_tiles < 1:
        raise ValueError('block_tiles must be positive')
    blocks = [(a//block_tiles, b//block_tiles, c//block_tiles, d//block_tiles)
              for a,b,c,d in rectangles]
    for y in range(min(r[1] for r in blocks), max(r[3] for r in blocks)+1):
        intervals = sorted((a,c) for a,b,c,d in blocks if b <= y <= d)
        end = -1
        for start, stop in intervals:
            for x in range(max(start, end+1), stop+1):
                yield x, y
            end = max(end, stop)


def iter_gti_batches(results, native, output, connection, workers, zoom=17, block_tiles=8,
                     prepare=None, shard_index=0, shard_count=1):
    """Yield one bounded block of raw evidence plus halo-filtered display tiles.

    Each worker owns a GTI handle. Only 2*workers block requests are in flight;
    returned tile arrays share the block buffer until the archive writer consumes
    them. Resume checks use the existing SQLite tile primary key, not a national set.
    """
    if not 0 <= shard_index < shard_count:
        raise ValueError('Invalid shard partition')
    if workers < 1 or block_tiles < 1:
        raise ValueError('workers and block_tiles must be positive')
    destination = Path(output) / 'change.gti.gpkg'
    rectangles = create_change_gti(results, native, destination, zoom)
    print('GTI READY', len(rectangles), 'sources; block width', block_tiles, 'tiles', flush=True)
    state, handles, lock = threading.local(), [], threading.Lock()
    tile_min_x, tile_min_y = min(r[0] for r in rectangles), min(r[1] for r in rectangles)
    # Match create_change_gti's padding; clip outer blocks to the source tile range.
    tile_max_x, tile_max_y = max(r[2] for r in rectangles), max(r[3] for r in rectangles)

    def requests():
        for number, (bx, by) in enumerate(block_coordinates(rectangles, block_tiles)):
            if number % shard_count != shard_index:
                continue
            x0, y0 = max(bx*block_tiles, tile_min_x), max(by*block_tiles, tile_min_y)
            x1, y1 = min((bx+1)*block_tiles-1, tile_max_x), min((by+1)*block_tiles-1, tile_max_y)
            completed = set()
            for x in range(x0, x1+1):
                completed.update(connection.execute(
                    'SELECT x,y FROM rendered WHERE x=? AND y>=? AND y<=?', (x,y0,y1)))
            if len(completed) != (x1-x0+1)*(y1-y0+1):
                yield x0,y0,x1,y1,completed

    def read(request):
        x0,y0,x1,y1,completed = request
        if not hasattr(state, 'source'):
            state.source = rasterio.open(destination)
            with lock:
                handles.append(state.source)
        col, row = (x0-tile_min_x+1)*256-1, (y0-tile_min_y+1)*256-1
        width, height = (x1-x0+1)*256+2, (y1-y0+1)*256+2
        values = state.source.read(window=Window(col,row,width,height))
        values[:,values[0] == 127] = 0
        filtered = median_filter(values[0], size=3) if values[1].any() else values[0]
        batch = []
        for y in range(y0,y1+1):
            for x in range(x0,x1+1):
                if (x,y) in completed:
                    continue
                top,left = (y-y0)*256+1, (x-x0)*256+1
                record = (x,y,values[:,top:top+256,left:left+256],
                          filtered[top:top+256,left:left+256])
                batch.append(prepare(*record) if prepare else record)
        return batch

    try:
        with rasterio.Env(GDAL_CACHEMAX=256*1024**2), ThreadPoolExecutor(max_workers=workers) as pool:
            pending = iter(requests())
            while chunk := list(islice(pending, workers*2)):
                yield from pool.map(read, chunk)
    finally:
        for source in handles:
            source.close()
