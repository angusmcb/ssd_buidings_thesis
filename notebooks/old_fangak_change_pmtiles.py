# ---
# jupyter:
#   jupytext:
#     formats: ipynb,py:percent
#     text_representation:
#       extension: .py
#       format_name: percent
#       format_version: '1.3'
#   kernelspec:
#     display_name: ssd-rs
#     language: python
#     name: python3
# ---

# %% [markdown]
# # Old Fangak: public footprint-change PMTiles
#
# A 4 km pilot inside MGRS tile 36PTR, comparing 2019-06-30 with 2026-06-30.
# These are Sentinel-2 model predictions from the public `angusmcb/buildings`
# bucket, not OBT observations. Each COG contains one date, so two are needed.
# Run with the repository kernel (`uv sync --group dev`).
#
# Follow `obt_footprint_change_leaflet.ipynb`: threshold native scores, sum into
# native 1 m footprint density, average over a ~570 m square, select absolute and
# relative net change, then retain fine changes agreeing with that direction.
# Green means gain, rust loss (the public viewer palette). Thresholds are exploratory; this is model-derived
# footprint change, not confirmed construction, demolition, or displacement.
# The final cells publish the archive to the **public** input bucket and preview
# it via anonymous HTTP range requests. Rerunning publication replaces this pilot.

# %%
from pathlib import Path
from io import BytesIO
import json
import math
import mmap

import huggingface_hub as hf
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap
import morecantile
import numpy as np
from PIL import Image
from pyproj import Transformer
import rasterio
from rasterio.enums import Resampling
from rasterio.transform import Affine, from_bounds
from rasterio.windows import Window
from rasterio.warp import reproject, transform_bounds
from scipy.ndimage import uniform_filter
from pmtiles.writer import write
from pmtiles.reader import Reader
from pmtiles.tile import Compression, TileType, zxy_to_tileid
import requests
from IPython.display import HTML, display

ROOT = Path.cwd().parent if Path.cwd().name == 'notebooks' else Path.cwd()
BUCKET = 'angusmcb/buildings'
DATES = ('2019-06-30', '2026-06-30')
TILE = '36PTR'
# Town location: https://www.openstreetmap.org/node/2513118810
LONGITUDE, LATITUDE = 30.88003, 9.06689
SIDE_METRES = 4000
FACTOR = 1
PRESENCE_THRESHOLD = 0.35
CONTEXT_THRESHOLD_PERCENT = 20  # Either-date building underlay, matching the reference notebook.
SUPPORT_METRES = 570
MINIMUM_CHANGE_M2_PER_HA = 5
MINIMUM_RELATIVE_CHANGE = 0.20
CHANGE_DISPLAY_MAX = 500
MIN_ZOOM, MAX_ZOOM = 8, 17
change_colormap = LinearSegmentedColormap.from_list('rust_green', ['#BC4F25', '#EFEDE3', '#2E7E72'])
SOURCE_DIR = ROOT / 'cache/old-fangak-change'
OUTPUT_DIR = ROOT / 'exports/old-fangak-change'
SOURCE_DIR.mkdir(parents=True, exist_ok=True)
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
archive_path = OUTPUT_DIR / 'old-fangak-2019-2026.pmtiles'
remote_path = 'pmtiles/old-fangak/old-fangak-2019-2026.pmtiles'
public_url = f'https://huggingface.co/buckets/{BUCKET}/resolve/{remote_path}'

# %% [markdown]
# ## Inspect sizes and download the two public COGs
# About 81 MiB compressed combined. Source downloads are disposable cache;
# outputs stay in `exports`. No credentials are needed to read these inputs.

# %%
remote_sources = [f'STAC/{date}/{TILE}/presence.tif' for date in DATES]
source_paths = [SOURCE_DIR / f'{TILE}-{date}.tif' for date in DATES]
source_entries = {entry.path: entry for entry in hf.get_bucket_paths_info(BUCKET, remote_sources, token=False)}
source_sizes = [source_entries[p].size for p in remote_sources]
print(f'Two COGs: {sum(source_sizes) / 2**20:.1f} MiB compressed')
for remote, local, size in zip(remote_sources, source_paths, source_sizes):
    if not local.exists() or local.stat().st_size != size:
        temporary = local.with_suffix('.part.tif')
        hf.download_bucket_files(BUCKET, [(remote, temporary)], token=False, raise_on_missing_files=True)
        temporary.replace(local)

# %% [markdown]
# ## Read one aligned native-pixel window and pool thresholded footprints
# Keep the same UTM grid in both dates. Read a neighbourhood halo so the displayed
# square does not acquire an artificial filter border. Missing pixels invalidate
# the analysis cell and any neighbourhood touching it. No source overviews enter
# the calculation. Density is m² footprint per hectare, using projected UTM area.

# %%
with rasterio.open(source_paths[0]) as source:
    source_crs, source_transform, source_shape = source.crs, source.transform, source.shape
    assert source_crs.to_epsg() == 32636 and source.res == (1.0, 1.0)
    assert source.count == 1 and source.nodata == 255 and source.dtypes == ('uint8',)
    x, y = Transformer.from_crs(4326, source_crs, always_xy=True).transform(LONGITUDE, LATITUDE)
    row, column = source.index(x, y)
    side_pixels = round(SIDE_METRES / FACTOR) * FACTOR
    left = (column - side_pixels // 2) // FACTOR * FACTOR
    top = (row - side_pixels // 2) // FACTOR * FACTOR
    cell_metres = FACTOR * source.res[0]
    window_size = max(1, 2 * round((SUPPORT_METRES / cell_metres - 1) / 2) + 1)
    halo = window_size // 2
    read_window = Window(left - halo * FACTOR, top - halo * FACTOR,
                         side_pixels + 2 * halo * FACTOR, side_pixels + 2 * halo * FACTOR)
    analysis_transform = source.window_transform(read_window) * Affine.scale(FACTOR)
    output_transform = source.window_transform(Window(left, top, side_pixels, side_pixels)) * Affine.scale(FACTOR)
    assert read_window.col_off >= 0 and read_window.row_off >= 0
    assert read_window.col_off + read_window.width <= source.width
    assert read_window.row_off + read_window.height <= source.height

density = []
building_union = None
for path in source_paths:
    with rasterio.open(path) as source:
        assert (source.crs, source.transform, source.shape) == (source_crs, source_transform, source_shape)
        assert source.count == 1 and source.nodata == 255 and source.dtypes == ('uint8',)
        scores = source.read(1, window=read_window, masked=True)
    assert np.all((scores.compressed() >= 0) & (scores.compressed() <= 100))
    present = (scores.data > CONTEXT_THRESHOLD_PERCENT) & ~np.ma.getmaskarray(scores)
    building_union = present if building_union is None else building_union | present
    rows, columns = np.array(scores.shape) // FACTOR
    valid = (~np.ma.getmaskarray(scores)).reshape(rows, FACTOR, columns, FACTOR).all(axis=(1, 3))
    counts = (scores.data / 100 >= PRESENCE_THRESHOLD).reshape(rows, FACTOR, columns, FACTOR).sum(axis=(1, 3))
    density.append(np.where(valid, counts * 10000 / FACTOR**2, np.nan).astype('float32'))
print(f'Analysis cells: {cell_metres:g} m; neighbourhood: {window_size * cell_metres:g} m')

# %% [markdown]
# ## Select neighbourhood change and restore fine spatial detail
# Relative change is symmetric: |after − before| / max(before, after).
# Opposite-sign fine changes are suppressed, so use raw totals for area accounting.

# %%
change = density[1] - density[0]
valid = np.isfinite(change)
coverage = uniform_filter(valid.astype('float64'), size=window_size, mode='constant', cval=0)
complete = coverage > 1 - 1e-10
local_density = [uniform_filter(np.where(valid, values, 0), size=window_size,
                                mode='constant', cval=0) for values in density]
local_change = local_density[1] - local_density[0]
larger = np.maximum(*local_density)
relative = np.divide(np.abs(local_change), larger, out=np.zeros_like(larger), where=larger > 0)
passes = (np.abs(local_change) >= MINIMUM_CHANGE_M2_PER_HA) & (relative >= MINIMUM_RELATIVE_CHANGE)
direction = np.where(passes, np.sign(local_change), 0)
retained = np.where(complete, np.where(change * direction > 0, change, 0), np.nan)
side_cells = side_pixels // FACTOR
crop = (slice(halo, halo + side_cells), slice(halo, halo + side_cells))
final_change = retained[crop]
raw_change = change[crop]
assert FACTOR == 1, "This native context display expects one source pixel per cell"
building_context = np.where(valid[crop], building_union[crop], np.nan).astype("float32")
print("Building-context pixels without retained change:", int(((building_context > 0) & (final_change == 0)).sum()))
assert np.isfinite(final_change).any(), 'No complete neighbourhoods in this window'
print('Raw net footprint change (m²):', float(np.nansum(raw_change) * cell_metres**2 / 10000))
print('Retained loss / gain cells:', int((final_change < 0).sum()), int((final_change > 0).sum()))
fig, axes = plt.subplots(1, 2, figsize=(12, 5), constrained_layout=True)
for ax, values, title in zip(axes, (raw_change, final_change), ('Unfiltered change', 'Retained change')):
    plot = ax.imshow(values, cmap=change_colormap, vmin=-CHANGE_DISPLAY_MAX, vmax=CHANGE_DISPLAY_MAX)
    ax.set_title(title)
    ax.set_axis_off()
fig.colorbar(plot, ax=axes, label='m² footprint / ha')
plt.show()

# %% [markdown]
# ## Encode the display pyramid as PNG PMTiles
# Analysis remains on the native UTM grid. Only display pixels are reprojected
# in memory to Web Mercator using nearest neighbour; no intermediate resampled
# raster is written. Zooms 8–17 are a pilot preview, not area-preserving summaries:
# sparse changes can disappear at low zoom. At z17, display pixels are about
# 1.18 m on the ground here, sampling native 1 m analysis pixels without
# upsampling. Higher browser zooms overzoom z17. Grey is the union of building
# evidence above 20 percent in either date, below the retained change overlay.
# Grey does not establish that a building is unchanged. Empty land is transparent.
# At lower zooms, average the union and signed change; divide net change by the
# building union with the reference notebook's scale floor. Its opacity rule
# keeps sparse grey context visible. Opposite changes can cancel in an overview.

# %%
height, width = final_change.shape
utm_bounds = rasterio.transform.array_bounds(height, width, output_transform)
west, south, east, north = transform_bounds(source_crs, 4326, *utm_bounds)
tms = morecantile.tms.get('WebMercatorQuad')
tiles = sorted((tile for zoom in range(MIN_ZOOM, MAX_ZOOM + 1)
                for tile in tms.tiles(west, south, east, north, zooms=[zoom])),
               key=lambda t: zxy_to_tileid(t.z, t.x, t.y))
metadata = dict(name='Old Fangak footprint change: 2019–2026', format='png',
                description='Rust loss / green gain over grey either-date building context; empty land and missing data transparent.',
                attribution='ssd_rs Sentinel-2 building presence model',
                sources=[f'https://huggingface.co/buckets/{BUCKET}/resolve/{p}' for p in remote_sources],
                dates=DATES, presence_threshold=PRESENCE_THRESHOLD, aggregation_factor=FACTOR,
                support_metres=window_size * cell_metres,
                minimum_change_m2_per_ha=MINIMUM_CHANGE_M2_PER_HA,
                minimum_relative_change=MINIMUM_RELATIVE_CHANGE, display_max=CHANGE_DISPLAY_MAX,
                loss_colour='#BC4F25', gain_colour='#2E7E72', context_colour='#918E82',
                context_threshold_percent=CONTEXT_THRESHOLD_PERCENT,
                context_definition='Either date >20 percent, beneath retained change',
                overview_style='Net change / building union with scale floor and union-opacity context')
written_tiles = []
with write(str(archive_path)) as writer:
    for tile in tiles:
        bounds = tms.xy_bounds(tile)
        values = np.full((256, 256), np.nan, dtype='float32')
        resampling = Resampling.nearest if tile.z == MAX_ZOOM else Resampling.average
        reproject(final_change, values, src_transform=output_transform, src_crs=source_crs,
                  src_nodata=np.nan, dst_transform=from_bounds(*bounds, 256, 256),
                  dst_crs='EPSG:3857', dst_nodata=np.nan, resampling=resampling)
        if not np.isfinite(values).any():
            continue
        context = np.full((256, 256), np.nan, dtype='float32')
        reproject(building_context, context, src_transform=output_transform, src_crs=source_crs,
                  src_nodata=np.nan, dst_transform=from_bounds(*bounds, 256, 256),
                  dst_crs='EPSG:3857', dst_nodata=np.nan, resampling=resampling)
        scale = 2 ** (MAX_ZOOM - tile.z)
        union = np.nan_to_num(context)
        ratio = np.nan_to_num(values / 10000) / np.maximum(union, 1 / scale)
        background = np.zeros((256, 256, 4), dtype='uint8')
        background[..., :3] = [145, 142, 130]
        background[..., 3] = (np.clip(union * scale, 0, 1) * 255).astype('uint8')
        overlay = change_colormap(np.clip(ratio / 2 + .5, 0, 1),
                                  alpha=np.clip(np.abs(ratio) * 2, 0, 1), bytes=True)
        rgba = np.asarray(Image.alpha_composite(Image.fromarray(background), Image.fromarray(overlay)))
        buffer = BytesIO()
        Image.fromarray(rgba).save(buffer, format='PNG')
        writer.write_tile(zxy_to_tileid(tile.z, tile.x, tile.y), buffer.getvalue())
        written_tiles.append(tile)
    assert written_tiles, 'No tiles to publish'
    writer.finalize(dict(tile_type=TileType.PNG, tile_compression=Compression.NONE,
                         min_lon_e7=round(west * 1e7), min_lat_e7=round(south * 1e7),
                         max_lon_e7=round(east * 1e7), max_lat_e7=round(north * 1e7),
                         center_lon_e7=round(LONGITUDE * 1e7), center_lat_e7=round(LATITUDE * 1e7),
                         center_zoom=14), metadata)
print(f'{len(written_tiles)} tiles; {archive_path.stat().st_size / 2**20:.2f} MiB: {archive_path}')

# %% [markdown]
# ## Verify every encoded tile, then publish the public pilot
# This uploads only the generated archive, under `pmtiles/old-fangak/`.

# %%
with archive_path.open('rb') as stream:
    mapped = mmap.mmap(stream.fileno(), 0, access=mmap.ACCESS_READ)
    reader = Reader(lambda offset, length: mapped[offset:offset + length])
    header = reader.header()
    assert header['addressed_tiles_count'] == len(written_tiles)
    assert reader.metadata()['dates'] == list(DATES)
    detail_colours = set()
    for tile in written_tiles:
        with Image.open(BytesIO(reader.get(tile.z, tile.x, tile.y))) as decoded:
            assert decoded.size == (256, 256) and decoded.mode == 'RGBA'
            decoded.load()
            if tile.z == MAX_ZOOM:
                pixels = np.asarray(decoded)
                for colour in ((145,142,130),(188,79,37),(46,126,114)):
                    if np.any(np.all(pixels[...,:3] == colour, axis=-1) & (pixels[...,3] > 0)):
                        detail_colours.add(colour)
    assert detail_colours == {(145,142,130),(188,79,37),(46,126,114)}, detail_colours
    mapped.close()
print('All PNG tiles decoded successfully')
# %% [markdown]
# ## Publish (requires write access to the public bucket)
# Run this cell after reviewing the local result. It replaces this exact pilot path.

# %%
hf.batch_bucket_files(BUCKET, add=[(archive_path, remote_path)])
print(public_url)

# %% [markdown]
# ## Check anonymous range serving and preview the public archive
# [Leaflet's PMTiles raster adapter](https://docs.protomaps.com/pmtiles/leaflet)
# reads the archive directly; no local tile server is needed. The legend is
# grey building context follows the reference notebook. Overview colours and
# opacity express net retained change relative to building context, not m²/ha.

# %%
def public_range(offset, length):
    response = requests.get(public_url, headers={'Range': f'bytes={offset}-{offset + length - 1}',
                                                'Origin': 'https://example.org'}, timeout=60)
    response.raise_for_status()
    assert response.status_code == 206 and len(response.content) == length
    assert response.headers.get('Access-Control-Allow-Origin') in ('*', 'https://example.org')
    return response.content

remote_reader = Reader(public_range)
assert remote_reader.header()['addressed_tiles_count'] == len(written_tiles)
example = written_tiles[-1]
assert remote_reader.get(example.z, example.x, example.y).startswith(b'\x89PNG')
print('Anonymous HTTP range reads and CORS verified')
preview = '''<!doctype html><html><head><meta charset="utf-8">
<link rel="stylesheet" href="https://unpkg.com/leaflet@1.9.4/dist/leaflet.css">
<script src="https://unpkg.com/leaflet@1.9.4/dist/leaflet.js"></script>
<script src="https://unpkg.com/pmtiles@4.3.0/dist/pmtiles.js"></script>
<style>body{margin:0;font:14px sans-serif}#map{height:550px}.legend{padding:10px;background:white}</style>
</head><body><div id="map"></div><script>
const map=L.map('map');
L.tileLayer('https://tile.openstreetmap.org/{z}/{x}/{y}.png', {maxZoom:19,attribution:'© OpenStreetMap contributors'}).addTo(map);
const change=pmtiles.leafletRasterLayer(new pmtiles.PMTiles(ARCHIVE_URL), {opacity:0.85,maxNativeZoom:17,maxZoom:19}).addTo(map);
L.control.layers({}, {'2019 → 2026 footprint change':change}).addTo(map);
map.fitBounds(MAP_BOUNDS);
const legend=L.control({position:'bottomleft'});
legend.onAdd=()=>{const div=L.DomUtil.create('div','legend');div.innerHTML='<b>Old Fangak · 2019 → 2026</b><br><span style="color:#BC4F25">Rust: loss</span> · <span style="color:#2E7E72">Green: gain</span><br><span style="color:#918E82">Grey: buildings without highlighted change</span><br>Either-date context >20%; change threshold 35%<br>Transparent: empty land or unavailable<br>Exploratory model change, native 1 m cells';return div;};legend.addTo(map);
</script></body></html>'''
assert preview.count('ARCHIVE_URL') == preview.count('MAP_BOUNDS') == 1
preview = preview.replace('ARCHIVE_URL', json.dumps(public_url)).replace('MAP_BOUNDS', json.dumps([[south, west], [north, east]]))
(OUTPUT_DIR / 'index.html').write_text(preview)
import html
display(HTML(f'<iframe srcdoc="{html.escape(preview, quote=True)}" width="100%" height="570" style="border:0"></iframe>'))
