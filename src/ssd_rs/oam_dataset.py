"""Materialize reviewed local OAM GeoPackages as a masked segmentation dataset."""
from __future__ import annotations

from collections import Counter
from contextlib import ExitStack
from datetime import date
import io
import json
from pathlib import Path
import shutil
import sqlite3
import subprocess
from tempfile import TemporaryDirectory
import tomllib

from affine import Affine
from datasets import Features, Image as DatasetImage, List, Value
import numpy as np
import pandas as pd
from PIL import Image
import pyarrow as pa
import pyarrow.parquet as pq
import pyogrio
from pyproj import CRS, Transformer
from rasterio.features import rasterize, shapes
import shapely

SPLITS = ('train', 'validation', 'test')


def quoted(name):
    return '"' + name.replace('"', '""') + '"'


def read_database(path):
    return sqlite3.connect(path.resolve().as_uri() + '?mode=ro', uri=True)


def load_config(path):
    path = Path(path).expanduser().resolve()
    config = tomllib.loads(path.read_text())
    source = (path.parent / config['source']['directory']).resolve()
    ids = [project['project_id'] for project in config['projects']]
    if len(ids) != len(set(ids)):
        raise ValueError('Duplicate project_id in [[projects]]')
    if any(p['decision'] not in ('include', 'exclude', 'hold', 'unreviewed') for p in config['projects']):
        raise ValueError('Unknown project review decision')
    projects = [project for project in config['projects'] if project['decision'] == 'include']
    if not projects:
        raise ValueError('No explicitly included projects')
    if any(project.get('split') not in SPLITS for project in projects):
        raise ValueError('Each included project needs split = train, validation or test')
    supported = {'imagery': 'preserve_original_bytes', 'labels': 'local_geopackage',
                 'feature_filter': 'building=*', 'task': 'binary_building_segmentation',
                 'valid_pixels': 'mask_intersect_imagery_alpha', 'outside_valid_pixels': 'ignore'}
    for key, value in supported.items():
        if config['build'][key] != value:
            raise ValueError(f'Unsupported build.{key}: expected {value}')
    if config['split'] != {'method': 'projects', 'shared_coverage_policy': 'require_same_split'}:
        raise ValueError('Expected whole-project splits with shared coverage kept together')
    if config['output']['format'] != 'parquet':
        raise ValueError('Only Parquet output is supported')
    return config, source, projects


def dataset_features():
    return Features({
        'image': DatasetImage(mode='RGB'), 'labels': DatasetImage(),
        'valid_masks': DatasetImage(),
        'project_id': Value('int32'), 'project_name': Value('string'),
        'country_code': Value('string'), 'split': Value('string'),
        'tile_x': Value('int32'), 'tile_y': Value('int32'), 'tile_z': Value('int8'),
        'capture_date': Value('date32'), 'bounds_wgs84': List(Value('float64'), length=4),
        'building_ids': List(Value('string')), 'building_polygons_wkt': List(Value('string')),
        'supervised_building_count': Value('float32'), 'valid_fraction': Value('float32'),
    })


def png_bytes(array):
    """Encode binary class IDs with a black/white palette and one bit per pixel."""
    output = io.BytesIO()
    image = Image.fromarray(array.astype(np.uint8))
    image.putpalette([0, 0, 0, 255, 255, 255])
    image.save(output, format='PNG', bits=1)
    return {'bytes': output.getvalue(), 'path': None}


def image_grid(database, layer, zoom, size):
    row = database.execute(
        'SELECT m.tile_width,m.tile_height,m.pixel_x_size,m.pixel_y_size,s.min_x,s.max_y,'
        'r.organization,r.organization_coordsys_id,r.definition '
        'FROM gpkg_tile_matrix m JOIN gpkg_tile_matrix_set s USING(table_name) '
        'JOIN gpkg_spatial_ref_sys r ON r.srs_id=s.srs_id '
        'WHERE m.table_name=? AND m.zoom_level=?', (layer, zoom),
    ).fetchone()
    if row is None or row[:2] != (size, size):
        raise ValueError(f'{layer}: configured zoom/tile size differs from GeoPackage matrix')
    crs = CRS.from_epsg(row[7]) if row[6].upper() == 'EPSG' else CRS.from_wkt(row[8])
    return row[2:6], crs


def union_layer(path, layer, crs):
    frame = pyogrio.read_dataframe(path, layer=layer)
    if frame.crs is None:
        raise ValueError(f'{path}, {layer}: missing CRS')
    frame = frame.to_crs(crs)
    if not frame.geometry.is_valid.all():
        raise ValueError(f'{path}, {layer}: invalid polygon; repair it in QGIS')
    return frame.geometry.union_all()


def valid_geometry(valid):
    """Pixel-aligned local geometry, used only for fractional building counts."""
    if valid.all():
        return shapely.box(0, 0, 1, 1)
    size = valid.shape[0]
    polygons = [shapely.geometry.shape(geometry) for geometry, value in shapes(
        valid.astype(np.uint8), mask=valid, transform=Affine.scale(1 / size, 1 / size)
    ) if value]
    return shapely.union_all(polygons)


def iter_project_records(config, source, project, stats=None):
    """Read current polygons and mask once; stream original image blobs per tile."""
    stats = stats if stats is not None else Counter()
    layers, build = config['source']['layers'], config['build']
    size, zoom = build['tile_size'], build['zoom']
    with read_database(source / project['imagery_file']) as database:
        grid, crs = image_grid(database, layers['imagery'], zoom, size)
        pixel_x, pixel_y, origin_x, origin_y = grid
        to_wgs84 = Transformer.from_crs(crs, 4326, always_xy=True)
        inclusion = union_layer(source / project['aoi_file'], layers['mask'], crs)
        buildings = pyogrio.read_dataframe(source / project['buildings_file'],
                                           layer=layers['buildings'], fid_as_index=True)
        if buildings.crs is None or 'building' not in buildings:
            raise ValueError(f"Project {project['project_id']}: building layer needs CRS and building tag")
        buildings = buildings.loc[buildings['building'].notna()].to_crs(crs)
        if not buildings.geometry.is_valid.all():
            raise ValueError(f"Project {project['project_id']}: invalid building polygons; repair them in QGIS")
        buildings = buildings.loc[~buildings.geometry.is_empty & buildings.geometry.notna()]
        building_ids = []
        for fid, row in buildings.iterrows():
            osm_id = row.get('osm_id')
            building_ids.append(f"{row.get('osm_type', 'osm')}/{int(osm_id)}" if pd.notna(osm_id)
                                else f'local/{fid}')
        geometries = buildings.geometry.to_numpy()
        index = shapely.STRtree(geometries)
        tiles = pyogrio.read_dataframe(source / project['tiles_file'], layer=layers['tiles'],
                                       read_geometry=False)
        tiles = tiles.loc[tiles.tile_z == zoom].sort_values(['tile_y', 'tile_x'])
        seen = set()
        for tile in tiles.itertuples():
            key = (int(tile.tile_z), int(tile.tile_x), int(tile.tile_y))
            if key in seen:
                raise ValueError(f"Project {project['project_id']}: duplicate tile {key}")
            seen.add(key)
            stats['candidate_tiles'] += 1
            left = origin_x + tile.tile_x * size * pixel_x
            top = origin_y - tile.tile_y * size * pixel_y
            width, height = size * pixel_x, size * pixel_y
            bounds = shapely.box(left, top - height, left + width, top)
            transform = Affine(pixel_x, 0, left, 0, -pixel_y, top)
            valid = np.zeros((size, size), dtype=np.uint8)
            if not inclusion.is_empty and inclusion.intersects(bounds):
                valid = rasterize([(inclusion, 1)], out_shape=(size, size),
                                  transform=transform, dtype='uint8', all_touched=False)
            if not valid.any() and build['drop_fully_invalid_tiles']:
                stats['outside_mask'] += 1
                continue
            blob = database.execute(
                f'SELECT tile_data FROM {quoted(layers["imagery"])} '
                'WHERE zoom_level=? AND tile_column=? AND tile_row=?', key,
            ).fetchone()
            if blob is None:
                raise ValueError(f"Project {project['project_id']}: missing image tile {key}")
            content = blob[0]
            with Image.open(io.BytesIO(content)) as image:
                if image.size != (size, size):
                    raise ValueError(f'Unexpected image size for {key}: {image.size}')
                valid &= (np.asarray(image.convert('RGBA'))[:, :, 3] > 0).astype(np.uint8)
            if not valid.any() and build['drop_fully_invalid_tiles']:
                stats['invalid_imagery'] += 1
                continue
            positions = np.sort(index.query(bounds, predicate='intersects'))
            local = shapely.transform(geometries[positions], lambda xy: np.column_stack(
                ((xy[:, 0] - left) / width, (top - xy[:, 1]) / height)))
            if valid.any() and len(local):
                support = valid_geometry(valid.astype(bool))
                areas = shapely.area(local)
                fractions = np.divide(shapely.area(shapely.intersection(local, support)), areas,
                                      out=np.zeros(len(local)), where=areas > 0)
                contributing = fractions > 0
                local, positions = local[contributing], positions[contributing]
                count = float(fractions[contributing].sum())
            else:
                local, positions, count = local[:0], positions[:0], 0.0
            labels = np.zeros((size, size), dtype=np.uint8)
            if len(local):
                labels = rasterize([(geometry, 1) for geometry in local], out_shape=(size, size),
                                   transform=Affine.scale(1 / size, 1 / size), dtype='uint8', all_touched=False)
                labels &= valid
            if valid.any() and not labels.any() and not build['keep_valid_empty_tiles']:
                stats['empty_labels_dropped'] += 1
                continue
            west, south, east, north = to_wgs84.transform_bounds(left, top - height, left + width, top)
            capture = getattr(tile, 'capture_date', None)
            capture = None if capture is None or pd.isna(capture) else date.fromisoformat(str(capture)[:10])
            stats['written_tiles'] += 1
            stats['valid_pixels'] += int(valid.sum())
            stats['foreground_pixels'] += int(labels.sum())
            yield {'image': {'bytes': content, 'path': None}, 'labels': png_bytes(labels),
                   'valid_masks': png_bytes(valid), 'project_id': project['project_id'],
                   'project_name': project['name'], 'country_code': project['country_code'],
                   'split': project['split'], 'tile_x': key[1], 'tile_y': key[2], 'tile_z': key[0],
                   'capture_date': capture, 'bounds_wgs84': [west, south, east, north],
                   'building_ids': [building_ids[int(position)] for position in positions],
                   'building_polygons_wkt': shapely.to_wkt(local, rounding_precision=-1).tolist(),
                   'supervised_building_count': count, 'valid_fraction': float(valid.mean())}


def check_sources(config, source, projects):
    """Check declared local inputs; never initialize or rewrite a source layer."""
    layers, build = config['source']['layers'], config['build']
    for project in projects:
        for key in ('imagery_file', 'tiles_file', 'aoi_file', 'buildings_file'):
            if not (source / project[key]).is_file():
                raise FileNotFoundError(source / project[key])
        for key, names in [('tiles_file', [layers['tiles']]),
                           ('aoi_file', [layers['aoi'], layers['mask']]),
                           ('buildings_file', [layers['buildings']])]:
            for name in names:
                pyogrio.read_info(source / project[key], layer=name)
        with read_database(source / project['imagery_file']) as database:
            image_grid(database, layers['imagery'], build['zoom'], build['tile_size'])
    return {'projects': len(projects), 'project_splits': {split: [p['project_id'] for p in projects
            if p['split'] == split] for split in SPLITS}, 'inputs_ready': True}


def build_dataset(config_path):
    """Write one Parquet per project, installing the release only after success."""
    config_path = Path(config_path).expanduser().resolve()
    config, source, projects = load_config(config_path)
    check_sources(config, source, projects)
    output = (config_path.parent / config['output']['directory']).resolve()
    if output.exists():
        raise FileExistsError(f'Output already exists: {output}. Choose a new output.directory.')
    output.parent.mkdir(parents=True, exist_ok=True)
    features = dataset_features()
    owners, source_owners = {}, {}
    stats = {'projects': [], 'splits': dict.fromkeys(SPLITS, 0)}
    inventory_path = source / config['source'].get('project_index', 'projects.json')
    inventory = json.loads(inventory_path.read_text()) if inventory_path.exists() else []
    origins = {p['project_id']: p.get('imagery_url') for p in inventory}
    with TemporaryDirectory(prefix='.oam-build-', dir=output.parent) as temporary:
        stage = Path(temporary)
        (stage / 'data').mkdir()
        for project in projects:
            split, project_id = project['split'], project['project_id']
            # Inventory metadata is used only to catch a source shared across projects.
            origin = origins.get(project_id)
            source_keys = [('file', str((source / project['imagery_file']).resolve()))]
            if origin:
                source_keys.append(('url', origin))
            for source_key in source_keys:
                previous = source_owners.setdefault(source_key, (project_id, split))
                if previous[1] != split:
                    raise ValueError(f'Projects {previous[0]} and {project_id} share an imagery source in different splits')
            counts = Counter()
            destination = stage / 'data' / f'{split}-project-{project_id}.parquet'
            with ExitStack() as stack:
                writer, batch = None, []
                for record in iter_project_records(config, source, project, counts):
                    address = (record['tile_z'], record['tile_x'], record['tile_y'])
                    previous = owners.setdefault(address, split)
                    if previous != split:
                        raise ValueError(f'Image cell {address} occurs in different splits')
                    if writer is None:
                        writer = stack.enter_context(pq.ParquetWriter(destination, features.arrow_schema, compression='zstd'))
                    batch.append(record)
                    if len(batch) == 64:
                        writer.write_table(pa.Table.from_pylist(batch, schema=features.arrow_schema))
                        batch.clear()
                if batch:
                    writer.write_table(pa.Table.from_pylist(batch, schema=features.arrow_schema))
            stats['projects'].append({'project_id': project_id, 'split': split, **counts})
            stats['splits'][split] += counts['written_tiles']
            print(f"Project {project_id}: {counts['written_tiles']} {split} tiles", flush=True)
        for split in {p['split'] for p in projects}:
            if stats['splits'][split] == 0:
                raise ValueError(f'No retained examples in assigned split {split}')
        shutil.copyfile(config_path, stage / 'dataset.toml')
        stats.update(name=config['name'], dataset_version=config['dataset_version'],
                     source_config=str(config_path), hugging_face=config['hugging_face'])
        (stage / 'build_summary.json').write_text(json.dumps(stats, indent=2) + '\n')
        data_files = '\n'.join(f'    - split: {split}\n      path: data/{split}-*.parquet'
                               for split, count in stats['splits'].items() if count)
        (stage / 'README.md').write_text(
            f'---\ntask_categories:\n  - image-segmentation\nconfigs:\n  - config_name: default\n    data_files:\n{data_files}\n---\n\n'
            f"# {config['name']}\n\n{config['description']}\n\n"
            'Native image bytes are unchanged. `labels` and `valid_masks` are lossless 1-bit palette PNGs '
            'with class IDs 0/1 and a black/white display palette. The default HF Image decoder '
            'preserves palette mode: `np.asarray(mask)` returns uint8 values 0/1. Do not convert '
            'masks to L or RGB for training, as this applies the display palette. '
            '**Use valid_masks in the loss and metrics**; outside validity is ignored, '
            'not background. Validity combines the edited inclusion mask with image alpha, rasterized '
            'at pixel centres. Valid empty examples are retained when configured.\n\n'
            '`building_polygons_wkt` stores complete tile-local normalized polygons: top-left (0,0), '
            'y down, possibly extending beyond the tile. `building_ids` are OSM type/ID or local FID. '
            '`supervised_building_count` sums polygon area fractions inside valid pixel support. '
            '`capture_date` is the source inventory date, not a guarantee of exact acquisition time.\n\n'
            'Splits contain whole projects. No test split is inferred when none is assigned. '
            'See build_summary.json for project counts and dataset.toml for the input specification. '
            'The config snapshot preserves its original relative paths; source_config in the summary '
            'identifies the original config location. Source imagery licences remain as reported in '
            'the original project catalogue; OSM labels are ODbL-1.0.\n')
        stage.rename(output)
    return stats


def publish_dataset(config_path):
    """Upload a completed local build to its configured Hugging Face dataset."""
    from huggingface_hub import HfApi
    from huggingface_hub.errors import RepositoryNotFoundError

    config_path = Path(config_path).expanduser().resolve()
    config, _, _ = load_config(config_path)
    output = (config_path.parent / config['output']['directory']).resolve()
    snapshot = tomllib.loads((output / 'dataset.toml').read_text())
    # Publication settings can change without rebuilding image/label content.
    if {k: v for k, v in snapshot.items() if k != 'hugging_face'} != {
            k: v for k, v in config.items() if k != 'hugging_face'}:
        raise ValueError('Build config differs from current config; publish with the matching config or rebuild')
    summary = json.loads((output / 'build_summary.json').read_text())
    expected = {f"data/{p['split']}-project-{p['project_id']}.parquet": p['written_tiles']
                for p in summary['projects'] if p['written_tiles']}
    actual = {p.relative_to(output).as_posix() for p in (output / 'data').glob('*.parquet')}
    if actual != set(expected):
        raise ValueError('Parquet files do not match the completed build summary')
    for name, rows in expected.items():
        if pq.read_metadata(output / name).num_rows != rows:
            raise ValueError(f'Parquet row count differs from build summary: {name}')
    files = ['README.md', 'dataset.toml', 'build_summary.json', *sorted(expected)]
    for name in files:
        if not (output / name).is_file():
            raise FileNotFoundError(output / name)

    repo_id, private = config['hugging_face']['repo_id'], config['hugging_face']['private']
    api = HfApi()
    try:
        existing = api.repo_info(repo_id, repo_type='dataset')
    except RepositoryNotFoundError:
        existing = None
    if existing is not None and existing.private != private:
        raise ValueError(f'{repo_id} visibility differs from hugging_face.private')
    command = ['hf', 'upload', repo_id, str(output), '.', '--type', 'dataset',
               '--private' if private else '--no-private',
               '--commit-message', f"Publish {config['name']} {config['dataset_version']}",
               '--delete', 'data/*.parquet']
    for name in files:
        command.extend(['--include', name])
    subprocess.run(command, check=True)
    info = api.repo_info(repo_id, repo_type='dataset', files_metadata=True)
    remote = {file.rfilename: file.size for file in info.siblings}
    if info.private != private or any(remote.get(name) != (output / name).stat().st_size for name in files):
        raise RuntimeError('Upload finished but remote visibility/files differ from the local build')
    if {name for name in remote if name.startswith('data/') and name.endswith('.parquet')} != set(expected):
        raise RuntimeError('Remote dataset contains unexpected Parquet shards')
    return {'url': f'https://huggingface.co/datasets/{repo_id}', 'commit': info.sha,
            'private': info.private, 'splits': summary['splits']}
