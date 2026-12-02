"""Build sparse lossless-WebP MBTiles from a loss/gain/stable evidence COG."""
from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
import io
import json
from pathlib import Path
import sqlite3
import threading

import morecantile
import numpy as np
from PIL import Image

TILE_SIZE = 256

#: Archive schema string for this extensive-count encoding. Releases published
#: before it existed carry no schema, so ``app.js`` treats an absent value as
#: this scheme.
SUMMED_EVIDENCE_SCHEMA = "ssd-viewer-webp-evidence-v1"
TMS = morecantile.tms.get("WebMercatorQuad")
_thread_state = threading.local()


def evidence_opacity(counts: np.ndarray, saturation_count: float) -> np.ndarray:
    """Quantise sparse counts with a saturating, monotonic transfer function."""
    if saturation_count <= 0:
        raise ValueError("saturation_count must be positive")
    return np.rint(255.0 * (1.0 - np.exp(-counts / saturation_count))).astype(np.uint8)


def saturation_for_zoom(base: float, zoom: int, anchor_zoom: int = 13) -> float:
    """Preserve channel contrast at overview zooms and detail visibility.

    Below the anchor, the saturation count doubles per coarser zoom. This
    prevents denser national aggregates from clipping loss and gain
    independently to the same value while retaining a sublinear emphasis on
    sparse change. Above the anchor, cells quarter in area, so the count
    divides by four to keep individual detail cells visible.
    """
    if base <= 0:
        raise ValueError("base saturation must be positive")
    if zoom < anchor_zoom:
        return base * (2 ** (anchor_zoom - zoom))
    return base / (4 ** (zoom - anchor_zoom))


def _dataset(path: str):
    import rasterio

    current = getattr(_thread_state, "dataset", None)
    if current is None or current.name != path:
        if current is not None:
            current.close()
        current = rasterio.open(path)
        _thread_state.dataset = current
    return current


def _render_tile(arguments: tuple) -> tuple[int, int, int, bytes] | None:
    import rasterio
    from affine import Affine
    from rasterio.warp import Resampling, reproject

    (path, z, x, y, detail_minzoom, change_saturation,
     stable_saturation, saturation_anchor_zoom, webp_method) = arguments
    source = _dataset(path)
    bounds = TMS.xy_bounds(x, y, z)
    transform = Affine((bounds.right - bounds.left) / TILE_SIZE, 0, bounds.left,
                       0, -(bounds.top - bounds.bottom) / TILE_SIZE, bounds.top)
    if z >= detail_minzoom:
        destination = np.zeros((3, TILE_SIZE, TILE_SIZE), dtype=np.uint8)
        resampling = Resampling.nearest
    else:
        destination = np.zeros((3, TILE_SIZE, TILE_SIZE), dtype=np.float32)
        resampling = Resampling.sum
    for band in range(1, 4):
        reproject(
            source=rasterio.band(source, band), destination=destination[band - 1],
            src_transform=source.transform, src_crs=source.crs, src_nodata=0,
            dst_transform=transform, dst_crs=TMS.rasterio_crs, dst_nodata=0,
            resampling=resampling, num_threads=1,
        )
    if not np.any(destination):
        return None
    if z >= detail_minzoom:
        encoded = destination * np.uint8(255)
    else:
        encoded = np.empty(destination.shape, dtype=np.uint8)
        change_k = saturation_for_zoom(change_saturation, z, saturation_anchor_zoom)
        stable_k = saturation_for_zoom(stable_saturation, z, saturation_anchor_zoom)
        encoded[0] = evidence_opacity(destination[0], change_k)
        encoded[1] = evidence_opacity(destination[1], change_k)
        encoded[2] = evidence_opacity(destination[2], stable_k)
    rgb = np.moveaxis(encoded, 0, 2)
    buffer = io.BytesIO()
    Image.fromarray(rgb, "RGB").save(
        buffer, format="WEBP", lossless=True, quality=100, method=webp_method)
    return z, x, y, buffer.getvalue()


def _metadata(bounds, minzoom: int, maxzoom: int, name: str) -> dict[str, str]:
    west, south, east, north = bounds
    return {
        "name": name,
        "type": "overlay",
        "version": "1",
        "description": "Raw loss/gain/stable building evidence; style in browser",
        "format": "webp",
        "schema": SUMMED_EVIDENCE_SCHEMA,
        "bounds": f"{west},{south},{east},{north}",
        "center": f"{(west + east) / 2},{(south + north) / 2},{minzoom}",
        "minzoom": str(minzoom),
        "maxzoom": str(maxzoom),
    }


def nonempty_block_bounds(
    source, index_size: int = 128,
) -> list[tuple[float, float, float, float]]:
    """Return WGS84 bounds for evidence-bearing index cells.

    Read each physical COG block once, then subdivide its in-memory mask. A
    128-pixel cell is 512 m for the 4 m evidence grid, closely matching a z16
    Web Mercator tile around South Sudan and avoiding 2 km-block false hits.
    """
    from rasterio.windows import Window
    from rasterio.warp import transform_bounds

    result = []
    for _, window in source.block_windows(1):
        mask = source.dataset_mask(window=window)
        if not np.any(mask):
            continue
        for row in range(0, mask.shape[0], index_size):
            for col in range(0, mask.shape[1], index_size):
                height = min(index_size, mask.shape[0] - row)
                width = min(index_size, mask.shape[1] - col)
                if not np.any(mask[row:row + height, col:col + width]):
                    continue
                subwindow = Window(window.col_off + col, window.row_off + row,
                                   width, height)
                native = source.window_bounds(subwindow)
                result.append(transform_bounds(
                    source.crs, "EPSG:4326", *native, densify_pts=4))
    return result


def tiles_for_blocks(block_bounds, zoom: int):
    """Deduplicate Web Mercator tiles touched by nonempty source blocks."""
    tiles = {
        (tile.x, tile.y): tile
        for bounds in block_bounds
        for tile in TMS.tiles(*bounds, [zoom], truncate=True)
    }
    return [tiles[key] for key in sorted(tiles)]


def build_sparse_mbtiles(
    source_path: str | Path,
    output_path: str | Path,
    *,
    minzoom: int = 6,
    maxzoom: int = 16,
    detail_minzoom: int = 16,
    change_saturation: float = 16,
    stable_saturation: float = 64,
    saturation_anchor_zoom: int = 13,
    workers: int = 8,
    webp_method: int = 6,
    resume: bool = False,
) -> dict:
    """Render non-empty XYZ tiles and return a build manifest."""
    import rasterio
    from rasterio.warp import transform_bounds

    source_path, output_path = Path(source_path), Path(output_path)
    resuming = output_path.exists()
    if resuming and not resume:
        raise FileExistsError(output_path)
    if not (0 <= minzoom <= maxzoom <= 24
            and minzoom <= detail_minzoom <= maxzoom + 1):
        raise ValueError(
            "require 0 <= minzoom <= maxzoom <= 24 and "
            "minzoom <= detail_minzoom <= maxzoom + 1")
    if not (0 <= saturation_anchor_zoom < detail_minzoom):
        raise ValueError("saturation_anchor_zoom must precede detail_minzoom")
    with rasterio.open(source_path) as source:
        if source.count != 3 or tuple(source.descriptions) != ("loss", "gain", "stable"):
            raise ValueError("source must have three bands described as loss, gain, stable")
        bounds = transform_bounds(source.crs, "EPSG:4326", *source.bounds, densify_pts=21)
        block_bounds = nonempty_block_bounds(source)
    if not nonempty_block_bounds:
        raise ValueError("source contains no evidence")
    output_path.parent.mkdir(parents=True, exist_ok=True)
    connection = sqlite3.connect(output_path)
    try:
        if not resuming:
            connection.executescript("""
            CREATE TABLE metadata (name TEXT, value TEXT);
            CREATE TABLE tiles (
                zoom_level INTEGER, tile_column INTEGER, tile_row INTEGER, tile_data BLOB);
            CREATE UNIQUE INDEX tile_index ON tiles
                (zoom_level, tile_column, tile_row);
        """)
            metadata = _metadata(bounds, minzoom, maxzoom, output_path.stem)
            connection.executemany("INSERT INTO metadata VALUES (?, ?)", metadata.items())
        completed_zooms = {
            row[0] for row in connection.execute(
                "SELECT DISTINCT zoom_level FROM tiles").fetchall()
        }
        tiles_written, bytes_written = connection.execute(
            "SELECT count(*), coalesce(sum(length(tile_data)), 0) FROM tiles").fetchone()
        candidates = 0
        extent_candidates = 0
        with ThreadPoolExecutor(max_workers=workers) as executor:
            for zoom in range(minzoom, maxzoom + 1):
                tiles = tiles_for_blocks(block_bounds, zoom)
                candidates += len(tiles)
                extent_candidates += len(list(TMS.tiles(*bounds, [zoom], truncate=True)))
                if zoom in completed_zooms:
                    print(f"z{zoom}: resume skips committed zoom", flush=True)
                    continue
                arguments = ((str(source_path), tile.z, tile.x, tile.y,
                              detail_minzoom, change_saturation, stable_saturation,
                              saturation_anchor_zoom, webp_method) for tile in tiles)
                zoom_tiles = 0
                for result in executor.map(_render_tile, arguments):
                    if result is None:
                        continue
                    z, x, y, payload = result
                    # MBTiles uses TMS rows; PMTiles convert restores XYZ IDs.
                    tms_y = (1 << z) - 1 - y
                    connection.execute("INSERT INTO tiles VALUES (?, ?, ?, ?)",
                                       (z, x, tms_y, payload))
                    zoom_tiles += 1
                    tiles_written += 1
                    bytes_written += len(payload)
                connection.commit()
                print(f"z{zoom}: {zoom_tiles}/{len(tiles)} non-empty tiles", flush=True)
    finally:
        connection.close()
    return {
        "source": str(source_path), "mbtiles": str(output_path),
        "bounds": list(bounds), "minzoom": minzoom, "maxzoom": maxzoom,
        "detail_minzoom": detail_minzoom,
        "channels": {"R": "loss", "G": "gain", "B": "stable"},
        "overview_encoding": "round(255 * (1 - exp(-source_cell_count / k(z))))",
        "change_saturation": change_saturation,
        "stable_saturation": stable_saturation,
        "saturation_anchor_zoom": saturation_anchor_zoom,
        "saturation_by_zoom": {
            str(z): {
                "change": saturation_for_zoom(change_saturation, z, saturation_anchor_zoom),
                "stable": saturation_for_zoom(stable_saturation, z, saturation_anchor_zoom),
            }
            for z in range(minzoom, detail_minzoom)
        },
        "detail_encoding": "binary evidence multiplied by 255",
        "tile_format": "lossless WebP RGB",
        "webp_method": webp_method,
        "candidate_tiles": candidates, "nonempty_tiles": tiles_written,
        "extent_candidate_tiles": extent_candidates,
        "nonempty_index_cells": len(block_bounds),
        "source_index_cell_pixels": 128,
        "tile_payload_bytes": bytes_written,
    }


def write_manifest(manifest: dict, path: str | Path) -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(manifest, indent=2) + "\n")
    return path
