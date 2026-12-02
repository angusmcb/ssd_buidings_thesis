"""Bounded L2A imagery and sliding-window inference for the building Space.

The demo selects the newest four acquisitions strictly before the target day.
Quality follows the dataset's rounded SCL bad-percent rule on 1 km cells,
conservatively requiring every cell covering the output and halo to pass.
"""
from __future__ import annotations

from dataclasses import dataclass
from datetime import date, timedelta
from math import ceil, floor
from pathlib import Path
import json

import mgrs
import numpy as np
from pyproj import Transformer
import rasterio
from rasterio.transform import from_origin
from rasterio.windows import from_bounds

from .mpc_l2a import PlanetaryComputerL2A, item_product_identity, preferred_items

CORE_METRES = 320
HALO_METRES = 160
WINDOW_METRES = CORE_METRES + 2 * HALO_METRES  # 64 native pixels -> 160 at 4 m.


@dataclass(frozen=True)
class Area:
    tile: str
    minx: int
    miny: int
    size: int

    @property
    def epsg(self):
        return 32600 + int(self.tile[:2])

    @property
    def bounds(self):
        return self.minx, self.miny, self.minx + self.size, self.miny + self.size

    @property
    def read_bounds(self):
        # Round the output up to whole inference cores; trim the result later.
        size = ceil(self.size / CORE_METRES) * CORE_METRES
        return (self.minx - HALO_METRES, self.miny + self.size - size - HALO_METRES,
                self.minx + size + HALO_METRES, self.miny + self.size + HALO_METRES)


def tile_bounds(tile):
    latitude, longitude = mgrs.MGRS().toLatLon(tile + "0000000000")
    x, y = Transformer.from_crs(4326, 32600 + int(tile[:2]), always_xy=True).transform(
        longitude, latitude
    )
    minx, miny = round(x / 100_000) * 100_000, round(y / 100_000) * 100_000
    return minx, miny, minx + 100_000, miny + 100_000


def make_area(tile, longitude, latitude, size_km):
    if size_km not in (1, 2, 4):
        raise ValueError("Choose a 1, 2 or 4 km square.")
    x, y = Transformer.from_crs(4326, 32600 + int(tile[:2]), always_xy=True).transform(
        longitude, latitude
    )
    west, south, east, north = tile_bounds(tile)
    size = int(size_km * 1_000)
    minx = round((x - size / 2) / 10) * 10
    miny = round((y - size / 2) / 10) * 10
    # The MGRS cell identifies the centre, not the imagery's larger footprint.
    # Permit boundary rounding from the map's five-decimal coordinates.
    if not (west - 10 <= x <= east + 10 and south - 10 <= y <= north + 10):
        raise ValueError("The centre must be inside the selected MGRS cell.")
    return Area(tile, minx, miny, size)


def quality_bounds(bounds):
    return (floor(bounds[0] / 1_000) * 1_000, floor(bounds[1] / 1_000) * 1_000,
            ceil(bounds[2] / 1_000) * 1_000, ceil(bounds[3] / 1_000) * 1_000)


def scl_is_clear(values):
    """Same integer rounding, obscured classes and complete coverage as inventory."""
    if values.shape[0] % 50 or values.shape[1] % 50:
        raise ValueError("SCL quality windows must contain whole 1 km cells at 20 m.")
    cells = values.reshape(values.shape[0] // 50, 50, values.shape[1] // 50, 50)
    complete = (cells != 0).all(axis=(1, 3))
    bad_percent = np.rint(np.isin(cells, [3, 8, 9, 10]).mean(axis=(1, 3)) * 100)
    return bool(np.all(complete & (bad_percent == 0)))


def read_quality(client, item, area):
    bounds = quality_bounds(area.read_bounds)
    with rasterio.Env(GDAL_DISABLE_READDIR_ON_OPEN="EMPTY_DIR", GDAL_PAM_ENABLED="NO",
                      GDAL_HTTP_MAX_RETRY="3", GDAL_HTTP_RETRY_DELAY="1"), \
            rasterio.open(client.signed_asset_href(item, "SCL")) as source:
        if source.crs != rasterio.crs.CRS.from_epsg(area.epsg) or source.res != (20, 20):
            raise ValueError("SCL must use the tile's UTM CRS and native 20 m grid.")
        window = from_bounds(*bounds, source.transform).round_offsets().round_lengths()
        values = source.read(1, window=window, boundless=True, fill_value=0)
    return scl_is_clear(values)


def harmonize(values, item):
    """Match S2_SR_HARMONIZED: PB >= 04.00 DNs shift down by 1000, clamped at zero."""
    if item_product_identity(item).processing_baseline >= 400:
        return np.maximum(values.astype(np.int32) - 1_000, 0).astype(np.uint16)
    return values


def prepare_imagery(area, target_day, progress=lambda fraction, description: None):
    from .ee_l2a_demo import prepare_imagery as prepare_earth_engine
    return prepare_earth_engine(area, target_day, progress)


def prepare_mpc_imagery(area, target_day, progress=lambda fraction, description: None):
    cutoff = date.fromisoformat(target_day)
    if cutoff > date.today():
        raise ValueError("Choose today or an earlier target date.")
    client = PlanetaryComputerL2A()
    progress(0, "Searching Planetary Computer…")
    items = preferred_items(client.search_tile(
        area.tile, (cutoff - timedelta(days=365)).isoformat(), cutoff.isoformat()
    ))
    # Product sensing start gives a stable acquisition time across providers.
    candidates = sorted((item for key, item in items.items()
                         if key.sensing < cutoff.strftime("%Y%m%dT000000")),
                        key=lambda item: item_product_identity(item).key.sensing, reverse=True)
    selected, arrays = [], []
    for index, item in enumerate(candidates):
        progress(index / max(len(candidates), 1),
                 f"Checking clouds: {index + 1}/{len(candidates)}; {len(selected)}/4 captures")
        if not read_quality(client, item, area):
            continue
        raw = client.read_window_10m(item, area.read_bounds)
        # MPC's raw zero is nodata; harmonized zero can be valid, so check first.
        if np.any(raw == 0):
            continue
        selected.append(item)
        arrays.append(harmonize(raw, item))
        if len(selected) == 4:
            break
    if len(selected) != 4:
        raise ValueError(f"Found {len(selected)}/4 suitable captures in the previous year. "
                         "Try a smaller area, another location or another date.")
    captures = [{"item_id": item.id,
                 "sensing_start": item_product_identity(item).key.sensing,
                 "product": item.properties["s2:product_uri"]} for item in selected]
    return {"area": area, "target_day": target_day,
            "values": np.stack(arrays), "captures": captures}


def predict(model, prepared, progress=lambda fraction, description: None):
    """Normalize and resize only on device, then hard-crop haloed 1 m predictions."""
    import torch
    from torchvision.transforms.v2 import functional as TF

    area = prepared["area"]
    side = ceil(area.size / CORE_METRES)
    output = np.empty((side * CORE_METRES, side * CORE_METRES), dtype=np.float32)
    device = next(model.parameters()).device
    for row in range(side):
        for column in range(side):
            progress((row * side + column) / side**2, f"Predicting {row * side + column + 1}/{side**2}")
            top, left = row * CORE_METRES // 10, column * CORE_METRES // 10
            native = prepared["values"][..., top:top + WINDOW_METRES // 10,
                                         left:left + WINDOW_METRES // 10]
            with torch.inference_mode():
                values = torch.from_numpy(np.ascontiguousarray(native)).to(device, torch.float32) / 10_000
                values = TF.resize(values, [WINDOW_METRES // 4] * 2)
                with torch.autocast(device.type, dtype=torch.bfloat16, enabled=device.type == "cuda"):
                    logits = model(values[None])
                probabilities = logits[0, 0].float().sigmoid().cpu().numpy()
            if probabilities.shape != (WINDOW_METRES, WINDOW_METRES) or not np.isfinite(probabilities).all():
                raise ValueError("Model produced invalid probability output.")
            output[row * CORE_METRES:(row + 1) * CORE_METRES,
                   column * CORE_METRES:(column + 1) * CORE_METRES] = probabilities[
                       HALO_METRES:HALO_METRES + CORE_METRES, HALO_METRES:HALO_METRES + CORE_METRES]
    return output[:area.size, :area.size]


def write_prediction(path: Path, probabilities, prepared, model_information):
    area = prepared["area"]
    with rasterio.open(path, "w", driver="GTiff", height=area.size, width=area.size,
                       count=1, dtype="float32", crs=area.epsg,
                       transform=from_origin(area.minx, area.miny + area.size, 1, 1),
                       tiled=True, compress="deflate", predictor=3) as destination:
        destination.write(probabilities, 1)
        destination.set_band_description(1, "building_presence_probability")
        destination.update_tags(target_day=prepared["target_day"], mgrs_tile=area.tile,
                                source=prepared.get("source", "Microsoft Planetary Computer / sentinel-2-l2a"),
                                captures=json.dumps(prepared["captures"]),
                                model=json.dumps(model_information),
                                quality="All enclosing 1 km SCL cells round to 0% classes 3/8/9/10",
                                halo_metres=HALO_METRES)
