"""Native matched-test inputs, reference rasterization, and frozen Esri teacher architecture."""
from io import BytesIO
import json
import math

import imagecodecs
import numpy as np
import torch
from torch import nn
from PIL import Image as PILImage
from affine import Affine
from shapely import from_wkt
from rasterio.features import rasterize
from torchvision.models import resnet18

NATIVE_BANDS = {10: ['B2', 'B3', 'B4', 'B8'], 20: ['B5', 'B6', 'B7', 'B8A', 'B11', 'B12'], 60: ['B1', 'B9']}
BAND_ORDER = ['B1', 'B2', 'B3', 'B4', 'B5', 'B6', 'B7', 'B8', 'B8A', 'B9', 'B11', 'B12']
MAX_INVALID_PIXELS = 2
matched_TILE_PIXELS = 256
matched_TARGET_SUPERSAMPLE = 4
matched_TILE_LOCAL_TRANSFORM = Affine.scale(1 / 256)

def tile_bounds(tile_x, tile_y, zoom=17):
    span = 40075016.68557849 / 2 ** zoom
    west = -20037508.342789244 + tile_x * span
    north = 20037508.342789244 - tile_y * span
    return (west, north - span, west + span, north)

def native_observation(payload, grids_json, bounds):
    """Expand native values and per-band masks to the requested 10 m grid in RAM."""
    grids = json.loads(grids_json)
    left, bottom, right, top = bounds
    xs = left + (np.arange((right - left) // 10) + 0.5) * 10
    ys = top - (np.arange((top - bottom) // 10) + 0.5) * 10
    values_by_band, masks_by_band = ({}, {})
    with np.load(BytesIO(imagecodecs.zstd_decode(payload)), allow_pickle=False) as native:
        for scale, bands in NATIVE_BANDS.items():
            grid = grids[str(scale)]
            columns = np.floor((xs - grid['left']) / scale).astype(int)
            rows = np.floor((grid['top'] - ys) / scale).astype(int)
            values_by_band.update(zip(bands, native[f'scale_{scale}'][:, rows][:, :, columns]))
            masks_by_band.update(zip(bands, native[f'invalid_{scale}'][:, rows][:, :, columns]))
    return (np.stack([values_by_band[band] for band in BAND_ORDER]), np.stack([masks_by_band[band] for band in BAND_ORDER]))

def native_tensor(payload, grids_json, bounds):
    """Return (12,60,60) DN; fill only missing band samples, only in memory."""
    from scipy.ndimage import distance_transform_edt
    values, invalid = native_observation(payload, grids_json, bounds)
    missing_count = int(invalid.any(axis=0).sum())
    if missing_count > MAX_INVALID_PIXELS:
        raise ValueError(f'Capture has {missing_count} invalid 10 m locations; limit is {MAX_INVALID_PIXELS}')
    for band in range(len(values)):
        mask = invalid[band]
        if mask.any():
            nearest = distance_transform_edt(mask, return_distances=False, return_indices=True)
            values[band, mask] = values[band][tuple(nearest[:, mask])]
    return values

def matched_aligned_polygon_window(polygon):
    """Return a supersample-aligned tight window around one tile-local polygon."""
    high_pixels = matched_TILE_PIXELS * matched_TARGET_SUPERSAMPLE
    minimum_x, minimum_y, maximum_x, maximum_y = polygon.bounds
    high_column_start = math.floor(minimum_x * high_pixels)
    high_row_start = math.floor(minimum_y * high_pixels)
    high_column_stop = math.ceil(maximum_x * high_pixels)
    high_row_stop = math.ceil(maximum_y * high_pixels)
    high_column_start = max(0, high_column_start // matched_TARGET_SUPERSAMPLE * matched_TARGET_SUPERSAMPLE)
    high_row_start = max(0, high_row_start // matched_TARGET_SUPERSAMPLE * matched_TARGET_SUPERSAMPLE)
    high_column_stop = min(high_pixels, math.ceil(high_column_stop / matched_TARGET_SUPERSAMPLE) * matched_TARGET_SUPERSAMPLE)
    high_row_stop = min(high_pixels, math.ceil(high_row_stop / matched_TARGET_SUPERSAMPLE) * matched_TARGET_SUPERSAMPLE)
    if high_column_stop <= high_column_start or high_row_stop <= high_row_start:
        return None
    return (high_row_start, high_row_stop, high_column_start, high_column_stop)

def matched_pool_window(values):
    native_height = values.shape[0] // matched_TARGET_SUPERSAMPLE
    native_width = values.shape[1] // matched_TARGET_SUPERSAMPLE
    blocks = values.reshape(native_height, matched_TARGET_SUPERSAMPLE, native_width, matched_TARGET_SUPERSAMPLE)
    return blocks.max(axis=(1, 3))

def matched_add_masks(row):
    if row['image'].size != (matched_TILE_PIXELS, matched_TILE_PIXELS):
        raise ValueError(f"Expected {matched_TILE_PIXELS}×{matched_TILE_PIXELS} imagery, got {row['image'].size}")
    valid_geometry = from_wkt(row['valid_polygon_wkt'])
    polygon_values = row['building_polygons_wkt']
    polygons = [from_wkt(value) for value in polygon_values]
    valid_mask = rasterize([(valid_geometry, 1)], out_shape=(matched_TILE_PIXELS, matched_TILE_PIXELS), transform=matched_TILE_LOCAL_TRANSFORM, fill=0, dtype='uint8')
    footprint = np.zeros((matched_TILE_PIXELS, matched_TILE_PIXELS), dtype=np.uint8)
    high_pixels = matched_TILE_PIXELS * matched_TARGET_SUPERSAMPLE
    high_transform = Affine.scale(1 / high_pixels, 1 / high_pixels)
    supervised_building_count = 0
    for polygon in polygons:
        if polygon.is_empty or polygon.area <= 0:
            continue
        window = matched_aligned_polygon_window(polygon)
        if window is None:
            continue
        high_row_start, high_row_stop, high_column_start, high_column_stop = window
        native_row_start = high_row_start // matched_TARGET_SUPERSAMPLE
        native_row_stop = high_row_stop // matched_TARGET_SUPERSAMPLE
        native_column_start = high_column_start // matched_TARGET_SUPERSAMPLE
        native_column_stop = high_column_stop // matched_TARGET_SUPERSAMPLE
        window_transform = high_transform * Affine.translation(high_column_start, high_row_start)
        mask = rasterize([(polygon, 1)], out_shape=(high_row_stop - high_row_start, high_column_stop - high_column_start), transform=window_transform, fill=0, dtype='uint8')
        native_valid_window = valid_mask[native_row_start:native_row_stop, native_column_start:native_column_stop]
        high_valid_window = np.repeat(np.repeat(native_valid_window, matched_TARGET_SUPERSAMPLE, axis=0), matched_TARGET_SUPERSAMPLE, axis=1)
        mask *= high_valid_window
        if not mask.any():
            column = math.floor(polygon.centroid.x * matched_TILE_PIXELS)
            row_index = math.floor(polygon.centroid.y * matched_TILE_PIXELS)
            if 0 <= row_index < matched_TILE_PIXELS and 0 <= column < matched_TILE_PIXELS and valid_mask[row_index, column]:
                footprint[row_index, column] = 1
                supervised_building_count += 1
            continue
        supervised_building_count += 1
        footprint[native_row_start:native_row_stop, native_column_start:native_column_stop] |= matched_pool_window(mask).astype(np.uint8)
    footprint *= valid_mask
    return {'labels': PILImage.fromarray(footprint), 'valid_masks': PILImage.fromarray(valid_mask), 'supervised_building_count': supervised_building_count}



class DoubleConv(nn.Module):

    def __init__(self, in_channels, out_channels):
        super().__init__()
        self.layers = nn.Sequential(nn.Conv2d(in_channels, out_channels, 3, padding=1), nn.BatchNorm2d(out_channels), nn.ReLU(inplace=True), nn.Conv2d(out_channels, out_channels, 3, padding=1), nn.BatchNorm2d(out_channels), nn.ReLU(inplace=True))

    def forward(self, x):
        return self.layers(x)

class ResNet18UNet(nn.Module):

    def __init__(self, base=32):
        super().__init__()
        backbone = resnet18(weights=None)
        self.conv1 = backbone.conv1
        self.bn1 = backbone.bn1
        self.relu = backbone.relu
        self.layer1 = backbone.layer1
        self.layer2 = backbone.layer2
        self.layer3 = backbone.layer3
        self.register_buffer('rgb_mean', torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1))
        self.register_buffer('rgb_std', torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1))
        self.full_resolution = DoubleConv(3, base)
        self.up3 = nn.ConvTranspose2d(256, base * 4, 2, 2)
        self.dec3 = DoubleConv(base * 4 + 128, base * 4)
        self.up2 = nn.ConvTranspose2d(base * 4, base * 2, 2, 2)
        self.dec2 = DoubleConv(base * 2 + 64, base * 2)
        self.up1 = nn.ConvTranspose2d(base * 2, base, 2, 2)
        self.dec1 = DoubleConv(base * 2, base)
        self.head = nn.Conv2d(base, 1, 1)
        nn.init.constant_(self.head.bias, -4.0)

    def forward(self, x):
        detail = self.full_resolution(x)
        normalized = (x - self.rgb_mean) / self.rgb_std
        half = self.layer1(self.relu(self.bn1(self.conv1(normalized))))
        quarter = self.layer2(half)
        eighth = self.layer3(quarter)
        d3 = self.dec3(torch.cat([self.up3(eighth), quarter], 1))
        d2 = self.dec2(torch.cat([self.up2(d3), half], 1))
        d1 = self.dec1(torch.cat([self.up1(d2), detail], 1))
        return self.head(d1)
