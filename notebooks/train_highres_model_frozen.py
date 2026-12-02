# ---
# jupyter:
#   jupytext:
#     formats: ipynb,py:percent
#     text_representation:
#       extension: .py
#       format_name: percent
#       format_version: '1.3'
#       jupytext_version: 1.19.3
#   kernelspec:
#     display_name: Python 3 (ipykernel)
#     language: python
#     name: python3
# ---

# %% [markdown] id="de6c0426"
# # Train the high-resolution 'teacher' building model
#
# This notebook is deliberately standalone: it does **not** import `ssd_rs` or
# require a checkout of this repository. It trains on the private
# `angusmcb/hot-z17-projects` dataset of project-masked, native z17 Esri tiles.
# The dataset stores tile-local valid and building polygons as WKT strings. This
# notebook rasterizes building presence under the valid mask, then trains a
# footprint-only U-Net with a pretrained ResNet-18 encoder that stops at 1/4
# resolution.
#
# The dataset contains Esri imagery whose redistribution is not cleared. Keep
# the Hugging Face repository private and do not share downloaded files,
# notebook outputs, or trained checkpoints until licensing is confirmed.

# %% [markdown] id="a3657386"
# ## Imports and configuration
#
# This experiment uses the z17 project dataset. `DATASET_VARIANT` below sets its
# model/run naming, while `MODEL_BASE_CHANNELS` controls the decoder and
# full-resolution skip width; the pretrained encoder uses fixed 64, 128 and
# 256-channel stages.
# The dataset's Arrow and download cache uses the job's node-local `TMPDIR`.
# Hub authentication and the pretrained encoder retain their normal cache.
#
# The project dataset stores complete tile-local building polygons and a
# project valid-mask polygon. Rasterization applies that mask, and this notebook
# also drops tiles listed in the current `hot_project_tile_exclusions.csv` before
# building targets, so new whole-tile review decisions take effect without
# rebuilding the dataset. The loss allows residual per-tile translation against
# the current model prediction; source polygons and geolocated validation
# metrics remain unchanged.
#
# `Dataset.map()` rasterizes hard building presence and valid supervision masks.
# z17 labels use 4× supersampling during rasterization. Tight, pixel-aligned
# windows preserve the existing footprint labels. Polygon totals
# are retained only for sampling and stratified footprint evaluation; no count
# density target is generated or predicted.
#
# Each experiment trains for the configured `EPOCHS` below at a fixed
# `LEARNING_RATE` by default; optional cosine decay is controlled by
# `USE_SCHEDULER`. Experiments can start from any saved epoch. Automatic selection
# uses the configured criterion; every epoch and separate best swept-IoU
# and best-loss checkpoints are retained. `PUSH_TO_HUB = True` uploads only the
# epoch chosen in the later review cell to the variant-specific model repository.
#

# %% id="9b80a279" outputId="7e8fae12-e53b-44a4-a84b-ebafe8a001f1"
import math
import json
import os
import random
import shutil
import time
from datetime import datetime, timezone
from pathlib import Path

import albumentations as A
import cv2
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
import ipywidgets as widgets
import torch.nn.functional as F
import huggingface_hub
from affine import Affine
from datasets import DatasetDict, Dataset, load_dataset
from datasets import Image as HFImage
from huggingface_hub import HfApi, PyTorchModelHubMixin, login
from huggingface_hub.utils import RepositoryNotFoundError
from IPython.display import clear_output, display
from PIL import Image as PILImage
from rasterio.features import rasterize
from scipy import ndimage
from shapely import from_wkt
from torch import nn
from torch.utils.data import DataLoader, WeightedRandomSampler
from torchvision.models import ResNet18_Weights, resnet18
from albumentations.pytorch import ToTensorV2

SEED = 20260820
DATASET_VARIANT = "z17"
DATASET_REPOSITORY = "angusmcb/hot-z17-projects"
DATASET_CACHE_DIR = Path(os.environ.get("TMPDIR", "/tmp")) / "ssd-rs-hot-z17-projects"
HF_BUCKET_ID = "angusmcb/ssd_rs"
TILE_EXCLUSIONS_BUCKET_PATH = "config/hot_project_tile_exclusions.csv"
TILE_EXCLUSIONS_PATH = Path("hot_project_tile_exclusions.csv")
EXCLUDED_HOT_PROJECT_IDS = []  # [17297, 42312]  # Add numeric HOT project IDs, e.g. [12345, 67890].
TARGET_SUPERSAMPLE = 4
RASTERIZE_NUM_PROC = min(4, os.cpu_count() or 1)

random.seed(SEED)
np.random.seed(SEED)
torch.manual_seed(SEED)
torch.backends.cudnn.benchmark = True
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"Using {DEVICE}")

if DEVICE == "cpu":
    print("*** USING CPU - CHANGE TO GPU ****")


# %% [markdown] id="7154ec5d"
# ## Load the Hub dataset
#
# The private repository publishes conventional `train`, `validation`, and
# protected `test` Parquet splits. `valid_polygon_wkt` and
# `building_polygons_wkt` store tile-local WKT with coordinates in `[0, 1]`,
# origin at the image's top-left and y increasing downwards. Complete building
# polygons are rasterized under the valid mask. After login,
# `config/hot_project_tile_exclusions.csv` is fetched from the private
# `angusmcb/ssd_rs` bucket; the viewer can upload reviewed changes back to it.
# Curated `is_hard_negative` tiles live in train and validation. Training draws
# them separately from ordinary empty tiles; validation reports both groups.
# Rebuild and publish the dataset before training; the loader checks the Hub
# revision instead of accepting an inaccessible repository's cached fallback.
# The builder's final publication step keeps the Hub dataset card's split list
# consistent with the published Parquet files.
#

# %% id="9cbb81d9" outputId="335ccbda-60c0-411f-ee5d-31a213be71fe"
login()
huggingface_hub.download_bucket_files(
    HF_BUCKET_ID,
    [(TILE_EXCLUSIONS_BUCKET_PATH, TILE_EXCLUSIONS_PATH)],
    raise_on_missing_files=True,
)
DATASET_CACHE_DIR.mkdir(parents=True, exist_ok=True)
dataset_revision = HfApi().dataset_info(DATASET_REPOSITORY).sha
print(f"Loading {DATASET_REPOSITORY} at {dataset_revision} into {DATASET_CACHE_DIR}")
records = load_dataset(
    DATASET_REPOSITORY,
    revision=dataset_revision,
    cache_dir=str(DATASET_CACHE_DIR),
)
for split_name in ("train", "validation"):
    if "is_hard_negative" not in records[split_name].column_names:
        raise ValueError("Rebuild the project dataset with is_hard_negative before training")
records = records.cast_column("image", HFImage(decode=True))
print(records)


# %% [markdown]
# ## Apply tile and project exclusions
#
# Drop `train`/`validation` tiles listed in the downloaded exclusion CSV before
# the expensive mask rasterization below, so reviewed decisions take effect
# without rebuilding the dataset. Also drop every tile from the HOT projects in
# `EXCLUDED_HOT_PROJECT_IDS`. The protected `test` split is untouched.
# Decisions for tiles absent from these splits are retained in the file and
# reported as not applying here. After saving new viewer decisions, rerun from
# this cell (then rasterization and training) to train without those tiles.
#
#

# %%
def exclusion_key(source_id, release_id, zoom, tile_x, tile_y):
    """Whole-tile exclusion key shared by dataset filtering and the viewer."""
    return (
        str(source_id),
        str(release_id),
        int(zoom),
        int(tile_x),
        int(tile_y),
    )


VIEWER_EXCLUSION_COLUMNS = ["source_id", "release_id", "zoom", "tile_x", "tile_y"]
exclusion_records = pd.read_csv(
    TILE_EXCLUSIONS_PATH,
    keep_default_na=False,
    dtype={"source_id": str, "release_id": str},
)
required_exclusion_columns = VIEWER_EXCLUSION_COLUMNS + ["reason"]
if missing := set(required_exclusion_columns) - set(exclusion_records.columns):
    raise ValueError(f"Exclusion CSV is missing columns: {sorted(missing)}")
excluded_tiles = {
    exclusion_key(row.source_id, row.release_id, row.zoom, row.tile_x, row.tile_y)
    for row in exclusion_records.itertuples(index=False)
}


def keep_unexcluded_tiles(batch):
    return [
        exclusion_key(source_id, release_id, zoom, tile_x, tile_y) not in excluded_tiles
        for source_id, release_id, zoom, tile_x, tile_y in zip(
            batch["source_id"],
            batch["release_id"],
            batch["zoom"],
            batch["tile_x"],
            batch["tile_y"],
        )
    ]


for exclusion_split in ("train", "validation"):
    tiles_before = len(records[exclusion_split])
    records[exclusion_split] = records[exclusion_split].filter(
        keep_unexcluded_tiles,
        batched=True,
        batch_size=1000,
        desc=f"Applying exclusions to {exclusion_split}",
    )
    print(
        f"{exclusion_split}: removed {tiles_before - len(records[exclusion_split]):,} "
        f"of {tiles_before:,} tiles "
        f"({len(excluded_tiles):,} exclusion decisions in file)."
    )

    if EXCLUDED_HOT_PROJECT_IDS:
        tiles_before = len(records[exclusion_split])
        records[exclusion_split] = records[exclusion_split].filter(
            lambda project_id: project_id not in EXCLUDED_HOT_PROJECT_IDS,
            input_columns="hot_project_id",
            desc=f"Excluding HOT projects from {exclusion_split}",
        )
        print(
            f"{exclusion_split}: removed {tiles_before - len(records[exclusion_split]):,} "
            f"tiles from HOT projects {EXCLUDED_HOT_PROJECT_IDS}."
        )


# %% colab={"base_uri": "https://localhost:8080/", "height": 113, "referenced_widgets": ["ac196b4bef2d41ada4b0230cc7da5c6d", "ec05f9e0c0f54f0798f2fa8ba10bc5e6", "d90991ab17da4d2c8f9c2bd389cd0d9f", "e701c452ea214117aabb9fe34c9be01b", "edcfce28611c4d6498c481250b0a59ae", "1e7ed848242d40f9b2ad4eeede5776f2", "c739d78028ac4b488bff3bc516a76ac5", "92037acbdd5049e3a14bdf5120ea7b58", "09a1c9b008134499bde0fee85fc77164", "fa3be3aed1104cd986c2677a83c0b82d", "74d81212d64a4bb5a0b6e643820437bc", "b61aa7f274864bd28053d032e307fe1e", "84aa47f09c8f4ebb8692b2cc4a7f43a8", "11010508dd04492fa44bf39137c93088", "8247dceb7809465db5575296f4eb9c4a", "238907ecea244a7fa609fff80c0a9364", "e80162562376416482b2dbfe3e30654e", "2f0db9d138fe4a2ab59b0f200bec518f", "95833e690e544c69920ff48e0b32c304", "709686c80d6f42e69400fca51746129b", "e8cf990ce24f42228be4df7a082d3824", "8155c0664f854dbea96669307560370e", "cafb1fbafc1e403599566f1257379469", "6d47b7e031f64f159104ab52a06ed864", "3c047d59d8094f59864046b727e82068", "aed6cad8a20841f78fe7d96f2193a9fc", "a0621a5f058b4078a261fc075bb9133f", "4a4b51973c124e92a3ac50e62ff88257", "d158ab9cd79544fea5ed7c0df3d2fbed", "70816a6b8cff4e53b983a9511aaea282", "24bdbd7989a4413297b5655a0da677f2", "99484a5a17764eec9494fb0a5c6fd03d", "cb84246734a94c32b48a41ccb583afb8"]} id="_3UOTs2Pmgpc" outputId="b44ef6ec-d718-4271-e376-59c3ddeb0901"
TILE_PIXELS = 256
TILE_LOCAL_TRANSFORM = Affine.scale(1 / TILE_PIXELS, 1 / TILE_PIXELS)


def aligned_polygon_window(polygon):
    """Return a supersample-aligned tight window around one tile-local polygon."""
    high_pixels = TILE_PIXELS * TARGET_SUPERSAMPLE
    minimum_x, minimum_y, maximum_x, maximum_y = polygon.bounds
    high_column_start = math.floor(minimum_x * high_pixels)
    high_row_start = math.floor(minimum_y * high_pixels)
    high_column_stop = math.ceil(maximum_x * high_pixels)
    high_row_stop = math.ceil(maximum_y * high_pixels)
    high_column_start = max(0, (high_column_start // TARGET_SUPERSAMPLE) * TARGET_SUPERSAMPLE)
    high_row_start = max(0, (high_row_start // TARGET_SUPERSAMPLE) * TARGET_SUPERSAMPLE)
    high_column_stop = min(
        high_pixels,
        math.ceil(high_column_stop / TARGET_SUPERSAMPLE) * TARGET_SUPERSAMPLE,
    )
    high_row_stop = min(
        high_pixels,
        math.ceil(high_row_stop / TARGET_SUPERSAMPLE) * TARGET_SUPERSAMPLE,
    )
    if high_column_stop <= high_column_start or high_row_stop <= high_row_start:
        return None
    return high_row_start, high_row_stop, high_column_start, high_column_stop


def pool_window(values):
    native_height = values.shape[0] // TARGET_SUPERSAMPLE
    native_width = values.shape[1] // TARGET_SUPERSAMPLE
    blocks = values.reshape(
        native_height,
        TARGET_SUPERSAMPLE,
        native_width,
        TARGET_SUPERSAMPLE,
    )
    return blocks.max(axis=(1, 3))


def add_masks(row):
    valid_geometry = from_wkt(row["valid_polygon_wkt"])
    polygon_values = row["building_polygons_wkt"]
    polygons = [from_wkt(value) for value in polygon_values]
    valid_mask = rasterize(
        [(valid_geometry, 1)],
        out_shape=(TILE_PIXELS, TILE_PIXELS),
        transform=TILE_LOCAL_TRANSFORM,
        fill=0,
        dtype="uint8",
    )
    footprint = np.zeros((TILE_PIXELS, TILE_PIXELS), dtype=np.uint8)
    high_pixels = TILE_PIXELS * TARGET_SUPERSAMPLE
    high_transform = Affine.scale(1 / high_pixels, 1 / high_pixels)
    supervised_building_count = 0

    for polygon in polygons:
        if polygon.is_empty or polygon.area <= 0:
            continue
        window = aligned_polygon_window(polygon)
        if window is None:
            continue
        high_row_start, high_row_stop, high_column_start, high_column_stop = window
        native_row_start = high_row_start // TARGET_SUPERSAMPLE
        native_row_stop = high_row_stop // TARGET_SUPERSAMPLE
        native_column_start = high_column_start // TARGET_SUPERSAMPLE
        native_column_stop = high_column_stop // TARGET_SUPERSAMPLE
        window_transform = high_transform * Affine.translation(high_column_start, high_row_start)
        mask = rasterize(
            [(polygon, 1)],
            out_shape=(
                high_row_stop - high_row_start,
                high_column_stop - high_column_start,
            ),
            transform=window_transform,
            fill=0,
            dtype="uint8",
        )
        native_valid_window = valid_mask[
            native_row_start:native_row_stop,
            native_column_start:native_column_stop,
        ]
        high_valid_window = np.repeat(
            np.repeat(native_valid_window, TARGET_SUPERSAMPLE, axis=0),
            TARGET_SUPERSAMPLE,
            axis=1,
        )
        mask *= high_valid_window
        if not mask.any():
            column = math.floor(polygon.centroid.x * TILE_PIXELS)
            row_index = math.floor(polygon.centroid.y * TILE_PIXELS)
            if (
                0 <= row_index < TILE_PIXELS
                and 0 <= column < TILE_PIXELS
                and valid_mask[row_index, column]
            ):
                footprint[row_index, column] = 1
                supervised_building_count += 1
            continue

        supervised_building_count += 1
        footprint[
            native_row_start:native_row_stop,
            native_column_start:native_column_stop,
        ] |= pool_window(mask).astype(np.uint8)
    footprint *= valid_mask
    return {
        "labels": PILImage.fromarray(footprint),
        "valid_masks": PILImage.fromarray(valid_mask),
        "supervised_building_count": supervised_building_count,
    }


prepared = DatasetDict(
    {
        split_name: records[split_name].map(
            add_masks,
            num_proc=RASTERIZE_NUM_PROC,
            writer_batch_size=256,
            desc=(f"Rasterizing {split_name} targets with tight {TARGET_SUPERSAMPLE}× windows"),
        )
        for split_name in ("train", "validation")
    }
)


# %% [markdown] id="dd87b257"
# ## ResNet-18 U-Net baseline with a 1/8-resolution bottleneck
#
# Retain the ImageNet-pretrained 7×7 stride-2 stem and layers 1–3, omit
# max-pooling, and stop before layer4. For a 240×240 training image, the residual
# features are 64×120×120, 128×60×60 and 256×30×30. All retained encoder
# weights are fine-tuned. The separate RGB branch learns full-resolution detail.
#
# The decoder uses skips from layers 2 and 1, plus a learned full-resolution
# RGB branch for fine building detail. Three upsampling stages restore the
# original pixel grid. Inputs remain RGB floats in [0, 1]; ImageNet channel
# normalization happens inside the model. Spatial crops are made by the data
# transforms for training; validation predicts every pixel of the full tile.
#
# The model emits one building-presence logit per pixel. Boundary-weighted BCE
# and Dice losses use translation-aligned footprint labels. This experiment has
# no count head or count-density targets.
#
# Architecture version 1 restores the baseline run directory and Hub repository.
# Baseline checkpoints can be used for continuation; stride-1 version 2
# checkpoints have a different decoder and cannot be loaded into this model.
#

# %% id="774c5a4f"
class DoubleConv(nn.Module):
    def __init__(self, in_channels, out_channels):
        super().__init__()
        self.layers = nn.Sequential(
            nn.Conv2d(in_channels, out_channels, 3, padding=1),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True),
            nn.Conv2d(out_channels, out_channels, 3, padding=1),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True),
        )

    def forward(self, x):
        return self.layers(x)


class ResNet18UNet(
    nn.Module,
    PyTorchModelHubMixin,
    repo_url="https://github.com/angusmcb/ssd_rs",
    license="other",
    pipeline_tag="image-segmentation",
):
    def __init__(self, base=32):
        super().__init__()
        # Weight loading is a separate training step, so restoring a saved model
        # does not download ImageNet weights or overwrite the trained encoder.
        backbone = resnet18(weights=None)
        self.conv1 = backbone.conv1
        self.bn1 = backbone.bn1
        self.relu = backbone.relu
        self.layer1 = backbone.layer1
        self.layer2 = backbone.layer2
        self.layer3 = backbone.layer3
        self.register_buffer("rgb_mean", torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1))
        self.register_buffer("rgb_std", torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1))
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


def model_predictions(raw_output):
    return {"building_presence": raw_output.sigmoid()}


def boundary_pixel_weights(target, valid):
    """A narrow band on both sides of observed foreground/background boundaries."""
    radius = BOUNDARY_RADIUS_PIXELS
    kernel = 2 * radius + 1
    nearby_building = F.max_pool2d(target * valid, kernel, stride=1, padding=radius)
    nearby_background = F.max_pool2d((1 - target) * valid, kernel, stride=1, padding=radius)
    # Invalid pixels and off-tile padding are not background evidence.
    boundary = (nearby_building > 0) & (nearby_background > 0)
    return 1 + (BOUNDARY_PIXEL_WEIGHT - 1) * boundary.float()


@torch.no_grad()
def align_targets_by_mse(raw_output, target, valid, boundary_weights):
    """Select one target-window offset (dy, dx) per tile, independently of autograd.

    Offsets index the source label window relative to its centred position;
    the equivalent movement of the labels is (-dy, -dx).
    """
    radius = MAX_TRANSLATION_PIXELS
    height, width = raw_output.shape[-2:]
    margin_y = (target.shape[-2] - height) // 2
    margin_x = (target.shape[-1] - width) // 2
    if margin_y < radius or margin_x < radius:
        raise ValueError("Alignment requires a real label margin around the input image crop.")
    probability = raw_output[:, 0:1].float().sigmoid()
    # All candidates use the same prediction pixels, including the image edges.
    # Only missing supervision across the search window removes pixels.
    search_valid = valid[
        ...,
        margin_y - radius : margin_y + height + radius,
        margin_x - radius : margin_x + width + radius,
    ]
    common_valid = 1 - F.max_pool2d(1 - search_valid, 2 * radius + 1, stride=1)
    denominator = common_valid.sum(dim=(1, 2, 3)).clamp_min(1)
    offsets = sorted(
        [(dy, dx) for dy in range(-radius, radius + 1) for dx in range(-radius, radius + 1)],
        key=lambda offset: offset[0] ** 2 + offset[1] ** 2,
    )
    errors = []
    for dy, dx in offsets:
        candidate = target[
            ..., margin_y + dy : margin_y + height + dy, margin_x + dx : margin_x + width + dx
        ]
        errors.append(
            ((probability - candidate).square() * common_valid).sum(dim=(1, 2, 3)) / denominator
        )
    # Only stack 49 scalar scores per tile, not 49 copies of all target rasters.
    # argmin takes the first tie: zero offset, then the smallest displacement.
    best = torch.stack(errors).argmin(dim=0)
    selected_offsets = torch.tensor(offsets, device=target.device)[best]
    rows = (
        torch.arange(height, device=target.device)[None, :, None]
        + margin_y
        + selected_offsets[:, 0, None, None]
    )
    columns = (
        torch.arange(width, device=target.device)[None, None, :]
        + margin_x
        + selected_offsets[:, 1, None, None]
    )
    values = torch.cat([target, boundary_weights], dim=1)
    aligned = values[
        torch.arange(len(target), device=target.device)[:, None, None, None],
        torch.arange(2, device=target.device)[None, :, None, None],
        rows[:, None],
        columns[:, None],
    ]
    return aligned[:, 0:1], common_valid, aligned[:, 1:2], selected_offsets


def validation_metric_valid(valid):
    """Exclude the optional edge halo from unshifted overlap metrics."""
    halo = VALIDATION_HALO_PIXELS
    if halo == 0:
        return valid
    return F.pad(valid[..., halo:-halo, halo:-halo], (halo, halo, halo, halo))


def aligned_batch_targets(raw_output, batch):
    """Search interior predictions; return metric arrays on the full tile grid."""
    target = batch["label_windows"].to(DEVICE, dtype=torch.float32, non_blocking=True)
    valid = batch["valid_windows"].to(DEVICE, dtype=torch.float32, non_blocking=True)
    halo = max(VALIDATION_HALO_PIXELS, MAX_TRANSLATION_PIXELS)
    interior_output = raw_output[..., halo:-halo, halo:-halo] if halo else raw_output
    target, valid, weights, offsets = align_targets_by_mse(
        interior_output, target, valid, boundary_pixel_weights(target, valid)
    )
    if halo:
        target, valid, weights = (
            F.pad(values, (halo, halo, halo, halo)) for values in (target, valid, weights)
        )
    return target, valid, weights, offsets


def masked_loss(
    raw_output, target, valid, return_components=False, alignment=None, search_translation=True,
):
    if alignment is None:
        weights = boundary_pixel_weights(target, valid)
        if search_translation:
            alignment = align_targets_by_mse(raw_output, target, valid, weights)
        else:
            height, width = raw_output.shape[-2:]
            top = (target.shape[-2] - height) // 2
            left = (target.shape[-1] - width) // 2
            target, valid, weights = (
                values[..., top:top + height, left:left + width]
                for values in (target, valid, weights)
            )
            alignment = target, valid, weights, None
    target, valid, weights, _ = alignment
    logits = raw_output[:, 0:1]
    bce_loss = F.binary_cross_entropy_with_logits(logits, target, reduction="none")
    weights = weights * valid
    bce_loss = (bce_loss * weights).sum() / weights.sum().clamp_min(1)
    outputs = model_predictions(raw_output)
    probability = outputs["building_presence"] * valid
    target = target * valid

    global_dice_loss = 1 - (2 * (probability * target).sum() + 1) / (
        probability.sum() + target.sum() + 1
    )
    dimensions = (1, 2, 3)
    tile_intersection = (probability * target).sum(dim=dimensions)
    tile_probability_pixels = probability.sum(dim=dimensions)
    tile_target_pixels = target.sum(dim=dimensions)
    tile_dice_loss = 1 - (2 * tile_intersection + 1) / (
        tile_probability_pixels + tile_target_pixels + 1
    )
    positive_tile = tile_target_pixels > 0
    observability_fraction = (tile_target_pixels / DICE_FULL_WEIGHT_MIN_LABEL_PIXELS).clamp(0, 1)
    tile_dice_weight = torch.where(
        positive_tile,
        MINIMUM_POSITIVE_TILE_DICE_WEIGHT
        + (1 - MINIMUM_POSITIVE_TILE_DICE_WEIGHT) * observability_fraction,
        torch.zeros_like(observability_fraction),
    )
    small_object_tile_dice_loss = (
        tile_dice_loss * tile_dice_weight
    ).sum() / positive_tile.sum().clamp_min(1)

    # Dice terms are always computed for monitoring, but only optimize the
    # model when USE_DICE_LOSS is set; otherwise the loss is BCE alone.
    loss = bce_loss
    if USE_DICE_LOSS:
        loss = (
            loss
            + GLOBAL_DICE_LOSS_WEIGHT * global_dice_loss
            + SMALL_OBJECT_TILE_DICE_LOSS_WEIGHT * small_object_tile_dice_loss
        )
    if return_components:
        return loss, {
            "bce_loss": bce_loss,
            "global_dice_loss": global_dice_loss,
            "small_object_tile_dice_loss": small_object_tile_dice_loss,
        }
    return loss


@torch.no_grad()
def evaluate():
    model.eval()
    totals = {
        key: torch.zeros((), device=DEVICE)
        for key in (
            "intersection",
            "unshifted_intersection",
            "unshifted_union",
            "union",
            "predicted_positive_pixels",
            "target_positive_pixels",
            "empty_tiles",
            "empty_tiles_with_predictions",
            "empty_tile_predicted_pixels",
            "empty_tile_valid_pixels",
            "hard_negative_tiles",
            "hard_negative_tiles_with_predictions",
            "hard_negative_predicted_pixels",
            "hard_negative_valid_pixels",
            "loss",
            "bce_loss",
            "global_dice_loss",
            "small_object_tile_dice_loss",
        )
    }
    batch_count = 0
    validation_offset = 0
    threshold_intersections = torch.zeros(len(THRESHOLD_SWEEP), device=DEVICE)
    threshold_unions = torch.zeros(len(THRESHOLD_SWEEP), device=DEVICE)
    for batch in validation_loader:
        image = (
            batch["image"].to(
                DEVICE, dtype=torch.float32, non_blocking=True, memory_format=torch.channels_last
            )
            / 255.0
        )
        target = batch["labels"].to(DEVICE, dtype=torch.float32, non_blocking=True)
        valid = batch["valid_masks"].to(DEVICE, dtype=torch.float32, non_blocking=True)
        with torch.autocast(device_type=DEVICE.type, enabled=DEVICE.type == "cuda"):
            raw_output = model(image)
            alignment = aligned_batch_targets(raw_output, batch)
            validation_loss, components = masked_loss(
                raw_output,
                target,
                valid,
                return_components=True,
                alignment=alignment,
            )
            outputs = model_predictions(raw_output)
        probability = outputs["building_presence"]
        centre_target, centre_valid = target, validation_metric_valid(valid)
        target, valid, _, _ = alignment
        target = target * valid
        for threshold_index, threshold in enumerate(THRESHOLD_SWEEP):
            threshold_prediction = (probability >= float(threshold)).float() * valid
            threshold_intersections[threshold_index] += (threshold_prediction * target).sum()
            threshold_unions[threshold_index] += ((threshold_prediction + target) > 0).sum()
        prediction = (probability >= THRESHOLD).float() * valid
        dimensions = (1, 2, 3)
        intersection = (prediction * target).sum()
        totals["intersection"].add_(intersection)
        totals["union"].add_(((prediction + target) > 0).sum())
        totals["predicted_positive_pixels"].add_(prediction.sum())
        totals["target_positive_pixels"].add_(target.sum())
        # Keep absolute-position overlap and empty/hard-negative diagnostics.
        target = centre_target * centre_valid
        valid = centre_valid
        prediction = (probability >= THRESHOLD).float() * valid
        totals["unshifted_intersection"].add_((prediction * target).sum())
        totals["unshifted_union"].add_(((prediction + target) > 0).sum())
        target_pixels = target.sum(dim=dimensions)
        predicted_pixels = prediction.sum(dim=dimensions)
        hard_negative = torch.as_tensor(
            validation_hard_negative[validation_offset : validation_offset + len(image)],
            device=DEVICE,
        )
        validation_offset += len(image)
        empty = target_pixels == 0
        totals["empty_tiles"].add_(empty.sum())
        totals["empty_tiles_with_predictions"].add_((empty & (predicted_pixels > 0)).sum())
        empty_mask = empty[:, None, None, None]
        totals["empty_tile_predicted_pixels"].add_((prediction * empty_mask).sum())
        totals["empty_tile_valid_pixels"].add_((valid * empty_mask).sum())
        totals["hard_negative_tiles"].add_(hard_negative.sum())
        totals["hard_negative_tiles_with_predictions"].add_(
            (hard_negative & (predicted_pixels > 0)).sum()
        )
        hard_negative_mask = hard_negative[:, None, None, None]
        totals["hard_negative_predicted_pixels"].add_((prediction * hard_negative_mask).sum())
        totals["hard_negative_valid_pixels"].add_((valid * hard_negative_mask).sum())
        totals["loss"].add_(validation_loss)
        for key, value in components.items():
            totals[key].add_(value)

        batch_count += 1

    if validation_offset != len(validation_hard_negative):
        raise RuntimeError("Validation loader order/count does not match hard-negative metadata")
    threshold_ious = threshold_intersections / threshold_unions.clamp_min(1)
    best_threshold_index = int(threshold_ious.argmax().item())
    return {
        "loss": (totals["loss"] / batch_count).item(),
        **{
            key: (totals[key] / batch_count).item()
            for key in (
                "bce_loss",
                "global_dice_loss",
                "small_object_tile_dice_loss",
            )
        },
        "iou": (totals["intersection"] / totals["union"].clamp_min(1)).item(),
        "unshifted_iou": (
            totals["unshifted_intersection"] / totals["unshifted_union"].clamp_min(1)
        ).item(),
        "best_iou_threshold": float(THRESHOLD_SWEEP[best_threshold_index]),
        "best_threshold_iou": threshold_ious[best_threshold_index].item(),
        "precision": (
            totals["intersection"] / totals["predicted_positive_pixels"].clamp_min(1)
        ).item(),
        "recall": (totals["intersection"] / totals["target_positive_pixels"].clamp_min(1)).item(),
        "empty_tile_false_positive_rate": (
            totals["empty_tiles_with_predictions"] / totals["empty_tiles"].clamp_min(1)
        ).item(),
        "empty_tile_predicted_pixel_rate": (
            totals["empty_tile_predicted_pixels"] / totals["empty_tile_valid_pixels"].clamp_min(1)
        ).item(),
        "ordinary_empty_false_positive_rate": (
            (
                totals["empty_tiles_with_predictions"]
                - totals["hard_negative_tiles_with_predictions"]
            )
            / (totals["empty_tiles"] - totals["hard_negative_tiles"]).clamp_min(1)
        ).item(),
        "ordinary_empty_predicted_pixel_rate": (
            (totals["empty_tile_predicted_pixels"] - totals["hard_negative_predicted_pixels"])
            / (totals["empty_tile_valid_pixels"] - totals["hard_negative_valid_pixels"]).clamp_min(
                1
            )
        ).item(),
        "hard_negative_false_positive_rate": (
            totals["hard_negative_tiles_with_predictions"] / totals["hard_negative_tiles"]
        ).item(),
        "hard_negative_predicted_pixel_rate": (
            totals["hard_negative_predicted_pixels"]
            / totals["hard_negative_valid_pixels"].clamp_min(1)
        ).item(),
    }


# %% [markdown] id="highres-experiment-settings"
# ## Experiment settings: start fresh or continue a chosen epoch
#
# Prepare the dataset and run the definitions above once. For each experiment,
# edit this cell and rerun from here through training; transforms, sampling and
# DataLoader workers are rebuilt without repeating downloads or rasterization.
# Use `START_CHECKPOINT = review_checkpoint_path` after selecting an epoch below,
# or enter its saved `.pt` path to reload it after a kernel restart.
# Each branch loads weights only, creates a fresh AdamW optimizer and scaler,
# and saves into a new run directory. Epochs are numbered from 1 within the branch.
# Keep validation settings fixed when comparing training settings.
#

# %% id="highres-experiment-config"
START_CHECKPOINT = None  # Or Path("runs/.../epochs/epoch_018.pt").
EPOCHS = 50
BATCH_SIZE = 48
LEARNING_RATE = 3e-4
USE_SCHEDULER = False  # True enables a fresh cosine schedule for this experiment.
MIN_LEARNING_RATE = 1e-5
NUM_WORKERS = min(4, os.cpu_count() or 1)
THRESHOLD = 0.5
THRESHOLD_SWEEP = np.round(np.arange(0.05, 1.0, 0.05), 2)
TRAIN_TRANSLATION_SEARCH = False  # False uses centred labels for training only.
MAX_TRANSLATION_PIXELS = 3  # Validation always searches this ±pixel radius.
LABEL_MARGIN_PIXELS = 4
TRAIN_CROP_PIXELS = 240
VALIDATION_HALO_PIXELS = 4  # Ignore image edges in overlap metrics, not model inputs.
COLOR_JITTER = {"brightness": 0.2, "contrast": 0.2, "saturation": 0.2, "hue": 0.05}
BOUNDARY_RADIUS_PIXELS = 2
BOUNDARY_PIXEL_WEIGHT = 1.0  # Set to 1 for unweighted BCE.
POSITIVE_TILE_FRACTION = 0.60
HARD_NEGATIVE_TILE_FRACTION = 0.20
ORDINARY_EMPTY_TILE_FRACTION = 1 - POSITIVE_TILE_FRACTION - HARD_NEGATIVE_TILE_FRACTION
USE_DICE_LOSS = False  # Set False to train on boundary-weighted BCE only.
GLOBAL_DICE_LOSS_WEIGHT = 0.5
SMALL_OBJECT_TILE_DICE_LOSS_WEIGHT = 0.5
MINIMUM_POSITIVE_TILE_DICE_WEIGHT = 0.25
DICE_FULL_WEIGHT_MIN_LABEL_PIXELS = 128
LOADER_BENCHMARK_BATCHES = 20
CHECKPOINT_SELECTION = "validation_best_threshold_iou"
SAVE_EVERY_EPOCH = True
MODEL_BASE_CHANNELS = 32
MODEL_REPOSITORY = f"angusmcb/hot-{DATASET_VARIANT}-resnet18-footprints"

random.seed(SEED)
np.random.seed(SEED)
torch.manual_seed(SEED)
# Release the previous experiment's persistent training/validation workers.
train_loader = validation_loader = None


# %% [markdown] id="0914f595"
# ## Transform records into U-Net tensors
#
# The Hugging Face dataset remains the data layer. Labels and valid masks were
# rasterized once above from the already aligned tile-local polygons; the
# training transform selects a random 248×248 joint window, applies a square
# symmetry, then takes its central 240×240 RGB crop. Label and validity windows keep
# four extra pixels on each side (248×248) for the ±3-pixel alignment search.
# `labels` and `valid_masks` describe the unshifted image crop; `label_windows`
# and `valid_windows` provide the larger canvases used only by the loss.
#
# Albumentations runs per sample in the DataLoader workers. A joint random
# 248×248 crop and square symmetry transform RGB, labels and validity together;
# trimming four pixels from the RGB edges gives the 240×240 training input.
# RGB alone receives color jitter: brightness, contrast and saturation factors
# in [0.8, 1.2], and hue by ±0.05. Factors and operation order vary per tile.
# Square symmetry uniformly samples the eight rotations/reflections, matching
# the distribution of the previous flips plus quarter-turn rotations.
# Validation and the viewer use the full 256×256 tile without augmentation.
# Validation loss and aligned metrics use shifted labels on common interior
# support. Overlap metrics exclude the
# configured edge halo; translation search crops predictions only, retaining
# real source-label context. There is no spatial interpolation.
# ToTensorV2 changes array layout to CHW but keeps uint8 values. RGB is divided
# by 255 on the training device; ImageNet normalization stays inside the model
# for the pretrained encoder, while the full-resolution branch receives [0, 1].
#

# %% id="3618c757"
to_tensor = ToTensorV2()


cv2.setNumThreads(0)
training_spatial_transform = A.Compose(
    [
        A.RandomCrop(
            height=TRAIN_CROP_PIXELS + 2 * LABEL_MARGIN_PIXELS,
            width=TRAIN_CROP_PIXELS + 2 * LABEL_MARGIN_PIXELS,
            p=1,
        ),
        A.D4(p=1),
    ],
    additional_targets={"valid_masks": "mask"},
    seed=SEED,
)
training_color_transform = A.Compose(
    [
        # A.ColorJitter(
        #     brightness_range=(1 - COLOR_JITTER["brightness"], 1 + COLOR_JITTER["brightness"]),
        #     contrast_range=(1 - COLOR_JITTER["contrast"], 1 + COLOR_JITTER["contrast"]),
        #     saturation_range=(1 - COLOR_JITTER["saturation"], 1 + COLOR_JITTER["saturation"]),
        #     hue_range=(-COLOR_JITTER["hue"], COLOR_JITTER["hue"]),
        #     p=1,
        # )
    ],
    seed=SEED + 1,
)


def tensorize_training_batch(batch):
    samples = []
    margin = LABEL_MARGIN_PIXELS
    for image, label, valid in zip(batch["image"], batch["labels"], batch["valid_masks"]):
        transformed = training_spatial_transform(
            image=np.asarray(image), mask=np.asarray(label), valid_masks=np.asarray(valid)
        )
        image = transformed["image"][margin:-margin, margin:-margin]
        image = training_color_transform(image=image)["image"]
        tensorized = to_tensor(
            image=np.array(image, copy=True),
            masks=np.stack([transformed["mask"], transformed["valid_masks"]]),
        )
        label_window, valid_window = tensorized["masks"].unsqueeze(1).unbind(0)
        samples.append(
            {
                "image": tensorized["image"],
                "labels": label_window[..., margin:-margin, margin:-margin],
                "valid_masks": valid_window[..., margin:-margin, margin:-margin],
                "label_windows": label_window,
                "valid_windows": valid_window,
            }
        )
    return {name: [sample[name] for sample in samples] for name in samples[0]}


def initialize_training_worker(worker_id):
    cv2.setNumThreads(0)
    worker_seed = torch.initial_seed() % (2**32)
    training_spatial_transform.set_random_seed(worker_seed)
    training_color_transform.set_random_seed((worker_seed + 1) % (2**32))


def tensorize_validation_batch(batch):
    samples = []
    for image, label, valid in zip(batch["image"], batch["labels"], batch["valid_masks"]):
        tensorized = to_tensor(
            image=np.array(image, copy=True),
            masks=np.stack([np.asarray(label), np.asarray(valid)]),
        )
        label, valid = tensorized["masks"].unsqueeze(1).unbind(0)
        samples.append({
            "image": tensorized["image"],
            "labels": label,
            "valid_masks": valid,
            "label_windows": label,
            "valid_windows": valid,
        })
    return {name: [sample[name] for sample in samples] for name in samples[0]}


columns = ["image", "labels", "valid_masks"]
train_dataset = prepared["train"]
train_dataset.set_transform(tensorize_training_batch, columns=columns)
validation_dataset = prepared["validation"]
validation_dataset.set_transform(tensorize_validation_batch, columns=columns)

training_supervised_building_counts = np.fromiter(
    prepared["train"].with_format(None)["supervised_building_count"],
    dtype=np.int64,
    count=len(prepared["train"]),
)
positive_training_tiles = training_supervised_building_counts > 0
hard_negative_training_tiles = np.asarray(
    prepared["train"].with_format(None)["is_hard_negative"], dtype=bool
)
if np.any(positive_training_tiles & hard_negative_training_tiles):
    raise ValueError("Hard-negative training tiles must have empty supervised labels")
ordinary_empty_training_tiles = ~positive_training_tiles & ~hard_negative_training_tiles
positive_tile_count = int(positive_training_tiles.sum())
ordinary_empty_tile_count = int(ordinary_empty_training_tiles.sum())
hard_negative_tile_count = int(hard_negative_training_tiles.sum())
if min(positive_tile_count, ordinary_empty_tile_count, hard_negative_tile_count) == 0:
    raise ValueError("Sampling requires positive, ordinary empty, and hard-negative training tiles")

sampling_weights = np.zeros(len(train_dataset), dtype=np.float64)
sampling_weights[positive_training_tiles] = POSITIVE_TILE_FRACTION / positive_tile_count
sampling_weights[ordinary_empty_training_tiles] = (
    ORDINARY_EMPTY_TILE_FRACTION / ordinary_empty_tile_count
)
sampling_weights[hard_negative_training_tiles] = (
    HARD_NEGATIVE_TILE_FRACTION / hard_negative_tile_count
)
training_sampler = WeightedRandomSampler(
    weights=torch.as_tensor(sampling_weights, dtype=torch.double),
    num_samples=len(train_dataset),
    replacement=True,
    generator=torch.Generator().manual_seed(SEED),
)
print(
    f"Training tiles: {positive_tile_count:,} supervised-positive, "
    f"{ordinary_empty_tile_count:,} ordinary empty, "
    f"{hard_negative_tile_count:,} hard negative; epoch sampler target: "
    f"{POSITIVE_TILE_FRACTION:.0%} positive / "
    f"{ORDINARY_EMPTY_TILE_FRACTION:.0%} ordinary empty / "
    f"{HARD_NEGATIVE_TILE_FRACTION:.0%} hard negative."
)

validation_hard_negative = np.asarray(
    prepared["validation"].with_format(None)["is_hard_negative"], dtype=bool
)
validation_building_counts = np.asarray(
    prepared["validation"].with_format(None)["supervised_building_count"], dtype=np.int64
)
if not validation_hard_negative.any() or np.any(
    validation_building_counts[validation_hard_negative]
):
    raise ValueError("Validation needs hard-negative tiles with empty supervised labels")
print(f"Validation includes {validation_hard_negative.sum():,} held-out hard negatives")

train_loader = DataLoader(
    train_dataset,
    batch_size=BATCH_SIZE,
    sampler=training_sampler,
    worker_init_fn=initialize_training_worker,
    num_workers=NUM_WORKERS,
    pin_memory=DEVICE.type == "cuda",
    persistent_workers=NUM_WORKERS > 0,
    prefetch_factor=2 if NUM_WORKERS > 0 else None,
)
validation_loader = DataLoader(
    validation_dataset,
    batch_size=BATCH_SIZE,
    shuffle=False,
    num_workers=NUM_WORKERS,
    pin_memory=DEVICE.type == "cuda",
    persistent_workers=NUM_WORKERS > 0,
    prefetch_factor=2 if NUM_WORKERS > 0 else None,
)

benchmark_started = time.perf_counter()
benchmark_records = 0
for batch_index, batch in enumerate(validation_loader):
    benchmark_records += len(batch["image"])
    if batch_index + 1 >= LOADER_BENCHMARK_BATCHES:
        break
benchmark_seconds = time.perf_counter() - benchmark_started
print(
    f"Validation loader preflight: {benchmark_records:,} records in "
    f"{benchmark_seconds:.2f}s ({benchmark_records / benchmark_seconds:.1f} records/s)."
)

# %% [markdown] id="highres-initialize-experiment"
# ## Initialize the experiment from the chosen weights
#
# A checkpoint branch does not reload ImageNet weights or restore the old
# optimizer/scheduler. `LEARNING_RATE` and `EPOCHS` apply to the new experiment.
# `USE_SCHEDULER = False` keeps the learning rate fixed for every epoch.
# The starting validation score is printed for comparison with the new epochs.
# Albumentations serializes the actual pipelines, including transform order,
# probabilities, parameters, target routing and library version, into checkpoints.
# Edit the pipeline cells freely and rerun them before initializing the experiment.
#

# %% id="highres-start-weights"
starting_checkpoint_path = None if START_CHECKPOINT is None else Path(START_CHECKPOINT).resolve()
starting_epoch = None
augmentation_config = {
    "spatial_transform": training_spatial_transform.to_dict(),
    "color_transform": training_color_transform.to_dict(),
    "tensor_transform": to_tensor.to_dict(),
    "label_margin_pixels": LABEL_MARGIN_PIXELS,
    "validation_input_pixels": TILE_PIXELS,
    "validation_halo_pixels": VALIDATION_HALO_PIXELS,
    "validation_loss_alignment": "presence-mse-common-valid-interior",
}
model = ResNet18UNet(base=MODEL_BASE_CHANNELS)
if starting_checkpoint_path is None:
    pretrained_encoder = resnet18(weights=ResNet18_Weights.IMAGENET1K_V1)
    for layer_name in ("conv1", "bn1", "layer1", "layer2", "layer3"):
        getattr(model, layer_name).load_state_dict(getattr(pretrained_encoder, layer_name).state_dict())
    del pretrained_encoder
else:
    starting_checkpoint = torch.load(starting_checkpoint_path, map_location="cpu", weights_only=False)
    if starting_checkpoint["model_config"]["architecture_version"] != 1:
        raise ValueError(
            "This model requires a baseline architecture version 1 checkpoint. "
            "Set START_CHECKPOINT = None to initialize the baseline from ImageNet."
        )
    model.load_state_dict(starting_checkpoint["model_state"])
    starting_epoch = starting_checkpoint["epoch"]
    del starting_checkpoint
model = model.to(DEVICE, memory_format=torch.channels_last)
optimizer = torch.optim.AdamW(model.parameters(), lr=LEARNING_RATE, weight_decay=1e-4)
scheduler = None
if USE_SCHEDULER:
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=EPOCHS, eta_min=MIN_LEARNING_RATE,
    )
scaler = torch.amp.GradScaler("cuda", enabled=DEVICE.type == "cuda")
RUN_ID = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ") + f"-seed{SEED}"
starting_validation = evaluate()
print(f"Starting weights: {starting_checkpoint_path or 'ImageNet encoder'}; source epoch: {starting_epoch}")
print(
    f"Starting validation loss={starting_validation['loss']:.4f}, "
    f"best swept aligned IoU={starting_validation['best_threshold_iou']:.4f}; "
    f"{EPOCHS} new epochs at lr={LEARNING_RATE:.2e}, "
    f"schedule={'cosine' if USE_SCHEDULER else 'fixed'}."
)


# %% [markdown]
# ## Visualize the boundary weights
#
# The per-pixel BCE weights for one validation tile with buildings: weight
# `BOUNDARY_PIXEL_WEIGHT` within two pixels of a footprint boundary, weight 1
# elsewhere, and weight 0 outside the valid mask (the loss multiplies by the
# mask after alignment). Weights depend only on labels, so this cell runs
# before training and needs no model weights. The loss applies the
# full 256×256 map for validation; training uses its translation-selected crop.
#
#

# %%
weight_view_records = prepared["validation"].with_format(None)

indexes = [
    index
    for index in range(len(weight_view_records))
    if weight_view_records["supervised_building_count"][index] > 5
]
weight_view_index = indexes[2]


weight_view_sample = validation_dataset[weight_view_index]
weight_view_image = weight_view_sample["image"].permute(1, 2, 0).numpy() / 255.0
weight_view_target = weight_view_sample["label_windows"][0].numpy()
weight_view_valid = weight_view_sample["valid_windows"][0].numpy()
weight_view_map = (
    boundary_pixel_weights(
        torch.as_tensor(weight_view_target[None, None], dtype=torch.float32),
        torch.as_tensor(weight_view_valid[None, None], dtype=torch.float32),
    )[0, 0].numpy()
    * weight_view_valid
)
print(
    f"Validation index {weight_view_index}: "
    f"{weight_view_valid.mean():.1%} valid pixels, "
    f"{(weight_view_map == BOUNDARY_PIXEL_WEIGHT).mean():.1%} at boundary weight, "
    f"{(weight_view_map == 0).mean():.1%} masked out."
)
figure, axes = plt.subplots(1, 3, figsize=(15, 5), constrained_layout=True)
axes[0].imshow(weight_view_image)
axes[0].set_title("RGB (full tile)")
axes[1].imshow(weight_view_target, cmap="Greens", vmin=0, vmax=1)
axes[1].set_title(f"Label window ({int(weight_view_target.sum()):,} px)")
weight_map_image = axes[2].imshow(weight_view_map, cmap="magma", vmin=0, vmax=BOUNDARY_PIXEL_WEIGHT)
axes[2].set_title("BCE weights (0 masked, 1 base, 3 boundary)")
figure.colorbar(weight_map_image, ax=axes[2], fraction=0.046)
for axis in axes:
    axis.axis("off")
plt.show()


# %% [markdown] id="81a68047"
# ## Train and select the checkpoint
#
# Every new epoch is evaluated on the fixed validation split and saved below
# a new run directory. The source checkpoint is preserved. Separate checkpoints track maximum swept-threshold IoU and
# minimum footprint validation loss. The configured criterion chooses the
# automatic checkpoint without deleting the
# alternatives.
#
# ### Boundary weighting and alignment at loss
#
# [Open Buildings §5.1](https://arxiv.org/abs/2107.12283) uses Gaussian-blurred
# instance edges for cross-entropy weighting. Here we use the requested simpler
# variant: weight 3 within a two-pixel square neighbourhood of a boundary in the
# binary building mask, weight 1 elsewhere. Both sides are weighted. Invalid
# pixels and tile padding do not count as background when finding boundaries.
# This binary-mask variant does not distinguish touching building instances.
# Set `USE_DICE_LOSS = False` to ablate the two Dice terms and train on
# boundary-weighted BCE alone; Dice metrics are still logged for comparison.
#
# Following [Open Buildings Temporal §6](https://arxiv.org/abs/2310.11622), a
# 7×7 exhaustive integer search selects the minimum presence-MSE translation for
# each training tile before computing the loss. This is a local best match to the current
# prediction, not an independent estimate of the true image registration. Ties
# prefer the smallest displacement. The default tolerance is ±3 **native image
# pixels**, so its ground distance depends on the dataset zoom.
#
# The training image and prediction are 240×240, with a 248×248 label window;
# validation predicts the full 256×256 image. Its overlap metrics search only
# interior predictions against the full labels, excluding the edge halo. The search
# selects a translated target of exactly the prediction size. The loss supervises
# **every valid output pixel, including all four image edges**; predictions are
# never cropped inside the loss. All candidates share the intersection of valid
# supervision across the search window. Footprint labels and boundary weights
# share the chosen translation, without padding, wrapping or resampling. The
# choice of translation is outside autograd; the selected BCE and Dice still
# train the presence head and encoder. Weighted BCE is normalized by the sum of
# valid pixel weights.
#
# Training loss uses the MSE-selected translation when `TRAIN_TRANSLATION_SEARCH`
# is enabled. Aligned validation overlap metrics always retain the search.
# Validation loss uses the same shifted labels and common interior support.
# IoU, precision, recall, threshold
# sweeps and viewer scores exclude the edge halo and use common valid support.
# Translations are selected before thresholding and held fixed across the sweep.
# Default checkpoint selection maximises swept aligned validation IoU; best-loss
# weights remain available. Unshifted IoU and the epoch empty/hard-negative
# diagnostics retain unshifted labels and exclude the configured edge halo. Set
# Set `TRAIN_TRANSLATION_SEARCH = False` to use centred labels for training;
# validation retains its MSE-selected translation. `BOUNDARY_PIXEL_WEIGHT = 1`
# disables boundary weighting. Validation predicts full tiles and aligns
# labels only for loss and metric calculation. `align_targets_by_mse` also returns the chosen source-window
# `(dy, dx)` offsets for inspection.
#

# %% id="6905ded9"
if not SAVE_EVERY_EPOCH:
    raise ValueError("Epoch review requires SAVE_EVERY_EPOCH=True.")
history = []
run_directory = Path(f"runs/hot_{DATASET_VARIANT}_resnet18_footprints") / RUN_ID
run_directory.mkdir(parents=True, exist_ok=False)
epoch_directory = run_directory / "epochs"
epoch_directory.mkdir()

selection_directions = {
    "validation_best_threshold_iou": "max",
    "validation_loss": "min",
}
if CHECKPOINT_SELECTION not in selection_directions:
    raise ValueError(f"Unknown CHECKPOINT_SELECTION: {CHECKPOINT_SELECTION}")
best_values = {
    "validation_best_threshold_iou": -float("inf"),
    "validation_loss": float("inf"),
}
best_epochs = {key: None for key in best_values}

for epoch in range(1, EPOCHS + 1):
    if DEVICE.type == "cuda":
        torch.cuda.synchronize()
    epoch_started = time.perf_counter()
    model.train()
    loss_sum = torch.zeros((), device=DEVICE)
    batch_count = records_seen = 0
    for batch in train_loader:
        image = batch["image"].to(DEVICE, dtype=torch.float32, non_blocking=True).div_(255)
        image = image.contiguous(memory_format=torch.channels_last)
        target = batch["label_windows"].to(DEVICE, dtype=torch.float32, non_blocking=True)
        valid = batch["valid_windows"].to(DEVICE, dtype=torch.float32, non_blocking=True)
        records_seen += len(image)
        optimizer.zero_grad(set_to_none=True)
        with torch.autocast(device_type=DEVICE.type, enabled=DEVICE.type == "cuda"):
            loss = masked_loss(
                model(image), target, valid, search_translation=TRAIN_TRANSLATION_SEARCH,
            )
        scaler.scale(loss).backward()
        scaler.step(optimizer)
        scaler.update()
        loss_sum.add_(loss.detach())
        batch_count += 1
    if DEVICE.type == "cuda":
        torch.cuda.synchronize()
    training_seconds = time.perf_counter() - epoch_started
    validation_metrics = evaluate()
    epoch_seconds = time.perf_counter() - epoch_started
    row = {
        "epoch": epoch,
        "learning_rate": optimizer.param_groups[0]["lr"],
        "loss": (loss_sum / batch_count).item(),
        "iou": validation_metrics["iou"],
        **{f"validation_{key}": value for key, value in validation_metrics.items()},
        "training_seconds": training_seconds,
        "epoch_seconds": epoch_seconds,
        "batches_per_second": batch_count / training_seconds,
        "records_per_second": records_seen / training_seconds,
    }
    history.append(row)
    if scheduler is not None:
        scheduler.step()
    model_state = {name: value.detach().cpu().clone() for name, value in model.state_dict().items()}
    metric_values = {
        "validation_best_threshold_iou": validation_metrics["best_threshold_iou"],
        "validation_loss": validation_metrics["loss"],
    }
    improved_metrics = []
    for metric, value in metric_values.items():
        improved = (
            value > best_values[metric]
            if selection_directions[metric] == "max"
            else value < best_values[metric]
        )
        if improved:
            best_values[metric] = value
            best_epochs[metric] = epoch
            improved_metrics.append(metric)

    payload = {
        "model_state": model_state,
        "model_config": {
            "architecture": "ssd-rs-resnet18-footprint-unet",
            "architecture_version": 1,
            "base": MODEL_BASE_CHANNELS,
            "encoder_output_stride": 8,
        },
        "loss_config": {
            "training_translation_search": TRAIN_TRANSLATION_SEARCH,
            "max_translation_pixels": MAX_TRANSLATION_PIXELS,
            "alignment_score": "presence-mse-common-valid-label-window",
            "boundary_radius_pixels": BOUNDARY_RADIUS_PIXELS,
            "boundary_pixel_weight": BOUNDARY_PIXEL_WEIGHT,
            "use_dice_loss": USE_DICE_LOSS,
        },
        "epoch": epoch,
        "augmentation_config": augmentation_config,
        "validation": validation_metrics,
        "best_iou_threshold": validation_metrics["best_iou_threshold"],
        "run_id": RUN_ID,
        "starting_checkpoint": str(starting_checkpoint_path) if starting_checkpoint_path else None,
        "starting_epoch": starting_epoch,
        "starting_validation": starting_validation,
        "training_config": {
            "epochs": EPOCHS,
            "learning_rate": LEARNING_RATE,
            "learning_rate_schedule": "cosine" if USE_SCHEDULER else "fixed",
            "minimum_learning_rate": MIN_LEARNING_RATE if USE_SCHEDULER else None,
            "positive_tile_fraction": POSITIVE_TILE_FRACTION,
            "hard_negative_tile_fraction": HARD_NEGATIVE_TILE_FRACTION,
            "ordinary_empty_tile_fraction": ORDINARY_EMPTY_TILE_FRACTION,
        },
    }
    if SAVE_EVERY_EPOCH:
        torch.save(payload, epoch_directory / f"epoch_{epoch:03d}.pt")
    if scheduler is not None:
        payload["scheduler_state"] = scheduler.state_dict()
    torch.save(
        {
            **payload,
            "optimizer_state": optimizer.state_dict(),
            "scaler_state": scaler.state_dict(),
        },
        run_directory / "last_checkpoint.pt",
    )
    for metric in improved_metrics:
        torch.save(payload, run_directory / f"best_{metric}_checkpoint.pt")

    print(
        f"epoch {epoch:02d}: lr={row['learning_rate']:.2e}, "
        f"loss={row['loss']:.4f}, val loss={validation_metrics['loss']:.4f}, "
        f"aligned IoU={validation_metrics['iou']:.4f}, "
        f"unshifted IoU={validation_metrics['unshifted_iou']:.4f}, best swept aligned IoU="
        f"{validation_metrics['best_threshold_iou']:.4f} "
        f"@ {validation_metrics['best_iou_threshold']:.2f}, "
        f"precision={validation_metrics['precision']:.4f}, "
        f"recall={validation_metrics['recall']:.4f}, "
        f"ordinary-empty FP tiles={validation_metrics['ordinary_empty_false_positive_rate']:.2%}, "
        f"ordinary-empty FP pixels={validation_metrics['ordinary_empty_predicted_pixel_rate']:.4%}, "
        f"hard-negative FP tiles={validation_metrics['hard_negative_false_positive_rate']:.2%}, "
        f"hard-negative FP pixels={validation_metrics['hard_negative_predicted_pixel_rate']:.4%} "
        f"(FP threshold={THRESHOLD:.2f}), "
        f"{row['records_per_second']:.1f} records/s, epoch={epoch_seconds:.1f}s"
        + (f" — improved {', '.join(improved_metrics)}" if improved_metrics else "")
    )

automatic_selected_epoch = best_epochs[CHECKPOINT_SELECTION]
if automatic_selected_epoch is None:
    raise RuntimeError("Training completed without selecting a checkpoint.")
automatic_checkpoint_path = epoch_directory / f"epoch_{automatic_selected_epoch:03d}.pt"
automatic_checkpoint = torch.load(automatic_checkpoint_path, map_location="cpu", weights_only=False)
model.load_state_dict(automatic_checkpoint["model_state"])
model.to(DEVICE, memory_format=torch.channels_last)
model.eval()
checkpoint_path = run_directory / "best_checkpoint.pt"
torch.save(
    {
        **automatic_checkpoint,
        "selection_metric": CHECKPOINT_SELECTION,
        "iou_alignment": "per-tile minimum MSE with common valid support",
        "best_epochs": best_epochs,
        "best_values": best_values,
    },
    checkpoint_path,
)
for row in history:
    row["is_automatic_selection"] = row["epoch"] == automatic_selected_epoch
print(
    f"Automatic selection: epoch {automatic_selected_epoch} by {CHECKPOINT_SELECTION}; "
    f"saved {checkpoint_path}"
)
print(f"Available specialist checkpoints: {best_epochs}")
print(
    f"Best new swept aligned IoU={best_values['validation_best_threshold_iou']:.4f} "
    f"versus starting IoU={starting_validation['best_threshold_iou']:.4f}."
)


# %% [markdown]
# ## Training curves
#
# Review footprint loss, presence metrics, and false positives on ordinary
# empty tiles and held-out hard negatives after each epoch.

# %%
epochs = np.asarray([row["epoch"] for row in history])
epoch_losses = np.asarray([row["loss"] for row in history])
validation_losses = np.asarray([row["validation_loss"] for row in history])
validation_ious = np.asarray([row["iou"] for row in history])
validation_precisions = np.asarray([row["validation_precision"] for row in history])
validation_recalls = np.asarray([row["validation_recall"] for row in history])
ordinary_empty_false_positive_rates = np.asarray(
    [row["validation_ordinary_empty_false_positive_rate"] for row in history]
)
hard_negative_false_positive_rates = np.asarray(
    [row["validation_hard_negative_false_positive_rate"] for row in history]
)

figure, axes = plt.subplots(1, 3, figsize=(18, 5))
axes[0].plot(epochs, epoch_losses, marker="o", label="training")
axes[0].plot(epochs, validation_losses, marker="o", label="validation")
axes[0].set_title("Footprint loss")
axes[0].legend()
axes[1].plot(epochs, validation_ious, marker="o", label="aligned IoU")
axes[1].plot(epochs, validation_precisions, marker="o", label="precision")
axes[1].plot(epochs, validation_recalls, marker="o", label="recall")
axes[1].plot(
    epochs, [row["validation_unshifted_iou"] for row in history], marker="o", label="unshifted IoU"
)
axes[1].set_title("Aligned presence metrics at fixed threshold")
axes[1].legend()
axes[2].plot(epochs, 100 * ordinary_empty_false_positive_rates, marker="o", label="ordinary empty")
axes[2].plot(epochs, 100 * hard_negative_false_positive_rates, marker="o", label="hard negative")
axes[2].set_title("Empty-tile false positives")
axes[2].set_ylabel("Percent")
for axis in axes.flat:
    axis.set_xlabel("Epoch")
    axis.set_xticks(epochs)
    axis.grid(alpha=0.25)
figure.tight_layout()
plt.show()


# %% [markdown] id="highres-training-progression-description"
# ### Training progression
#
# Shared epoch axis: train/validation loss, aligned validation IoU at 0.5
# and at each epoch's best swept threshold,
# and mean predicted-positive pixels per ordinary empty or hard empty validation
# tile at 0.5. A dotted line marks the selected epoch. The bottom axis is
# logarithmic; zero means are omitted. Means include tiles with zero predictions.
# Convert the recorded
# pixel rates using each group's valid pixels per tile; this needs only masks,
# not another model prediction pass. Keep the validation split and metric halo
# the same as during training. Losses use the respective training and validation
# sampling, crops and alignment settings, so their levels are not directly
# comparable. The figure is saved as a 300 dpi PNG in the run directory.

# %% id="highres-training-progression"
if THRESHOLD != 0.5:
    raise ValueError("This figure requires epoch metrics recorded at THRESHOLD=0.5.")

# Epoch empty-tile diagnostics use unshifted labels and the metric halo.
empty_group_tiles = {"ordinary empty": 0, "hard empty": 0}
empty_group_valid_pixels = {"ordinary empty": 0, "hard empty": 0}
validation_mask_records = prepared["validation"].select_columns(
    ["labels", "valid_masks", "is_hard_negative"]
).with_format(None)
for record in validation_mask_records:
    valid = validation_metric_valid(
        torch.from_numpy(np.array(record["valid_masks"], dtype=np.float32, copy=True))[None, None]
    )[0, 0].numpy()
    if (np.asarray(record["labels"]) * valid).sum() > 0:
        continue
    group = "hard empty" if record["is_hard_negative"] else "ordinary empty"
    empty_group_tiles[group] += 1
    empty_group_valid_pixels[group] += float(valid.sum())

progression = pd.DataFrame(history)
figure, axes = plt.subplots(3, 1, figsize=(8, 10), sharex=True, constrained_layout=True)
axes[0].plot(progression["epoch"], progression["loss"], label="Train", color="tab:blue")
axes[0].plot(progression["epoch"], progression["validation_loss"], label="Validation", color="tab:orange")
axes[0].set(title="Training and validation loss", ylabel="Loss")
axes[0].legend()
axes[1].plot(progression["epoch"], progression["validation_iou"], color="tab:blue", label="Fixed threshold 0.5")
axes[1].plot(progression["epoch"], progression["validation_best_threshold_iou"], color="tab:orange", label="Best swept threshold")
axes[1].set(title="Aligned validation IoU", ylabel="IoU", ylim=(0.40, 0.65))
axes[1].legend()
for group, rate_column, color in (
    ("ordinary empty", "validation_ordinary_empty_predicted_pixel_rate", "tab:blue"),
    ("hard empty", "validation_hard_negative_predicted_pixel_rate", "tab:orange"),
):
    mean_valid_pixels = (
        empty_group_valid_pixels[group] / empty_group_tiles[group]
        if empty_group_tiles[group] else np.nan
    )
    axes[2].plot(
        progression["epoch"], progression[rate_column] * mean_valid_pixels,
        label=group.title() + " tiles", color=color,
    )
axes[2].set(
    title="Predicted-positive pixels on empty validation tiles at threshold 0.5",
    ylabel="Mean positive pixels per tile", xlabel="Epoch",
)
axes[2].set_yscale("log", nonpositive="mask")
axes[2].legend()
axes[2].set_xlim(left=0)
axes[2].set_xticks(np.arange(0, progression["epoch"].max() + 1, 10))
selected_epoch = review_epoch if "review_epoch" in globals() else automatic_selected_epoch
for axis in axes:
    axis.axvline(selected_epoch, color="grey", linestyle=":", linewidth=1.5)
    axis.grid(alpha=0.25)
axes[0].legend()
figure.savefig(run_directory / "training_progression.png", dpi=300)
plt.show()


# %% [markdown]
# ## Choose the checkpoint to review and publish
#
# Automatic selection defaults to maximum swept aligned validation IoU. Set
# `REVIEW_EPOCH_OVERRIDE` to any saved epoch, rerun this cell, then rerun every
# cell below it to inspect and publish that exact checkpoint without retraining.
# The summary also exposes the separate IoU- and loss-selected epochs.
# Reports, viewer, test evaluation and export use this checkpoint's
# validation-selected threshold. Training curves keep their fixed threshold.
# To branch from this selection, set `START_CHECKPOINT = review_checkpoint_path`
# in Experiment settings, change training parameters, then rerun from that cell
# through training. The new experiment leaves this checkpoint file intact.
#

# %%
REVIEW_EPOCH_OVERRIDE = None

checkpoint_summary = pd.DataFrame(
    [
        {
            "criterion": metric,
            "epoch": best_epochs[metric],
            "value": best_values[metric],
            "automatic": metric == CHECKPOINT_SELECTION,
        }
        for metric in best_epochs
    ]
)
display(checkpoint_summary)

review_epoch = (
    automatic_selected_epoch if REVIEW_EPOCH_OVERRIDE is None else int(REVIEW_EPOCH_OVERRIDE)
)
if not 1 <= review_epoch <= EPOCHS:
    raise ValueError(f"REVIEW_EPOCH_OVERRIDE must be between 1 and {EPOCHS}.")
review_checkpoint_path = epoch_directory / f"epoch_{review_epoch:03d}.pt"
if not review_checkpoint_path.exists():
    raise FileNotFoundError(review_checkpoint_path)
review_checkpoint = torch.load(review_checkpoint_path, map_location="cpu", weights_only=False)
model.load_state_dict(review_checkpoint["model_state"])
model.to(DEVICE, memory_format=torch.channels_last)
model.eval()
review_metrics = review_checkpoint["validation"]
REVIEW_THRESHOLD = float(review_metrics["best_iou_threshold"])
print(
    f"Reviewing epoch {review_epoch}: aligned IoU={review_metrics['iou']:.4f}, "
    f"validation loss={review_metrics['loss']:.4f}; "
    f"review threshold={REVIEW_THRESHOLD:.2f} (selected on validation)."
)


# %% [markdown]
# ## Validation threshold sweep
#
# Sweep the hard-decision threshold over the complete validation split. Selection
# should balance overlap, sparse-target recall, and false positives on all empty
# tiles and the held-out hard negatives. Connected components use 8-connectivity.
# This cell does not alter `REVIEW_THRESHOLD` or the saved checkpoint.

# %%
SPARSE_MAX_LABEL_PIXELS = 128
COMPONENT_CONNECTIVITY = np.ones((3, 3), dtype=np.uint8)


def threshold_ratio(numerator, denominator):
    return numerator / denominator if denominator else np.nan


@torch.inference_mode()
def sweep_validation_thresholds():
    statistics = [
        {
            "intersection": 0,
            "union": 0,
            "predicted_pixels": 0,
            "target_pixels": 0,
            "positive_intersection": 0,
            "positive_union": 0,
            "sparse_intersection": 0,
            "sparse_target_pixels": 0,
            "sparse_tiles": 0,
            "sparse_zero_iou_tiles": 0,
            "resolved_intersection": 0,
            "resolved_target_pixels": 0,
            "empty_tiles": 0,
            "empty_tiles_with_predictions": 0,
            "empty_predicted_pixels": 0,
            "empty_valid_pixels": 0,
            "empty_component_sizes": [],
            "hard_negative_tiles": 0,
            "hard_negative_tiles_with_predictions": 0,
            "hard_negative_predicted_pixels": 0,
            "hard_negative_valid_pixels": 0,
            "hard_negative_component_count": 0,
        }
        for _ in THRESHOLD_SWEEP
    ]

    model.eval()
    validation_offset = 0
    for batch in validation_loader:
        image = (
            batch["image"].to(
                DEVICE,
                dtype=torch.float32,
                non_blocking=True,
                memory_format=torch.channels_last,
            )
            / 255.0
        )
        with torch.autocast(device_type=DEVICE.type, enabled=DEVICE.type == "cuda"):
            raw_output = model(image)
            probability = model_predictions(raw_output)["building_presence"]
        target, valid, _, _ = aligned_batch_targets(raw_output, batch)
        target = target * valid

        reduce_dimensions = (1, 2, 3)
        target_pixels_per_tile = target.sum(dim=reduce_dimensions)
        positive_tile = target_pixels_per_tile > 0
        sparse_tile = positive_tile & (target_pixels_per_tile <= SPARSE_MAX_LABEL_PIXELS)
        resolved_tile = target_pixels_per_tile > SPARSE_MAX_LABEL_PIXELS
        empty_tile = ~positive_tile
        hard_negative_tile = torch.as_tensor(
            validation_hard_negative[validation_offset : validation_offset + len(image)],
            device=DEVICE,
        )
        validation_offset += len(image)

        empty_probability = (probability[empty_tile] * valid[empty_tile]).float().cpu().numpy()
        empty_is_hard_negative = hard_negative_tile[empty_tile].cpu().numpy()
        for threshold_index, threshold in enumerate(THRESHOLD_SWEEP):
            prediction = (probability >= float(threshold)).float() * valid
            intersection_per_tile = (prediction * target).sum(dim=reduce_dimensions)
            union_per_tile = ((prediction + target) > 0).sum(dim=reduce_dimensions)
            predicted_pixels_per_tile = prediction.sum(dim=reduce_dimensions)

            group = statistics[threshold_index]
            group["intersection"] += float(intersection_per_tile.sum())
            group["union"] += float(union_per_tile.sum())
            group["predicted_pixels"] += float(predicted_pixels_per_tile.sum())
            group["target_pixels"] += float(target_pixels_per_tile.sum())
            group["positive_intersection"] += float(intersection_per_tile[positive_tile].sum())
            group["positive_union"] += float(union_per_tile[positive_tile].sum())
            group["sparse_intersection"] += float(intersection_per_tile[sparse_tile].sum())
            group["sparse_target_pixels"] += float(target_pixels_per_tile[sparse_tile].sum())
            group["sparse_tiles"] += int(sparse_tile.sum())
            group["sparse_zero_iou_tiles"] += int(
                (sparse_tile & (intersection_per_tile == 0)).sum()
            )
            group["resolved_intersection"] += float(intersection_per_tile[resolved_tile].sum())
            group["resolved_target_pixels"] += float(target_pixels_per_tile[resolved_tile].sum())
            group["empty_tiles"] += int(empty_tile.sum())
            group["empty_tiles_with_predictions"] += int(
                (empty_tile & (predicted_pixels_per_tile > 0)).sum()
            )
            group["empty_predicted_pixels"] += float(predicted_pixels_per_tile[empty_tile].sum())
            group["empty_valid_pixels"] += float(valid[empty_tile].sum())
            group["hard_negative_tiles"] += int(hard_negative_tile.sum())
            group["hard_negative_tiles_with_predictions"] += int(
                (hard_negative_tile & (predicted_pixels_per_tile > 0)).sum()
            )
            group["hard_negative_predicted_pixels"] += float(
                predicted_pixels_per_tile[hard_negative_tile].sum()
            )
            group["hard_negative_valid_pixels"] += float(valid[hard_negative_tile].sum())

            empty_prediction = empty_probability[:, 0] >= float(threshold)
            for tile_prediction, is_hard_negative in zip(empty_prediction, empty_is_hard_negative):
                component_labels, component_count = ndimage.label(
                    tile_prediction, structure=COMPONENT_CONNECTIVITY
                )
                if component_count:
                    component_sizes = np.bincount(component_labels.ravel())[1:]
                    group["empty_component_sizes"].extend(component_sizes.tolist())
                    if is_hard_negative:
                        group["hard_negative_component_count"] += component_count

    if validation_offset != len(validation_hard_negative):
        raise RuntimeError("Validation loader order/count does not match hard-negative metadata")

    rows = []
    for threshold, group in zip(THRESHOLD_SWEEP, statistics):
        component_sizes = np.asarray(group["empty_component_sizes"], dtype=np.int64)
        rows.append(
            {
                "threshold": float(threshold),
                "global IoU": threshold_ratio(group["intersection"], group["union"]),  # Aligned.
                "positive IoU": threshold_ratio(
                    group["positive_intersection"], group["positive_union"]
                ),
                "precision": threshold_ratio(group["intersection"], group["predicted_pixels"]),
                "recall": threshold_ratio(group["intersection"], group["target_pixels"]),
                "sparse recall": threshold_ratio(
                    group["sparse_intersection"], group["sparse_target_pixels"]
                ),
                "sparse zero-IoU tiles": threshold_ratio(
                    group["sparse_zero_iou_tiles"], group["sparse_tiles"]
                ),
                "resolved recall": threshold_ratio(
                    group["resolved_intersection"], group["resolved_target_pixels"]
                ),
                "empty tiles with predictions": threshold_ratio(
                    group["empty_tiles_with_predictions"], group["empty_tiles"]
                ),
                "empty predicted-pixel rate": threshold_ratio(
                    group["empty_predicted_pixels"], group["empty_valid_pixels"]
                ),
                "ordinary-empty mean predicted pixels/tile": threshold_ratio(
                    group["empty_predicted_pixels"] - group["hard_negative_predicted_pixels"],
                    group["empty_tiles"] - group["hard_negative_tiles"],
                ),
                "hard-negative mean predicted pixels/tile": threshold_ratio(
                    group["hard_negative_predicted_pixels"], group["hard_negative_tiles"]
                ),
                "empty FP components/tile": threshold_ratio(
                    len(component_sizes), group["empty_tiles"]
                ),
                "ordinary-empty tiles with predictions": threshold_ratio(
                    group["empty_tiles_with_predictions"]
                    - group["hard_negative_tiles_with_predictions"],
                    group["empty_tiles"] - group["hard_negative_tiles"],
                ),
                "ordinary-empty predicted-pixel rate": threshold_ratio(
                    group["empty_predicted_pixels"] - group["hard_negative_predicted_pixels"],
                    group["empty_valid_pixels"] - group["hard_negative_valid_pixels"],
                ),
                "ordinary-empty FP components/tile": threshold_ratio(
                    len(component_sizes) - group["hard_negative_component_count"],
                    group["empty_tiles"] - group["hard_negative_tiles"],
                ),
                "hard-negative tiles with predictions": threshold_ratio(
                    group["hard_negative_tiles_with_predictions"], group["hard_negative_tiles"]
                ),
                "hard-negative predicted-pixel rate": threshold_ratio(
                    group["hard_negative_predicted_pixels"], group["hard_negative_valid_pixels"]
                ),
                "hard-negative FP components/tile": threshold_ratio(
                    group["hard_negative_component_count"], group["hard_negative_tiles"]
                ),
                "median empty FP component px": (
                    float(np.median(component_sizes)) if len(component_sizes) else 0.0
                ),
                "p90 empty FP component px": (
                    float(np.quantile(component_sizes, 0.9)) if len(component_sizes) else 0.0
                ),
            }
        )
    return pd.DataFrame(rows)


threshold_sweep_report = sweep_validation_thresholds()
best_threshold_row = threshold_sweep_report.loc[threshold_sweep_report["global IoU"].idxmax()]
display(threshold_sweep_report.round(4))
print(
    f"Best global-IoU threshold: {best_threshold_row['threshold']:.2f}; "
    f"IoU={best_threshold_row['global IoU']:.4f}, "
    f"precision={best_threshold_row['precision']:.4f}, "
    f"recall={best_threshold_row['recall']:.4f}."
)

# %% [markdown] id="highres-threshold-summary-description"
# ### Threshold summary
#
# Three panels share the decision-threshold axis: aligned global IoU, pixel
# precision/recall, and mean predicted-positive pixels per ordinary empty or
# hard-negative tile. These two empty groups are disjoint. Means include every
# tile in each group, including tiles with zero predicted-positive pixels.
# Rerun the validation threshold sweep once to populate the per-tile means.

# %% id="highres-threshold-summary"
figure, axes = plt.subplots(3, 1, figsize=(8, 10), sharex=True, constrained_layout=True)
thresholds = threshold_sweep_report["threshold"]
axes[0].plot(thresholds, threshold_sweep_report["global IoU"], marker="o", color="tab:blue")
axes[0].set(title="Validation IoU", ylabel="IoU", ylim=(0, 1))
for metric, color in (("precision", "tab:blue"), ("recall", "tab:orange")):
    axes[1].plot(thresholds, threshold_sweep_report[metric], marker="o", color=color, label=metric.title())
axes[1].set(title="Validation precision and recall", ylabel="Fraction", ylim=(0, 1))
axes[1].legend()
for column, label, color in (
    ("ordinary-empty mean predicted pixels/tile", "Ordinary empty tiles", "tab:blue"),
    ("hard-negative mean predicted pixels/tile", "Hard empty tiles", "tab:orange"),
):
    axes[2].plot(thresholds, threshold_sweep_report[column], marker="o", color=color, label=label)
axes[2].set(title="Predicted-positive pixels on empty tiles", ylabel="Mean positive pixels per tile", xlabel="Threshold")
axes[2].set_ylim(bottom=0)
axes[2].ticklabel_format(axis="y", style="plain", useOffset=False)
axes[2].legend()
for axis in axes:
    axis.axvline(REVIEW_THRESHOLD, color="grey", linestyle="--", linewidth=1)
    axis.grid(alpha=0.25)
axes[2].set_xticks(np.arange(0.1, 1.0, 0.1))
figure.savefig(run_directory / "threshold_sweep_summary.png", dpi=300)
plt.show()


# %% [markdown]
# ### Separate threshold-sweep figures
#
# Rerun these plotting cells using `threshold_sweep_report` without rerunning
# validation. Each figure is saved as a 300 dpi PNG in the run directory.
# Global IoU is pooled intersection / pooled union across all validation tiles;
# false-positive pixels on empty tiles increase its denominator.
#
# **Sparse tiles** have 1–128 labelled pixels (see `SPARSE_MAX_LABEL_PIXELS`)
# within aligned, valid evaluation support. **Sparse recall** is the fraction
# of those tiles' pooled labelled pixels predicted as building. **Sparse
# zero-IoU** is the percentage of sparse tiles with no predicted pixel overlapping
# a labelled pixel; it also counts tiles whose predictions miss the buildings.
#
# **Empty tiles with predictions** is the percentage of empty tiles containing
# at least one predicted building pixel in valid evaluation support. **Empty
# false-positive components** are 8-connected clusters of those pixels (diagonal
# neighbours connect), with no minimum-size filter. Components per empty tile
# averages over all empty tiles, including tiles with no predictions; median
# component size pools all components across empty tiles, in pixels. When there
# are no components, the report records the median as zero. These are pixel
# clusters, not counts of distinct buildings.

# %%
figure, axis = plt.subplots(figsize=(6.5, 4.5), constrained_layout=True)
axis.plot(threshold_sweep_report["threshold"], threshold_sweep_report["global IoU"], marker="o")
axis.set(title="IoU threshold sweep", xlabel="Threshold", ylabel="IoU")
axis.grid(alpha=0.25)
figure.savefig(run_directory / "threshold_sweep_iou.png", dpi=300)
plt.show()

# %%
figure, axis = plt.subplots(figsize=(6.5, 4.5), constrained_layout=True)
for metric in ("precision", "recall",):# "sparse recall"):
    axis.plot(threshold_sweep_report["threshold"], threshold_sweep_report[metric], marker="o", label=metric)
axis.set(title="Precision and recall", xlabel="Threshold", ylabel="Fraction")
axis.legend()
axis.grid(alpha=0.25)
figure.savefig(run_directory / "threshold_sweep_precision_recall.png", dpi=300)
plt.show()

# %%
figure, axis = plt.subplots(figsize=(6.5, 4.5), constrained_layout=True)
axis.plot(
    threshold_sweep_report["threshold"], 100 * threshold_sweep_report["sparse zero-IoU tiles"],
    marker="o", label="sparse tiles with no label overlap",
)
axis.plot(
    threshold_sweep_report["threshold"], 100 * threshold_sweep_report["empty tiles with predictions"],
    marker="o", label="empty tiles with predictions",
)
axis.set(title="Tile-level failure rates", xlabel="Threshold", ylabel="Percent")
axis.legend()
axis.grid(alpha=0.25)
figure.savefig(run_directory / "threshold_sweep_failure_rates.png", dpi=300)
plt.show()

# %%
figure, axis = plt.subplots(figsize=(6.5, 4.5), constrained_layout=True)
component_line = axis.plot(
    threshold_sweep_report["threshold"], threshold_sweep_report["empty FP components/tile"],
    marker="o", color="tab:blue", label="components / empty tile",
)
size_axis = axis.twinx()
size_line = size_axis.plot(
    threshold_sweep_report["threshold"], threshold_sweep_report["median empty FP component px"],
    marker="o", color="tab:orange", label="median component size",
)
axis.set(title="Empty-tile false-positive components", xlabel="Threshold", ylabel="Components per empty tile")
size_axis.set_ylabel("Median component size (pixels)")
axis.set_ylim(bottom=0)
size_axis.set_ylim(bottom=0)
axis.tick_params(axis="y", colors="tab:blue")
size_axis.tick_params(axis="y", colors="tab:orange")
lines = component_line + size_line
axis.legend(lines, [line.get_label() for line in lines])
axis.grid(alpha=0.25)
figure.savefig(run_directory / "threshold_sweep_empty_components.png", dpi=300)
plt.show()

# %% [markdown]
# ## Validation translation statistics
#
# Distribution of the metric's chosen per-tile translation (dy, dx) across
# validation tiles with label pixels under the current model weights. Tiles
# whose alignment window has no label pixels are excluded: every candidate is
# then identical background, so the search always returns (0, 0) by tie-break
# and those tiles carry no translation signal. A second report covers only
# matched tiles with aligned IoU at the configured threshold above
# `translation_match_iou`. Offsets index the source label window, as in
# `align_targets_by_mse`; the equivalent label movement is (-dy, -dx). Mean,
# median and RMS describe each distribution; RMS stays informative when most
# offsets are zero. This is a local best match to the current prediction, not
# an independent estimate of image registration. Rerun this cell after
# reviewing a different epoch.
# Heatmap colours use a logarithmic count scale; zero-count cells are grey.
#
#
#
#

# %%
from matplotlib.colors import LogNorm


@torch.inference_mode()
def validation_translation_offsets():
    offsets = []
    window_target_pixels = []
    unshifted_ious = []
    aligned_ious = []
    model.eval()
    for batch in validation_loader:
        image = (
            batch["image"].to(
                DEVICE,
                dtype=torch.float32,
                non_blocking=True,
                memory_format=torch.channels_last,
            )
            / 255.0
        )
        target = batch["label_windows"].to(DEVICE, dtype=torch.float32, non_blocking=True)
        valid = batch["valid_windows"].to(DEVICE, dtype=torch.float32, non_blocking=True)
        centre_target = batch["labels"].to(DEVICE, dtype=torch.float32, non_blocking=True)
        centre_valid = validation_metric_valid(
            batch["valid_masks"].to(DEVICE, dtype=torch.float32, non_blocking=True)
        )
        with torch.autocast(device_type=DEVICE.type, enabled=DEVICE.type == "cuda"):
            raw_output = model(image)
            probability = model_predictions(raw_output)["building_presence"]
        aligned_target, aligned_valid, _, selected = aligned_batch_targets(
            raw_output.float(), batch
        )
        aligned_prediction = (probability >= REVIEW_THRESHOLD).float() * aligned_valid
        aligned_target = aligned_target * aligned_valid
        aligned_intersection = (aligned_prediction * aligned_target).sum(dim=(1, 2, 3))
        aligned_union = ((aligned_prediction + aligned_target) > 0).sum(dim=(1, 2, 3))
        aligned_ious.append((aligned_intersection / aligned_union.clamp_min(1)).cpu().numpy())
        offsets.append(selected.cpu().numpy())
        window_target_pixels.append(target.sum(dim=(1, 2, 3)).cpu().numpy())
        prediction = (probability >= REVIEW_THRESHOLD).float() * centre_valid
        masked_target = centre_target * centre_valid
        intersection = (prediction * masked_target).sum(dim=(1, 2, 3))
        union = ((prediction + masked_target) > 0).sum(dim=(1, 2, 3))
        unshifted_ious.append((intersection / union.clamp_min(1)).cpu().numpy())
    return (
        np.concatenate(offsets, axis=0).astype(np.int64),
        np.concatenate(window_target_pixels, axis=0),
        np.concatenate(aligned_ious, axis=0),
        np.concatenate(unshifted_ious, axis=0),
    )


translation_match_iou = 0.5

translation_offsets, translation_window_pixels, translation_ious, translation_unshifted_ious = (
    validation_translation_offsets()
)
translation_count = len(translation_offsets)
has_labels = translation_window_pixels > 0
print(
    f"Validation tiles: {translation_count:,} ({has_labels.sum():,} with label "
    "pixels in the alignment window); empty-window tiles always select (0, 0) "
    "and are excluded below."
)
labelled_offsets = translation_offsets[has_labels]
labelled_ious = translation_ious[has_labels]
if not len(labelled_offsets):
    raise ValueError("No validation tiles have label pixels in the alignment window.")
translation_subsets = {
    "labelled tiles": np.ones(len(labelled_offsets), dtype=bool),
    f"matched tiles (aligned IoU >= {translation_match_iou:.2f})": (
        labelled_ious >= translation_match_iou
    ),
}
for subset_name, subset in translation_subsets.items():
    subset_offsets = labelled_offsets[subset]
    print(f"{subset_name}: {len(subset_offsets):,} tiles")
    if not len(subset_offsets):
        continue
    absolute_dy = np.abs(subset_offsets[:, 0])
    absolute_dx = np.abs(subset_offsets[:, 1])
    zero_translation = (absolute_dy + absolute_dx) == 0
    print(
        f"  zero translation: {zero_translation.mean():.1%} "
        f"({zero_translation.sum():,} tiles); mean |dy|={absolute_dy.mean():.2f}px "
        f"(median {np.median(absolute_dy):.2f}px, RMS "
        f"{np.sqrt((subset_offsets[:, 0] ** 2).mean()):.2f}px), mean "
        f"|dx|={absolute_dx.mean():.2f}px (median {np.median(absolute_dx):.2f}px, "
        f"RMS {np.sqrt((subset_offsets[:, 1] ** 2).mean()):.2f}px)."
    )
    translation_grid = pd.DataFrame(
        0,
        index=pd.Index(range(-MAX_TRANSLATION_PIXELS, MAX_TRANSLATION_PIXELS + 1), name="dy"),
        columns=pd.Index(range(-MAX_TRANSLATION_PIXELS, MAX_TRANSLATION_PIXELS + 1), name="dx"),
    )
    for dy, dx in subset_offsets:
        translation_grid.loc[dy, dx] += 1
    display(translation_grid)

    figure, axis = plt.subplots(figsize=(5, 4.5), constrained_layout=True)
    translation_counts = translation_grid.to_numpy()
    heatmap = axis.matshow(
        np.ma.masked_equal(translation_counts, 0),
        norm=LogNorm(vmin=1, vmax=max(2, translation_counts.max())),
        cmap=plt.get_cmap("viridis").with_extremes(bad="lightgrey"),
    )
    axis.set_xticks(range(translation_grid.shape[1]), labels=translation_grid.columns)
    axis.set_yticks(range(translation_grid.shape[0]), labels=translation_grid.index)
    axis.set_xlabel("dx")
    axis.set_ylabel("dy")
    axis.set_title(f"Chosen validation translations ({subset_name})")
    figure.colorbar(heatmap, ax=axis, label="tiles (log scale; grey = 0)")
    plt.show()


# %% [markdown]
# ## Validation metrics by supervised building count
#
# All report IoUs, precision and recall use MSE-aligned labels and common valid support.
# The headline IoU, precision, and recall are pixel-aggregated (micro) metrics, so dense tiles contribute more pixels. This report also shows per-tile IoU, where every positive tile has equal weight. IoU is undefined for genuinely empty targets; empty tiles instead use false-positive diagnostics. Building-count strata describe supervised polygons in the source tile, before metric halo exclusion, to compare footprint quality in sparse and dense scenes.

# %%
VALIDATION_COUNT_STRATA = [
    ("empty", 0, 0),
    ("all positive", 1, None),
    ("1", 1, 1),
    ("2–4", 2, 4),
    ("5–9", 5, 9),
    ("10–19", 10, 19),
    ("20–49", 20, 49),
    ("50–99", 50, 99),
    ("100+", 100, None),
]


def safe_ratio(numerator, denominator):
    return numerator / denominator if denominator else np.nan


@torch.inference_mode()
def validation_metrics_by_building_count():
    supervised_building_counts = np.fromiter(
        prepared["validation"].with_format(None)["supervised_building_count"],
        dtype=np.int64,
        count=len(prepared["validation"]),
    )
    statistics = {
        name: {
            "tiles": 0,
            "intersection": 0,
            "union": 0,
            "predicted_pixels": 0,
            "target_pixels": 0,
            "valid_pixels": 0,
            "tiles_with_predictions": 0,
            "tile_ious": [],
        }
        for name, _, _ in VALIDATION_COUNT_STRATA
    }

    model.eval()
    offset = 0
    for batch in validation_loader:
        image = (
            batch["image"].to(
                DEVICE,
                dtype=torch.float32,
                non_blocking=True,
                memory_format=torch.channels_last,
            )
            / 255.0
        )
        with torch.autocast(device_type=DEVICE.type, enabled=DEVICE.type == "cuda"):
            raw_output = model(image)
            outputs = model_predictions(raw_output)
            probability = outputs["building_presence"]
        target, valid, _, _ = aligned_batch_targets(raw_output, batch)
        prediction = (probability >= REVIEW_THRESHOLD).float() * valid
        target = target * valid

        reduce_dimensions = (1, 2, 3)
        intersection = (prediction * target).sum(dim=reduce_dimensions).cpu().numpy()
        union = ((prediction + target) > 0).sum(dim=reduce_dimensions).cpu().numpy()
        predicted_pixels = prediction.sum(dim=reduce_dimensions).cpu().numpy()
        target_pixels = target.sum(dim=reduce_dimensions).cpu().numpy()
        valid_pixels = valid.sum(dim=reduce_dimensions).cpu().numpy()
        batch_counts = supervised_building_counts[offset : offset + image.shape[0]]
        offset += image.shape[0]

        for name, lower, upper in VALIDATION_COUNT_STRATA:
            selected = batch_counts >= lower
            if upper is not None:
                selected &= batch_counts <= upper
            if not selected.any():
                continue
            group = statistics[name]
            group["tiles"] += int(selected.sum())
            group["intersection"] += float(intersection[selected].sum())
            group["union"] += float(union[selected].sum())
            group["predicted_pixels"] += float(predicted_pixels[selected].sum())
            group["target_pixels"] += float(target_pixels[selected].sum())
            group["valid_pixels"] += float(valid_pixels[selected].sum())
            group["tiles_with_predictions"] += int((predicted_pixels[selected] > 0).sum())
            if lower > 0:
                group["tile_ious"].extend(
                    (intersection[selected] / np.maximum(union[selected], 1)).tolist()
                )

    if offset != len(supervised_building_counts):
        raise RuntimeError("Validation loader order/count does not match validation metadata.")

    rows = []
    for name, lower, _ in VALIDATION_COUNT_STRATA:
        group = statistics[name]
        tile_ious = np.asarray(group["tile_ious"], dtype=np.float64)
        is_empty = lower == 0
        rows.append(
            {
                "building stratum": name,
                "tiles": group["tiles"],
                "micro IoU": np.nan
                if is_empty
                else safe_ratio(group["intersection"], group["union"]),
                "mean tile IoU": np.nan
                if is_empty or not len(tile_ious)
                else float(tile_ious.mean()),
                "median tile IoU": np.nan
                if is_empty or not len(tile_ious)
                else float(np.median(tile_ious)),
                "zero-IoU tiles": np.nan
                if is_empty or not len(tile_ious)
                else float((tile_ious == 0).mean()),
                "precision": np.nan
                if is_empty
                else safe_ratio(group["intersection"], group["predicted_pixels"]),
                "recall": np.nan
                if is_empty
                else safe_ratio(group["intersection"], group["target_pixels"]),
                "empty tiles with predictions": (
                    safe_ratio(group["tiles_with_predictions"], group["tiles"])
                    if is_empty
                    else np.nan
                ),
                "empty predicted-pixel rate": (
                    safe_ratio(group["predicted_pixels"], group["valid_pixels"])
                    if is_empty
                    else np.nan
                ),
            }
        )
    return pd.DataFrame(rows)


validation_count_report = validation_metrics_by_building_count()
display(validation_count_report.round(4))

# %% [markdown]
# ## Validation metrics by supervised label area
#
# Building count alone does not distinguish a well-resolved roof from a one-pixel boundary sliver. This report groups tiles by the number of positive target pixels that remain inside the valid supervision mask. It uses the same micro, equal-tile, and empty-target diagnostics as the building-count report.

# %%
VALIDATION_LABEL_PIXEL_STRATA = [
    ("empty", 0, 0),
    ("all positive", 1, None),
    ("1–4", 1, 4),
    ("5–9", 5, 9),
    ("10–16", 10, 16),
    ("17–32", 17, 32),
    ("33–64", 33, 64),
    ("65–128", 65, 128),
    ("129+", 129, None),
]


@torch.inference_mode()
def validation_metrics_by_label_area():
    statistics = {
        name: {
            "tiles": 0,
            "intersection": 0,
            "union": 0,
            "predicted_pixels": 0,
            "target_pixels": 0,
            "valid_pixels": 0,
            "tiles_with_predictions": 0,
            "tile_ious": [],
        }
        for name, _, _ in VALIDATION_LABEL_PIXEL_STRATA
    }

    model.eval()
    for batch in validation_loader:
        image = (
            batch["image"].to(
                DEVICE,
                dtype=torch.float32,
                non_blocking=True,
                memory_format=torch.channels_last,
            )
            / 255.0
        )
        with torch.autocast(device_type=DEVICE.type, enabled=DEVICE.type == "cuda"):
            raw_output = model(image)
            probability = model_predictions(raw_output)["building_presence"]
        target, valid, _, _ = aligned_batch_targets(raw_output, batch)
        prediction = (probability >= REVIEW_THRESHOLD).float() * valid
        target = target * valid

        reduce_dimensions = (1, 2, 3)
        intersection = (prediction * target).sum(dim=reduce_dimensions).cpu().numpy()
        union = ((prediction + target) > 0).sum(dim=reduce_dimensions).cpu().numpy()
        predicted_pixels = prediction.sum(dim=reduce_dimensions).cpu().numpy()
        target_pixels = target.sum(dim=reduce_dimensions).cpu().numpy()
        valid_pixels = valid.sum(dim=reduce_dimensions).cpu().numpy()

        for name, lower, upper in VALIDATION_LABEL_PIXEL_STRATA:
            selected = target_pixels >= lower
            if upper is not None:
                selected &= target_pixels <= upper
            if not selected.any():
                continue
            group = statistics[name]
            group["tiles"] += int(selected.sum())
            group["intersection"] += float(intersection[selected].sum())
            group["union"] += float(union[selected].sum())
            group["predicted_pixels"] += float(predicted_pixels[selected].sum())
            group["target_pixels"] += float(target_pixels[selected].sum())
            group["valid_pixels"] += float(valid_pixels[selected].sum())
            group["tiles_with_predictions"] += int((predicted_pixels[selected] > 0).sum())
            if lower > 0:
                group["tile_ious"].extend(
                    (intersection[selected] / np.maximum(union[selected], 1)).tolist()
                )

    rows = []
    for name, lower, _ in VALIDATION_LABEL_PIXEL_STRATA:
        group = statistics[name]
        tile_ious = np.asarray(group["tile_ious"], dtype=np.float64)
        is_empty = lower == 0
        rows.append(
            {
                "label-pixel stratum": name,
                "tiles": group["tiles"],
                "micro IoU": np.nan
                if is_empty
                else safe_ratio(group["intersection"], group["union"]),
                "mean tile IoU": np.nan
                if is_empty or not len(tile_ious)
                else float(tile_ious.mean()),
                "median tile IoU": np.nan
                if is_empty or not len(tile_ious)
                else float(np.median(tile_ious)),
                "zero-IoU tiles": np.nan
                if is_empty or not len(tile_ious)
                else float((tile_ious == 0).mean()),
                "precision": np.nan
                if is_empty
                else safe_ratio(group["intersection"], group["predicted_pixels"]),
                "recall": np.nan
                if is_empty
                else safe_ratio(group["intersection"], group["target_pixels"]),
                "empty tiles with predictions": (
                    safe_ratio(group["tiles_with_predictions"], group["tiles"])
                    if is_empty
                    else np.nan
                ),
                "empty predicted-pixel rate": (
                    safe_ratio(group["predicted_pixels"], group["valid_pixels"])
                    if is_empty
                    else np.nan
                ),
            }
        )
    return pd.DataFrame(rows)


validation_label_area_report = validation_metrics_by_label_area()
display(validation_label_area_report.round(4))


# %% [markdown]
# ## Train and validation metrics by area
#
# Evaluate every train and validation tile with the same full-tile input.
# Exclude the edge halo only from metrics. Report each `source_id` by split and across both splits. Positive-tile
# overlap and empty-tile false positives remain separate; a missing category
# has NaN metrics.
#
#

# %%
area_datasets = {
    "train": prepared["train"].with_format(None),
    "validation": validation_dataset,
}
area_datasets["train"].set_transform(tensorize_validation_batch, columns=columns)
area_loaders = {
    "train": DataLoader(
        area_datasets["train"],
        batch_size=BATCH_SIZE,
        shuffle=False,
        num_workers=NUM_WORKERS,
        pin_memory=DEVICE.type == "cuda",
        persistent_workers=NUM_WORKERS > 0,
        prefetch_factor=2 if NUM_WORKERS > 0 else None,
    ),
    "validation": validation_loader,
}


@torch.inference_mode()
def metrics_by_split_and_area():
    statistics = {}
    for split_name in ("train", "validation"):
        source_ids = np.asarray(prepared[split_name].with_format(None)["source_id"], dtype=str)
        for area in set(source_ids):
            for report_split in (split_name, "all"):
                statistics.setdefault(
                    (report_split, area),
                    {
                        "tiles": 0,
                        "intersection": 0,
                        "union": 0,
                        "predicted_pixels": 0,
                        "target_pixels": 0,
                        "valid_pixels": 0,
                        "positive_tiles": 0,
                        "empty_tiles": 0,
                        "empty_tiles_with_predictions": 0,
                        "empty_predicted_pixels": 0,
                        "empty_valid_pixels": 0,
                        "tile_ious": [],
                    },
                )

    model.eval()
    for split_name, loader in area_loaders.items():
        source_ids = np.asarray(prepared[split_name].with_format(None)["source_id"], dtype=str)
        offset = 0
        for batch in loader:
            image = (
                batch["image"].to(
                    DEVICE,
                    dtype=torch.float32,
                    non_blocking=True,
                    memory_format=torch.channels_last,
                )
                / 255.0
            )
            with torch.autocast(device_type=DEVICE.type, enabled=DEVICE.type == "cuda"):
                raw_output = model(image)
                probability = model_predictions(raw_output)["building_presence"]
            target, valid, _, _ = aligned_batch_targets(raw_output, batch)
            prediction = (probability >= REVIEW_THRESHOLD).float() * valid
            target = target * valid

            reduce_dimensions = (1, 2, 3)
            intersection = (prediction * target).sum(dim=reduce_dimensions).cpu().numpy()
            union = ((prediction + target) > 0).sum(dim=reduce_dimensions).cpu().numpy()
            predicted_pixels = prediction.sum(dim=reduce_dimensions).cpu().numpy()
            target_pixels = target.sum(dim=reduce_dimensions).cpu().numpy()
            valid_pixels = valid.sum(dim=reduce_dimensions).cpu().numpy()
            batch_areas = source_ids[offset : offset + image.shape[0]]
            offset += image.shape[0]

            for area in np.unique(batch_areas):
                selected = batch_areas == area
                positive = selected & (target_pixels > 0)
                empty = selected & (target_pixels == 0)
                for report_split in (split_name, "all"):
                    group = statistics[(report_split, area)]
                    group["tiles"] += int(selected.sum())
                    group["positive_tiles"] += int(positive.sum())
                    group["empty_tiles"] += int(empty.sum())
                    group["intersection"] += float(intersection[positive].sum())
                    group["union"] += float(union[positive].sum())
                    group["predicted_pixels"] += float(predicted_pixels[positive].sum())
                    group["target_pixels"] += float(target_pixels[positive].sum())
                    group["valid_pixels"] += float(valid_pixels[positive].sum())
                    group["empty_tiles_with_predictions"] += int(
                        (predicted_pixels[empty] > 0).sum()
                    )
                    group["empty_predicted_pixels"] += float(predicted_pixels[empty].sum())
                    group["empty_valid_pixels"] += float(valid_pixels[empty].sum())
                    group["tile_ious"].extend(
                        (intersection[positive] / np.maximum(union[positive], 1)).tolist()
                    )

        if offset != len(source_ids):
            raise RuntimeError(f"{split_name} loader order/count does not match area metadata.")

    rows = []
    for split_name, area in sorted(statistics):
        group = statistics[(split_name, area)]
        tile_ious = np.asarray(group["tile_ious"], dtype=np.float64)
        has_positive = group["positive_tiles"] > 0
        has_empty = group["empty_tiles"] > 0
        rows.append(
            {
                "split": split_name,
                "area": area,
                "tiles": group["tiles"],
                "positive tiles": group["positive_tiles"],
                "empty tiles": group["empty_tiles"],
                "micro IoU": safe_ratio(group["intersection"], group["union"])
                if has_positive
                else np.nan,
                "mean tile IoU": float(tile_ious.mean())
                if has_positive and len(tile_ious)
                else np.nan,
                "median tile IoU": float(np.median(tile_ious))
                if has_positive and len(tile_ious)
                else np.nan,
                "zero-IoU tiles": float((tile_ious == 0).mean())
                if has_positive and len(tile_ious)
                else np.nan,
                "precision": safe_ratio(group["intersection"], group["predicted_pixels"])
                if has_positive
                else np.nan,
                "recall": safe_ratio(group["intersection"], group["target_pixels"])
                if has_positive
                else np.nan,
                "empty tiles with predictions": safe_ratio(
                    group["empty_tiles_with_predictions"], group["empty_tiles"]
                )
                if has_empty
                else np.nan,
                "empty predicted-pixel rate": safe_ratio(
                    group["empty_predicted_pixels"], group["empty_valid_pixels"]
                )
                if has_empty
                else np.nan,
            }
        )
    return pd.DataFrame(rows)


area_report = metrics_by_split_and_area()
display(area_report.round(4))


# %% [markdown]
# ## Stratified train and validation prediction viewer
#
# Browse all train and validation tiles together, or filter by split, area,
# and label-pixel stratum. Sort by IoU, precision, recall, or false-positive plus
# false-negative pixels at the configured threshold, or by translation magnitude
# (Euclidean distance in pixels). Worst first puts the largest translations first.
# Undefined scores sort last.
# Training tiles use the same full-tile input as validation, without
# the random training augmentations. Each exclusion key is a whole
# source/release/tile (`source_id`, `release_id`, `zoom`, `tile_x`, `tile_y`),
# shared with `build_highres_hot_project_dataset`; capture dates no longer
# restrict exclusions. The project exclusion CSV is downloaded from the
# private Hugging Face bucket after login. Add reviewed tiles or remove an
# existing decision. Exclude/Include immediately save the full list locally,
# retaining decisions for tiles outside this dataset. Excluding advances to the
# next tile. Save to Hub uploads the local list and displays success or failure.
# Upload before restarting from the dataset download, which refreshes this CSV.
#
# The viewer ranks records using a fixed prediction pass, while the display
# threshold can be adjusted without changing the ranking. Green outlines are
# labels and magenta outlines are predictions. The four panels show imagery,
# labels, presence probability and the footprint overlay. The header also
# reports the MSE-selected per-tile translation (dy, dx) under the current
# model weights. Scores use that shift; panels show full source labels and
# predictions without shifting or hiding the halo. Unshifted IoU is also
# shown as a diagnostic. The Area dropdown
# limits browsing to one `source_id` and defaults to all areas. Per-tile HOT
# task ids are not stored (a tile can span several tasks), so `source_id` is
# the finest area grouping available.
#

# %%
viewer_splits = ("train", "validation")
viewer_metadata = {
    split_name: prepared[split_name].with_format(None) for split_name in viewer_splits
}
viewer_datasets = area_datasets
viewer_loaders = area_loaders

exclusions = pd.read_csv(
    TILE_EXCLUSIONS_PATH,
    keep_default_na=False,
    dtype={"source_id": str, "release_id": str},
)
required_exclusion_columns = VIEWER_EXCLUSION_COLUMNS + ["reason"]
if missing := set(required_exclusion_columns) - set(exclusions.columns):
    raise ValueError(f"Exclusion CSV is missing columns: {sorted(missing)}")
if exclusions.duplicated(VIEWER_EXCLUSION_COLUMNS).any():
    raise ValueError("Exclusions contain duplicate source/release/tile keys")
expected_zoom = int(DATASET_VARIANT.removeprefix("z"))
if not pd.to_numeric(exclusions.zoom, errors="raise").eq(expected_zoom).all():
    raise ValueError(f"Expected only z{expected_zoom} exclusions")
viewer_excluded_keys = {
    exclusion_key(row.source_id, row.release_id, row.zoom, row.tile_x, row.tile_y): str(row.reason)
    for row in exclusions.itertuples(index=False)
}
print(
    f"Loaded {len(viewer_excluded_keys)} exclusions from "
    f"hf://buckets/{HF_BUCKET_ID}/{TILE_EXCLUSIONS_BUCKET_PATH}; "
    "decisions for tiles outside this dataset are retained."
)


def viewer_tile_key(split_name, dataset_index):
    metadata = viewer_metadata[split_name]
    return exclusion_key(
        metadata["source_id"][dataset_index],
        metadata["release_id"][dataset_index],
        metadata["zoom"][dataset_index],
        metadata["tile_x"][dataset_index],
        metadata["tile_y"][dataset_index],
    )


@torch.inference_mode()
def score_tiles_for_viewer(split_name):
    rows = []
    offset = 0
    model.eval()
    for batch in viewer_loaders[split_name]:
        image = (
            batch["image"].to(
                DEVICE,
                dtype=torch.float32,
                non_blocking=True,
                memory_format=torch.channels_last,
            )
            / 255.0
        )
        with torch.autocast(device_type=DEVICE.type, enabled=DEVICE.type == "cuda"):
            raw_output = model(image)
            outputs = model_predictions(raw_output)
            probability = outputs["building_presence"]
        target, valid, _, selected_offsets = aligned_batch_targets(raw_output, batch)
        translation_pixels = selected_offsets.float().norm(dim=1).cpu().numpy()
        prediction = (probability >= REVIEW_THRESHOLD).float() * valid
        target = target * valid
        dimensions = (1, 2, 3)
        intersection = (prediction * target).sum(dim=dimensions).cpu().numpy()
        union = ((prediction + target) > 0).sum(dim=dimensions).cpu().numpy()
        predicted_pixels = prediction.sum(dim=dimensions).cpu().numpy()
        target_pixels = target.sum(dim=dimensions).cpu().numpy()
        for batch_index in range(len(image)):
            dataset_index = offset + batch_index
            target_area = int(target_pixels[batch_index])
            stratum = "empty" if target_area == 0 else "sparse (1–128 px)"
            if target_area > SPARSE_MAX_LABEL_PIXELS:
                stratum = "resolved (129+ px)"
            rows.append(
                {
                    "split": split_name,
                    "dataset_index": dataset_index,
                    "source_id": str(viewer_metadata[split_name]["source_id"][dataset_index]),
                    "stratum": stratum,
                    "target_pixels": target_area,
                    "translation_pixels": float(translation_pixels[batch_index]),
                    "predicted_pixels": int(predicted_pixels[batch_index]),
                    "false_positive_pixels": int(
                        predicted_pixels[batch_index] - intersection[batch_index]
                    ),
                    "false_negative_pixels": int(
                        target_pixels[batch_index] - intersection[batch_index]
                    ),
                    "wrong_pixels": int(union[batch_index] - intersection[batch_index]),
                    "precision": (
                        float(intersection[batch_index] / predicted_pixels[batch_index])
                        if predicted_pixels[batch_index] > 0
                        else np.nan
                    ),
                    "recall": (
                        float(intersection[batch_index] / target_area)
                        if target_area > 0
                        else np.nan
                    ),
                    "tile_iou": (
                        float(intersection[batch_index] / max(union[batch_index], 1))
                        if target_area > 0
                        else np.nan
                    ),
                }
            )
        offset += len(image)
    if offset != len(viewer_datasets[split_name]):
        raise RuntimeError(f"{split_name} viewer scoring changed dataset order or length.")
    return pd.DataFrame(rows)


viewer_scores = pd.concat(
    [score_tiles_for_viewer(split_name) for split_name in viewer_splits],
    ignore_index=True,
)
viewer_state = {"rows": None, "cache_key": None, "cache": None}
viewer_split = widgets.Dropdown(
    options=[("All", "all"), ("Train", "train"), ("Validation", "validation")],
    description="Split",
)
viewer_stratum = widgets.Dropdown(
    options=["all", "empty", "sparse (1–128 px)", "resolved (129+ px)"],
    description="Stratum",
)
viewer_sort = widgets.Dropdown(
    options=[
        ("IoU", "tile_iou"),
        ("Precision", "precision"),
        ("Recall", "recall"),
        ("Wrong pixels", "wrong_pixels"),
        ("Translation (px)", "translation_pixels"),
    ],
    description="Sort by",
)
viewer_order = widgets.Dropdown(
    options=[("Worst first", True), ("Best first", False)],
    description="Order",
)
viewer_area = widgets.Dropdown(
    options=[
        "all",
        *sorted(
            {
                str(value)
                for split_name in viewer_splits
                for value in viewer_metadata[split_name]["source_id"]
            }
        ),
    ],
    value="all",
    description="Area",
)
viewer_position = widgets.IntSlider(
    value=1,
    min=1,
    max=1,
    continuous_update=False,
    description="Tile",
    layout=widgets.Layout(width="550px"),
)
viewer_threshold = widgets.FloatSlider(
    value=float(REVIEW_THRESHOLD),
    min=0.05,
    max=0.95,
    step=0.05,
    continuous_update=False,
    description="Threshold",
    readout_format=".2f",
    layout=widgets.Layout(width="550px"),
)
viewer_details = widgets.HTML()
viewer_review_status = widgets.Label()
viewer_output = widgets.Output()
viewer_reason = widgets.Text(
    description="Reason",
    placeholder="e.g. incomplete mapping, cloud, wrong imagery",
)
viewer_exclude_button = widgets.Button(description="Exclude")
viewer_include_button = widgets.Button(description="Include")
viewer_next_button = widgets.Button(description="Next")
viewer_save_button = widgets.Button(description="Save to Hub")
viewer_save_status = widgets.Label(value=f"Loaded {len(viewer_excluded_keys)} exclusions from {TILE_EXCLUSIONS_PATH.resolve()}.")


@torch.inference_mode()
def load_viewer_tile(split_name, dataset_index):
    cache_key = (split_name, dataset_index)
    if viewer_state["cache_key"] == cache_key:
        return viewer_state["cache"]
    sample = viewer_datasets[split_name][int(dataset_index)]
    image_tensor = sample["image"].to(DEVICE, dtype=torch.float32)
    valid = sample["valid_masks"][0].numpy().astype(bool)
    target = sample["labels"][0].numpy().astype(bool) & valid
    with torch.autocast(device_type=DEVICE.type, enabled=DEVICE.type == "cuda"):
        raw_output = model((image_tensor[None] / 255.0).to(memory_format=torch.channels_last))
        outputs = model_predictions(raw_output)
    probability = outputs["building_presence"][0, 0].float().cpu().numpy()
    aligned_target, aligned_valid, _, selected_offsets = aligned_batch_targets(
        raw_output.float(),
        {
            "label_windows": sample["label_windows"][None],
            "valid_windows": sample["valid_windows"][None],
        },
    )
    unshifted_target, unshifted_valid = target, valid
    valid = aligned_valid[0, 0].cpu().numpy().astype(bool)
    target = aligned_target[0, 0].cpu().numpy().astype(bool) & valid
    shift_y, shift_x = (int(value) for value in selected_offsets[0].tolist())
    values = (
        image_tensor.permute(1, 2, 0).cpu().numpy() / 255.0,
        target,
        valid,
        probability,
        (shift_y, shift_x),
        unshifted_target,
        unshifted_valid,
    )
    viewer_state["cache_key"], viewer_state["cache"] = cache_key, values
    return values


def render_tile_viewer():
    rows = viewer_state["rows"]
    if rows is None or not len(rows):
        viewer_details.value = "No tiles match these filters."
        viewer_review_status.value = ""
        with viewer_output:
            clear_output(wait=True)
        return
    row = rows.iloc[viewer_position.value - 1]
    split_name = str(row["split"])
    dataset_index = int(row["dataset_index"])
    image, target, valid, probability, (shift_y, shift_x), unshifted_target, unshifted_valid = (
        load_viewer_tile(split_name, dataset_index)
    )
    prediction = (probability >= viewer_threshold.value) & valid
    intersection = int((prediction & target).sum())
    union = int((prediction | target).sum())
    false_positive_pixels = int(prediction.sum()) - intersection
    false_negative_pixels = int(target.sum()) - intersection
    displayed_iou = intersection / union if target.any() and union else np.nan
    unshifted_score_valid = (
        validation_metric_valid(torch.as_tensor(unshifted_valid[None, None], dtype=torch.float32))[
            0, 0
        ]
        .numpy()
        .astype(bool)
    )
    unshifted_scored_target = unshifted_target & unshifted_score_valid
    unshifted_prediction = (probability >= viewer_threshold.value) & unshifted_score_valid
    unshifted_union = int((unshifted_prediction | unshifted_scored_target).sum())
    unshifted_iou = (
        int((unshifted_prediction & unshifted_scored_target).sum()) / unshifted_union
        if unshifted_scored_target.any() and unshifted_union
        else np.nan
    )
    metadata = viewer_metadata[split_name]
    viewer_details.value = (
        f"<b>{viewer_position.value}/{len(rows)}</b> — {split_name} index {dataset_index:,} — "
        f"source {metadata['source_id'][dataset_index]} — "
        f"{metadata['release_id'][dataset_index]} — "
        f"z{metadata['zoom'][dataset_index]}/{metadata['tile_x'][dataset_index]}/"
        f"{metadata['tile_y'][dataset_index]}<br>"
        f"{metadata['supervised_building_count'][dataset_index]} supervised buildings — "
        f"label {int(target.sum()):,} px — prediction {int(prediction.sum()):,} px — "
        f"aligned IoU at {viewer_threshold.value:.2f}: {displayed_iou:.3f} — "
        f"unshifted IoU: {unshifted_iou:.3f} — "
        f"false positive {false_positive_pixels:,} px — "
        f"false negative {false_negative_pixels:,} px — "
        f"wrong {false_positive_pixels + false_negative_pixels:,} px<br>"
        f"metric translation (dy, dx) = ({shift_y}, {shift_x}) px — "
        f"labels move ({-shift_y}, {-shift_x}) — "
        f"magnitude {math.hypot(shift_y, shift_x):.2f} px"
    )
    reason = viewer_excluded_keys.get(viewer_tile_key(split_name, dataset_index))
    viewer_review_status.value = f"Excluded: {reason}" if reason else "Included"
    figure, axes = plt.subplots(1, 4, figsize=(18, 4.8), constrained_layout=True)
    axes[0].imshow(image)
    axes[0].set_title("RGB")
    axes[1].imshow(image)
    source_valid, source_target = unshifted_valid, unshifted_target
    source_prediction = (probability >= viewer_threshold.value) & source_valid
    axes[1].imshow(source_target, cmap="Greens", alpha=0.55, vmin=0, vmax=1)
    axes[1].set_title(f"Source label ({source_target.sum():,} px)")
    probability_image = axes[2].imshow(
        np.where(source_valid, probability, np.nan), cmap="magma", vmin=0, vmax=1
    )
    axes[2].set_title("Predicted probability")
    figure.colorbar(probability_image, ax=axes[2], fraction=0.046)
    axes[3].imshow(image)
    if source_target.any():
        axes[3].contour(source_target, levels=[0.5], colors=["lime"], linewidths=1.2)
    if source_prediction.any():
        axes[3].contour(source_prediction, levels=[0.5], colors=["magenta"], linewidths=1.2)
    axes[3].set_title("Green=label; magenta=prediction")
    for axis in axes:
        axis.axis("off")
    with viewer_output:
        clear_output(wait=True)
        display(figure)
        plt.close(figure)


def refresh_tile_viewer(*_):
    rows = viewer_scores
    if viewer_split.value != "all":
        rows = rows.loc[rows["split"].eq(viewer_split.value)]
    if viewer_stratum.value != "all":
        rows = rows.loc[rows["stratum"].eq(viewer_stratum.value)]
    if viewer_area.value != "all":
        rows = rows.loc[rows["source_id"].eq(viewer_area.value)]
    rows = rows.sort_values(
        viewer_sort.value,
        ascending=not viewer_order.value
        if viewer_sort.value in ("wrong_pixels", "translation_pixels")
        else viewer_order.value,
        na_position="last",
        kind="stable",
    )
    viewer_state["rows"] = rows.reset_index(drop=True)
    viewer_position.max = max(1, len(rows))
    viewer_position.value = 1
    viewer_state["cache_key"] = None
    render_tile_viewer()


def next_viewer_tile(_=None):
    if viewer_state["rows"] is None or not len(viewer_state["rows"]):
        viewer_review_status.value = "No tile is selected."
        return
    next_position = viewer_position.value % len(viewer_state["rows"]) + 1
    if next_position == viewer_position.value:
        render_tile_viewer()
    else:
        viewer_position.value = next_position


def exclude_current_tile(_):
    if viewer_state["rows"] is None or not len(viewer_state["rows"]):
        viewer_review_status.value = "No tile is selected."
        return
    reason = viewer_reason.value.strip()
    if not reason:
        viewer_review_status.value = "Enter a reason before excluding this tile."
        return
    row = viewer_state["rows"].iloc[viewer_position.value - 1]
    key = viewer_tile_key(str(row["split"]), int(row["dataset_index"]))
    viewer_excluded_keys[key] = reason
    write_viewer_exclusions()
    next_viewer_tile()


def include_current_tile(_):
    if viewer_state["rows"] is None or not len(viewer_state["rows"]):
        viewer_review_status.value = "No tile is selected."
        return
    row = viewer_state["rows"].iloc[viewer_position.value - 1]
    key = viewer_tile_key(str(row["split"]), int(row["dataset_index"]))
    viewer_excluded_keys.pop(key, None)
    write_viewer_exclusions()
    render_tile_viewer()


def write_viewer_exclusions():
    rows = [
        dict(zip(VIEWER_EXCLUSION_COLUMNS, key)) | {"reason": reason}
        for key, reason in sorted(viewer_excluded_keys.items())
    ]
    try:
        pd.DataFrame(rows, columns=VIEWER_EXCLUSION_COLUMNS + ["reason"]).to_csv(
            TILE_EXCLUSIONS_PATH, index=False
        )
    except Exception as error:
        viewer_save_status.value = f"Local save failed: {type(error).__name__}: {error}"
        raise
    viewer_save_status.value = (
        f"{len(rows)} exclusions saved locally to {TILE_EXCLUSIONS_PATH.resolve()}; "
        "click Save to Hub to upload."
    )
    return len(rows)


def save_viewer_exclusions(_=None):
    import subprocess
    import tempfile
    import threading

    if viewer_save_button.disabled:
        return
    count = write_viewer_exclusions()
    # Snapshot these decisions so reviewing more tiles cannot change this upload.
    payload = TILE_EXCLUSIONS_PATH.read_bytes()
    destination = f"hf://buckets/{HF_BUCKET_ID}/{TILE_EXCLUSIONS_BUCKET_PATH}"
    viewer_save_button.disabled = True
    viewer_save_status.value = f"Saved {count} exclusions locally; uploading to Hub…"

    def upload():
        try:
            # Xet scans its shard cache before uploading, even for this tiny CSV.
            # Use an empty node-local cache instead of the large shared cache.
            with tempfile.TemporaryDirectory(prefix="ssd-rs-exclusion-xet-") as xet_cache:
                subprocess.run(
                    ["hf", "buckets", "cp", "-", destination],
                    input=payload, capture_output=True, check=True, timeout=60,
                    env=dict(os.environ, HF_XET_CACHE=xet_cache),
                )
        except Exception as error:
            detail = (
                error.stderr.decode(errors="replace").strip()
                if isinstance(error, subprocess.CalledProcessError) else str(error)
            )
            viewer_save_status.value = (
                f"{count} exclusions saved locally, but Hub upload failed: "
                f"{type(error).__name__}: {detail}. Click Save to Hub to retry."
            )
        else:
            viewer_save_status.value = f"Saved and uploaded {count} exclusions to {destination}."
        finally:
            viewer_save_button.disabled = False

    threading.Thread(target=upload, daemon=True).start()

for control in (viewer_split, viewer_stratum, viewer_sort, viewer_order, viewer_area):
    control.observe(
        lambda change: refresh_tile_viewer() if change["name"] == "value" else None,
        names="value",
    )
viewer_position.observe(
    lambda change: render_tile_viewer() if change["name"] == "value" else None,
    names="value",
)
viewer_threshold.observe(
    lambda change: render_tile_viewer() if change["name"] == "value" else None,
    names="value",
)
viewer_exclude_button.on_click(exclude_current_tile)
viewer_include_button.on_click(include_current_tile)
viewer_next_button.on_click(next_viewer_tile)
viewer_save_button.on_click(save_viewer_exclusions)
display(
    widgets.VBox(
        [
            widgets.HBox([viewer_split, viewer_stratum, viewer_area, viewer_sort, viewer_order]),
            viewer_position,
            viewer_threshold,
            viewer_details,
            widgets.HBox(
                [
                    viewer_reason,
                    viewer_exclude_button,
                    viewer_include_button,
                    viewer_next_button,
                ]
            ),
            viewer_save_button,
            viewer_save_status,
            viewer_review_status,
            viewer_output,
        ]
    )
)
refresh_tile_viewer()


# %% [markdown] id="highres-test-analysis-description"
# ## Analyse the held-out test dataset
#
# Run after selecting the checkpoint and threshold on validation. The default
# threshold below comes from the reviewed checkpoint's validation sweep; edit it
# only to a threshold already chosen on validation. The test split is not filtered
# by the training/validation exclusions and is rasterized only when this cell runs.
# Full tiles, label alignment and the ignored edge halo match validation.
# Reports include aligned and unshifted IoU, pixel precision/recall, sparse-target
# performance, empty-tile false positives, and results by source area. Recall is
# measured over label pixels, not individual buildings. Sparse tiles contain
# 1–128 valid target pixels. Fractions in the tables are in [0, 1].

# %% id="highres-test-analysis"
TEST_THRESHOLD = REVIEW_THRESHOLD
model.load_state_dict(review_checkpoint["model_state"])
model.eval()
print(f"Test evaluation: reviewed epoch {review_epoch}, validation-selected threshold {TEST_THRESHOLD:.2f}.")

test_dataset = records["test"].map(
    add_masks,
    num_proc=RASTERIZE_NUM_PROC,
    writer_batch_size=256,
    desc=f"Rasterizing test targets with tight {TARGET_SUPERSAMPLE}× windows",
)
test_metadata = test_dataset.select_columns(
    ["source_id", "supervised_building_count", "is_hard_negative"]
).with_format(None)
test_dataset.set_transform(tensorize_validation_batch, columns=columns)
test_loader = DataLoader(
    test_dataset,
    batch_size=BATCH_SIZE,
    shuffle=False,
    num_workers=NUM_WORKERS,
    pin_memory=DEVICE.type == "cuda",
)

test_rows = []
test_offset = 0
with torch.inference_mode():
    for batch in test_loader:
        image = batch["image"].to(
            DEVICE, dtype=torch.float32, memory_format=torch.channels_last,
            non_blocking=True,
        ) / 255.0
        with torch.autocast(device_type=DEVICE.type, enabled=DEVICE.type == "cuda"):
            raw_output = model(image)
        probability = model_predictions(raw_output)["building_presence"]
        target, valid, _, _ = aligned_batch_targets(raw_output, batch)
        target = target * valid
        prediction = (probability >= TEST_THRESHOLD).float() * valid
        centre_valid = validation_metric_valid(batch["valid_masks"].to(DEVICE, dtype=torch.float32))
        centre_target = batch["labels"].to(DEVICE, dtype=torch.float32) * centre_valid
        centre_prediction = (probability >= TEST_THRESHOLD).float() * centre_valid
        dimensions = (1, 2, 3)
        batch_statistics = {
            "intersection": (prediction * target).sum(dim=dimensions),
            "union": ((prediction + target) > 0).sum(dim=dimensions),
            "predicted_pixels": prediction.sum(dim=dimensions),
            "target_pixels": target.sum(dim=dimensions),
            "valid_pixels": valid.sum(dim=dimensions),
            "unshifted_intersection": (centre_prediction * centre_target).sum(dim=dimensions),
            "unshifted_union": ((centre_prediction + centre_target) > 0).sum(dim=dimensions),
        }
        batch_statistics = {name: values.cpu().numpy() for name, values in batch_statistics.items()}
        for index in range(len(image)):
            metadata = test_metadata[test_offset + index]
            test_rows.append({
                "area": metadata["source_id"],
                "building_count": metadata["supervised_building_count"],
                "hard_negative": metadata["is_hard_negative"],
                **{name: float(values[index]) for name, values in batch_statistics.items()},
            })
        test_offset += len(image)

test_tile_report = pd.DataFrame(test_rows)
test_tile_report["IoU"] = np.divide(
    test_tile_report["intersection"], test_tile_report["union"],
    out=np.full(len(test_tile_report), np.nan), where=test_tile_report["union"] > 0,
)


def summarize_test_tiles(tiles):
    positive = tiles[tiles["target_pixels"] > 0]
    empty = tiles[tiles["target_pixels"] == 0]
    return {
        "tiles": len(tiles),
        "positive tiles": len(positive),
        "aligned IoU": threshold_ratio(tiles["intersection"].sum(), tiles["union"].sum()),
        "unshifted IoU": threshold_ratio(tiles["unshifted_intersection"].sum(), tiles["unshifted_union"].sum()),
        "precision": threshold_ratio(tiles["intersection"].sum(), tiles["predicted_pixels"].sum()),
        "recall": threshold_ratio(tiles["intersection"].sum(), tiles["target_pixels"].sum()),
        "mean positive tile IoU": positive["IoU"].mean(),
        "zero-IoU positive tiles": threshold_ratio((positive["intersection"] == 0).sum(), len(positive)),
        "empty tiles with predictions": threshold_ratio((empty["predicted_pixels"] > 0).sum(), len(empty)),
        "empty predicted-pixel rate": threshold_ratio(empty["predicted_pixels"].sum(), empty["valid_pixels"].sum()),
    }


test_positive = test_tile_report["target_pixels"] > 0
test_empty = ~test_positive
test_groups = {
    "all": np.ones(len(test_tile_report), dtype=bool),
    "positive": test_positive,
    "sparse (1–128 label pixels)": test_positive & (test_tile_report["target_pixels"] <= SPARSE_MAX_LABEL_PIXELS),
    "resolved (>128 label pixels)": test_tile_report["target_pixels"] > SPARSE_MAX_LABEL_PIXELS,
    "empty": test_empty,
    "ordinary empty": test_empty & ~test_tile_report["hard_negative"],
    "hard negative": test_empty & test_tile_report["hard_negative"],
}
test_summary = pd.DataFrame([
    {"group": name, **summarize_test_tiles(test_tile_report.loc[selected])}
    for name, selected in test_groups.items()
])
test_area_report = pd.DataFrame([
    {"area": area, **summarize_test_tiles(tiles)}
    for area, tiles in test_tile_report.groupby("area", sort=True)
])
display(test_summary.round(4))
display(test_area_report.round(4))


# %% [markdown]
# ## Publish the reviewed model candidate to Hugging Face
#
# Save the reviewed weights, model config, and the quantitative report tables
# together. They are uploaded in one commit: to a private model repository's
# main branch on first publication, or to one candidate pull request thereafter.
# Merge that pull request only after reviewing both the model and training data.
#
# The local .pt checkpoints retain every epoch and optimizer state. The Hub
# model contains the selected inference weights and can be loaded with
# ResNet18UNet.from_pretrained(MODEL_REPOSITORY, revision=...) after running
# the class definitions above. Reloading does not fetch ImageNet weights.
#

# %%
PUSH_TO_HUB = False

hub_config = {
    "architecture": "ssd-rs-resnet18-footprint-unet",
    "encoder": "resnet18-through-layer3-no-maxpool",
    "encoder_initialization": "ResNet18_Weights.IMAGENET1K_V1",
    "encoder_output_stride": 8,
    "architecture_version": 1,
    "base": MODEL_BASE_CHANNELS,
    "input_channels": 3,
    "input_pixels": TILE_PIXELS,
    "input_size_multiple": 8,
    "input_transform": "rgb-uint8-divide-255",
    "internal_normalization": {
        "mean": [0.485, 0.456, 0.406],
        "std": [0.229, 0.224, 0.225],
    },
    "output_heads": {
        "building_presence": {
            "channel": 0,
            "activation": "sigmoid",
            "threshold": REVIEW_THRESHOLD,
        },
    },
    "run_id": RUN_ID,
    "starting_checkpoint": str(starting_checkpoint_path) if starting_checkpoint_path else None,
    "starting_epoch": starting_epoch,
    "starting_validation": starting_validation,
    "selected_epoch": review_epoch,
    "automatic_selected_epoch": automatic_selected_epoch,
    "selection_metric": CHECKPOINT_SELECTION,
    "iou_alignment": "per-tile minimum MSE with common valid support",
    "review_epoch_override": REVIEW_EPOCH_OVERRIDE,
    "review_validation_metrics": review_metrics,
    "augmentation_config": review_checkpoint["augmentation_config"],
    "best_epochs": best_epochs,
    "best_values": best_values,
    "threshold": REVIEW_THRESHOLD,
    "threshold_sweep_best_global_iou_threshold": float(best_threshold_row["threshold"]),
    "threshold_sweep_best_global_iou": float(best_threshold_row["global IoU"]),
    "dataset_repository": DATASET_REPOSITORY,
    "dataset_revision": dataset_revision,
    "excluded_hot_project_ids": EXCLUDED_HOT_PROJECT_IDS,
    "dataset_variant": DATASET_VARIANT,
    "seed": SEED,
    "history": history,
    "training_config": {
        "training_translation_search": review_checkpoint["loss_config"].get("training_translation_search", True),
        "max_translation_pixels": MAX_TRANSLATION_PIXELS,
        "use_dice_loss": USE_DICE_LOSS,
        "alignment_score": "presence-mse-common-valid-label-window",
        "boundary_radius_pixels": BOUNDARY_RADIUS_PIXELS,
        "boundary_pixel_weight": BOUNDARY_PIXEL_WEIGHT,
        "source_tile_pixels": TILE_PIXELS,
        "epochs": EPOCHS,
        "batch_size": BATCH_SIZE,
        "learning_rate": LEARNING_RATE,
        "minimum_learning_rate": MIN_LEARNING_RATE if USE_SCHEDULER else None,
        "learning_rate_schedule": "cosine" if USE_SCHEDULER else "fixed",
        "positive_tile_fraction": POSITIVE_TILE_FRACTION,
        "ordinary_empty_tile_fraction": ORDINARY_EMPTY_TILE_FRACTION,
        "hard_negative_tile_fraction": HARD_NEGATIVE_TILE_FRACTION,
        "global_dice_loss_weight": GLOBAL_DICE_LOSS_WEIGHT,
        "small_object_tile_dice_loss_weight": SMALL_OBJECT_TILE_DICE_LOSS_WEIGHT,
        "minimum_positive_tile_dice_weight": MINIMUM_POSITIVE_TILE_DICE_WEIGHT,
        "dice_full_weight_min_label_pixels": DICE_FULL_WEIGHT_MIN_LABEL_PIXELS,
        "target_supersample": TARGET_SUPERSAMPLE,
        "rasterize_num_proc": RASTERIZE_NUM_PROC,
        "checkpoint_selection": CHECKPOINT_SELECTION,
        "save_every_epoch": SAVE_EVERY_EPOCH,
    },
}

upload_directory = run_directory / "hub_candidate"
model.save_pretrained(upload_directory, config=hub_config)
training_data_directory = upload_directory / "training_data"
training_data_directory.mkdir(exist_ok=True)

reports = {
    "history": pd.DataFrame(history),
    "checkpoint_summary": checkpoint_summary,
    "threshold_sweep": threshold_sweep_report,
    "validation_by_building_count": validation_count_report,
    "validation_by_label_area": validation_label_area_report,
    "metrics_by_area": area_report,
}
for name, report in reports.items():
    report.to_csv(training_data_directory / f"{name}.csv", index=False)

pd.DataFrame(
    {
        "dy": translation_offsets[:, 0],
        "dx": translation_offsets[:, 1],
        "label_window_pixels": translation_window_pixels,
        "aligned_iou": translation_ious,
        "unshifted_iou": translation_unshifted_ious,
    }
).to_csv(training_data_directory / "validation_translations.csv", index=False)

(training_data_directory / "run_metadata.json").write_text(
    json.dumps(
        {
            "run_id": RUN_ID,
            "dataset_repository": DATASET_REPOSITORY,
            "dataset_revision": dataset_revision,
            "excluded_hot_project_ids": EXCLUDED_HOT_PROJECT_IDS,
            "model_repository": MODEL_REPOSITORY,
            "review_epoch": review_epoch,
        },
        indent=2,
    )
)
shutil.copy2(TILE_EXCLUSIONS_PATH, training_data_directory / TILE_EXCLUSIONS_PATH.name)

if PUSH_TO_HUB:
    hub_api = HfApi()
    try:
        existing_model = hub_api.model_info(MODEL_REPOSITORY)
        create_candidate_pull_request = existing_model.sha is not None
    except RepositoryNotFoundError:
        create_candidate_pull_request = False
        hub_api.create_repo(repo_id=MODEL_REPOSITORY, repo_type="model", private=True)

    hub_result = hub_api.upload_folder(
        repo_id=MODEL_REPOSITORY,
        repo_type="model",
        folder_path=upload_directory,
        create_pr=create_candidate_pull_request,
        commit_message=f"HOT/Esri ResNet-18 U-Net candidate {RUN_ID} epoch {review_epoch}",
    )
    print(
        f"Created candidate pull request: {hub_result.pr_url}"
        if hub_result.pr_url
        else f"Initialized private model repository: {hub_result.commit_url}"
    )
else:
    print(f"PUSH_TO_HUB is False; model and reports remain in {upload_directory}.")
