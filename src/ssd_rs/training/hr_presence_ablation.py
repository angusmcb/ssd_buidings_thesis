"""Controlled 256-versus-512 building-presence ablation.

The experiment keeps one authoritative presence output, a native count-density
output, and a binary circular/not-circular auxiliary head.  Spatial loss is
tolerant to a fixed *native-pixel* displacement so the 512 model is not
penalized twice as strongly for the same physical label offset.
"""

from __future__ import annotations

import math
from pathlib import Path

import numpy as np

from ssd_rs.datasets import hot_hr
from ssd_rs.training import hr_semantic


class PresenceAblationDataset:
    """Add circular targets and per-record spatial-supervision eligibility."""

    def __init__(
        self,
        dataset_path: Path,
        *,
        split: str,
        presence_scale: int,
        geometry_attribute_cache: Path,
        raster_target_cache: Path | None = None,
        supersample: int = 4,
        augment: bool = False,
        max_records: int | None = None,
        seed: int = 12345,
        target_cache_size: int = 128,
        exclude_declared_offsets: bool = True,
        random_crop_pixels: int | None = None,
        mask_crop_boundary_circular: bool = True,
    ):
        if presence_scale not in (1, 2):
            raise ValueError("presence_scale must be 1 or 2")
        self.presence_scale = int(presence_scale)
        if random_crop_pixels is not None:
            random_crop_pixels = int(random_crop_pixels)
            if not 1 <= random_crop_pixels < hot_hr.TILE_PIXELS:
                raise ValueError("random_crop_pixels must be between 1 and 255")
        self.random_crop_pixels = random_crop_pixels
        self.mask_crop_boundary_circular = bool(mask_crop_boundary_circular)
        self.dataset = hr_semantic.HRSemanticDataset(
            dataset_path,
            split=split,
            supersample=supersample,
            footprint_scale=self.presence_scale,
            circular_targets=True,
            geometry_attribute_cache=geometry_attribute_cache,
            raster_target_cache=raster_target_cache,
            return_circular_instances=(
                self.random_crop_pixels is not None and self.mask_crop_boundary_circular
            ),
            augment=augment,
            max_records=max_records,
            seed=seed,
            target_cache_size=target_cache_size,
        )
        self.index = self.dataset.index
        declared_offset = np.zeros(len(self.index), dtype=bool)
        for column in ("imagery_offset_east_m", "imagery_offset_north_m"):
            if column in self.index:
                declared_offset |= self.index[column].notna().to_numpy()
        self.spatial_supervision = (
            ~declared_offset if exclude_declared_offsets else np.ones(len(self.index), dtype=bool)
        )

    def __len__(self) -> int:
        return len(self.dataset)

    def __getitem__(self, position: int) -> dict:
        import torch

        position = int(position)
        result = self.dataset[position]
        if self.random_crop_pixels is not None:
            result = crop_presence_sample(
                result,
                presence_scale=self.presence_scale,
                crop_pixels=self.random_crop_pixels,
                mask_boundary_circular=self.mask_crop_boundary_circular,
            )
        result["spatial_supervision_weight"] = torch.tensor(
            float(self.spatial_supervision[position]), dtype=torch.float32
        )
        return result


def crop_presence_sample(
    sample: dict,
    *,
    presence_scale: int,
    crop_pixels: int,
    mask_boundary_circular: bool = True,
    top: int | None = None,
    left: int | None = None,
) -> dict:
    """Crop one training sample and suppress truncated circular instances."""
    import torch

    native_pixels = int(sample["image"].shape[-1])
    if sample["image"].shape[-2] != native_pixels:
        raise ValueError("training image must be square")
    crop_pixels = int(crop_pixels)
    if not 1 <= crop_pixels < native_pixels:
        raise ValueError("crop_pixels must be smaller than the native image")
    maximum_offset = native_pixels - crop_pixels
    if top is None:
        top = int(torch.randint(0, maximum_offset + 1, ()).item())
    if left is None:
        left = int(torch.randint(0, maximum_offset + 1, ()).item())
    if not 0 <= top <= maximum_offset or not 0 <= left <= maximum_offset:
        raise ValueError("crop offset falls outside the native image")

    result = dict(sample)
    native_keys = (
        "image",
        "building_presence",
        "building_fractional_count",
        "valid_mask",
    )
    detailed_keys = (
        "building_footprint",
        "footprint_valid_mask",
        "building_circular",
        "building_circular_weight",
        "_building_circular_instance",
    )
    for key in native_keys:
        if key in result:
            result[key] = result[key][..., top : top + crop_pixels, left : left + crop_pixels]
    detailed_top = top * int(presence_scale)
    detailed_left = left * int(presence_scale)
    detailed_pixels = crop_pixels * int(presence_scale)
    for key in detailed_keys:
        if key in result:
            result[key] = result[key][
                ...,
                detailed_top : detailed_top + detailed_pixels,
                detailed_left : detailed_left + detailed_pixels,
            ]

    boundary_count = 0
    instance = result.pop("_building_circular_instance", None)
    if mask_boundary_circular:
        if instance is None:
            raise ValueError("boundary-safe circular cropping requires an instance target")
        boundary = torch.cat(
            (
                instance[..., 0, :].reshape(-1),
                instance[..., -1, :].reshape(-1),
                instance[..., :, 0].reshape(-1),
                instance[..., :, -1].reshape(-1),
            )
        )
        boundary_instances = torch.unique(boundary)
        boundary_instances = boundary_instances[boundary_instances > 0]
        boundary_count = int(boundary_instances.numel())
        for instance_id in boundary_instances:
            result["building_circular_weight"][instance == instance_id] = 0
    result["crop_top"] = torch.tensor(top, dtype=torch.int16)
    result["crop_left"] = torch.tensor(left, dtype=torch.int16)
    result["crop_boundary_circular_buildings"] = torch.tensor(
        boundary_count, dtype=torch.int16
    )
    return result


def authoritative_presence(raw_output: dict, presence_scale: int):
    """Return the sole presence logits for one ablation variant."""
    if presence_scale == 1:
        return raw_output["native"][:, :1]
    if presence_scale == 2:
        return raw_output["footprint_logits"]
    raise ValueError("presence_scale must be 1 or 2")


def ablation_predictions(
    raw_output: dict,
    *,
    presence_scale: int,
    count_scale: float = 100.0,
) -> dict:
    """Decode authoritative presence, native count density, and circularity."""
    import torch
    from torch.nn import functional

    if not math.isfinite(count_scale) or count_scale <= 0:
        raise ValueError("count_scale must be finite and positive")
    presence = authoritative_presence(raw_output, presence_scale).sigmoid()
    native_presence = (
        presence
        if presence_scale == 1
        else functional.avg_pool2d(presence, kernel_size=presence_scale)
    )
    native = raw_output["native"]
    count_density = functional.softplus(native[:, 1:2]) / count_scale
    count_density = count_density * native_presence
    return {
        "building_presence": presence,
        "building_fractional_count": count_density,
        "building_circular_probability": raw_output["circular_logits"].sigmoid(),
    }


def _dilate(values, radius: int):
    from torch.nn import functional

    if radius <= 0:
        return values
    return functional.max_pool2d(values, kernel_size=2 * radius + 1, stride=1, padding=radius)


def tolerant_presence_losses(
    logits,
    target,
    valid,
    *,
    native_target,
    spatial_record_weight,
    presence_scale: int,
    tolerance_native_pixels: int = 1,
    positive_weight: float = 10.0,
) -> tuple:
    """Return offset-tolerant BCE and native-grid Dice.

    Positive target pixels use the maximum probability in the allowed physical
    neighbourhood.  Negative loss applies only beyond a similarly dilated
    target.  A native-grid Dice term prevents the prediction from simply
    occupying the complete tolerance envelope.
    """
    import torch
    from torch.nn import functional

    if tolerance_native_pixels < 0:
        raise ValueError("tolerance_native_pixels must be non-negative")
    radius = int(tolerance_native_pixels) * int(presence_scale)
    probability = logits.sigmoid()
    hard_target = (target >= 0.5).to(probability.dtype)
    record_weight = spatial_record_weight[:, None, None, None].to(probability.dtype)
    valid = valid.to(probability.dtype) * record_weight
    positive = hard_target * valid
    allowed_positive = _dilate(hard_target, radius)
    negative = (1.0 - allowed_positive) * valid
    neighbourhood_probability = _dilate(probability, radius)
    epsilon = torch.finfo(probability.dtype).eps
    positive_loss = -torch.log(neighbourhood_probability.clamp_min(epsilon)) * positive
    negative_loss = -torch.log1p(-probability.clamp(max=1.0 - epsilon)) * negative
    tolerant_bce = (positive_weight * positive_loss.sum() + negative_loss.sum()) / (
        positive_weight * positive.sum() + negative.sum()
    ).clamp_min(1.0)

    native_probability = (
        probability
        if presence_scale == 1
        else functional.avg_pool2d(probability, kernel_size=presence_scale)
    )
    native_valid = (
        valid if presence_scale == 1 else functional.avg_pool2d(valid, kernel_size=presence_scale)
    )
    native_target = native_target.to(probability.dtype)
    intersection = (native_probability * native_target * native_valid).sum(dim=(1, 2, 3))
    denominator = (native_probability * native_valid).sum(dim=(1, 2, 3)) + (
        native_target * native_valid
    ).sum(dim=(1, 2, 3))
    eligible = spatial_record_weight > 0
    per_record_dice = 1.0 - (2.0 * intersection + 1.0) / (denominator + 1.0)
    native_dice = per_record_dice[eligible].mean() if eligible.any() else probability.sum() * 0.0
    return tolerant_bce, native_dice


def presence_ablation_losses(
    raw_output: dict,
    batch: dict,
    *,
    presence_scale: int,
    count_scale: float = 100.0,
    tolerance_native_pixels: int = 1,
    presence_positive_weight: float = 10.0,
    native_dice_weight: float = 1.0,
    count_density_weight: float = 0.5,
    tile_count_weight: float = 0.25,
    circular_weight: float = 0.25,
    circular_positive_weight: float = 10.0,
) -> dict:
    """Compute the matched P256/P512 objective.

    ``circular_positive_weight`` compensates for the much smaller exposure of
    circular pixels.  It is a positive-class weight inside BCE, rather than a
    multiplier on the whole auxiliary loss (which remains ``circular_weight``).
    """
    import torch
    from torch.nn import functional

    logits = authoritative_presence(raw_output, presence_scale)
    target = batch["building_presence"] if presence_scale == 1 else batch["building_footprint"]
    valid = batch["valid_mask"] if presence_scale == 1 else batch["footprint_valid_mask"]
    tolerant_bce, native_dice = tolerant_presence_losses(
        logits,
        target,
        valid,
        native_target=batch["building_presence"],
        spatial_record_weight=batch["spatial_supervision_weight"],
        presence_scale=presence_scale,
        tolerance_native_pixels=tolerance_native_pixels,
        positive_weight=presence_positive_weight,
    )
    prediction = ablation_predictions(
        raw_output, presence_scale=presence_scale, count_scale=count_scale
    )
    native_valid = batch["valid_mask"]
    native_presence = batch["building_presence"]
    predicted_scaled = prediction["building_fractional_count"] * count_scale
    target_scaled = batch["building_fractional_count"] * count_scale
    density_weight = 1.0 + 9.0 * native_presence
    density_map = functional.smooth_l1_loss(predicted_scaled, target_scaled, reduction="none")
    count_density = (density_map * density_weight * native_valid).sum() / (
        density_weight * native_valid
    ).sum().clamp_min(1.0)
    predicted_count = (prediction["building_fractional_count"] * native_valid).sum(dim=(1, 2, 3))
    target_count = (batch["building_fractional_count"] * native_valid).sum(dim=(1, 2, 3))
    tile_count = functional.smooth_l1_loss(predicted_count.log1p(), target_count.log1p())

    if not math.isfinite(circular_positive_weight) or circular_positive_weight <= 0:
        raise ValueError("circular_positive_weight must be finite and positive")
    circular_map = functional.binary_cross_entropy_with_logits(
        raw_output["circular_logits"],
        batch["building_circular"],
        pos_weight=torch.as_tensor(
            circular_positive_weight,
            dtype=raw_output["circular_logits"].dtype,
            device=raw_output["circular_logits"].device,
        ),
        reduction="none",
    )
    circular_weights = (
        batch["building_circular_weight"] * batch["spatial_supervision_weight"][:, None, None, None]
    )
    circular = (circular_map * circular_weights).sum() / circular_weights.sum().clamp_min(1e-6)
    total = (
        tolerant_bce
        + native_dice_weight * native_dice
        + count_density_weight * count_density
        + tile_count_weight * tile_count
        + circular_weight * circular
    )
    return {
        "total": total,
        "presence_tolerant_bce": tolerant_bce,
        "presence_native_dice": native_dice,
        "count_density": count_density,
        "tile_count": tile_count,
        "circular": circular,
    }


def load_compatible_checkpoint(model, checkpoint: dict) -> dict:
    """Load all shape-compatible tensors and report intentional omissions."""
    current = model.state_dict()
    source = checkpoint["model"]
    compatible = {
        key: value
        for key, value in source.items()
        if key in current and current[key].shape == value.shape
    }
    if not any(key.startswith("encoders.") for key in compatible):
        raise ValueError("checkpoint contains no compatible encoder tensors")
    missing, unexpected = model.load_state_dict(compatible, strict=False)
    skipped = sorted(set(source) - compatible.keys())
    return {
        "loaded_tensors": len(compatible),
        "missing": sorted(missing),
        "unexpected": sorted(unexpected),
        "skipped": skipped,
    }
