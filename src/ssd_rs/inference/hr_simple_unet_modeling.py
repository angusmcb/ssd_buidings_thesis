"""Standalone inference bundle for the compact HOT high-resolution U-Net.

This module intentionally imports no other :mod:`ssd_rs` code.  The same file
is published as ``modeling.py`` beside each accepted Hugging Face model so an
inference notebook can load the architecture, preprocessing contract and head
decoding from one immutable model revision without a GitHub checkout.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, Mapping

import torch
from safetensors.torch import load_file
from torch import nn
from torch.nn import functional as F

ARCHITECTURE = "ssd-rs-compact-two-head-unet"
ARCHITECTURE_VERSION = 1
INPUT_PIXELS = 256


class DoubleConv(nn.Module):
    """Two 3x3 convolution, BatchNorm and ReLU stages."""

    def __init__(self, in_channels: int, out_channels: int):
        super().__init__()
        self.layers = nn.Sequential(
            nn.Conv2d(in_channels, out_channels, 3, padding=1),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True),
            nn.Conv2d(out_channels, out_channels, 3, padding=1),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True),
        )

    def forward(self, values: torch.Tensor) -> torch.Tensor:
        return self.layers(values)


class UNet(nn.Module):
    """Exact compact U-Net used by the accepted z17 and z18 checkpoints."""

    def __init__(self, base: int = 32, count_head: bool = False):
        super().__init__()
        self.count_head = bool(count_head)
        self.enc1 = DoubleConv(3, base)
        self.enc2 = DoubleConv(base, base * 2)
        self.enc3 = DoubleConv(base * 2, base * 4)
        self.pool = nn.MaxPool2d(2)
        self.middle = DoubleConv(base * 4, base * 8)
        self.up3 = nn.ConvTranspose2d(base * 8, base * 4, 2, 2)
        self.dec3 = DoubleConv(base * 8, base * 4)
        self.up2 = nn.ConvTranspose2d(base * 4, base * 2, 2, 2)
        self.dec2 = DoubleConv(base * 4, base * 2)
        self.up1 = nn.ConvTranspose2d(base * 2, base, 2, 2)
        self.dec1 = DoubleConv(base * 2, base)
        self.head = nn.Conv2d(base, 2 if self.count_head else 1, 1)
        if self.count_head:
            nn.init.constant_(self.head.bias[0], -4.0)
            nn.init.constant_(self.head.bias[1], -6.0)

    def forward(self, values: torch.Tensor) -> torch.Tensor:
        encoded1 = self.enc1(values)
        encoded2 = self.enc2(self.pool(encoded1))
        encoded3 = self.enc3(self.pool(encoded2))
        middle = self.middle(self.pool(encoded3))
        decoded3 = self.dec3(torch.cat([self.up3(middle), encoded3], dim=1))
        decoded2 = self.dec2(torch.cat([self.up2(decoded3), encoded2], dim=1))
        decoded1 = self.dec1(torch.cat([self.up1(decoded2), encoded1], dim=1))
        return self.head(decoded1)


def validate_config(config: Mapping[str, Any], *, expected_zoom: int | None = None) -> None:
    """Fail closed when a Hub config does not describe this inference bundle."""
    if config.get("architecture") != ARCHITECTURE:
        raise ValueError(f"unsupported model architecture: {config.get('architecture')!r}")
    if int(config.get("architecture_version", -1)) != ARCHITECTURE_VERSION:
        raise ValueError(
            f"unsupported architecture version: {config.get('architecture_version')!r}"
        )
    if int(config.get("input_channels", -1)) != 3:
        raise ValueError("model must consume three RGB channels")
    if int(config.get("input_pixels", -1)) != INPUT_PIXELS:
        raise ValueError(f"model must consume {INPUT_PIXELS}x{INPUT_PIXELS} tiles")
    if config.get("input_transform") != "rgb-uint8-divide-255":
        raise ValueError(f"unsupported input transform: {config.get('input_transform')!r}")
    if not bool(config.get("count_head")):
        raise ValueError("accepted model must contain the two-channel count head")
    if float(config.get("count_scale", 0.0)) <= 0:
        raise ValueError("count_scale must be positive")
    threshold = float(config.get("threshold", 0.0))
    if not 0.0 < threshold < 1.0:
        raise ValueError("threshold must lie strictly between zero and one")
    expected_heads = {
        "building_presence": {"channel": 0, "activation": "sigmoid"},
        "building_fractional_count": {
            "channel": 1,
            "activation": "softplus-presence-gated",
        },
    }
    heads = config.get("output_heads")
    if not isinstance(heads, Mapping):
        raise ValueError("model config lacks output_heads")
    for name, expected in expected_heads.items():
        value = heads.get(name)
        if not isinstance(value, Mapping) or any(value.get(key) != item for key, item in expected.items()):
            raise ValueError(f"model config has an incompatible {name!r} output head")
    if expected_zoom is not None:
        variant = str(config.get("dataset_variant", ""))
        if variant != f"z{int(expected_zoom)}":
            raise ValueError(
                f"model variant {variant!r} is incompatible with source zoom {expected_zoom}"
            )


def build_model(config: Mapping[str, Any]) -> UNet:
    """Construct the architecture described by one validated Hub config."""
    validate_config(config)
    return UNet(base=int(config["base"]), count_head=bool(config["count_head"]))


def load_model(
    config: Mapping[str, Any],
    weights_path: str | Path,
    device: str | torch.device,
) -> UNet:
    """Strictly load safetensors weights and return an evaluation-mode model."""
    model = build_model(config)
    model.load_state_dict(load_file(str(weights_path), device="cpu"), strict=True)
    return model.to(torch.device(device)).eval()


def preprocess_rgb_uint8(values: torch.Tensor) -> torch.Tensor:
    """Convert an NCHW uint8 RGB batch to the model's floating input contract."""
    if values.ndim != 4 or values.shape[1] != 3:
        raise ValueError(f"expected NCHW RGB input, got shape {tuple(values.shape)}")
    if values.shape[-2:] != (INPUT_PIXELS, INPUT_PIXELS):
        raise ValueError(
            f"expected {INPUT_PIXELS}x{INPUT_PIXELS} tiles, got {tuple(values.shape[-2:])}"
        )
    if values.dtype != torch.uint8:
        raise ValueError(f"expected uint8 RGB input, got {values.dtype}")
    return values.to(dtype=torch.float32).div_(255.0)


def decode_predictions(
    raw_output: torch.Tensor,
    config: Mapping[str, Any],
) -> dict[str, torch.Tensor]:
    """Decode raw channels into named presence and count-density outputs."""
    validate_config(config)
    if raw_output.ndim != 4 or raw_output.shape[1] != 2:
        raise ValueError(f"expected two model output channels, got {tuple(raw_output.shape)}")
    building_presence = raw_output[:, 0:1].sigmoid()
    building_fractional_count = (
        F.softplus(raw_output[:, 1:2])
        / float(config["count_scale"])
        * building_presence
    )
    return {
        "building_presence": building_presence,
        "building_fractional_count": building_fractional_count,
    }


def threshold_building_presence(
    building_presence: torch.Tensor,
    config: Mapping[str, Any],
) -> torch.Tensor:
    """Apply the accepted config threshold to the named presence output."""
    validate_config(config)
    return building_presence >= float(config["threshold"])

