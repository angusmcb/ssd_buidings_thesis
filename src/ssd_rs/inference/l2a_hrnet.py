"""Inference snapshot of the L2A notebook HRNet (2026-10-11).

Keep the architecture identical to notebooks/train_sentinel2_l2a_16.py;
checkpoint compatibility is tested against the notebook definitions.
"""
from pathlib import Path

import timm
import torch
from torch import nn
from torch.nn import functional as F


def load_checkpoint(path: Path, device="cpu"):
    """Load trusted project weights, refusing the legacy L1C input contract."""
    checkpoint = torch.load(path, map_location="cpu", weights_only=True)
    specification = checkpoint["model"]
    configuration = checkpoint["training_config"]
    if specification != {"backbone": "hrnet_w18", "frames": 4, "in_channels": 12}:
        raise ValueError(f"Expected four-capture L2A HRNet, got {specification}")
    if configuration["capture_indices"] != [0, 1, 2, 3] or configuration["output_scale"] != 4:
        raise ValueError("Checkpoint must use captures 0–3 and the 1 m decoder.")
    model = TemporalHRNet(frames=4, bands=12, pretrained=False,
                          temporal_fusion=configuration.get("temporal_fusion", "broadcast"))
    model.load_state_dict(checkpoint["model_state"], strict=True)
    model.eval().to(device)
    information = {"run_id": checkpoint["run_id"], "step": checkpoint["step"],
                   "threshold": checkpoint["validation"]["best_swept_threshold"]}
    return model, information

class TemporalFusion(nn.Module):
    def __init__(self, channels, frames):
        super().__init__()
        self.depthwise = nn.Conv1d(channels, channels * 4, kernel_size=frames, groups=channels)
        self.pointwise = nn.Conv1d(channels * 4, channels, kernel_size=1)

    def forward(self, values):
        batch, frames, channels, height, width = values.shape
        sequences = values.permute(0, 3, 4, 2, 1).reshape(batch * height * width, channels, frames)
        fused = self.pointwise(F.relu(self.depthwise(sequences)))
        fused = fused.reshape(batch, height, width, channels, 1).permute(0, 4, 3, 1, 2)
        return values + fused

class GoogleTemporalFusion(nn.Module):
    """Paper §5.2: depth multiplier T, reshape before shared C→C mixing."""
    def __init__(self, channels, frames):
        super().__init__()
        self.depthwise = nn.Conv1d(channels, channels * frames, frames, groups=channels)
        self.pointwise = nn.Conv1d(channels, channels, 1)

    def forward(self, values):
        batch, frames, channels, height, width = values.shape
        sequences = values.permute(0, 3, 4, 2, 1).reshape(-1, channels, frames)
        # Grouped convolution emits each channel's T outputs contiguously.
        mixed = self.depthwise(sequences).reshape(-1, channels, frames)
        mixed = self.pointwise(mixed)  # The paper specifies no intervening activation.
        mixed = mixed.reshape(batch, height, width, channels, frames).permute(0, 4, 3, 1, 2)
        return values + mixed

class DecoderBlock(nn.Module):
    def __init__(self, input_channels, width, output_channels):
        super().__init__()
        self.body = nn.Sequential(
            nn.BatchNorm2d(input_channels),
            nn.ReLU(inplace=True),
            nn.Conv2d(input_channels, width, 3, padding=1),
            nn.BatchNorm2d(width),
            nn.ReLU(inplace=True),
            nn.Conv2d(width, width, 3, padding=1),
            nn.BatchNorm2d(width),
            nn.ReLU(inplace=True),
        )
        self.skip = nn.Conv2d(input_channels, width, 1)
        self.upconvolution = nn.ConvTranspose2d(width, output_channels, 2, stride=2)

    def forward(self, values):
        return self.upconvolution(self.body(values) + self.skip(values))

class TemporalHRNet(nn.Module):
    def __init__(self, frames=16, bands=12, pretrained=True, temporal_fusion="broadcast"):
        super().__init__()
        self.frames = frames
        self.temporal_fusion = temporal_fusion
        if temporal_fusion not in {"broadcast", "google"}:
            raise ValueError("Choose broadcast or google temporal fusion.")
        self.encoder = timm.create_model(
            "hrnet_w18", pretrained=pretrained, features_only=True, in_chans=bands
        )
        # Preserve 4 m features for two 2x decoder blocks and a 1 m output.
        self.encoder.conv1.stride = (1, 1)
        self.encoder.conv2.stride = (1, 1)

        widths = self._probe_widths(bands)
        fusion_class = GoogleTemporalFusion if temporal_fusion == "google" else TemporalFusion
        fusion_widths = ({key: value for key, value in widths.items() if "_" in key}
                         if temporal_fusion == "google" else widths)
        self.stage_fusion = nn.ModuleDict({
            stage: nn.ModuleList([fusion_class(width, frames) for width in stage_widths])
            for stage, stage_widths in fusion_widths.items()
        })
        self.decoder = nn.Sequential(
            DecoderBlock(sum(widths["output"]), 360, 180),
            DecoderBlock(180, 180, 90),
            nn.Conv2d(90, 90, 3, padding=1),
            nn.BatchNorm2d(90),
            nn.ReLU(inplace=True),
        )
        self.presence = nn.Conv2d(90, 1, 1)

    def _run(self, module, values):
        return list(module(list(values))) if isinstance(values, (list, tuple)) else module(values)

    def _fuse(self, branches, stage, batch):
        fused = []
        for branch, temporal_fusion in zip(branches, self.stage_fusion[stage]):
            _, channels, height, width = branch.shape
            branch = branch.reshape(batch, self.frames, channels, height, width)
            fused.append(temporal_fusion(branch).reshape(-1, channels, height, width))
        return fused

    def _stage(self, branches, name, batch, fuse, widths):
        if self.temporal_fusion == "broadcast":
            return self._run(getattr(self.encoder, name), branches)
        # Each HRNet module exchanges information between resolution branches;
        # retain the temporal axis and fuse each branch after every module.
        for index, module in enumerate(getattr(self.encoder, name)):
            branches = self._run(module, branches)
            key = f"{name}_{index}"
            if widths is not None:
                widths[key] = [branch.shape[1] for branch in branches]
            if fuse:
                branches = self._fuse(branches, key, batch)
        return branches

    def _stages(self, values, batch=None, fuse=False, widths=None):
        encoder = self.encoder
        values = self._run(nn.Sequential(encoder.conv1, encoder.bn1, encoder.act1), values)
        values = self._run(nn.Sequential(encoder.conv2, encoder.bn2, encoder.act2), values)
        values = self._run(encoder.layer1, values)
        branches = [self._run(transition, values) for transition in encoder.transition1]
        branches = self._stage(branches, "stage2", batch, fuse, widths)
        if widths is not None:
            widths["stage2"] = [branch.shape[1] for branch in branches]
        if fuse and self.temporal_fusion == "broadcast":
            branches = self._fuse(branches, "stage2", batch)

        branches = [
            self._run(
                transition,
                branches[-1] if not isinstance(transition, nn.Identity) else branches[index],
            )
            for index, transition in enumerate(encoder.transition2)
        ]
        branches = self._stage(branches, "stage3", batch, fuse, widths)
        if widths is not None:
            widths["stage3"] = [branch.shape[1] for branch in branches]
        if fuse and self.temporal_fusion == "broadcast":
            branches = self._fuse(branches, "stage3", batch)

        branches = [
            self._run(
                transition,
                branches[-1] if not isinstance(transition, nn.Identity) else branches[index],
            )
            for index, transition in enumerate(encoder.transition3)
        ]
        branches = self._stage(branches, "stage4", batch, fuse, widths)
        if widths is not None:
            widths["output"] = [branch.shape[1] for branch in branches]
        return branches

    def _probe_widths(self, bands):
        widths = {}
        self.eval()
        with torch.no_grad():
            self._stages(torch.zeros(1, bands, 64, 64), widths=widths)
        self.train()
        return widths

    def forward(self, values):
        batch, frames, bands, height, width = values.shape
        if frames != self.frames:
            raise ValueError(f"input has {frames} frames; expected {self.frames}")
        values = values.reshape(batch * frames, bands, height, width).contiguous(
            memory_format=torch.channels_last
        )
        branches = self._stages(values, batch, True)
        output_height, output_width = branches[0].shape[-2:]
        fused = []
        for index, branch in enumerate(branches):
            _, channels, branch_height, branch_width = branch.shape
            branch = branch.reshape(batch, frames, channels, branch_height, branch_width)
            if self.temporal_fusion == "broadcast":
                branch = self.stage_fusion["output"][index](branch)
            branch = branch.mean(dim=1)
            fused.append(
                F.interpolate(
                    branch, size=(output_height, output_width), mode="bilinear", align_corners=False
                )
            )
        return self.presence(self.decoder(torch.cat(fused, dim=1)))
