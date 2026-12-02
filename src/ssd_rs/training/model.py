"""The OBT student model and its losses.

Shared HRNet encoder per frame (optional stride-1 stem surgery), cross-time
fusion (interleaved between HRNet stages — the paper's arrangement — or a
single late fusion as the small-GPU fallback), decoder, three heads. The two
fusion modes are CHECKPOINT-INCOMPATIBLE: timm ``features_only`` returns
incre-head features (64->1024 ch), interleaved consumes raw branches
(18/36/72/144). See docs/design_decisions.md §6 for the loss rationale.
"""
from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

from .config import IN_CHANNELS, TrainingConfig
from .geometry import (auxiliary_boundary_loss, auxiliary_distance_loss,
                       boundary_dice_loss, boundary_distance_loss)
from .raster_loss import (presence_gradient_loss,
                          presence_laplacian_pyramid_loss)


def pad_to_hrnet_grid(x: torch.Tensor, multiple: int = 32) -> tuple[torch.Tensor, tuple[int, int]]:
    """Pad bottom/right to a grid HRNet can merge at every resolution.

    With the stride-1 stem, HRNet's multi-resolution additions require input
    dimensions divisible by 32.  Crops such as 256 already satisfy that;
    a full 300-pixel label tile does not (one branch becomes 300 while an
    upsampled branch becomes 304).  Replicating only beyond the requested
    edge preserves the native crop and lets the caller remove the padding
    from its predictions.
    """
    height, width = x.shape[-2:]
    pad_height = (-height) % multiple
    pad_width = (-width) % multiple
    if not (pad_height or pad_width):
        return x, (height, width)
    # ``replicate`` padding supports spatial pads on 4-D tensors, while the
    # temporal input here is 5-D (B, T, C, H, W).
    leading = x.shape[:-3]
    padded = F.pad(x.reshape(-1, *x.shape[-3:]),
                   (0, pad_width, 0, pad_height), mode="replicate")
    return padded.reshape(*leading, *padded.shape[-3:]), (height, width)


class TemporalFusion(nn.Module):
    """Paper's cross-time fusion: per-pixel 1D depth-wise conv across the T
    axis (depth multiplier folded into the point-wise 1x1), residual."""

    def __init__(self, ch, T):
        super().__init__()
        self.dw = nn.Conv1d(ch, ch * 4, kernel_size=T, groups=ch)
        self.pw = nn.Conv1d(ch * 4, ch, kernel_size=1)

    def forward(self, x, frame_valid):  # x: (B, T, C, H, W)
        B, T, Cc, H, W = x.shape
        mask = frame_valid[:, :, None, None, None].to(dtype=x.dtype)
        # The encoder can turn an all-zero padded image into non-zero features
        # through convolutions/BatchNorm. Mask before and after fusion so those
        # positions neither contribute nor reappear in temporal pooling.
        x = x * mask
        v = x.permute(0, 3, 4, 2, 1).reshape(B * H * W, Cc, T)
        f = self.pw(torch.relu(self.dw(v)))  # (BHW, C, 1)
        f = f.reshape(B, H, W, Cc, 1).permute(0, 4, 3, 1, 2)
        return (x + f) * mask  # broadcast residual over valid frames only


class DecoderBlock(nn.Module):
    def __init__(self, cin, cout, upsample):
        super().__init__()
        self.body = nn.Sequential(
            nn.BatchNorm2d(cin),
            nn.ReLU(inplace=True),
            nn.Conv2d(cin, cout, 3, padding=1),
            nn.BatchNorm2d(cout),
            nn.ReLU(inplace=True),
            nn.Conv2d(cout, cout, 3, padding=1),
        )
        self.skip = nn.Conv2d(cin, cout, 1)
        self.up = nn.ConvTranspose2d(cout, cout, 2, stride=2) if upsample else nn.Identity()

    def forward(self, x):
        return self.up(self.body(x) + self.skip(x))


class HighResolutionPresenceDecoder(nn.Module):
    """Pixel-aligned residual presence path with a native-resolution skip.

    The existing decoder first bilinearly resizes every HRNet scale to the
    output grid and mixes them together. This path retains a direct route from
    HRNet's native highest-resolution stream, while also seeing the existing
    decoder feature. GroupNorm avoids adding batch-statistic dependence to
    the small physical batches used by stride-1 training.
    """

    def __init__(self, decoder_channels: int, lateral_channels: int,
                 channels: int = 64):
        super().__init__()
        self.decoder_projection = nn.Conv2d(decoder_channels, channels, 1)
        self.lateral_projection = nn.Conv2d(lateral_channels, channels, 1)
        self.refine = nn.Sequential(
            nn.GroupNorm(8, channels),
            nn.SiLU(inplace=True),
            nn.Conv2d(channels, channels, 3, padding=1),
            nn.GroupNorm(8, channels),
            nn.SiLU(inplace=True),
            nn.Conv2d(channels, channels, 3, padding=1),
        )
        self.output = nn.Conv2d(channels, 1, 1)
        # Adding this module to a mature checkpoint must not perturb its first
        # prediction. Gradients train the output immediately; the rest of the
        # branch starts receiving gradients after that zero layer moves.
        nn.init.zeros_(self.output.weight)
        nn.init.zeros_(self.output.bias)

    def forward(self, decoder: torch.Tensor,
                high_resolution: torch.Tensor) -> torch.Tensor:
        seed = (
            self.decoder_projection(decoder)
            + self.lateral_projection(high_resolution)
        )
        return self.output(seed + self.refine(seed))


class OBTStudent(nn.Module):
    """Shared HRNet encoder over the frame stack, temporal fusion, decoder,
    three heads.

    fusion="interleaved" (paper): temporal fusion is applied BETWEEN the HRNet
    stages, so spatial feature extraction repeatedly reacts to temporally
    mixed features (early stages: phenology/shadows; later stages: persistent
    geometry). Fusion couples the frames, so memory is managed by
    checkpointing each STAGE rather than frame chunks.

    fusion="late" (small-GPU fallback): each frame is encoded independently,
    with one cross-time fusion at each encoder output level.

    Both modes end the same way: mean over time per level, concatenate the
    upsampled levels, decode, three heads. (Known checkpointing wart either
    way: BatchNorm running statistics update twice per step under recompute.)
    """

    def __init__(
        self, T=32, n_up=0, backbone="hrnet_w18", stride1=True,
        fusion="late", pretrained=True, count_target_scale=100.0,
        geometry_auxiliary_heads=False, high_resolution_decoder=False,
    ):
        super().__init__()
        import timm

        self.T = T
        self.fusion = fusion
        self.count_target_scale = count_target_scale
        self.geometry_auxiliary_heads = geometry_auxiliary_heads
        self.high_resolution_decoder = high_resolution_decoder
        print("building encoder" + (" (loading ImageNet weights)..." if pretrained else "..."))
        enc = timm.create_model(
            backbone, pretrained=pretrained, features_only=True, in_chans=IN_CHANNELS
        )
        if stride1:
            # paper: remove the 4x stem downsampling (stride 2 -> 1 twice).
            # Runs every layer at full crop resolution: ~16x the compute and
            # memory -> A100-class. Smaller GPUs keep the standard stem
            # (features are upsampled to input size before the decoder).
            enc.conv1.stride = (1, 1)
            enc.conv2.stride = (1, 1)
        self.enc = enc
        print("encoder ready")

        if fusion == "interleaved":
            stage_widths = self._probe_stage_widths()
            self.fuse_mid = nn.ModuleDict({
                stage: nn.ModuleList(
                    [TemporalFusion(width, T) for width in widths])
                for stage, widths in stage_widths.items() if stage != "out"
            })
            output_channels = stage_widths["out"]
        else:
            output_channels = enc.feature_info.channels()
        self.fuse = nn.ModuleList(
            [TemporalFusion(width, T) for width in output_channels])

        widths = [360, 180, 90][: max(1, n_up)] if n_up else [90]
        cin = sum(output_channels)
        blocks = []
        for k, wd in enumerate(widths):
            blocks.append(DecoderBlock(cin, wd, upsample=k < n_up))
            cin = wd
        self.dec = nn.Sequential(*blocks)
        if high_resolution_decoder:
            self.high_resolution_presence_decoder = HighResolutionPresenceDecoder(
                decoder_channels=cin,
                lateral_channels=output_channels[0],
            )
        self.heads = nn.ModuleDict(
            {
                "presence": nn.Conv2d(cin, 1, 1),
                "count": nn.Conv2d(cin, 1, 1),
                "height": nn.Conv2d(cin, 1, 1),
            }
        )
        if geometry_auxiliary_heads:
            self.geometry_refine = nn.Sequential(
                nn.Conv2d(cin, cin, 3, padding=1),
                nn.ReLU(inplace=True),
                nn.Conv2d(cin, cin, 3, padding=1),
                nn.ReLU(inplace=True),
            )
            self.heads["boundary"] = nn.Conv2d(cin, 1, 1)
            self.heads["distance"] = nn.Conv2d(cin, 1, 1)
            self.heads["presence_geometry"] = nn.Conv2d(cin, 1, 1)
            # Preserve the source checkpoint's presence prediction exactly at
            # initialization. The new branch contributes only after learning.
            nn.init.zeros_(self.heads["presence_geometry"].weight)
            nn.init.zeros_(self.heads["presence_geometry"].bias)
        # A 4 m count pixel stores *mean* native centroid density.  With the
        # 64x area correction applied only to integrated totals, one building
        # across a 128x128 crop is about 1e-6 per output cell.  Start near
        # that sparse density rather than predicting hundreds of buildings at
        # the first tile-total loss evaluation.
        nn.init.constant_(self.heads["count"].bias, -9.0)

    # ------------------------------------------------ interleaved plumbing

    def _run_stage(self, module, inputs, row_valid=None):
        """Run one HRNet stage, checkpointed during training. HRNet stages
        take and return LISTS of branch tensors, so they are unpacked to
        star-args for the checkpoint machinery. Invalid (padded) frame rows
        are excluded before every BatchNorm-bearing module, then scattered
        back as zero rows for temporal fusion."""
        from torch.utils.checkpoint import checkpoint

        if row_valid is not None and not bool(row_valid.all()):
            source = inputs[0] if isinstance(inputs, (list, tuple)) else inputs
            indices = row_valid.nonzero(as_tuple=False).flatten()
            compact = ([part.index_select(0, indices) for part in inputs]
                       if isinstance(inputs, (list, tuple))
                       else inputs.index_select(0, indices))
            compact_outputs = self._run_stage(module, compact)

            def scatter(output):
                full = output.new_zeros((source.shape[0], *output.shape[1:]))
                return full.index_copy(0, indices, output)

            if isinstance(compact_outputs, (list, tuple)):
                return [scatter(output) for output in compact_outputs]
            return scatter(compact_outputs)

        if isinstance(inputs, (list, tuple)):
            if self.training:
                outputs = checkpoint(
                    lambda *branches: tuple(module(list(branches))),
                    *inputs, use_reentrant=False)
            else:
                outputs = module(list(inputs))
            return list(outputs)
        if self.training:
            return checkpoint(module, inputs, use_reentrant=False)
        return module(inputs)

    def _fuse_branches(self, branches, stage, batch, frame_valid):
        fused = []
        for branch, module in zip(branches, self.fuse_mid[stage]):
            rows, channels, height, width = branch.shape
            mixed = module(
                branch.reshape(batch, self.T, channels, height, width), frame_valid,
            )
            fused.append(mixed.reshape(rows, channels, height, width))
        return fused

    def _staged(self, flat, batch=None, apply_fusion=False, collect=None,
                frame_valid=None):
        """Mirror timm HRNet's stages() so temporal fusion can be interleaved
        between the stages (bypasses the features_only forward)."""
        e = self.enc
        row_valid = frame_valid.reshape(-1) if frame_valid is not None else None
        x = self._run_stage(nn.Sequential(e.conv1, e.bn1, e.act1), flat, row_valid)
        x = self._run_stage(nn.Sequential(e.conv2, e.bn2, e.act2), x, row_valid)
        x = self._run_stage(e.layer1, x, row_valid)
        branches = [self._run_stage(transition, x, row_valid) for transition in e.transition1]
        branches = self._run_stage(e.stage2, branches, row_valid)
        if collect is not None:
            collect["stage2"] = [b.shape[1] for b in branches]
        if apply_fusion:
            branches = self._fuse_branches(branches, "stage2", batch, frame_valid)
        branches = [self._run_stage(
            t, branches[-1] if not isinstance(t, nn.Identity) else branches[i], row_valid,
        ) for i, t in enumerate(e.transition2)]
        branches = self._run_stage(e.stage3, branches, row_valid)
        if collect is not None:
            collect["stage3"] = [b.shape[1] for b in branches]
        if apply_fusion:
            branches = self._fuse_branches(branches, "stage3", batch, frame_valid)
        branches = [self._run_stage(
            t, branches[-1] if not isinstance(t, nn.Identity) else branches[i], row_valid,
        ) for i, t in enumerate(e.transition3)]
        branches = self._run_stage(e.stage4, branches, row_valid)
        if collect is not None:
            collect["out"] = [b.shape[1] for b in branches]
        return branches

    def _probe_stage_widths(self):
        """Branch channel counts at each fusion point, discovered by a tiny
        dry run — robust to timm version and backbone width differences."""
        widths: dict = {}
        was_training = self.training
        self.eval()
        with torch.no_grad():
            self._staged(torch.zeros(1, IN_CHANNELS, 64, 64), collect=widths)
        self.train(was_training)
        print("stage widths:", widths)
        return widths

    def _encode_masked(self, flat, row_valid):
        """Encode only genuine frame rows, then restore the B×T layout."""
        if bool(row_valid.all()):
            return list(self.enc(flat))
        indices = row_valid.nonzero(as_tuple=False).flatten()
        compact_features = self.enc(flat.index_select(0, indices))
        features = []
        for compact in compact_features:
            full = compact.new_zeros((flat.shape[0], *compact.shape[1:]))
            features.append(full.index_copy(0, indices, compact))
        return features

    def forward(self, x, frame_valid):  # (B, T, IN_CHANNELS, H, W)
        B, T, channels, H, W = x.shape
        if frame_valid.shape != (B, T):
            raise ValueError(f"frame-validity mask has {frame_valid.shape}, expected {(B, T)}")
        if not frame_valid.any(1).all():
            raise ValueError("every sample must contain at least one valid frame")
        x, requested_size = pad_to_hrnet_grid(x)
        H, W = x.shape[-2:]
        flat = x.reshape(B * T, channels, H, W)
        if self.fusion == "interleaved":
            feats = self._staged(
                flat, batch=B, apply_fusion=True, frame_valid=frame_valid,
            )
        else:
            feats = self._encode_masked(flat, frame_valid.reshape(-1))
        fused = []
        mask = frame_valid[:, :, None, None, None].to(dtype=x.dtype)
        valid_count = mask.sum(1).clamp_min(1)
        for f, fu in zip(feats, self.fuse):
            _, c, h, w = f.shape
            f = fu(f.reshape(B, T, c, h, w), frame_valid)
            f = f.sum(1) / valid_count  # mask-aware temporal mean fusion
            fused.append(F.interpolate(f, size=(H, W), mode="bilinear", align_corners=False))
        z = self.dec(torch.cat(fused, 1))
        z = F.interpolate(z, size=(H, W), mode="bilinear", align_corners=False)
        output_slice = (..., slice(0, requested_size[0]), slice(0, requested_size[1]))
        presence = self.heads["presence"](z)
        if self.high_resolution_decoder:
            presence = presence + self.high_resolution_presence_decoder(
                z, fused[0])
        result = {
            # presence as raw LOGITS (sigmoid is applied in the loss / eval /
            # viz). Returning probabilities here forced the loss to reconstruct
            # logits and underflowed under fp16 — a source of the NaNs.
            "presence": presence[output_slice],
            "count": (F.softplus(self.heads["count"](z)) / self.count_target_scale)[output_slice],
            "height": F.softplus(self.heads["height"](z))[output_slice],
        }
        if self.geometry_auxiliary_heads:
            geometry = self.geometry_refine(z)
            result["presence"] = (
                presence + self.heads["presence_geometry"](geometry)
            )[output_slice]
            result["boundary"] = self.heads["boundary"](geometry)[output_slice]
            result["distance"] = torch.tanh(
                self.heads["distance"](geometry))[output_slice]
        return result


def soft_dice(logits, y, mask=None, eps=1.0):
    """1 - soft Dice overlap on probabilities. Imbalance-robust: it cares
    only about overlap with the (rare) building mass, not the sea of correct
    background zeros, so predicting 0 everywhere does not minimise it."""
    p = torch.sigmoid(logits)
    if mask is not None:
        p = p * mask
        y = y * mask
    num = 2 * (p * y).sum((1, 2, 3)) + eps
    den = p.sum((1, 2, 3)) + y.sum((1, 2, 3)) + eps
    return (1 - num / den).mean()


def loss_fn(out, y, config: TrainingConfig):
    # BCE and KL have the same minimizer for a fixed soft target.  Keep the
    # logits formulation and do not distort uncalibrated OBT confidences by
    # default with a large positive class weight.
    logits = out["presence"].float()
    yl = y[:, 0:1].float()
    supervision = (
        y[:, 3:4].float().clamp(0, 1)
        if y.shape[1] >= 4 else torch.ones_like(yl)
    )
    pw = None if config.pos_weight is None else torch.tensor(
        config.pos_weight, device=logits.device)
    bce_map = F.binary_cross_entropy_with_logits(
        logits, yl, pos_weight=pw, reduction="none")
    bce = (bce_map * supervision).sum() / supervision.sum().clamp(1)
    dice = soft_dice(logits, yl, supervision)
    probability = torch.sigmoid(logits)
    brier = (
        (probability - yl).square() * supervision
    ).sum() / supervision.sum().clamp(1)
    gradient = logits.new_zeros(())
    if config.presence_gradient_loss_weight:
        gradient = presence_gradient_loss(probability, yl, supervision)
    laplacian = logits.new_zeros(())
    if config.presence_laplacian_loss_weight:
        laplacian = presence_laplacian_pyramid_loss(
            probability, yl, supervision)
    boundary = logits.new_zeros(())
    if config.boundary_loss_weight:
        boundary = boundary_dice_loss(
            probability, yl, supervision,
            threshold=config.boundary_presence_threshold,
            radius=config.boundary_radius,
        )
    distance = logits.new_zeros(())
    if config.boundary_distance_loss_weight:
        distance = boundary_distance_loss(
            probability, yl, supervision,
            threshold=config.boundary_presence_threshold,
            boundary_radius=config.boundary_radius,
            max_distance=config.boundary_distance_radius,
        )
    auxiliary_boundary = logits.new_zeros(())
    auxiliary_boundary_bce = logits.new_zeros(())
    auxiliary_boundary_dice = logits.new_zeros(())
    auxiliary_distance = logits.new_zeros(())
    if config.geometry_auxiliary_heads:
        if "boundary" not in out or "distance" not in out:
            raise ValueError(
                "geometry_auxiliary_heads requires boundary and distance outputs")
        if config.boundary_head_loss_weight:
            (auxiliary_boundary, auxiliary_boundary_bce,
             auxiliary_boundary_dice) = auxiliary_boundary_loss(
                out["boundary"], yl, supervision,
                threshold=config.boundary_presence_threshold,
                radius=config.boundary_radius,
            )
        if config.distance_head_loss_weight:
            auxiliary_distance = auxiliary_distance_loss(
                out["distance"], yl, supervision,
                threshold=config.boundary_presence_threshold,
                boundary_radius=config.boundary_radius,
                max_distance=config.boundary_distance_radius,
            )
    presence = (
        bce
        + config.soft_dice_loss_weight * dice
        + config.brier_loss_weight * brier
        + config.presence_gradient_loss_weight * gradient
        + config.presence_laplacian_loss_weight * laplacian
        + config.boundary_loss_weight * boundary
        + config.boundary_distance_loss_weight * distance
        + config.boundary_head_loss_weight * auxiliary_boundary
        + config.distance_head_loss_weight * auxiliary_distance
    )

    target_count = y[:, 1:2].float()
    count_pixel_map = F.smooth_l1_loss(
        out["count"] * config.count_target_scale,
        target_count * config.count_target_scale,
        reduction="none",
    )
    count_pixel = (
        count_pixel_map * supervision
    ).sum() / supervision.sum().clamp(1)
    # Each 4 m output pixel is the mean over 8x8 native count-density cells.
    # Convert map integrals back to estimated buildings for the tile loss.
    factor = config.count_cell_area_factor
    count_tile = F.smooth_l1_loss(
        torch.log1p((out["count"] * supervision).sum((1, 2, 3)) * factor),
        torch.log1p((target_count * supervision).sum((1, 2, 3)) * factor),
    )
    count = count_pixel + config.count_tile_loss_weight * count_tile
    count_delta = logits.new_zeros(())
    count_delta_mae = logits.new_zeros(())
    count_delta_bias = logits.new_zeros(())
    if config.paired_count_loss_weight:
        if out["count"].shape[0] % 2:
            raise ValueError(
                "paired count loss requires adjacent records in an even batch")
        predicted_total = (
            out["count"] * supervision
        ).sum((1, 2, 3)) * factor
        target_total = (
            target_count * supervision
        ).sum((1, 2, 3)) * factor
        predicted_pairs = predicted_total.reshape(-1, 2)
        target_pairs = target_total.reshape(-1, 2)
        predicted_delta = predicted_pairs[:, 1] - predicted_pairs[:, 0]
        target_delta = target_pairs[:, 1] - target_pairs[:, 0]
        delta_error = predicted_delta - target_delta
        count_delta = F.huber_loss(
            predicted_delta / config.paired_count_delta_scale,
            target_delta / config.paired_count_delta_scale,
            delta=1.0,
        )
        count_delta_mae = delta_error.abs().mean()
        count_delta_bias = delta_error.mean()

    hmask = (y[:, 2:3] > 0).float() * supervision  # zero loss where missing
    height = (
        F.huber_loss(out["height"], y[:, 2:3], reduction="none") * hmask
    ).sum() / hmask.sum().clamp(1)
    total = (config.presence_loss_weight * presence
             + config.count_loss_weight * count
             + config.paired_count_loss_weight * count_delta
             + config.height_loss_weight * height)
    return total, {
        "bce": bce.item(),
        "dice": dice.item(),
        "brier": brier.item(),
        "gradient": gradient.item(),
        "laplacian": laplacian.item(),
        "boundary": boundary.item(),
        "boundary_distance": distance.item(),
        "aux_boundary": auxiliary_boundary.item(),
        "aux_boundary_bce": auxiliary_boundary_bce.item(),
        "aux_boundary_dice": auxiliary_boundary_dice.item(),
        "aux_distance": auxiliary_distance.item(),
        "count_px": count_pixel.item(),
        "count_tile": count_tile.item(),
        "count_delta": count_delta.item(),
        "count_delta_mae": count_delta_mae.item(),
        "count_delta_bias": count_delta_bias.item(),
        "height": height.item(),
    }
