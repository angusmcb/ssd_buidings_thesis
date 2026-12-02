import os, json, sys, time
from pathlib import Path
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
import imagecodecs
import albumentations as A
import timm
from datasets import load_dataset
from torch.utils.data import DataLoader, WeightedRandomSampler
from torchvision.transforms.v2 import RandomCrop
from torchvision.transforms.v2 import functional as TF
from tqdm.auto import tqdm
DATASET_REPOSITORY = 'angusmcb/sentinel2-l2a-16-gee'
TEMPORAL_FUSION = 'broadcast'
MODEL_ARCHITECTURE = 'hrnet_w18'
IMAGENET_INITIALIZATION = True
STORED_FRAMES = 16
BANDS = 12
NATIVE_SIZE = 50
UPSAMPLED_SIZE = 125
OUTPUT_SCALE = 4
TEACHER_SIZE = 500
DEVICE = 'cuda'
CAPTURE_INDICES = [0, 1, 2, 3]
RANDOM_TRAINING_CAPTURES = False
FRAMES = 4
TRAIN_STEPS = 500000
REPORT_EVERY_STEPS = 5000
BATCH_SIZE = 16
EVAL_BATCH_SIZE = 16
NUM_WORKERS = 4
LEARNING_RATE = 0.0003
LOSS_TYPE = 'bce'
USE_DICE_LOSS = True
DENSE_PIXEL_THRESHOLD = 5000
MEDIUM_PIXEL_THRESHOLD = 500
DENSE_RECORD_FRACTION = 0.5
MEDIUM_RECORD_FRACTION = 0.4
REMAINING_RECORD_FRACTION = 0.09999999999999998
CROP_SIZE = 96
MAX_TRANSLATION_PIXELS = 6
PRESENCE_THRESHOLD = 0.5

def collate_model_records(batch, random_captures=False):
    sentinel2 = np.stack([
        np.frombuffer(imagecodecs.zstd_decode(record["sentinel2_frames"]), dtype=np.uint16)
        .reshape(STORED_FRAMES, BANDS, NATIVE_SIZE, NATIVE_SIZE)[
            np.sort(np.random.choice(STORED_FRAMES, len(CAPTURE_INDICES), replace=False))
            if random_captures else CAPTURE_INDICES
        ]
        for record in batch
    ])
    teacher = np.stack([
        np.asarray(record["building_presence"], dtype=np.uint8) for record in batch
    ])[:, None]
    return {
        "sentinel2": torch.from_numpy(sentinel2),
        "teacher": torch.from_numpy(teacher),
        "area_id": [record["area_id"] for record in batch],
    }


def collate_training_records(records):
    batch = collate_model_records(records, random_captures=RANDOM_TRAINING_CAPTURES)
    # Fresh entropy per batch avoids cloned random streams in forked workers.
    random_generator = np.random.default_rng()
    transform = A.D4(p=1)
    for index in range(len(records)):
        # Sample once: native imagery and teacher have different pixel sizes,
        # which the combined image/mask call would reject.
        group_element = random_generator.choice(["e", "r90", "r180", "r270", "v", "hvt", "h", "t"])
        images = transform.apply_to_images(
            batch["sentinel2"][index].numpy().transpose(0, 2, 3, 1),
            group_element=group_element,
        )
        teacher = transform.apply_to_mask(
            batch["teacher"][index, 0].numpy(), group_element=group_element,
        )
        batch["sentinel2"][index] = torch.from_numpy(
            np.ascontiguousarray(images.transpose(0, 3, 1, 2))
        )
        batch["teacher"][index, 0] = torch.from_numpy(np.ascontiguousarray(teacher))
    return batch


def prepare_batch(batch):
    pixel_values = TF.resize(
        batch["sentinel2"].to(DEVICE, dtype=torch.float32, non_blocking=True) / 10_000,
        [UPSAMPLED_SIZE, UPSAMPLED_SIZE],
    )
    labels = batch["teacher"].to(DEVICE, dtype=torch.float32, non_blocking=True) / 100
    return pixel_values, labels


def random_crop_batch(pixel_values, labels):
    margin = (MAX_TRANSLATION_PIXELS + OUTPUT_SCALE - 1) // OUTPUT_SCALE
    interior = pixel_values[..., margin:-margin, margin:-margin]
    top, left, height, width = RandomCrop.get_params(interior, (CROP_SIZE, CROP_SIZE))
    top += margin
    left += margin
    images = TF.crop(pixel_values, top, left, height, width)
    target_windows = TF.crop(
        labels,
        top * OUTPUT_SCALE - MAX_TRANSLATION_PIXELS,
        left * OUTPUT_SCALE - MAX_TRANSLATION_PIXELS,
        height * OUTPUT_SCALE + 2 * MAX_TRANSLATION_PIXELS,
        width * OUTPUT_SCALE + 2 * MAX_TRANSLATION_PIXELS,
    )
    return images, target_windows


def center_crop_batch(pixel_values, labels):
    top = left = (UPSAMPLED_SIZE - CROP_SIZE) // 2
    images = TF.crop(pixel_values, top, left, CROP_SIZE, CROP_SIZE)
    target_windows = TF.crop(
        labels,
        top * OUTPUT_SCALE - MAX_TRANSLATION_PIXELS,
        left * OUTPUT_SCALE - MAX_TRANSLATION_PIXELS,
        CROP_SIZE * OUTPUT_SCALE + 2 * MAX_TRANSLATION_PIXELS,
        CROP_SIZE * OUTPUT_SCALE + 2 * MAX_TRANSLATION_PIXELS,
    )
    return images, target_windows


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

class TemporalUNet(nn.Module):
    """Compact U-Net with captures stacked as channels and a 4x output decoder."""
    def __init__(self, frames=4, bands=12, pretrained=False):
        super().__init__()
        self.frames = frames
        def block(input_channels, output_channels):
            return nn.Sequential(
                nn.Conv2d(input_channels, output_channels, 3, padding=1, bias=False),
                nn.BatchNorm2d(output_channels), nn.ReLU(inplace=True),
                nn.Conv2d(output_channels, output_channels, 3, padding=1, bias=False),
                nn.BatchNorm2d(output_channels), nn.ReLU(inplace=True),
            )
        self.encoder = nn.ModuleList([
            block(frames * bands, 32), block(32, 64), block(64, 128), block(128, 256),
        ])
        self.decoder = nn.ModuleList([
            block(256 + 128, 128), block(128 + 64, 64), block(64 + 32, 32),
        ])
        self.output_decoder = nn.Sequential(
            nn.Upsample(scale_factor=2, mode="bilinear", align_corners=False), block(32, 16),
            nn.Upsample(scale_factor=2, mode="bilinear", align_corners=False), block(16, 16),
        )
        self.presence = nn.Conv2d(16, 1, 1)

    def forward(self, values):
        batch, frames, bands, height, width = values.shape
        if frames != self.frames:
            raise ValueError(f"input has {frames} frames; expected {self.frames}")
        values = values.reshape(batch, frames * bands, height, width)
        skips = []
        for index, encoder in enumerate(self.encoder):
            if index:
                values = F.max_pool2d(values, 2)
            values = encoder(values)
            skips.append(values)
        for decoder, skip in zip(self.decoder, reversed(skips[:-1])):
            values = F.interpolate(values, size=skip.shape[-2:], mode="bilinear", align_corners=False)
            values = decoder(torch.cat([values, skip], dim=1))
        return self.presence(self.output_decoder(values))

class TemporalResNetUNet(nn.Module):
    """U-Net with a full-resolution ResNet-18 encoder; optional ImageNet weights."""
    def __init__(self, frames=4, bands=12, pretrained=False):
        super().__init__()
        self.frames = frames
        self.encoder = timm.create_model(
            "resnet18.a1_in1k", pretrained=pretrained, features_only=True,
            in_chans=frames * bands, out_indices=(1, 2, 3, 4),
        )
        # Preserve spatial detail while retaining the pretrained convolution weights.
        self.encoder.conv1.stride = (1, 1)
        self.encoder.maxpool = nn.Identity()
        # Shared multispectral approximation to ImageNet input scaling. Apply it
        # in both random and pretrained variants so the comparison is controlled.
        self.input_mean = sum(self.encoder.pretrained_cfg["mean"]) / 3
        self.input_std = sum(self.encoder.pretrained_cfg["std"]) / 3
        def block(input_channels, output_channels):
            return nn.Sequential(
                nn.Conv2d(input_channels, output_channels, 3, padding=1, bias=False),
                nn.BatchNorm2d(output_channels), nn.ReLU(inplace=True),
                nn.Conv2d(output_channels, output_channels, 3, padding=1, bias=False),
                nn.BatchNorm2d(output_channels), nn.ReLU(inplace=True),
            )
        self.decoder = nn.ModuleList([
            block(512 + 256, 128), block(128 + 128, 64), block(64 + 64, 32),
        ])
        self.output_decoder = nn.Sequential(
            nn.Upsample(scale_factor=2, mode="bilinear", align_corners=False), block(32, 16),
            nn.Upsample(scale_factor=2, mode="bilinear", align_corners=False), block(16, 16),
        )
        self.presence = nn.Conv2d(16, 1, 1)

    def forward(self, values):
        batch, frames, bands, height, width = values.shape
        if frames != self.frames:
            raise ValueError(f"input has {frames} frames; expected {self.frames}")
        values = values.reshape(batch, frames * bands, height, width)
        features = self.encoder((values - self.input_mean) / self.input_std)
        values = features[-1]
        for decoder, skip in zip(self.decoder, reversed(features[:-1])):
            values = F.interpolate(values, size=skip.shape[-2:], mode="bilinear", align_corners=False)
            values = decoder(torch.cat([values, skip], dim=1))
        return self.presence(self.output_decoder(values))

def build_model(frames, bands, pretrained=False):
    if MODEL_ARCHITECTURE == "unet":
        if pretrained:
            raise ValueError("The compact U-Net has no ImageNet weights; choose unet_resnet18.")
        return TemporalUNet(frames=frames, bands=bands)
    if MODEL_ARCHITECTURE == "unet_resnet18":
        return TemporalResNetUNet(frames=frames, bands=bands, pretrained=pretrained)
    if MODEL_ARCHITECTURE == "hrnet_w18":
        return TemporalHRNet(frames=frames, bands=bands, pretrained=pretrained,
                             temporal_fusion=TEMPORAL_FUSION)
    raise ValueError(f"Unknown MODEL_ARCHITECTURE: {MODEL_ARCHITECTURE}")


def soft_dice(logits, targets, epsilon=1.0):
    probabilities = logits.float().sigmoid()
    targets = targets.float()
    intersection = (probabilities * targets).sum()
    denominator = probabilities.sum() + targets.sum()
    return 1 - (2 * intersection + epsilon) / (denominator + epsilon)


def align_targets_by_mse(logits, target_windows, return_offsets=False):
    height, width = logits.shape[-2:]
    translations = range(2 * MAX_TRANSLATION_PIXELS + 1)
    best_y = torch.full((len(logits),), MAX_TRANSLATION_PIXELS, dtype=torch.long, device=logits.device)
    best_x = torch.zeros_like(best_y)
    best_x.fill_(MAX_TRANSLATION_PIXELS)
    with torch.no_grad():
        probabilities = logits.detach().float().sigmoid()
        centre = target_windows[..., MAX_TRANSLATION_PIXELS:MAX_TRANSLATION_PIXELS + height,
                                MAX_TRANSLATION_PIXELS:MAX_TRANSLATION_PIXELS + width]
        best_error = (centre - probabilities).square().mean(dim=(1, 2, 3))
        for y in translations:
            candidates = torch.stack(
                [target_windows[..., y : y + height, x : x + width] for x in translations]
            )
            errors = (candidates - probabilities.unsqueeze(0)).square().mean(dim=(2, 3, 4))
            row_error, row_x = errors.min(dim=0)
            better = row_error < best_error
            best_error = torch.minimum(best_error, row_error)
            best_y = torch.where(better, y, best_y)
            best_x = torch.where(better, row_x, best_x)
    batch = torch.arange(len(logits), device=logits.device)[:, None, None]
    rows = best_y[:, None, None] + torch.arange(height, device=logits.device)[None, :, None]
    columns = best_x[:, None, None] + torch.arange(width, device=logits.device)[None, None, :]
    aligned = target_windows[batch, 0, rows, columns].unsqueeze(1)
    if return_offsets:
        return aligned, torch.stack((best_y, best_x), dim=1) - MAX_TRANSLATION_PIXELS
    return aligned


def focal_kld(logits, targets, epsilon=1e-7, gamma=0.25):
    """Paper Eq. (2): pixelwise focal Bernoulli KL(label || prediction)."""
    probabilities = logits.float().sigmoid().clamp(epsilon, 1 - epsilon)
    labels = targets.float().clamp(epsilon, 1 - epsilon)
    divergence = labels * torch.log(labels / probabilities) + (
        1 - labels
    ) * torch.log((1 - labels) / (1 - probabilities))
    return (divergence + epsilon).pow(gamma)


def base_presence_loss(logits, aligned_targets):
    if LOSS_TYPE == "kld":
        return focal_kld(logits, aligned_targets).mean()
    if LOSS_TYPE == "bce":
        return F.binary_cross_entropy_with_logits(logits.float(), aligned_targets.float())
    raise ValueError(f"Unknown LOSS_TYPE: {LOSS_TYPE}")


def presence_loss(logits, aligned_targets):
    loss = base_presence_loss(logits, aligned_targets)
    return loss + soft_dice(logits, aligned_targets) if USE_DICE_LOSS else loss


def validation_threshold_counts(probabilities, target_mask, empty_crops, thresholds):
    # Bin each pixel once instead of scanning the image at every threshold.
    # right=True puts values equal to a threshold in its positive bin (>=).
    bins = torch.bucketize(probabilities.float().contiguous(), thresholds, right=True)
    number_of_bins = len(thresholds) + 1
    return torch.stack([
        torch.bincount(bins.flatten(), minlength=number_of_bins),
        torch.bincount(bins[target_mask], minlength=number_of_bins),
        torch.bincount(bins[empty_crops].flatten(), minlength=number_of_bins),
        torch.bincount(bins.amax(dim=(1, 2, 3))[empty_crops], minlength=number_of_bins),
    ])


@torch.inference_mode()
def evaluate():
    model.eval()
    loss_sum = 0.0
    aligned_bce_sum = unshifted_bce_sum = dice_sum = 0.0
    thresholds = torch.as_tensor(
        np.arange(0.05, 0.81, 0.025, dtype=np.float64).astype(np.float32), device=DEVICE,
    )
    sweep_counts = torch.zeros((4, len(thresholds) + 1), dtype=torch.int64, device=DEVICE)
    records_seen = intersection = union = predicted_positive = target_positive = 0
    unshifted_intersection = unshifted_union = 0
    empty_crops = empty_crops_with_predictions = empty_pixels = empty_predicted_pixels = 0
    for batch in tqdm(eval_dataloader, desc="Validation", leave=False):
        images, target_windows = center_crop_batch(*prepare_batch(batch))
        targets = TF.center_crop(target_windows, [CROP_SIZE * OUTPUT_SCALE] * 2)
        with torch.autocast(DEVICE, dtype=torch.bfloat16, enabled=DEVICE == "cuda"):
            logits = model(images)
            aligned_targets = align_targets_by_mse(logits, target_windows)
            loss = presence_loss(logits, aligned_targets)
        probabilities = logits.sigmoid()
        predictions = probabilities >= PRESENCE_THRESHOLD
        target_mask = aligned_targets >= PRESENCE_THRESHOLD
        unshifted_mask = targets >= PRESENCE_THRESHOLD
        batch_size = len(images)
        loss_sum += loss.item() * batch_size
        # Soft-label BCE uses probabilities continuously, without a mask threshold.
        aligned_bce_sum += F.binary_cross_entropy_with_logits(logits.float(), aligned_targets.float()).item() * batch_size
        unshifted_bce_sum += F.binary_cross_entropy_with_logits(logits.float(), targets.float()).item() * batch_size
        dice_sum += soft_dice(logits, aligned_targets).item() * batch_size
        records_seen += batch_size
        intersection += int((predictions & target_mask).sum())
        union += int((predictions | target_mask).sum())
        predicted_positive += int(predictions.sum())
        target_positive += int(target_mask.sum())

        unshifted_intersection += int((predictions & unshifted_mask).sum())
        unshifted_union += int((predictions | unshifted_mask).sum())

        target_pixels_per_crop = unshifted_mask.sum(dim=(1, 2, 3))
        predicted_pixels_per_crop = predictions.sum(dim=(1, 2, 3))
        empty = target_pixels_per_crop == 0
        sweep_counts += validation_threshold_counts(probabilities, target_mask, empty, thresholds)
        empty_crops += int(empty.sum())
        empty_crops_with_predictions += int((predicted_pixels_per_crop[empty] > 0).sum())
        empty_pixels += int(empty.sum()) * targets.shape[-2] * targets.shape[-1]
        empty_predicted_pixels += int(predicted_pixels_per_crop[empty].sum())

    # Reverse cumulative counts recover exact >=-threshold totals across all batches.
    prediction_counts, intersections, empty_pixel_counts, empty_crop_counts = (
        sweep_counts.flip(1).cumsum(1).flip(1)[:, 1:].cpu().numpy()
    )
    swept_ious = intersections / np.maximum(prediction_counts + target_positive - intersections, 1)
    best_index = int(swept_ious.argmax())  # Prefer the first/lower threshold on ties.
    return {
        "loss": loss_sum / records_seen,
        "aligned_bce": aligned_bce_sum / records_seen,
        "unshifted_bce": unshifted_bce_sum / records_seen,
        "dice_loss": dice_sum / records_seen,
        "best_swept_threshold": float(thresholds[best_index].item()),
        "best_swept_iou": float(swept_ious[best_index]),
        "best_swept_empty_crop_false_positive_rate": float(empty_crop_counts[best_index] / max(empty_crops, 1)),
        "best_swept_empty_pixel_false_positive_rate": float(empty_pixel_counts[best_index] / max(empty_pixels, 1)),
        "empty_crops": empty_crops,
        "validation_crops": records_seen,
        "aligned_iou": intersection / max(union, 1),
        "aligned_precision": intersection / max(predicted_positive, 1),
        "aligned_recall": intersection / max(target_positive, 1),
        "unshifted_iou": unshifted_intersection / max(unshifted_union, 1),
        "empty_crop_false_positive_rate": empty_crops_with_predictions / max(empty_crops, 1),
        "empty_pixel_false_positive_rate": empty_predicted_pixels / max(empty_pixels, 1),
    }


def save_checkpoint(payload, path):
    # Keep the previous complete checkpoint if writing is interrupted.
    temporary_path = path.with_suffix(".tmp")
    torch.save(payload, temporary_path)
    temporary_path.replace(path)


def distributed_training_worker():
    """Entry point exported to a standalone torchrun worker by the notebook."""
    import os
    import sys
    import torch.distributed as distributed
    import torch.distributed.nn.functional as distributed_functions
    from torch.nn.parallel import DistributedDataParallel

    rank = int(os.environ["LOCAL_RANK"])
    gpu_count = int(os.environ["WORLD_SIZE"])
    torch.cuda.set_device(rank)
    torch.set_num_threads(4)
    torch.backends.cudnn.benchmark = True
    distributed.init_process_group("nccl", device_id=torch.device("cuda", rank))
    checkpoint_path = Path(sys.argv[1])
    checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
    training_config = checkpoint["training_config"]
    run_directory = checkpoint_path.parent
    step_directory = run_directory / "steps"
    global_step = checkpoint["step"]
    history = checkpoint["history"]
    best_values, best_steps = checkpoint["best_values"], checkpoint["best_steps"]

    records = load_dataset(DATASET_REPOSITORY, num_proc=1)
    train_dataset = records["train"].select_columns([
        "sentinel2_frames", "building_presence", "area_id",
    ])
    counts = np.asarray(records["train"]["positive_pixels"], dtype=np.int64)
    groups = [counts > DENSE_PIXEL_THRESHOLD,
              (counts > MEDIUM_PIXEL_THRESHOLD) & (counts <= DENSE_PIXEL_THRESHOLD),
              counts <= MEDIUM_PIXEL_THRESHOLD]
    weights = np.zeros(len(counts), dtype=np.float64)
    for group, fraction in zip(groups, [DENSE_RECORD_FRACTION, MEDIUM_RECORD_FRACTION,
                                       REMAINING_RECORD_FRACTION]):
        if fraction > 0 and not group.any():
            raise ValueError("A requested sampling band contains no training records.")
        if group.any():
            weights[group] = fraction / group.sum()
    sampler = WeightedRandomSampler(
        torch.as_tensor(weights, dtype=torch.double), len(counts), replacement=True,
        generator=torch.Generator().manual_seed(42 + rank),
    )
    # Spawn avoids forking a process after CUDA/NCCL initialization.
    loader_options = {"num_workers": NUM_WORKERS, "pin_memory": True,
                      "persistent_workers": NUM_WORKERS > 0}
    if NUM_WORKERS > 0:
        loader_options["multiprocessing_context"] = "spawn"
    train_loader = DataLoader(
        train_dataset, batch_size=BATCH_SIZE, sampler=sampler, drop_last=True,
        collate_fn=collate_training_records, **loader_options,
    )
    if len(train_loader) == 0:
        raise ValueError("Training needs at least BATCH_SIZE records per GPU.")
    if rank == 0:
        eval_loader = DataLoader(
            records["validation"].select_columns([
                "sentinel2_frames", "building_presence", "area_id",
            ]), batch_size=EVAL_BATCH_SIZE, collate_fn=collate_model_records, **loader_options,
        )
    model = build_model(frames=FRAMES, bands=BANDS, pretrained=False)
    if MODEL_ARCHITECTURE == "hrnet_w18":
        # Retained HRNet heads are not used by this notebook's forward path.
        for parameter in model.encoder.incre_modules.parameters():
            parameter.requires_grad_(False)
    model.load_state_dict(checkpoint["model_state"])
    model.to("cuda", memory_format=torch.channels_last)
    optimizer = torch.optim.Adam(model.parameters(), lr=LEARNING_RATE, fused=True)
    optimizer.load_state_dict(checkpoint["optimizer_state"])
    for group in optimizer.param_groups:
        group["fused"] = True
    scaler = torch.amp.GradScaler("cuda", enabled=False)
    scaler.load_state_dict(checkpoint["scaler_state"])
    network = DistributedDataParallel(
        model, device_ids=[rank], static_graph=True, gradient_as_bucket_view=True,
        broadcast_buffers=False,  # Local BatchNorm; rank zero validates and saves its buffers.
    )
    globals()["model"] = model  # evaluate() uses the plain model, without collectives.
    if rank == 0:
        globals()["eval_dataloader"] = eval_loader
        globals()["tqdm"] = lambda iterable, **kwargs: iterable
        print(f"Run {run_directory}: {gpu_count} GPUs, global batch {gpu_count * BATCH_SIZE}, "
              f"starting step {global_step:,}", flush=True)
    torch.manual_seed(42 + rank)
    iterator = None
    train_loss_sum = torch.zeros((), device="cuda")
    records_seen = 0
    distributed.barrier()
    interval_started = time.perf_counter()
    try:
        while global_step < TRAIN_STEPS:
            if iterator is None:
                iterator = iter(train_loader)
            try:
                batch = next(iterator)
            except StopIteration:
                iterator = iter(train_loader)
                batch = next(iterator)
            network.train()
            images, target_windows = random_crop_batch(*prepare_batch(batch))
            optimizer.zero_grad(set_to_none=True)
            with torch.autocast("cuda", dtype=torch.bfloat16):
                logits = network(images)
                targets = align_targets_by_mse(logits, target_windows)
            logits = logits.float()
            loss = base_presence_loss(logits, targets)
            if USE_DICE_LOSS:
                # Global Dice ratio; DDP averages parameter gradients afterwards.
                probabilities = logits.sigmoid()
                statistics = distributed_functions.all_reduce(torch.stack([
                    (probabilities * targets).sum(), probabilities.sum() + targets.sum(),
                ]))
                loss = loss + 1 - (2 * statistics[0] + 1) / (statistics[1] + 1)
            loss.backward()
            # BF16 needs no scaler. Check loss and gradients together before any rank updates.
            gradient_norm = torch.nn.utils.clip_grad_norm_(
                network.parameters(), float("inf"), error_if_nonfinite=False,
            )
            finite_update = (torch.isfinite(loss) & torch.isfinite(gradient_norm)).to(torch.int32)
            distributed.all_reduce(finite_update, op=distributed.ReduceOp.MIN)
            if not int(finite_update):
                raise FloatingPointError("Nonfinite training loss or gradients; stopping before the optimizer update.")
            optimizer.step()
            global_step += 1
            train_loss_sum += loss.detach() * BATCH_SIZE
            records_seen += BATCH_SIZE
            if global_step % REPORT_EVERY_STEPS != 0 and global_step != TRAIN_STEPS:
                continue
            torch.cuda.synchronize()
            training_seconds = torch.tensor(time.perf_counter() - interval_started, device="cuda")
            distributed.all_reduce(training_seconds, op=distributed.ReduceOp.MAX)
            distributed.all_reduce(train_loss_sum)
            # Average local pixelwise losses; global Dice is identical on all ranks.
            mean_train_loss = float(train_loss_sum) / (records_seen * gpu_count)
            distributed.barrier()
            if rank == 0:
                print(f"step {global_step:,}/{TRAIN_STEPS:,}: loss={mean_train_loss:.4f}, "
                      f"{records_seen * gpu_count / float(training_seconds):.2f} records/s; "
                      "validating...", flush=True)
                validation = evaluate()
                row = {"step": global_step, "loss": mean_train_loss,
                       **{f"validation_{key}": value for key, value in validation.items()},
                       "training_seconds": float(training_seconds),
                       "records_per_second": records_seen * gpu_count / float(training_seconds),
                       "learning_rate": optimizer.param_groups[0]["lr"]}
                history.append(row)
                improved = []
                for metric, value in (("validation_loss", validation["loss"]),
                                      ("validation_aligned_iou", validation["aligned_iou"])):
                    better = (value < best_values[metric] if metric == "validation_loss"
                              else value > best_values[metric])
                    if better:
                        best_values[metric], best_steps[metric] = value, global_step
                        improved.append(metric)
                weights_checkpoint = {
                    key: value for key, value in checkpoint.items()
                    if key not in ("optimizer_state", "scaler_state", "history",
                                   "best_values", "best_steps", "model_state", "step", "validation")
                }
                weights_checkpoint.update(
                    model_state={key: value.detach().cpu().clone()
                                 for key, value in model.state_dict().items()},
                    step=global_step, validation=validation,
                )
                save_checkpoint(weights_checkpoint, step_directory / f"step_{global_step:06d}.pt")
                for metric in improved:
                    save_checkpoint(weights_checkpoint, run_directory / f"best_{metric}_checkpoint.pt")
                save_checkpoint({**weights_checkpoint, "optimizer_state": optimizer.state_dict(),
                                 "scaler_state": scaler.state_dict(), "history": history,
                                 "best_values": best_values, "best_steps": best_steps},
                                run_directory / "last_checkpoint.pt")
                pd.DataFrame(history).to_csv(run_directory / "history.csv", index=False)
                print(f"step {global_step:,}: val loss={validation['loss']:.4f}, "
                      f"fixed IoU={validation['aligned_iou']:.4f}, "
                      f"best swept IoU={validation['best_swept_iou']:.4f} "
                      f"at {validation['best_swept_threshold']:.3f}, "
                      f"empty-crop FP={validation['empty_crop_false_positive_rate']:.2%}", flush=True)
            distributed.barrier()
            train_loss_sum.zero_()
            records_seen = 0
            interval_started = time.perf_counter()
    finally:
        distributed.destroy_process_group()


if __name__ == "__main__":
    distributed_training_worker()
