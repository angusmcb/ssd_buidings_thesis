"""Evaluation and cautious refinement of HR building instance models."""
from __future__ import annotations

import hashlib
import json
import math
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image, ImageDraw

from ssd_rs.datasets import hot_hr


DEFAULT_THRESHOLDS = (0.05, 0.10, 0.25, 0.50, 0.75)
SEMANTIC_THRESHOLDS = (0.10, 0.25, 0.50, 0.75, 0.90)


def load_esri_africa_model(
    checkpoint: Path,
    device,
    *,
    image_size: int = 400,
    max_detections: int = 300,
):
    """Load the official Esri Africa Mask R-CNN in plain torchvision."""
    import torch
    from torchvision.models.detection import maskrcnn_resnet50_fpn

    model = maskrcnn_resnet50_fpn(
        weights=None,
        weights_backbone=None,
        num_classes=2,
        min_size=image_size,
        max_size=image_size,
        box_score_thresh=0.0,
        box_detections_per_img=max_detections,
    )
    state = torch.load(
        checkpoint, map_location="cpu", weights_only=True)
    model.load_state_dict(state, strict=True)
    return model.to(device)


def load_spacenet_rio_model(checkpoint: Path, device):
    """Load the Apache-2.0 residual U-Net published with SpaceNet Rio weights."""
    import torch
    from safetensors.torch import load_file

    class ResidualBlock(torch.nn.Module):
        def __init__(self, input_channels, output_channels):
            super().__init__()
            self.conv = torch.nn.Sequential(
                torch.nn.Conv2d(
                    input_channels, output_channels, 3, padding=1, bias=False),
                torch.nn.BatchNorm2d(output_channels),
                torch.nn.ReLU(inplace=True),
                torch.nn.Conv2d(
                    output_channels, output_channels, 3, padding=1, bias=False),
                torch.nn.BatchNorm2d(output_channels),
            )
            self.skip = torch.nn.Conv2d(
                input_channels, output_channels, 1, bias=False)

        def forward(self, value):
            return torch.relu(self.conv(value) + self.skip(value))

    class Encoder(torch.nn.Module):
        def __init__(self, input_channels, output_channels):
            super().__init__()
            self.conv = ResidualBlock(input_channels, output_channels)

        def forward(self, value):
            return self.conv(value)

    class Decoder(torch.nn.Module):
        def __init__(self, input_channels, output_channels):
            super().__init__()
            self.up = torch.nn.ConvTranspose2d(
                input_channels, output_channels, 2, stride=2)
            self.conv = ResidualBlock(input_channels, output_channels)

        def forward(self, value, skip):
            value = self.up(value)
            value = torch.cat([value, skip], dim=1)
            return self.conv(value)

    class SpaceNetRioUNet(torch.nn.Module):
        def __init__(self):
            super().__init__()
            channels = (64, 128, 256, 512)
            inputs = (3,) + channels[:-1]
            self.encoders = torch.nn.ModuleList(
                Encoder(before, after)
                for before, after in zip(inputs, channels))
            self.bottleneck = ResidualBlock(512, 1024)
            self.decoders = torch.nn.ModuleList([
                Decoder(1024, 512),
                Decoder(512, 256),
                Decoder(256, 128),
                Decoder(128, 64),
            ])
            self.head = torch.nn.Conv2d(64, 2, 1)
            self.pool = torch.nn.MaxPool2d(2)
            self.dropout = torch.nn.Dropout2d(0.1)

        def forward(self, value):
            skips = []
            for encoder in self.encoders:
                value = encoder(value)
                skips.append(value)
                value = self.pool(value)
            value = self.dropout(self.bottleneck(value))
            for decoder, skip in zip(self.decoders, reversed(skips)):
                value = decoder(value, skip)
            return self.head(value)

    model = SpaceNetRioUNet()
    model.load_state_dict(load_file(str(checkpoint), device="cpu"), strict=True)
    return model.to(device)


def _prediction_mask(output: dict, threshold: float) -> tuple[np.ndarray, int]:
    scores = output["scores"].detach().cpu().numpy()
    selected = np.flatnonzero(scores >= threshold)
    if not len(selected):
        shape = tuple(output["masks"].shape[-2:])
        return np.zeros(shape, dtype=bool), 0
    masks = output["masks"][selected, 0].detach().cpu().numpy() >= 0.5
    nonempty = masks.reshape(len(masks), -1).sum(1) >= 4
    masks = masks[nonempty]
    return (
        masks.any(0) if len(masks)
        else np.zeros(tuple(output["masks"].shape[-2:]), dtype=bool),
        int(len(masks)),
    )


def _instance_predictor(model, device):
    """Mask R-CNN: one thresholded instance mask plus its instance count."""
    def predict(image):
        output = model([image.to(device)])[0]
        return lambda threshold, valid: _prediction_mask(output, threshold)
    return predict


def _semantic_predictor(model, device):
    """Two-class semantic model: thresholded probability, components counted."""
    from scipy.ndimage import label

    def predict(image):
        probability = model(
            image[None].to(device)).softmax(1)[0, 1].cpu().numpy()

        def at(threshold, valid):
            predicted = probability >= threshold
            return predicted, int(label(np.logical_and(predicted, valid))[1])
        return at
    return predict


def _evaluate(model, dataset_path: Path, split: str, predictor_factory,
              thresholds, limit: int | None) -> tuple[dict, dict]:
    """Score fixed thresholds within validated task pixels.

    ``predictor_factory(model, device)`` returns a per-image callable, which in
    turn yields ``(mask, count)`` for a threshold — the only thing that differs
    between the instance and semantic models.
    """
    import torch

    dataset = hot_hr.HRHotTeacherDataset(dataset_path, split=split, limit=limit)
    totals = {
        float(threshold): {"tp": 0, "fp": 0, "fn": 0, "sample_iou": [],
                           "count_error": [], "rows": []}
        for threshold in thresholds
    }
    model.eval()
    with torch.inference_mode():
        for position in range(len(dataset)):
            image, target = dataset[position]
            at_threshold = predictor_factory(image)
            truth = target[0].numpy() > 0
            valid = target[3].numpy() > 0
            record = dataset.index.iloc[position]
            target_count = int(record.building_count)
            for threshold, values in totals.items():
                predicted, predicted_count = at_threshold(threshold, valid)
                tp = int(np.logical_and(predicted, truth)[valid].sum())
                fp = int(np.logical_and(predicted, ~truth)[valid].sum())
                fn = int(np.logical_and(~predicted, truth)[valid].sum())
                union = tp + fp + fn
                sample_iou = tp / union if union else 1.0
                values["tp"] += tp
                values["fp"] += fp
                values["fn"] += fn
                values["sample_iou"].append(sample_iou)
                values["count_error"].append(predicted_count - target_count)
                values["rows"].append({
                    "record_id": record.record_id,
                    "project_id": int(record.project_id),
                    "target_count": target_count,
                    "predicted_count": predicted_count,
                    "iou": sample_iou,
                })

    summary, rows = {}, {}
    for threshold, values in totals.items():
        tp, fp, fn = values["tp"], values["fp"], values["fn"]
        errors = np.asarray(values["count_error"], dtype=np.float64)
        summary[str(threshold)] = {
            "records": len(values["sample_iou"]),
            "micro_iou": tp / max(tp + fp + fn, 1),
            "micro_dice": 2 * tp / max(2 * tp + fp + fn, 1),
            "precision": tp / max(tp + fp, 1),
            "recall": tp / max(tp + fn, 1),
            "mean_sample_iou": float(np.mean(values["sample_iou"])),
            "count_mae": float(np.mean(np.abs(errors))),
            "count_bias": float(np.mean(errors)),
        }
        rows[threshold] = values["rows"]
    return summary, rows


def evaluate_split(
    model,
    dataset_path: Path,
    split: str,
    device,
    *,
    thresholds=DEFAULT_THRESHOLDS,
    limit: int | None = None,
) -> tuple[dict, dict[float, list[dict]]]:
    """Evaluate a Mask R-CNN's score thresholds within validated task pixels."""
    return _evaluate(model, dataset_path, split,
                     _instance_predictor(model, device), thresholds, limit)


def evaluate_semantic_split(
    model,
    dataset_path: Path,
    split: str,
    device,
    *,
    thresholds=SEMANTIC_THRESHOLDS,
    limit: int | None = None,
) -> dict:
    """Evaluate a two-class semantic model within validated task pixels."""
    return _evaluate(model, dataset_path, split,
                     _semantic_predictor(model, device), thresholds, limit)[0]


def best_threshold(summary: dict) -> float:
    return float(max(
        summary.items(), key=lambda item: item[1]["micro_iou"])[0])


def _write_atlas(model, dataset_path: Path, split: str, predictor_factory,
                 destination: Path, *, threshold: float, records: int,
                 columns: int, show_predicted_count: bool) -> None:
    """RGB/target/prediction QC atlas: red false positive, blue missed truth,
    green agreement, unvalidated pixels dimmed."""
    import torch

    dataset = hot_hr.HRHotTeacherDataset(dataset_path, split=split)
    counts = dataset.index.building_count.to_numpy()
    positive = np.flatnonzero(counts > 0).tolist()
    empty = np.flatnonzero(counts == 0).tolist()
    empty_count = min(max(records // 4, 1), len(empty))
    positions = (positive[:max(records - empty_count, 0)]
                 + empty[:empty_count])[:records]
    tiles = []
    model.eval()
    with torch.inference_mode():
        for position in positions:
            image, target = dataset[position]
            truth = target[0].numpy() > 0
            valid = target[3].numpy() > 0
            predicted, predicted_count = predictor_factory(image)(threshold, valid)
            canvas = np.clip(np.moveaxis(image.numpy(), 0, -1) * 255,
                             0, 255).astype(np.uint8)
            canvas[~valid] = (canvas[~valid] * 0.25).astype(np.uint8)
            canvas[np.logical_and(predicted, ~truth)] = [230, 45, 35]
            canvas[np.logical_and(truth, ~predicted)] = [40, 90, 230]
            canvas[np.logical_and(truth, predicted)] = [40, 210, 80]
            tile = Image.fromarray(canvas)
            draw = ImageDraw.Draw(tile)
            caption = f"truth {int(counts[position])}"
            if show_predicted_count:
                caption += f" pred {predicted_count}"
            draw.rectangle((0, 0, 150 if show_predicted_count else 105, 13),
                           fill=(0, 0, 0))
            draw.text((2, 2), caption, fill=(255, 255, 255))
            tiles.append(tile)
    rows = math.ceil(len(tiles) / columns)
    atlas = Image.new(
        "RGB", (columns * hot_hr.TILE_PIXELS, rows * hot_hr.TILE_PIXELS),
        "black")
    for index, tile in enumerate(tiles):
        atlas.paste(
            tile,
            ((index % columns) * hot_hr.TILE_PIXELS,
             (index // columns) * hot_hr.TILE_PIXELS))
    destination.parent.mkdir(parents=True, exist_ok=True)
    atlas.save(destination)


def write_semantic_atlas(
    model,
    dataset_path: Path,
    split: str,
    device,
    destination: Path,
    *,
    threshold: float,
    records: int = 16,
    columns: int = 4,
) -> None:
    """QC atlas for a two-class semantic model."""
    _write_atlas(model, dataset_path, split,
                 _semantic_predictor(model, device), destination,
                 threshold=threshold, records=records, columns=columns,
                 show_predicted_count=False)


def write_atlas(
    model,
    dataset_path: Path,
    split: str,
    device,
    destination: Path,
    *,
    threshold: float,
    records: int = 16,
    columns: int = 4,
) -> None:
    """QC atlas for an instance model, captioned with its detection count."""
    _write_atlas(model, dataset_path, split,
                 _instance_predictor(model, device), destination,
                 threshold=threshold, records=records, columns=columns,
                 show_predicted_count=True)


class DetectionTrainingDataset:
    """Full-validity HR rows converted to torchvision instance targets."""

    def __init__(
        self,
        dataset_path: Path,
        *,
        split: str = "train",
        min_valid_fraction: float = 0.95,
        horizontal_flip: bool = True,
    ):
        import torch

        shards, _ = hot_hr.load_local_dataset(dataset_path)
        index = pd.read_parquet(Path(dataset_path) / "index.parquet")
        keep = index.split.eq(split) & (
            index.valid_pixels >=
            min_valid_fraction * hot_hr.TILE_PIXELS ** 2)
        positions = np.flatnonzero(keep.to_numpy())
        if not len(positions):
            raise ValueError("no sufficiently full-validity training records")
        self.arrow = shards.select(positions.tolist())
        self.index = index.iloc[positions].reset_index(drop=True)
        self.horizontal_flip = horizontal_flip

    def __len__(self):
        return len(self.arrow)

    def __getitem__(self, position):
        import torch

        image, target = hot_hr.decode_example(self.arrow[int(position)])
        image = torch.from_numpy(image.copy())
        instance = torch.from_numpy(target[1].astype(np.int64))
        ids = torch.unique(instance)
        ids = ids[ids > 0]
        masks = instance[None].eq(ids[:, None, None])
        boxes = []
        kept_masks = []
        for mask in masks:
            ys, xs = torch.where(mask)
            if not len(xs):
                continue
            boxes.append(torch.tensor(
                [xs.min(), ys.min(), xs.max() + 1, ys.max() + 1],
                dtype=torch.float32))
            kept_masks.append(mask)
        if boxes:
            boxes = torch.stack(boxes)
            masks = torch.stack(kept_masks).to(torch.uint8)
        else:
            boxes = torch.empty((0, 4), dtype=torch.float32)
            masks = torch.empty(
                (0, hot_hr.TILE_PIXELS, hot_hr.TILE_PIXELS),
                dtype=torch.uint8)
        if self.horizontal_flip and bool(torch.rand(()) < 0.5):
            image = image.flip(-1)
            masks = masks.flip(-1)
            if len(boxes):
                old_left = boxes[:, 0].clone()
                boxes[:, 0] = hot_hr.TILE_PIXELS - boxes[:, 2]
                boxes[:, 2] = hot_hr.TILE_PIXELS - old_left
        labels = torch.ones((len(boxes),), dtype=torch.int64)
        return image, {
            "boxes": boxes,
            "labels": labels,
            "masks": masks,
            "image_id": torch.tensor([position]),
            "area": (
                (boxes[:, 2] - boxes[:, 0])
                * (boxes[:, 3] - boxes[:, 1])),
            "iscrowd": torch.zeros((len(boxes),), dtype=torch.int64),
        }


def refine_heads(
    model,
    dataset_path: Path,
    device,
    output_checkpoint: Path,
    *,
    epochs: int = 2,
    batch_size: int = 2,
    learning_rate: float = 1e-4,
    min_valid_fraction: float = 0.95,
) -> dict:
    """Fine-tune proposal and ROI heads on fully supervised HOT tiles."""
    import torch

    training = DetectionTrainingDataset(
        dataset_path, min_valid_fraction=min_valid_fraction)
    for parameter in model.parameters():
        parameter.requires_grad = False
    trainable_prefixes = ("rpn.head", "roi_heads")
    for name, parameter in model.named_parameters():
        if name.startswith(trainable_prefixes):
            parameter.requires_grad = True
    parameters = [value for value in model.parameters() if value.requires_grad]
    optimizer = torch.optim.AdamW(
        parameters, lr=learning_rate, weight_decay=1e-4)
    loader = torch.utils.data.DataLoader(
        training, batch_size=batch_size, shuffle=True, num_workers=2,
        collate_fn=lambda batch: tuple(zip(*batch)))
    losses = []
    model.train()
    for epoch in range(epochs):
        for images, targets in loader:
            images = [value.to(device) for value in images]
            targets = [
                {key: value.to(device) for key, value in target.items()}
                for target in targets]
            loss_map = model(images, targets)
            loss = sum(loss_map.values())
            if not torch.isfinite(loss):
                raise RuntimeError(f"non-finite refinement loss: {loss_map}")
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()
            losses.append(float(loss.detach().cpu()))
        print(
            f"refinement epoch {epoch + 1}/{epochs}: "
            f"loss={np.mean(losses[-len(loader):]):.5f}", flush=True)
    output_checkpoint.parent.mkdir(parents=True, exist_ok=True)
    torch.save(model.state_dict(), output_checkpoint)
    return {
        "training_records": len(training),
        "epochs": epochs,
        "steps": len(losses),
        "loss_first": losses[0],
        "loss_last": losses[-1],
        "loss_mean": float(np.mean(losses)),
        "checkpoint": str(output_checkpoint),
        "checkpoint_sha256": hashlib.sha256(
            output_checkpoint.read_bytes()).hexdigest(),
    }


def write_evaluation(
    destination: Path,
    *,
    model_name: str,
    checkpoint: Path,
    validation: dict,
    test: dict,
    selected_threshold: float,
    refinement: dict | None = None,
) -> dict:
    result = {
        "model": model_name,
        "checkpoint": str(checkpoint),
        "checkpoint_sha256": hashlib.sha256(
            Path(checkpoint).read_bytes()).hexdigest(),
        "selected_on": "val.micro_iou",
        "selected_threshold": selected_threshold,
        "validation": validation,
        "test": test,
        "refinement": refinement,
    }
    destination.parent.mkdir(parents=True, exist_ok=True)
    destination.write_text(json.dumps(result, indent=2))
    return result
