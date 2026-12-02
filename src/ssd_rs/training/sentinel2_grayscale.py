"""A grayscale-reference auxiliary head for the saved Sentinel-2 HRNet experiment."""
from pathlib import Path
import runpy
import time

import albumentations as A
import imagecodecs
import numpy as np
import pandas as pd
import torch
from torch import nn
from torch.nn import functional as F
from torch.utils.data import DataLoader, WeightedRandomSampler
from torchvision.transforms.v2 import RandomCrop
from torchvision.transforms.v2 import functional as TF


class PresenceAndGrayscale(nn.Module):
    """Two independent 1×1 heads on the existing shared 1 m decoder features."""

    def __init__(self, presence):
        super().__init__()
        self.presence = presence
        self.grayscale = nn.Conv2d(presence.in_channels, 1, 1)

    def forward(self, features):
        return torch.cat((self.presence(features), self.grayscale(features)), dim=1)


def build_branch_model(parent_worker, parent_checkpoint):
    definitions = runpy.run_path(str(parent_worker))
    parent = torch.load(parent_checkpoint, map_location="cpu", weights_only=False)
    model = definitions["build_model"](frames=4, bands=12, pretrained=False)
    model.load_state_dict(parent["model_state"])
    model.presence = PresenceAndGrayscale(model.presence)
    for parameter in model.encoder.incre_modules.parameters():
        parameter.requires_grad_(False)
    return model, parent, definitions


class ReferenceCollator:
    def __init__(self, training=False):
        self.training = training

    def __call__(self, records):
        stacks, labels, references = [], [], []
        transform = A.D4(p=1)
        for record in records:
            stack = np.frombuffer(imagecodecs.zstd_decode(record["sentinel2_frames"]), dtype=np.uint16)
            stack = stack.reshape(16, 12, 50, 50)[:4].copy()
            label = np.asarray(record["building_presence"], dtype=np.uint8)
            if record["original_image"] is None:
                raise ValueError(f"Reference image missing for {record['area_id']}")
            # Native JPEG is unchanged on disk. Downsampling is a training-time tensor op.
            grayscale = torch.from_numpy(np.array(record["original_image"].convert("L"), dtype=np.uint8))[None]
            grayscale = TF.resize(grayscale, [500, 500], antialias=True)[0].numpy()
            if self.training:
                element = np.random.choice(["e", "r90", "r180", "r270", "v", "hvt", "h", "t"])
                stack = transform.apply_to_images(stack.transpose(0, 2, 3, 1), group_element=element).transpose(0, 3, 1, 2)
                label = transform.apply_to_mask(label, group_element=element)
                grayscale = transform.apply_to_mask(grayscale, group_element=element)
            stacks.append(np.ascontiguousarray(stack))
            labels.append(np.ascontiguousarray(label))
            references.append(np.ascontiguousarray(grayscale))
        return {
            "sentinel2": torch.from_numpy(np.stack(stacks)),
            "teacher": torch.from_numpy(np.stack(labels))[:, None],
            "grayscale": torch.from_numpy(np.stack(references))[:, None],
        }


def crop_reference_batch(batch, training, device="cuda"):
    images = TF.resize(batch["sentinel2"].to(device, dtype=torch.float32) / 10000, [125, 125])
    labels = batch["teacher"].to(device, dtype=torch.float32) / 100
    grayscale = batch["grayscale"].to(device, dtype=torch.float32) / 255
    if training:
        top, left, _, _ = RandomCrop.get_params(images[..., 2:-2, 2:-2], (96, 96))
        top, left = top + 2, left + 2
    else:
        top = left = (125 - 96) // 2
    images = TF.crop(images, top, left, 96, 96)
    windows = [TF.crop(target, top * 4 - 6, left * 4 - 6, 396, 396)
               for target in (labels, grayscale)]
    return images, *windows


def align_reference_by_offsets(windows, offsets, height, width, margin=6):
    batch = torch.arange(len(windows), device=windows.device)[:, None, None]
    rows = offsets[:, 0, None, None] + margin + torch.arange(height, device=windows.device)[None, :, None]
    columns = offsets[:, 1, None, None] + margin + torch.arange(width, device=windows.device)[None, None, :]
    return windows[batch, 0, rows, columns].unsqueeze(1)


def save_checkpoint(payload, path):
    temporary = path.with_suffix(".tmp")
    torch.save(payload, temporary)
    temporary.replace(path)


@torch.inference_mode()
def evaluate_reference_model(model, loader, align_targets, reconstruction_weight=1.0):
    model.eval()
    losses = torch.zeros(3, device="cuda")
    counts = torch.zeros((2, 4), dtype=torch.int64, device="cuda")
    seen = 0
    panels = None
    for batch in loader:
        images, label_windows, reference_windows = crop_reference_batch(batch, False)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            outputs = model(images)
        presence, grayscale = outputs[:, :1].float(), outputs[:, 1:].float()
        labels, offsets = align_targets(presence, label_windows, return_offsets=True)
        references = align_reference_by_offsets(reference_windows, offsets, *presence.shape[-2:])
        probabilities = presence.sigmoid()
        dice = 1 - (2 * (probabilities * labels).sum() + 1) / (probabilities.sum() + labels.sum() + 1)
        losses += torch.stack((F.binary_cross_entropy_with_logits(presence, labels), dice,
                               F.mse_loss(grayscale.sigmoid(), references))) * len(images)
        target = labels >= 0.5
        for index, threshold in enumerate((0.35, 0.5)):
            prediction = probabilities >= threshold
            counts[index] += torch.stack(((prediction & target).sum(), (prediction & ~target).sum(),
                                          (~prediction & target).sum(), (~prediction & ~target).sum()))
        seen += len(images)
        if panels is None:
            panels = [value[:2].cpu().numpy() for value in
                      (references, grayscale.sigmoid(), labels, probabilities)]
    bce, dice, mse = (losses / seen).cpu().tolist()
    metrics = {"presence_bce": bce, "presence_dice_loss": dice, "presence_loss": bce + dice,
               "grayscale_mse": mse, "grayscale_psnr": -10 * np.log10(max(mse, 1e-12)),
               "joint_loss": bce + dice + reconstruction_weight * mse}
    for threshold, (tp, fp, fn, tn) in zip(("035", "050"), counts.cpu().tolist()):
        metrics.update({f"iou_{threshold}": tp / max(tp + fp + fn, 1),
                        f"precision_{threshold}": tp / max(tp + fp, 1),
                        f"recall_{threshold}": tp / max(tp + fn, 1),
                        f"f1_{threshold}": 2 * tp / max(2 * tp + fp + fn, 1),
                        f"accuracy_{threshold}": (tp + tn) / max(tp + fp + fn + tn, 1)})
    return metrics, panels


def save_reference_panels(panels, path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    reference, reconstruction, labels, presence = panels
    figure, axes = plt.subplots(len(reference), 4, figsize=(12, 3 * len(reference)), squeeze=False)
    for row in range(len(reference)):
        for column, (values, title) in enumerate(zip(
            (reference, reconstruction, labels, presence),
            ("Aligned grayscale reference", "Grayscale reconstruction", "Teacher presence", "Predicted presence"),
        )):
            axes[row, column].imshow(values[row, 0], cmap="gray", vmin=0, vmax=1)
            axes[row, column].set_title(title)
            axes[row, column].axis("off")
    figure.tight_layout()
    figure.savefig(path, dpi=140)
    plt.close(figure)


def train_reference_experiment(parent_worker, parent_checkpoint, run_directory, additional_steps=50000,
                               batch_size=16, learning_rate=3e-4, reconstruction_weight=1.0):
    import torch.distributed as distributed
    import torch.distributed.nn.functional as distributed_functions
    from torch.nn.parallel import DistributedDataParallel
    from datasets import load_dataset

    import os
    rank = int(os.environ["LOCAL_RANK"])
    world_size = int(os.environ["WORLD_SIZE"])
    torch.cuda.set_device(rank)
    torch.set_num_threads(4)
    torch.manual_seed(42 + rank)
    torch.backends.cudnn.benchmark = True
    distributed.init_process_group("nccl", device_id=torch.device("cuda", rank))
    run_directory = Path(run_directory)
    if rank == 0:
        run_directory.mkdir(parents=True, exist_ok=False)
        (run_directory / "steps").mkdir()
        records = load_dataset("angusmcb/sentinel2-l2a-16-gee", num_proc=8)
        for split in ("train", "validation"):
            if records[split].data.column("original_image").null_count:
                raise ValueError(f"Missing reference images in {split}")
        print(f"Reference audit: {len(records['train'])} train, {len(records['validation'])} validation; "
              f"first JPEG {records['train'][0]['original_image'].size}", flush=True)
    distributed.barrier()
    if rank != 0:
        records = load_dataset("angusmcb/sentinel2-l2a-16-gee", num_proc=1)
    columns = ["sentinel2_frames", "building_presence", "original_image", "area_id"]
    training = records["train"].select_columns(columns)
    counts = np.asarray(records["train"]["positive_pixels"])
    weights = np.zeros(len(counts), dtype=np.float64)
    for group, fraction in zip((counts > 5000, (counts > 500) & (counts <= 5000), counts <= 500),
                               (0.5, 0.4, 0.1)):
        weights[group] = fraction / group.sum()
    sampler = WeightedRandomSampler(torch.as_tensor(weights), len(counts), replacement=True,
                                    generator=torch.Generator().manual_seed(42 + rank))
    train_loader = DataLoader(training, batch_size=batch_size, sampler=sampler, drop_last=True,
                              num_workers=2, pin_memory=True, persistent_workers=True,
                              multiprocessing_context="spawn", collate_fn=ReferenceCollator(True))
    validation_loader = (DataLoader(records["validation"].select_columns(columns), batch_size=16,
                                   num_workers=2, pin_memory=True, persistent_workers=True,
                                   multiprocessing_context="spawn", collate_fn=ReferenceCollator())
                         if rank == 0 else None)
    model, parent, definitions = build_branch_model(parent_worker, parent_checkpoint)
    model.to("cuda", memory_format=torch.channels_last)
    if rank == 0:
        model.eval()
        example = ReferenceCollator()(list(records["validation"].select(range(2))))
        images, _, _ = crop_reference_batch(example, False)
        heads = model.presence
        with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
            model.presence = heads.presence
            original_presence = model(images)
            model.presence = heads
            branched_presence = model(images)[:, :1]
        torch.testing.assert_close(branched_presence, original_presence, rtol=0, atol=0)
        print("Initial presence predictions match parent exactly; grayscale head is newly initialized.", flush=True)
    distributed.barrier()
    network = DistributedDataParallel(model, device_ids=[rank], static_graph=True,
                                      gradient_as_bucket_view=True, broadcast_buffers=False)
    optimizer = torch.optim.Adam(model.parameters(), lr=learning_rate, fused=True)
    config = {**parent["training_config"], "train_steps": additional_steps, "gpu_count": world_size,
              "batch_size": batch_size, "global_batch_size": batch_size * world_size,
              "learning_rate": learning_rate, "reconstruction_head": "1x1 shared-decoder grayscale",
              "reference_target": "PIL luminance; 1m tensor grid; same D4/crop/presence-MSE offsets",
              "reconstruction_loss": "MSE on sigmoid grayscale in [0,1]",
              "reconstruction_weight": reconstruction_weight}
    history = []
    best_iou, best_mse = -np.inf, np.inf
    align_targets = definitions["align_targets_by_mse"]

    def report(step, train_presence=np.nan, train_mse=np.nan, seconds=0):
        nonlocal best_iou, best_mse
        metrics, panels = evaluate_reference_model(model, validation_loader, align_targets, reconstruction_weight)
        row = {"step": step, "parent_step": parent["step"], "train_presence_loss": train_presence,
               "train_grayscale_mse": train_mse, "training_seconds": seconds, **metrics}
        history.append(row)
        payload = {"model_state": {key: value.detach().cpu().clone() for key, value in model.state_dict().items()},
                   "step": step, "run_id": run_directory.name, "training_config": config,
                   "model": {**parent["model"], "grayscale_head": True}, "validation": metrics,
                   "starting_checkpoint": str(parent_checkpoint), "starting_step": parent["step"],
                   "history": history}
        save_checkpoint(payload, run_directory / "steps" / f"step_{step:06d}.pt")
        if metrics["iou_050"] > best_iou:
            best_iou = metrics["iou_050"]
            save_checkpoint(payload, run_directory / "best_presence_checkpoint.pt")
        if metrics["grayscale_mse"] < best_mse:
            best_mse = metrics["grayscale_mse"]
            save_checkpoint(payload, run_directory / "best_reconstruction_checkpoint.pt")
        save_checkpoint({**payload, "optimizer_state": optimizer.state_dict(),
                         "best_iou": best_iou, "best_mse": best_mse}, run_directory / "last_checkpoint.pt")
        pd.DataFrame(history).to_csv(run_directory / "history.csv", index=False)
        save_reference_panels(panels, run_directory / "steps" / f"step_{step:06d}_reconstruction.png")
        print(f"step {step:,}: IoU0.5={metrics['iou_050']:.6f}, IoU0.35={metrics['iou_035']:.6f}, "
              f"gray MSE={metrics['grayscale_mse']:.6f}, PSNR={metrics['grayscale_psnr']:.2f}, "
              f"training seconds={seconds:.1f}", flush=True)

    if rank == 0:
        report(0)
    distributed.barrier()
    iterator = iter(train_loader)
    loss_sums = torch.zeros(2, device="cuda")
    interval_started = time.perf_counter()
    for step in range(1, additional_steps + 1):
        try:
            batch = next(iterator)
        except StopIteration:
            iterator = iter(train_loader)
            batch = next(iterator)
        model.train()
        images, labels, reference_windows = crop_reference_batch(batch, True)
        optimizer.zero_grad(set_to_none=True)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            outputs = network(images)
        presence, grayscale = outputs[:, :1].float(), outputs[:, 1:].float()
        targets, offsets = align_targets(presence, labels, return_offsets=True)
        references = align_reference_by_offsets(reference_windows, offsets, *presence.shape[-2:])
        probabilities = presence.sigmoid()
        statistics = distributed_functions.all_reduce(torch.stack(((probabilities * targets).sum(),
                                                                   probabilities.sum() + targets.sum())))
        dice = 1 - (2 * statistics[0] + 1) / (statistics[1] + 1)
        presence_loss = F.binary_cross_entropy_with_logits(presence, targets) + dice
        grayscale_loss = F.mse_loss(grayscale.sigmoid(), references)
        loss = presence_loss + reconstruction_weight * grayscale_loss
        loss.backward()
        gradient_norm = torch.nn.utils.clip_grad_norm_(network.parameters(), float("inf"))
        finite = (torch.isfinite(loss) & torch.isfinite(gradient_norm)).to(torch.int32)
        distributed.all_reduce(finite, op=distributed.ReduceOp.MIN)
        if not int(finite):
            raise FloatingPointError("Nonfinite joint loss/gradients; stopping before the update")
        optimizer.step()
        loss_sums += torch.stack((presence_loss.detach(), grayscale_loss.detach()))
        if step == 20 and rank == 0:
            print(f"First20 updates finite; {time.perf_counter() - interval_started:.2f}s including warmup.", flush=True)
        if step % 5000 != 0 and step != additional_steps:
            continue
        elapsed = torch.tensor(time.perf_counter() - interval_started, device="cuda")
        distributed.all_reduce(elapsed, op=distributed.ReduceOp.MAX)
        distributed.all_reduce(loss_sums)
        interval_steps = 5000 if step % 5000 == 0 else step % 5000
        averages = (loss_sums / (world_size * interval_steps)).cpu().tolist()
        distributed.barrier()
        if rank == 0:
            report(step, *averages, seconds=float(elapsed))
        distributed.barrier()
        loss_sums.zero_()
        interval_started = time.perf_counter()
    distributed.destroy_process_group()
