"""Self-contained HTML run reports rendered from local or bucket artifacts.

Everything a report needs outlives the training VM: the run manifest
(``run.json`` with configuration, tier and environment), the frozen sample and
frame manifests, the metrics/train logs, the checkpoints (which carry the band
normalization statistics), and the imagery/label archive itself. A report can
therefore be generated in two places with the same code:

- at the end of ``scripts/train.py`` on the VM, while the imagery cache is
  warm — the uploaded ``models/{run_name}/report.html`` is the archive;
- later on any machine (CPU is fine) with ``scripts/report.py``, to
  regenerate a report or backfill an old run. Only the panel patches' blobs
  are downloaded, not the whole training sample.

Prediction panels span the split's label-density range (computed from the
label rasters themselves — a few KiB each) under a fixed deterministic rule,
so runs sharing a sample (the default ``sample_seed``) show the *same*
patches and reports compare like for like.
"""
from __future__ import annotations

import base64
import dataclasses
import html
import io
import json
import math
import time
from importlib import resources
from pathlib import Path
from typing import TYPE_CHECKING

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F

from .. import gcs
from ..config import BUCKET, LABEL_SCALE, MODELS_PREFIX, PREFIX
from . import crops, data, loop, sampling
from .config import Tier, TrainingConfig
from .model import OBTStudent

if TYPE_CHECKING:
    from google.cloud.storage import Bucket

# Keys shared by every log record that are context, not plotted metrics.
_LOG_CONTEXT_KEYS = (
    "step", "time", "training_seconds", "updates_per_second",
    "evaluated_at", "evaluation_seconds",
)

_PAGE_STYLE = """
body { font-family: -apple-system, 'Segoe UI', Roboto, Helvetica, Arial,
       sans-serif; margin: 2rem auto; max-width: 1240px; padding: 0 1rem;
       color: #1c1c1c; background: #fff; }
h1 { margin-bottom: 0.2rem; }
h2 { margin-top: 2rem; border-bottom: 1px solid #ddd; padding-bottom: 0.2rem; }
.subtitle { color: #555; margin-bottom: 1.5rem; }
table { border-collapse: collapse; margin: 0.8rem 0 1.6rem; }
th, td { border: 1px solid #ccc; padding: 0.3rem 0.7rem; text-align: left;
         font-size: 0.92rem; }
th { background: #f2f2f2; }
tr.changed td { background: #fff3cd; }
img { max-width: 100%; height: auto; }
.note { color: #777; font-style: italic; }
code { background: #f5f5f5; padding: 0.1rem 0.3rem; }
table.panels th, table.panels td { border: none; background: none;
    text-align: center; vertical-align: top; padding: 0.3rem 0.35rem; }
table.panels img { width: 176px; image-rendering: pixelated; }
table.panels td.rowhead { text-align: right; font-size: 0.85rem;
    padding-top: 1.1rem; min-width: 8rem; }
table.panels .stat { font-size: 0.78rem; color: #555; margin-top: 0.15rem; }
"""


def report_blob(run_name: str) -> str:
    return f"{MODELS_PREFIX}/{run_name}/report.html"


# ---------------------------------------------------------------- artifacts


def fetch_jsonl_records(bucket: "Bucket | None", blob_name: str,
                        local_path: Path) -> list[dict]:
    """Read an append-only JSONL log.

    Online rendering refreshes the local copy from the bucket. Offline
    rendering treats the local artifact as authoritative and performs no
    remote fallback.
    """
    if bucket is not None:
        blob = bucket.blob(blob_name)
        if blob.exists():
            local_path.parent.mkdir(parents=True, exist_ok=True)
            blob.download_to_filename(local_path)
    if not local_path.exists():
        return []
    return [json.loads(line)
            for line in local_path.read_text().splitlines() if line.strip()]


def merge_local_retrospective_metrics(
    metrics_records: list[dict], local_run_dir: Path,
) -> list[dict]:
    """Overlay cache-only checkpoint re-evaluation onto historical metrics.

    Older training jobs did not emit fractional-raster metrics. The
    retrospective evaluator writes those values beside the run as
    ``retrospective_metrics.jsonl``. Reports should show them at their
    original optimizer steps without discarding training time or other
    fields from ``metrics.jsonl``.
    """
    retrospective = fetch_jsonl_records(
        None, "", local_run_dir / "retrospective_metrics.jsonl")
    if not retrospective:
        return metrics_records
    by_step = {
        int(record["step"]): dict(record)
        for record in metrics_records if "step" in record
    }
    for record in retrospective:
        step = int(record["step"])
        by_step.setdefault(step, {}).update(record)
    return [by_step[step] for step in sorted(by_step)]


def fetch_checkpoint(bucket: "Bucket | None", cache_dir: Path, run_name: str,
                     step: int | None = None) -> Path:
    """Local path of a run checkpoint, downloading the bucket copy on a miss.

    ``step=None`` is the rolling resume checkpoint; otherwise the immutable
    ``checkpoints/step_XXXXXXX.pt`` snapshot written at that evaluation."""
    if step is None:
        path = loop.run_dir(cache_dir, run_name) / "checkpoint.pt"
        blob_name = loop.rolling_checkpoint_blob(run_name)
    elif step < 0:
        raise ValueError("step must be non-negative")
    else:
        path = (loop.run_dir(cache_dir, run_name) / "checkpoints"
                / f"step_{step:07d}.pt")
        blob_name = loop.snapshot_checkpoint_blob(run_name, step)
    if not path.exists():
        if bucket is None:
            raise FileNotFoundError(f"offline checkpoint is absent: {path}")
        blob = bucket.blob(blob_name)
        if not blob.exists():
            raise FileNotFoundError(f"no checkpoint in the bucket: {blob_name}")
        path.parent.mkdir(parents=True, exist_ok=True)
        blob.download_to_filename(path)
        print("downloaded checkpoint:", blob_name)
    return path


def _resolve_checkpoint(bucket: "Bucket | None", cache_dir: Path, run_name: str,
                        step: int | None,
                        metrics_records: list[dict]) -> Path | None:
    """Default to the immutable snapshot with the highest validation IoU (fresh
    even when a stale local rolling checkpoint exists); an explicitly
    requested ``step`` must exist. ``None`` when the run has no checkpoint."""
    if step is not None:
        return fetch_checkpoint(bucket, cache_dir, run_name, step)
    candidates: list[int | None] = []
    best = loop.best_metric_record(metrics_records)
    if best is not None:
        candidates.append(int(best["step"]))
    if metrics_records:
        last_step = int(metrics_records[-1]["step"])
        if last_step not in candidates:
            candidates.append(last_step)
    candidates.append(None)  # a run that has not evaluated yet: rolling only
    for candidate in candidates:
        try:
            return fetch_checkpoint(bucket, cache_dir, run_name, candidate)
        except FileNotFoundError:
            continue
    return None


def load_model_and_assembler(checkpoint: dict, config: TrainingConfig,
                             tier: Tier, device: torch.device):
    """Rebuild the trained student and the input assembler from a saved
    checkpoint; the band normalization statistics travel in the checkpoint."""
    model = OBTStudent(
        T=config.t_frames, backbone=config.backbone, stride1=tier.stride1,
        fusion=tier.fusion,
        count_target_scale=config.count_target_scale,
        geometry_auxiliary_heads=config.geometry_auxiliary_heads,
        high_resolution_decoder=config.high_resolution_decoder,
        pretrained=False,
    ).to(device)
    model.load_state_dict(checkpoint["model_state"])
    model.eval()
    saved = checkpoint["config"]
    assembler = loop.Assembler(
        device,
        torch.tensor(saved["band_mean"], dtype=torch.float32),
        torch.tensor(saved["band_std"], dtype=torch.float32),
        tier.crop,
    )
    return model, assembler


def download_item_inputs(bucket: "Bucket | None", inputs: "pd.DataFrame",
                         config: TrainingConfig,
                         items: "set[tuple[str, int]]") -> "pd.DataFrame":
    """Cache only the blobs behind the given (patch name, year) items and
    return that manifest subset — a laptop render must not pull the whole
    training sample."""
    pairs = {(name, int(year)) for name, year in items}
    selected = [(name, int(year)) in pairs
                for name, year in zip(inputs["name"], inputs["year"])]
    subset = inputs[selected]
    missing = data.missing_cached_inputs(subset, config.cache_dir)
    if missing and bucket is None:
        raise FileNotFoundError(
            f"offline report is missing {len(missing)} cached panel inputs "
            f"under {config.cache_dir} (e.g. {missing[:3]})")
    if missing:
        data.download_sample(bucket, subset, config)
    return subset


# ------------------------------------------------------------------ figures


def predict_item(model, assembler: "loop.Assembler", dataset, index: int,
                 tier: Tier) -> dict:
    """Run one dataset item through the model and return the crop-aligned
    arrays every renderer needs (RGB, label/predicted presence and count).

    Works for both panel sources: a :class:`~ssd_rs.training.data.StackDataset`
    keyed by ``(patch row, year)`` and a ``MaterializedStackDataset`` keyed by
    an Arrow index row.
    """
    device = assembler.device
    index = int(index)
    if hasattr(dataset, "items"):
        row, year = dataset.items[index]
        name, validation_axis = str(row.name), None
    else:
        row = dataset.index.iloc[index]
        name = str(row.get("name", row.get("tile_id", index)))
        year = (
            int(row["year"])
            if "year" in row and not pd.isna(row["year"])
            else pd.Timestamp(row["imagery_capture_date"]).year
        )
        validation_axis = str(row.get("validation_axis", "none"))
    xb, mb, yb, frame_valid = dataset[index]
    if not frame_valid.any():
        raise ValueError(
            f"item {index} ({name} | {year}) contains no valid "
            "Sentinel-2 frames")
    with torch.no_grad(), torch.amp.autocast(device.type,
                                             enabled=device.type == "cuda"):
        offsets = None
        if dataset.config.eval_mode == "fixed-max-presence":
            offsets = crops.max_presence_offsets(
                yb[None], assembler.crop)
        x, valid, offsets = assembler(
            xb[None], mb[None], frame_valid[None], train=False,
            offsets=offsets,
        )
        out = model(x, valid)
    i0, j0 = offsets[0]
    crop = tier.crop
    label = yb[..., i0:i0 + crop, j0:j0 + crop]
    label_side = int(yb.shape[-1])
    rgb_frames = F.interpolate(
        xb[frame_valid][:, [3, 2, 1]],
        size=(label_side, label_side),
        mode="bilinear",
        align_corners=False,
    )
    rgb = np.median(rgb_frames[..., i0:i0 + crop, j0:j0 + crop].numpy(), axis=0)
    rgb = np.clip(rgb.transpose(1, 2, 0) * 3.5, 0, 1)
    # Count maps store mean native (0.5 m) centroid density per 4 m pixel;
    # integrating a map to a building total needs the cell-area factor.
    factor = float(dataset.config.count_cell_area_factor)
    label_count = label[1].numpy()
    predicted_count = out["count"].float()[0, 0].cpu().numpy()
    item = {
        "name": name,
        "year": int(year),
        "rgb": rgb,
        "label_presence": label[0].numpy(),
        "label_count": label_count,
        "predicted_presence":
            torch.sigmoid(out["presence"].float())[0, 0].cpu().numpy(),
        "predicted_count": predicted_count,
        "count_area_factor": factor,
        "label_buildings": float(label_count.sum()) * factor,
        "predicted_buildings": float(predicted_count.sum()) * factor,
    }
    if validation_axis is not None:
        item["validation_axis"] = validation_axis
    return item


def _building_total(value: float) -> str:
    """A count-map integral as text: an estimated building total."""
    return f"≈ {value:.1f} buildings"


def _print_item_summary(item: dict) -> None:
    print(
        f"{item['name']} | {item['year']} | "
        f"label mean {item['label_presence'].mean():.3f} "
        f"max {item['label_presence'].max():.2f} "
        f"buildings {item['label_buildings']:.1f}; "
        f"prediction max {item['predicted_presence'].max():.2f} "
        f"buildings {item['predicted_buildings']:.1f}"
    )


def render_prediction_rows(model, assembler: "loop.Assembler",
                           dataset: "data.StackDataset", indices: list[int],
                           tier: Tier):
    """Single-figure PNG path (``scripts/visualize_predictions.py``): one
    RGB | OB presence | presence prediction | OB count | count prediction
    row per dataset item. The HTML report renders the same ``predict_item``
    arrays as an image grid instead."""
    figure, axes = plt.subplots(
        len(indices), 5, figsize=(22, 4.5 * len(indices)),
        constrained_layout=True, squeeze=False,
    )
    for plot_row, index in enumerate(indices):
        item = predict_item(model, assembler, dataset, index, tier)
        count_scale = float(max(item["label_count"].max(),
                                item["predicted_count"].max(), 1e-6))
        row_axes = axes[plot_row]
        row_axes[0].imshow(item["rgb"])
        row_axes[0].set_title(f"S2 median RGB\n{item['name']} | {item['year']}")
        row_axes[1].imshow(item["label_presence"], vmin=0, vmax=1)
        row_axes[1].set_title(
            f"OB presence label (mean {item['label_presence'].mean():.3f}, "
            f"max {item['label_presence'].max():.2f})"
        )
        row_axes[2].imshow(item["predicted_presence"], vmin=0, vmax=1)
        row_axes[2].set_title(
            f"presence prediction (max {item['predicted_presence'].max():.2f})"
        )
        row_axes[3].imshow(item["label_count"], vmin=0, vmax=count_scale)
        row_axes[3].set_title(
            f"OB count ({_building_total(item['label_buildings'])})"
        )
        row_axes[4].imshow(item["predicted_count"], vmin=0, vmax=count_scale)
        row_axes[4].set_title(
            "count prediction "
            f"({_building_total(item['predicted_buildings'])})"
        )
        for axis in row_axes:
            axis.axis("off")
        _print_item_summary(item)
    return figure


def _ordered_metric_keys(records: list[dict]) -> list[str]:
    keys: list[str] = []
    for record in records:
        for key, value in record.items():
            if (key not in _LOG_CONTEXT_KEYS
                    and isinstance(value, (int, float))
                    and not isinstance(value, bool)
                    and key not in keys):
                keys.append(key)
    return keys


def _series(records: list[dict], key: str) -> list[float]:
    return [record.get(key, math.nan) for record in records]


def evaluation_curves_figure(metrics_records: list[dict]):
    """One panel per validation metric, plus cumulative training hours."""
    steps = _series(metrics_records, "step")
    panels = _ordered_metric_keys(metrics_records) + ["training hours"]
    columns = 3
    rows = math.ceil(len(panels) / columns)
    figure, axes = plt.subplots(
        rows, columns, figsize=(4.6 * columns, 3.4 * rows),
        constrained_layout=True, squeeze=False,
    )
    flat = axes.ravel()
    for axis, key in zip(flat, panels):
        if key == "training hours":
            values = [seconds / 3600 for seconds in
                      _series(metrics_records, "training_seconds")]
        else:
            values = _series(metrics_records, key)
        axis.plot(steps, values, marker="o", markersize=3)
        axis.set_title(key)
        axis.set_xlabel("optimizer step")
        axis.grid(alpha=0.3)
    for axis in flat[len(panels):]:
        axis.set_visible(False)
    return figure


def threshold_diagnostics_figure(record: dict):
    """Final validation threshold sweep: calibration and PR trade-off."""
    curve = record["threshold_curve"]
    thresholds = [point["threshold"] for point in curve]
    figure, (threshold_axis, pr_axis) = plt.subplots(
        1, 2, figsize=(10.5, 3.8), constrained_layout=True,
    )
    for key, label in (("IoU", "IoU"), ("precision", "precision"),
                       ("recall", "recall")):
        threshold_axis.plot(thresholds, [point[key] for point in curve],
                            marker="o", markersize=3, label=label)
    threshold_axis.set_xlabel("prediction threshold")
    threshold_axis.set_ylim(0, 1)
    threshold_axis.grid(alpha=0.3)
    threshold_axis.legend(fontsize=8)
    threshold_axis.set_title("threshold calibration")
    pr_axis.plot([point["recall"] for point in curve],
                 [point["precision"] for point in curve], marker="o",
                 markersize=3)
    best = max(curve, key=lambda point: point["IoU"])
    pr_axis.scatter([best["recall"]], [best["precision"]], color="tab:red",
                    label=f"best IoU @ {best['threshold']:.2f}")
    pr_axis.set_xlabel("recall")
    pr_axis.set_ylabel("precision")
    pr_axis.set_xlim(0, 1)
    pr_axis.set_ylim(0, 1)
    pr_axis.grid(alpha=0.3)
    pr_axis.legend(fontsize=8)
    pr_axis.set_title("precision-recall sweep")
    return figure


def evaluation_diagnostics_html(record: dict) -> str:
    """Method context and final count diagnostics for new-format metrics."""
    parts = []
    context = record.get("evaluation")
    if context:
        parts.append(
            f"<p>Validation mode: <b>{html.escape(str(context['mode']))}</b>; "
            f"{context['samples']} patch/year samples; "
            f"{context['side_pixels']}&times;{context['side_pixels']} pixels "
            f"per sample; label threshold {context['label_threshold']:g}.</p>"
        )
    if record.get("threshold_curve"):
        parts.extend(("<h3>Presence threshold diagnostics</h3>",
                      _figure_html(threshold_diagnostics_figure(record))))
    count_bins = record.get("count_bins")
    if count_bins:
        rows = []
        for name, values in count_bins.items():
            rows.append((
                name.replace("_", " "), values["n"],
                "—" if values["MAE"] is None else f"{values['MAE']:.3f}",
                "—" if values["bias"] is None else f"{values['bias']:.3f}",
                "—" if values.get("zero_MAE") is None
                else f"{values['zero_MAE']:.3f}",
                "—" if values.get("median_MAE") is None
                else f"{values['median_MAE']:.3f}",
            ))
        parts.extend((
            "<h3>Count error by true building total</h3>",
            _table_html(rows, header=("bin", "n", "model MAE", "model bias",
                                      "zero baseline MAE",
                                      "global-median baseline MAE")),
            '<p class="note">Bias is prediction minus label. Count bins and '
            "totals refer to the validation extent stated above.</p>",
        ))
    return "\n".join(parts)


def train_progress_figure(train_records: list[dict]):
    """Report-interval mean loss components and optimizer update throughput."""
    steps = _series(train_records, "step")
    figure, (loss_axis, rate_axis) = plt.subplots(
        1, 2, figsize=(12.5, 3.8), constrained_layout=True,
    )
    for key in _ordered_metric_keys(train_records):
        loss_axis.plot(steps, _series(train_records, key),
                       label=key, linewidth=1)
    loss_axis.set_title("train loss components (report-interval mean)")
    loss_axis.set_xlabel("optimizer step")
    loss_axis.legend(fontsize=8)
    loss_axis.grid(alpha=0.3)
    rate_axis.plot(steps, _series(train_records, "updates_per_second"),
                   linewidth=1)
    rate_axis.set_title("optimizer updates per second")
    rate_axis.set_xlabel("optimizer step")
    rate_axis.grid(alpha=0.3)
    return figure


def _admin_boundary_segments(zone: int) \
        -> list[tuple[np.ndarray, np.ndarray, str]]:
    """Country boundary lines near South Sudan in zone km coordinates, with
    their kind (``land`` or ``disputed`` — the Ilemi Triangle and Abyei
    sections that Natural Earth keeps out of the land-boundaries file).
    Vendored extract — see ``src/ssd_rs/data/README.md``."""
    import pyproj

    path = resources.files("ssd_rs") / "data" / "admin_boundaries_ssd.geojson"
    collection = json.loads(path.read_text())
    transformer = pyproj.Transformer.from_crs(4326, 32600 + zone,
                                              always_xy=True)
    segments = []
    for feature in collection["features"]:
        geometry = feature["geometry"]
        kind = feature["properties"].get("kind", "land")
        lines = ([geometry["coordinates"]]
                 if geometry["type"] == "LineString"
                 else geometry["coordinates"])
        for line in lines:
            x, y = transformer.transform([point[0] for point in line],
                                         [point[1] for point in line])
            segments.append((np.asarray(x) / 1000, np.asarray(y) / 1000, kind))
    return segments


# Reference towns for the sample map (lon, lat); those outside the plotted
# extent are dropped, so out-of-zone entries are harmless.
_TOWNS = (
    ("Juba", 31.582, 4.859), ("Bor", 31.559, 6.211),
    ("Malakal", 31.661, 9.534), ("Bentiu", 29.797, 9.233),
    ("Yei", 30.678, 4.095), ("Torit", 32.568, 4.413),
    ("Kapoeta", 33.590, 4.772), ("Akobo", 33.006, 7.783),
    ("Renk", 32.793, 11.746), ("Nasir", 33.064, 8.605),
)


def sample_map_figure(sample: "pd.DataFrame",
                      archive_patches: "pd.DataFrame | None" = None,
                      zone: int = 36):
    """The spatial-block train/validation split of the frozen sample, over
    the full archive footprint (all settlement-bearing patches of the zone),
    with country boundaries and reference towns for orientation. Axes are in
    km, equal aspect; the extent follows the patches, not the boundaries."""
    figure, axis = plt.subplots(figsize=(8, 8), constrained_layout=True)
    if archive_patches is not None:
        axis.scatter(archive_patches["minx"] / 1000,
                     archive_patches["miny"] / 1000, s=3, color="0.85",
                     linewidths=0,
                     label=f"archive ({len(archive_patches):,} patches)")
    for split, color in (("train", "tab:blue"), ("val", "tab:orange")):
        subset = sample[sample["split"] == split]
        axis.scatter(subset["minx"] / 1000, subset["miny"] / 1000,
                     s=12, color=color, alpha=0.8, linewidths=0, label=split)
    x_low, x_high = axis.get_xlim()
    y_low, y_high = axis.get_ylim()
    labelled = set()
    for x, y, kind in _admin_boundary_segments(zone):
        label = {"land": "country boundaries",
                 "disputed": "disputed boundaries"}[kind]
        axis.plot(x, y, color="0.45", linewidth=0.9, zorder=0,
                  linestyle="--" if kind == "disputed" else "-",
                  label=None if label in labelled else label)
        labelled.add(label)
    import pyproj
    transformer = pyproj.Transformer.from_crs(4326, 32600 + zone,
                                              always_xy=True)
    for town, lon, lat in _TOWNS:
        x, y = transformer.transform(lon, lat)
        x, y = x / 1000, y / 1000
        if x_low <= x <= x_high and y_low <= y <= y_high:
            axis.plot(x, y, marker="^", color="black", markersize=5)
            axis.annotate(town, (x, y), textcoords="offset points",
                          xytext=(4, 4), fontsize=8)
    axis.set_xlim(x_low, x_high)
    axis.set_ylim(y_low, y_high)
    axis.set_xlabel("UTM easting (km)")
    axis.set_ylabel("UTM northing (km)")
    axis.set_title(f"sample patches ({len(sample)}), zone {zone}")
    axis.set_aspect("equal")
    axis.legend(loc="upper left")
    axis.grid(alpha=0.3)
    return figure


# --------------------------------------------------------------------- html


def _figure_html(figure, dpi: int = 110) -> str:
    buffer = io.BytesIO()
    figure.savefig(buffer, format="png", dpi=dpi, bbox_inches="tight")
    plt.close(figure)
    encoded = base64.b64encode(buffer.getvalue()).decode("ascii")
    return f'<img src="data:image/png;base64,{encoded}"/>'


def _array_image_html(array: np.ndarray, cmap: str | None = None,
                      vmin: float | None = None,
                      vmax: float | None = None) -> str:
    """One data array as a pixel-exact embedded PNG (no axes, no resampling
    — the CSS scales it with ``image-rendering: pixelated``)."""
    buffer = io.BytesIO()
    plt.imsave(buffer, array, cmap=cmap, vmin=vmin, vmax=vmax, format="png")
    encoded = base64.b64encode(buffer.getvalue()).decode("ascii")
    return f'<img src="data:image/png;base64,{encoded}"/>'


_PANEL_COLUMNS = ("S2 median RGB", "OB presence", "presence prediction",
                  "OB count", "count prediction")


def _panel_grid_html(items: list[dict],
                     density: dict[str, float] | None = None) -> str:
    """Prediction panels as an HTML image grid: one row per (patch, year),
    captions as text. Presence maps share the fixed 0-1 scale; the two count
    maps of a row share a scale so label and prediction compare directly."""
    parts = ['<table class="panels">']
    parts.append("<tr><th></th>" + "".join(
        f"<th>{column}</th>" for column in _PANEL_COLUMNS) + "</tr>")
    for item in items:
        count_scale = float(max(item["label_count"].max(),
                                item["predicted_count"].max(), 1e-6))
        cells = (
            (_array_image_html(item["rgb"]), "&nbsp;"),
            (_array_image_html(item["label_presence"], "viridis", 0, 1),
             f"mean {item['label_presence'].mean():.3f} | "
             f"max {item['label_presence'].max():.2f}"),
            (_array_image_html(item["predicted_presence"], "viridis", 0, 1),
             f"mean {item['predicted_presence'].mean():.3f} | "
             f"max {item['predicted_presence'].max():.2f}"),
            (_array_image_html(item["label_count"], "viridis", 0, count_scale),
             html.escape(_building_total(item["label_buildings"]))),
            (_array_image_html(item["predicted_count"], "viridis", 0,
                               count_scale),
             html.escape(_building_total(item["predicted_buildings"]))),
        )
        head = f"<b>{html.escape(item['name'])}</b><br>{item['year']}"
        item_density = item.get("density")
        if item_density is None and density is not None:
            item_density = density.get(item["name"])
        if item_density is not None:
            head += f"<br>density {item_density:.4f}"
        if item.get("validation_axis") not in (None, "none"):
            head += f"<br>{html.escape(item['validation_axis'])}"
        parts.append(
            f'<tr><td class="rowhead">{head}</td>'
            + "".join(f'<td>{image}<div class="stat">{caption}</div></td>'
                      for image, caption in cells)
            + "</tr>")
    parts.append("</table>")
    factor = items[0]["count_area_factor"] if items else 1.0
    parts.append('<p class="note">presence maps use a fixed 0&ndash;1 colour '
                 "scale; the two count maps of each row share a scale from 0 "
                 "to the row&rsquo;s maximum. Count pixels are mean native "
                 "0.5 m centroid density per 4 m cell; building totals apply "
                 f"the &times;{factor:g} cell-area factor.</p>")
    return "\n".join(parts)


def _table_html(rows: list[tuple], header: tuple | None = None,
                highlight: set[int] | None = None) -> str:
    parts = ["<table>"]
    if header:
        parts.append("<tr>" + "".join(
            f"<th>{html.escape(str(cell))}</th>" for cell in header) + "</tr>")
    for index, row in enumerate(rows):
        row_class = ' class="changed"' if highlight and index in highlight else ""
        parts.append(f"<tr{row_class}>" + "".join(
            f"<td>{html.escape(str(cell))}</td>" for cell in row) + "</tr>")
    parts.append("</table>")
    return "\n".join(parts)


def _html_page(title: str, sections: list[str]) -> str:
    return ("<!doctype html>\n<html><head><meta charset=\"utf-8\">"
            f"<title>{html.escape(title)}</title>"
            f"<style>{_PAGE_STYLE}</style></head><body>\n"
            + "\n".join(sections) + "\n</body></html>\n")


def _headline_section(manifest: dict, metrics_records: list[dict],
                      sample: "pd.DataFrame | None",
                      checkpoint_step: int | None) -> str:
    config = manifest["training_config"]
    tier = manifest["tier"]
    environment = manifest.get("environment", {})
    rows: list[tuple] = []
    if checkpoint_step is not None:
        rows.append(("reported checkpoint",
                     f"optimizer step {checkpoint_step} of {config['opt_steps']}"))
    if metrics_records:
        last = metrics_records[-1]
        best = loop.best_metric_record(metrics_records)
        if best is not None:
            rows.append(("best validation checkpoint",
                         f"step {best['step']} | bestIoU {best['bestIoU']:.4f} "
                         f"@ threshold {best.get('bestThreshold', '?')}"))
        seconds = float(last.get("training_seconds", 0.0))
        rows.append(("training time",
                     f"{seconds / 3600:.2f} h to step {last['step']}"))
        if seconds > 0:
            rows.append(("mean update rate",
                         f"{last['step'] / seconds:.3f} updates/s"))
        for key in _ordered_metric_keys([last]):
            rows.append((f"final {key}", f"{last[key]:.4g}"))
    tier_label = "paper-faithful" if tier["stride1"] else "small-GPU"
    rows.append(("tier", f"{tier_label} | crop {tier['crop']} | "
                 f"batch {tier['batch']}x{tier['accum']} | "
                 f"{tier['fusion']} fusion"))
    rows.append(("backbone", config["backbone"]))
    rows.append(("label years", ", ".join(str(year) for year in config["years"])))
    if sample is not None:
        counts = sample["split"].value_counts()
        rows.append(("sample", f"{counts.get('train', 0)} train / "
                     f"{counts.get('val', 0)} val patches "
                     f"x {len(config['years'])} label years"))
    materialized = manifest.get("materialized_dataset")
    if materialized:
        axes = materialized.get("validation_records_per_axis", {})
        if materialized.get("overfit_train_eval"):
            validation_summary = (
                f"{axes.get('overfit_train', '?')} reused train/evaluation records"
            )
        else:
            validation_summary = (
                f"{axes.get('spatial', '?')} spatial + "
                f"{axes.get('temporal', '?')} temporal validation"
            )
        rows.append((
            "materialized dataset",
            f"{materialized.get('records', '?'):,} embedded records | "
            f"{materialized.get('train_records_used', '?'):,} train | "
            f"{validation_summary}",
        ))
    if environment.get("gpu"):
        rows.append(("gpu", f"{environment['gpu']} "
                     f"({environment.get('gpu_memory_gb', '?')} GB)"))
    if environment.get("git_commit"):
        rows.append(("git commit", environment["git_commit"][:12]))
    if environment.get("started"):
        rows.append(("started", environment["started"]))
    return _table_html(rows)


def _settings_section(manifest: dict) -> str:
    current = manifest["training_config"]
    defaults = loop.config_record(TrainingConfig())
    rows, highlight = [], set()
    for index, key in enumerate(sorted(current)):
        default = defaults.get(key)
        rows.append((key, current[key], default))
        if current[key] != default:
            highlight.add(index)
    sections = [
        "<h2>Configuration</h2>",
        "<h3>Training (highlighted where it deviates from the current defaults)</h3>",
        _table_html(rows, header=("setting", "value", "default"),
                    highlight=highlight),
        "<h3>GPU tier</h3>",
        _table_html(sorted(manifest["tier"].items()),
                    header=("setting", "value")),
        "<h3>Environment</h3>",
        _table_html(sorted(manifest["environment"].items()),
                    header=("property", "value")),
    ]
    return "\n".join(sections)


# ------------------------------------------------------------- run reports


def patch_label_density(bucket: "Bucket | None", inputs: "pd.DataFrame",
                        config: TrainingConfig,
                        names: list[str]) -> dict[str, float]:
    """Mean label presence per patch, averaged over the run's label years.

    Read from the label rasters themselves — a few KiB each, so ranking a
    whole split costs about a megabyte and needs no Earth Engine or index."""
    import rasterio

    label_rows = inputs[(inputs["kind"] == "label")
                        & inputs["name"].isin(names)]
    missing = data.missing_cached_inputs(label_rows, config.cache_dir)
    if missing and bucket is None:
        raise FileNotFoundError(
            f"offline report is missing {len(missing)} cached labels "
            f"under {config.cache_dir} (e.g. {missing[:3]})")
    if missing:
        data.download_sample(bucket, label_rows, config)
    presence_means: dict[str, list[float]] = {}
    for label in label_rows.itertuples():
        with rasterio.open(config.cache_dir / label.blob_name) as dataset:
            presence = dataset.read(3).astype(np.float32) / 10000.0
        presence_means.setdefault(label.name, []).append(float(presence.mean()))
    return {name: sum(values) / len(values)
            for name, values in presence_means.items()}


def select_panel_patches(sample: "pd.DataFrame", inputs: "pd.DataFrame",
                         split: str, count: int, bucket: "Bucket",
                         config: TrainingConfig) -> list[tuple[str, float]]:
    """(patch, density) panels spanning the split's label-density range,
    densest first: rank every patch of the split by mean label presence and
    take evenly spaced ranks. A fixed rule with no randomness, so runs
    sharing a frozen sample render identical panels."""
    names = sorted(sample.loc[sample["split"] == split, "name"].unique())
    if not names or count < 1:
        return []
    density = patch_label_density(bucket, inputs, config, names)
    ranked = sorted(names, key=lambda name: (-density.get(name, 0.0), name))
    if count < len(ranked):
        positions = np.linspace(0, len(ranked) - 1, count).round().astype(int)
        ranked = [ranked[position] for position in positions]
    return [(name, density.get(name, 0.0)) for name in ranked]


def _prediction_panel_sections(bucket: "Bucket | None", config: TrainingConfig,
                               tier: Tier, sample: "pd.DataFrame",
                               inputs: "pd.DataFrame", model, assembler,
                               panel_patches: int) -> list[str]:
    sections = []
    incidence, incidence_fallback = sampling.load_incidence(
        bucket, config.zone, cache_dir=config.cache_dir)
    # Decode straight from the cached TIFFs: the report must not depend on a
    # pre-built decoded .npy cache that only the training VM had.
    panel_config = dataclasses.replace(config, decoded_cache=False)
    for split in ("val", "train"):
        sections.append(f"<h3>{split} split</h3>")
        panels = select_panel_patches(sample, inputs, split, panel_patches,
                                      bucket, panel_config)
        if not panels:
            sections.append(f"<p class=\"note\">no {split} patches in the "
                            "sample</p>")
            continue
        names = [name for name, _ in panels]
        densities = [density for _, density in panels]
        sections.append(
            "<p>Patches span the split's label-density range, densest "
            f"first (mean OB presence {densities[0]:.4f} &rarr; "
            f"{densities[-1]:.4f} across {panel_config.years[0]}&ndash;"
            f"{panel_config.years[-1]}).</p>")
        # Preserve the dense -> sparse panel order in the rendered rows.
        rows = sample[sample["name"].isin(names)]
        rows = rows.set_index("name").loc[names].reset_index()
        item_keys = {(name, year)
                     for name in names for year in panel_config.years}
        subset_inputs = download_item_inputs(bucket, inputs, panel_config,
                                             item_keys)
        dataset = data.StackDataset(rows, subset_inputs, panel_config,
                                    incidence, incidence_fallback, train=False)
        items = []
        for index in range(len(dataset)):
            item = predict_item(model, assembler, dataset, index, tier)
            _print_item_summary(item)
            items.append(item)
        sections.append(_panel_grid_html(items, dict(panels)))
    return sections


def _materialized_panel_indices(dataset, count: int) -> list[tuple[int, float]]:
    """Select deterministic density-spanning Arrow records for a report.

    Decoding every embedded label in a 60k-record dataset would make report
    generation needlessly expensive. Instead, rank a fixed, evenly spaced
    candidate set and then choose evenly spaced density ranks from it.
    """
    if count < 1 or not len(dataset):
        return []
    candidate_count = min(len(dataset), max(64, count * 32))
    candidates = np.unique(np.linspace(
        0, len(dataset) - 1, candidate_count).round().astype(int))
    ranked = []
    for index in candidates:
        label = dataset._decode(dataset.arrow[int(index)]["label"])
        presence_band = 0 if label.shape[0] == 4 else 2
        density = float(label[presence_band].astype(np.float32).mean() / 10000.0)
        ranked.append((int(index), density))
    ranked.sort(key=lambda item: (-item[1], item[0]))
    if count < len(ranked):
        positions = np.linspace(0, len(ranked) - 1, count).round().astype(int)
        ranked = [ranked[position] for position in positions]
    return ranked


def _materialized_prediction_panel_sections(
        config: TrainingConfig, tier: Tier, dataset_path: Path, model,
        assembler, panel_patches: int,
        nearest_frames: int | None = None) -> list[str]:
    """Render train and both held-out axes from embedded Arrow bytes."""
    from .materialized_data import MaterializedStackDataset

    sections = []
    index = pd.read_parquet(Path(dataset_path) / "index.parquet")
    if index.split.eq("val").any():
        groups = (
            ("validation — spatial holdout", "val", "spatial"),
            ("validation — temporal holdout", "val", "temporal"),
            ("training split", "train", None),
        )
    else:
        groups = (
            ("overfit training/evaluation records", "train", None),
        )
    for title, split, axis in groups:
        sections.append(f"<h3>{title}</h3>")
        dataset = MaterializedStackDataset(
            dataset_path, config, split=split, validation_axis=axis,
            train=False, nearest_frames=nearest_frames)
        panels = _materialized_panel_indices(dataset, panel_patches)
        if not panels:
            sections.append("<p class=\"note\">no records available</p>")
            continue
        sections.append(
            "<p>Records span a deterministic sampled label-density range, "
            f"densest first ({panels[0][1]:.4f} &rarr; "
            f"{panels[-1][1]:.4f}). All imagery and labels are decoded "
            "directly from the local Arrow shards."
            + (f" Predictions use the {nearest_frames} acquisition(s) "
               "nearest the label date."
               if nearest_frames is not None else
               " Predictions use the complete temporal stack.")
            + "</p>")
        items = []
        for index, density in panels:
            item = predict_item(model, assembler, dataset, index, tier)
            item["density"] = density
            _print_item_summary(item)
            items.append(item)
        sections.append(_panel_grid_html(items))
    return sections


def generate_run_report(bucket: "Bucket | None", cache_dir: Path, run_name: str, *,
                        step: int | None = None, panel_patches: int = 4,
                        output_path: Path | None = None,
                        upload: bool = True,
                        data_cache_dir: Path | None = None,
                        materialized_dataset_path: Path | None = None) -> Path:
    """Render one run's report and, by default, archive it in the bucket.

    Sections degrade gracefully for old runs that predate some artifacts
    (train log, frame manifests, snapshots): what exists is reported."""
    manifest = loop.load_run_manifest(bucket, cache_dir, run_name)
    if manifest is None:
        raise FileNotFoundError(f"no run manifest for {run_name!r}")
    config = loop.manifest_config(manifest, data_cache_dir or cache_dir)
    tier = loop.manifest_tier(manifest)
    local_run_dir = loop.run_dir(cache_dir, run_name)
    metrics_records = fetch_jsonl_records(
        bucket, loop.metrics_blob(run_name), local_run_dir / "metrics.jsonl")
    metrics_records = merge_local_retrospective_metrics(
        metrics_records, local_run_dir)
    train_records = fetch_jsonl_records(
        bucket, loop.train_log_blob(run_name), local_run_dir / "train_log.jsonl")
    sample = sampling.load_run_sample(bucket, cache_dir, run_name)
    inputs = sampling.load_run_frames(bucket, cache_dir, run_name)
    materialized = manifest.get("materialized_dataset")
    materialized_path = materialized_dataset_path
    if materialized_path is None:
        materialized_path = (
            Path(materialized["path"])
            if materialized and materialized.get("path") else None
        )

    checkpoint_path = _resolve_checkpoint(bucket, cache_dir, run_name, step,
                                          metrics_records)
    checkpoint = checkpoint_step = None
    if checkpoint_path is not None:
        if checkpoint_path.parent.name == "checkpoints":
            checkpoint_step = int(checkpoint_path.stem.removeprefix("step_"))
        elif step is not None:
            checkpoint_step = step
        else:
            best = loop.best_metric_record(metrics_records)
            checkpoint_step = (int(best["step"]) if best is not None
                               else (int(metrics_records[-1]["step"])
                                     if metrics_records else None))
        # A metrics/settings-only summary should not deserialize a large model
        # checkpoint or construct HRNet merely to say prediction panels were
        # intentionally omitted.
        if panel_patches > 0:
            checkpoint = torch.load(checkpoint_path, map_location="cpu",
                                    weights_only=False)
            checkpoint_step = checkpoint.get("optimizer_step", checkpoint_step)

    generated = time.strftime("%Y-%m-%d %H:%M UTC", time.gmtime())
    sections = [
        f"<h1>{html.escape(run_name)}</h1>",
        f"<p class=\"subtitle\">OBT student training run | generated "
        f"{generated}</p>",
        _headline_section(manifest, metrics_records, sample, checkpoint_step),
        "<h2>Evaluation</h2>",
    ]
    if metrics_records:
        sections.append(_figure_html(evaluation_curves_figure(metrics_records)))
        checkpoint_record = next(
            (record for record in metrics_records
             if record.get("step") == checkpoint_step), metrics_records[-1])
        diagnostics = evaluation_diagnostics_html(checkpoint_record)
        if diagnostics:
            sections.append(diagnostics)
    else:
        sections.append("<p class=\"note\">no evaluation metrics recorded "
                        "yet</p>")
    sections.append("<h2>Training progress</h2>")
    if train_records:
        sections.append(_figure_html(train_progress_figure(train_records)))
    else:
        sections.append("<p class=\"note\">no train log yet</p>")

    sections.append("<h2>Predictions</h2>")
    if checkpoint_path is None:
        sections.append("<p class=\"note\">no checkpoint available yet</p>")
    elif panel_patches < 1:
        sections.append("<p class=\"note\">prediction panels omitted "
                        "(--panel-patches 0)</p>")
    elif (sample is None or inputs is None) and materialized_path is None:
        sections.append("<p class=\"note\">no frozen sample/frame manifest "
                        "— prediction panels skipped</p>")
    else:
        crop_metres = tier.crop * LABEL_SCALE
        sections.append(
            f"<p>Rendered from the checkpoint at optimizer step "
            f"{checkpoint_step}. Each map is a {tier.crop}&times;{tier.crop} "
            f"px centre crop at {LABEL_SCALE} m/px ({crop_metres} m on a "
            f"side, of the 1200 m patch); the S2 median RGB is bilinearly "
            "upsampled from its native 10 m.</p>")
        device, _ = loop.pick_device()
        model, assembler = load_model_and_assembler(checkpoint, config, tier,
                                                    device)
        if materialized_path is not None:
            if not materialized_path.is_dir():
                raise FileNotFoundError(
                    f"materialized dataset is absent: {materialized_path}")
            sections += _materialized_prediction_panel_sections(
                config, tier, materialized_path, model, assembler,
                panel_patches,
                nearest_frames=(
                    int(materialized["eval_nearest_frames"])
                    if materialized
                    and materialized.get("eval_nearest_frames") else None
                ))
        else:
            sections += _prediction_panel_sections(
                bucket, config, tier, sample, inputs, model, assembler,
                panel_patches)

    if sample is not None:
        sections.append("<h2>Sample</h2>")
        if bucket is None:
            index_path = (config.cache_dir / PREFIX / "index"
                          / f"patches_z{config.zone}.parquet")
            archive_patches = (pd.read_parquet(index_path)
                               if index_path.exists() else None)
        else:
            archive_patches = gcs.read_parquet(
                bucket, f"{PREFIX}/index/patches_z{config.zone}.parquet")
        sections.append(_figure_html(
            sample_map_figure(sample, archive_patches, config.zone)))

    sections.append(_settings_section(manifest))
    if bucket is None:
        data_location = materialized_path or config.cache_dir
        sections.append(
            "<h2>Artifacts</h2><p>This report was rendered offline from "
            f"<code>{html.escape(str(local_run_dir))}</code>; imagery and "
            f"labels were read from <code>{html.escape(str(data_location))}"
            "</code>.</p>")
    else:
        sections.append(
            "<h2>Artifacts</h2><p>Checkpoints, manifests and logs for this run "
            f"live under <code>gs://{BUCKET}/{MODELS_PREFIX}/"
            f"{html.escape(run_name)}/</code>. Regenerate this report anywhere "
            "with <code>uv run python scripts/report.py --run-name "
            f"{html.escape(run_name)}</code>.</p>")

    output_path = output_path or local_run_dir / "report.html"
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(_html_page(f"{run_name} — training report",
                                      sections))
    print("report written:", output_path)
    if upload and bucket is None:
        raise ValueError("cannot upload an offline report")
    if upload:
        bucket.blob(report_blob(run_name)).upload_from_filename(
            output_path, content_type="text/html")
        print("report uploaded:", report_blob(run_name))
    return output_path


# ------------------------------------------------------------- comparisons


def comparison_curves_figure(runs: list[tuple[str, list[dict]]],
                             metric_keys: list[str]):
    """Overlay each run's evaluation curves; one panel per metric, plus
    softIoU against wall-clock training hours (compute efficiency)."""
    panels = metric_keys + ["training hours"]
    efficiency = "softIoU" in metric_keys
    if efficiency:
        panels = panels + ["softIoU vs training hours"]
    columns = 3
    rows = math.ceil(len(panels) / columns)
    figure, axes = plt.subplots(
        rows, columns, figsize=(4.6 * columns, 3.4 * rows),
        constrained_layout=True, squeeze=False,
    )
    flat = axes.ravel()
    for axis, key in zip(flat, panels):
        for run_name, records in runs:
            steps = _series(records, "step")
            hours = [seconds / 3600
                     for seconds in _series(records, "training_seconds")]
            if key == "training hours":
                axis.plot(steps, hours, linewidth=1.2, label=run_name)
            elif key == "softIoU vs training hours":
                axis.plot(hours, _series(records, "softIoU"),
                          linewidth=1.2, label=run_name)
            else:
                axis.plot(steps, _series(records, key),
                          linewidth=1.2, label=run_name)
        x_label = ("training hours" if key == "softIoU vs training hours"
                   else "optimizer step")
        axis.set_title(key)
        axis.set_xlabel(x_label)
        axis.grid(alpha=0.3)
    flat[0].legend(fontsize=8)
    for axis in flat[len(panels):]:
        axis.set_visible(False)
    return figure


def generate_comparison_report(bucket: "Bucket | None", cache_dir: Path,
                               run_names: list[str],
                               output_path: Path | None = None) -> Path:
    """Settings diff and overlaid evaluation curves across runs — needs only
    each run's manifest and metrics log (kilobytes), never imagery."""
    runs = []
    for run_name in run_names:
        manifest = loop.load_run_manifest(bucket, cache_dir, run_name)
        if manifest is None:
            raise FileNotFoundError(f"no run manifest for {run_name!r}")
        records = fetch_jsonl_records(
            bucket, loop.metrics_blob(run_name),
            loop.run_dir(cache_dir, run_name) / "metrics.jsonl")
        records = merge_local_retrospective_metrics(
            records, loop.run_dir(cache_dir, run_name))
        runs.append((run_name, manifest, records))

    metric_keys = _ordered_metric_keys(
        [record for _, _, records in runs for record in records])

    generated = time.strftime("%Y-%m-%d %H:%M UTC", time.gmtime())
    sections = [
        "<h1>Run comparison</h1>",
        f"<p class=\"subtitle\">{html.escape(', '.join(run_names))} | "
        f"generated {generated}</p>",
        "<h2>Summary</h2>",
    ]
    summary_rows = []
    for run_name, manifest, records in runs:
        config = manifest["training_config"]
        environment = manifest.get("environment", {})
        last = records[-1] if records else {}
        summary_rows.append((
            run_name,
            last.get("step", "—"),
            f"{last['training_seconds'] / 3600:.2f}"
            if "training_seconds" in last else "—",
            config["backbone"],
            config["n_patches"],
            environment.get("gpu", "—"),
            *[f"{last[key]:.4g}" if key in last else "—"
              for key in metric_keys],
        ))
    sections.append(_table_html(
        summary_rows,
        header=("run", "step", "hours", "backbone", "patches", "gpu",
                *metric_keys)))

    sections.append("<h2>Prediction reports</h2>")
    sections.append(
        "<p>Each link opens that run&rsquo;s deterministic train/validation "
        "prediction panels. A scheduled offline render may still be in "
        "progress if the file is not yet available.</p><ul>"
        + "".join(
            f'<li><a href="{html.escape(run_name)}/report.html">'
            f"{html.escape(run_name)}</a></li>"
            for run_name in run_names)
        + "</ul>")

    setting_keys: list[str] = []
    for _, manifest, _ in runs:
        for key in manifest["training_config"]:
            if key not in setting_keys:
                setting_keys.append(key)
    differing = [key for key in setting_keys if len({
        json.dumps(manifest["training_config"].get(key))
        for _, manifest, _ in runs}) > 1]
    sections.append("<h2>Differing settings</h2>")
    if differing:
        sections.append(_table_html(
            [(key, *[manifest["training_config"].get(key, "—")
                     for _, manifest, _ in runs]) for key in differing],
            header=("setting", *run_names)))
    else:
        sections.append("<p class=\"note\">identical training "
                        "configuration</p>")

    sections.append("<h2>Evaluation curves</h2>")
    curves = [(run_name, records) for run_name, _, records in runs if records]
    if curves:
        sections.append(_figure_html(
            comparison_curves_figure(curves, metric_keys)))
    else:
        sections.append("<p class=\"note\">no metrics recorded for these "
                        "runs</p>")

    output_path = output_path or cache_dir / "runs" / "comparison.html"
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(_html_page("Run comparison", sections))
    print("comparison written:", output_path)
    return output_path
