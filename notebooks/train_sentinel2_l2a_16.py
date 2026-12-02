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

# %% [markdown]
# # Train HRNet or U-Net on Sentinel-2 L2A
#
# Train a temporal HRNet-W18 or compact U-Net on the private
# `angusmcb/sentinel2-l2a-16` dataset. Sentinel-2 remains at its native 10 m
# resolution on disk and is bilinearly upsampled to 4 m on the training device.
# The decoder predicts on the teacher's aligned 1 m grid.
# Training uses random crops rather than the whole 500 m area. The dataset's
# authoritative train and validation splits drive fitting and checkpoint
# selection; a separate final cell compares registration on the existing test split.
#
# The default U-Net experiment starts from scratch in its own run directory.
# Set `MODEL_ARCHITECTURE="hrnet_w18"` to use HRNet; its earlier checkpoints
# require that architecture. `USE_DICE_LOSS=False` trains with soft-target BCE
# only, with fresh Adam state. Set it to `True`
# to use BCE + Dice. Forward passes use BF16, with FP32 losses and no gradient
# scaling. Nonfinite training loss or gradients stop the run immediately.
#
# For inspection instead of training, move the chosen checkpoint path from
# `START_CHECKPOINT` to `INSPECT_CHECKPOINT` and set `START_CHECKPOINT=None`.
# Training and Hub staging are then skipped. Curves use the saved run history;
# samples, reports and the viewer use the selected weights.

# %% [markdown]
# ## Completed HRNet training curves: 0–200,000 steps
#
# Run the next cell on its own to plot the complete saved run, without downloading
# the dataset or loading a GPU model. The archived CSVs cover all 40 reporting
# steps from 5,000 through 200,000. The dotted line marks the successful checkpoint
# at step 185,000; training continued to 200,000.
#
# The panels show train/validation loss, fixed and swept validation IoU, and
# precision/recall/F1/pixel accuracy at prediction threshold 0.35. Pixel accuracy
# includes the abundant background pixels. Edit `curve_directory` to plot another
# run's CSVs and `selected_step` to mark its chosen checkpoint. The figure is saved
# as `checkpoint_progress.png` beside the CSVs.
#
# Continue below only to inspect predictions or train a model.

# %%
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd

# Archived scalar history for the completed HRNet run; no model or dataset needed.
repository_directory = Path.cwd()
if repository_directory.name == "notebooks":
    repository_directory = repository_directory.parent
curve_directory = repository_directory / "runs/sentinel2-resume-20261013"
selected_step = 185_000

checkpoint_metrics_path = curve_directory / "checkpoint_validation_metrics.csv"
history_frame = pd.read_csv(curve_directory / "history.csv").sort_values("step")
checkpoint_metrics = (pd.read_csv(checkpoint_metrics_path) if checkpoint_metrics_path.exists()
                      else pd.DataFrame())
figure, axes = plt.subplots(3, 1, figsize=(12, 11), sharex=True, constrained_layout=True)
axes[0].plot(history_frame["step"], history_frame["loss"], label="Train")
axes[0].plot(history_frame["step"], history_frame["validation_loss"], label="Validation")
axes[0].set(title="Training and validation loss", ylabel="Loss")

axes[1].plot(history_frame["step"], history_frame["validation_aligned_iou"], marker="o", markersize=3, label="Fixed threshold 0.50")
axes[1].plot(history_frame["step"], history_frame["validation_best_swept_iou"], marker="o", markersize=3, label="Best swept threshold")
if not checkpoint_metrics.empty:
    fixed_metrics = checkpoint_metrics.loc[checkpoint_metrics["threshold"].eq(0.35)].sort_values("step")
    axes[1].plot(fixed_metrics["step"], fixed_metrics["iou"], marker="o", markersize=3, label="Fixed threshold 0.35")
    for metric in ("precision", "recall", "f1", "accuracy"):
        axes[2].plot(fixed_metrics["step"], fixed_metrics[metric], label=metric.capitalize())
if checkpoint_metrics.empty:
    axes[2].text(0.5, 0.5, "Per-checkpoint metrics are being evaluated",
                 ha="center", va="center", transform=axes[2].transAxes)
axes[1].set(title="Aligned validation IoU", ylabel="IoU")
axes[2].set(title="Aligned validation metrics at prediction threshold 0.35", ylabel="Score", xlabel="Optimizer step")
for axis in axes:
    axis.axvline(selected_step, color="0.45", linestyle=":", label=f"Selected checkpoint ({selected_step:,})")
    axis.grid(alpha=0.25)
    axis.legend()
axes[-1].set_xlim(0, history_frame["step"].max())
figure.savefig(curve_directory / "checkpoint_progress.png", dpi=160)
plt.show()


# %% [markdown]
# ## IoU at each training checkpoint
#
# Run the curves cell above, then this cell. Every dot is one saved checkpoint,
# 5,000 optimizer steps apart. Both curves use a fixed prediction threshold across
# the whole run and aligned validation labels. The table lists all 40 checkpoints;
# Δ IoU is the change since the previous checkpoint at threshold 0.35.
# The selected step 185,000 is highlighted.

# %%
from IPython.display import display

checkpoint_iou = history_frame[["step", "validation_aligned_iou"]].rename(
    columns={"validation_aligned_iou": "IoU (threshold 0.50)"}
).merge(
    checkpoint_metrics.loc[checkpoint_metrics["threshold"].eq(0.35), ["step", "iou"]]
    .rename(columns={"iou": "IoU (threshold 0.35)"}),
    on="step",
).sort_values("step")
checkpoint_iou["Δ IoU (threshold 0.35)"] = checkpoint_iou["IoU (threshold 0.35)"].diff()
checkpoint_iou["Selected"] = checkpoint_iou["step"].eq(selected_step).map({True: "← selected", False: ""})

checkpoint_figure, checkpoint_axis = plt.subplots(figsize=(16, 5), constrained_layout=True)
for column in ("IoU (threshold 0.35)", "IoU (threshold 0.50)"):
    checkpoint_axis.plot(checkpoint_iou["step"], checkpoint_iou[column], marker="o", markersize=4, label=column)
checkpoint_axis.axvline(selected_step, color="0.4", linestyle=":", label=f"Selected step {selected_step:,}")
checkpoint_axis.set_xticks(checkpoint_iou["step"],
                          [f"{step // 1000}k" for step in checkpoint_iou["step"]], rotation=60)
checkpoint_axis.set(xlabel="Training checkpoint (optimizer step)", ylabel="Aligned validation IoU",
                    title="Validation IoU at every 5,000-step checkpoint", xlim=(0, 200_000))
checkpoint_axis.grid(alpha=0.25)
checkpoint_axis.legend()
checkpoint_figure.savefig(curve_directory / "checkpoint_iou.png", dpi=160)
plt.show()

display(checkpoint_iou.set_index("step").style.format({
    "IoU (threshold 0.50)": "{:.5f}", "IoU (threshold 0.35)": "{:.5f}",
    "Δ IoU (threshold 0.35)": "{:+.5f}",
}, na_rep="—").set_properties(
    subset=pd.IndexSlice[[selected_step], :], **{"background-color": "#fff2cc", "color": "#222"}
))

# %% [markdown]
# ## Training and validation IoU at threshold 0.35
#
# Every saved checkpoint is evaluated on a fixed random sample of 10,000 training records and all
# 10,187 validation records, once each, using centre crops without augmentation.
# Both curves use the same ±6 m soft MSE alignment, teacher cutoff 0.50 and
# prediction cutoff 0.35. These are retrospective checkpoint metrics, rather than
# averages of the random training crops. Seed 42 selects the same sample without
# replacement for all 40 checkpoints. The selected step 185,000 is marked.
# Run the curves cell above, then the next cell to regenerate this graph.

# %%
training_metrics_path = curve_directory / "checkpoint_training_metrics.csv"
if not training_metrics_path.exists():
    raise FileNotFoundError(
        "Training IoU was not recorded. Run the training-set checkpoint evaluation "
        "below and copy checkpoint_training_metrics.csv into curve_directory."
    )
training_curve = pd.read_csv(training_metrics_path)
validation_curve = pd.read_csv(curve_directory / "checkpoint_validation_metrics.csv")
iou_figure, iou_axis = plt.subplots(figsize=(14, 5), constrained_layout=True)
for split, frame in (("Training", training_curve), ("Validation", validation_curve)):
    values = frame.loc[frame["threshold"].eq(0.35)].sort_values("step")
    iou_axis.plot(values["step"], values["iou"], marker="o", markersize=4, label=split)
iou_axis.axvline(selected_step, color="0.4", linestyle=":", label="Selected checkpoint")
iou_axis.set(title="Training and validation IoU — prediction threshold 0.35",
             xlabel="Optimizer step", ylabel="Aligned IoU", xlim=(0, history_frame["step"].max()))
iou_axis.grid(alpha=0.25)
iou_axis.legend()
iou_figure.savefig(curve_directory / "training_validation_iou_035.png", dpi=160)
plt.show()

# %% [markdown]
# ## Training and validation loss
#
# Recorded BCE + Dice loss through all 200,000 optimizer steps. Training loss is
# averaged over the sampled, augmented training batches between reports;
# validation loss uses the full validation split's centre crops at each checkpoint.
# These are the losses saved during training. The selected step 185,000 is marked.

# %%
loss_history = pd.read_csv(curve_directory / "history.csv").sort_values("step")
loss_figure, loss_axis = plt.subplots(figsize=(14, 5), constrained_layout=True)
loss_axis.plot(loss_history["step"], loss_history["loss"], marker="o", markersize=4, label="Training")
loss_axis.plot(loss_history["step"], loss_history["validation_loss"], marker="o", markersize=4, label="Validation")
loss_axis.axvline(selected_step, color="0.4", linestyle=":", label="Selected checkpoint")
loss_axis.set(title="Training and validation loss", xlabel="Optimizer step", ylabel="BCE + Dice loss",
              xlim=(0, loss_history["step"].max()))
loss_axis.grid(alpha=0.25)
loss_axis.legend()
loss_figure.savefig(curve_directory / "training_validation_loss.png", dpi=160)
plt.show()

# %% [markdown]
# ## Validation precision, recall and F1 through training
#
# All three metrics use the full validation split at each checkpoint, fixed
# prediction threshold **0.35**, teacher cutoff **0.50**, and ±6 m soft MSE
# alignment. Scores aggregate pixel confusion counts over the split (micro
# precision, recall and F1). The selected step 185,000 is marked.

# %%
prf_validation = pd.read_csv(curve_directory / "checkpoint_validation_metrics.csv")
prf_values = prf_validation.loc[prf_validation["threshold"].eq(0.35)].sort_values("step")
prf_figure, prf_axis = plt.subplots(figsize=(14, 5), constrained_layout=True)
for metric, label in (("precision", "Precision"), ("recall", "Recall"), ("f1", "F1")):
    prf_axis.plot(prf_values["step"], prf_values[metric], marker="o", markersize=4, label=label)
prf_axis.axvline(selected_step, color="0.4", linestyle=":", label="Selected checkpoint")
prf_axis.set(title="Validation precision, recall and F1 — threshold 0.35",
             xlabel="Optimizer step", ylabel="Score", xlim=(0, 200_000))
prf_axis.grid(alpha=0.25)
prf_axis.legend()
prf_figure.savefig(curve_directory / "validation_precision_recall_f1_035.png", dpi=160)
plt.show()

# %% [markdown]
# ## Selected step-185,000 checkpoint: test results
#
# Fixed prediction cutoff **0.35**, teacher cutoff **0.50**. Checkpoint and threshold
# were fixed before this test evaluation. Native = the full existing test split;
# clean = the previously audited cohort excluding overlap with either model's
# training and validation sets. The audit cannot establish all historical training
# ancestry. Aligned results allow ±6 m soft MSE registration; unshifted scores
# measure agreement without that registration. These are teacher-agreement scores.
#
# | cohort   | alignment   |   crops |     iou |   precision |   recall |      f1 |   accuracy |
# |:---------|:------------|--------:|--------:|------------:|---------:|--------:|-----------:|
# | clean    | aligned_6m  |   10908 | 0.45416 |     0.58825 |  0.66581 | 0.62463 |    0.98973 |
# | clean    | unshifted   |   10908 | 0.35285 |     0.49156 |  0.55563 | 0.52163 |    0.98690 |
# | native   | aligned_6m  |   11224 | 0.45283 |     0.58696 |  0.66462 | 0.62338 |    0.98987 |
# | native   | unshifted   |   11224 | 0.35130 |     0.48988 |  0.55393 | 0.51994 |    0.98708 |
#
# Example panels below show the first record from each teacher-density stratum,
# selected independently of model performance. All twelve panels (three per stratum)
# and the per-crop metrics are retained in
# `runs/sentinel2-training-test-iou-20261020/results/`.
# White = true positive, green = false negative, magenta = false positive.
# Pixel accuracy includes background.

# %%
from IPython.display import Image, display

test_results_directory = repository_directory / "runs/sentinel2-training-test-iou-20261020/results"
display(pd.read_csv(test_results_directory / "test_metrics.csv"))
for stratum in ("dense", "medium", "sparse", "empty"):
    display(Image(filename=str(test_results_directory / "test_images" / f"{stratum}_00.png")))

# %% [markdown]
# ## Step 185,000: test results by AOI
#
# Run the next cell independently; it reads the saved test predictions' pixel
# counts and needs no dataset download or GPU. AOI means the dataset's `area_id`
# (500 m area); all reference dates for each area are pooled. The **full test
# split** contains 11,224 center crops across 4,702 AOIs, without the clean-cohort
# exclusions used in the comparison above.
#
# The displayed table uses the fixed prediction threshold **0.35**, teacher cutoff
# **0.50**, and **±6 m MSE alignment**. Edit `test_prediction_threshold` or
# `test_alignment` to inspect the other saved settings (0.50 or `unshifted`).
# Scores use summed pixel confusion counts per AOI, rather than averaging crop
# scores. Empty denominators produce 0, matching the existing evaluation.
# `crops` counts reference-date records, not distinct areas. These measure agreement
# with the teacher; accuracy includes background pixels.
#
# The cell saves **all AOIs, both alignments and both prediction thresholds** to
# `test_metrics_by_aoi.csv` beside the existing results. Pandas abbreviates the
# large displayed table; use `test_aoi_results.loc[["area_id_here"]]` to inspect
# specific areas.

# %%
from pathlib import Path

import pandas as pd
from IPython.display import display

test_prediction_threshold = 0.35
test_alignment = "aligned_6m"  # Or "unshifted".
repository_directory = Path.cwd()
if repository_directory.name == "notebooks":
    repository_directory = repository_directory.parent
test_results_directory = repository_directory / "runs/sentinel2-training-test-iou-20261020/results"
test_crop_metrics = pd.read_csv(test_results_directory / "test_crop_metrics.csv")
assert test_crop_metrics["step"].eq(185_000).all(), "Expected the selected step-185,000 checkpoint"

confusion_columns = ["true_positive", "false_positive", "false_negative", "true_negative"]
test_aoi_metrics = test_crop_metrics.groupby(
    ["step", "threshold", "alignment", "area_id"], as_index=False
).agg(crops=("record_id", "size"), **{column: (column, "sum") for column in confusion_columns})
true_positive, false_positive, false_negative, true_negative = (
    test_aoi_metrics[column] for column in confusion_columns
)
test_aoi_metrics["iou"] = true_positive / (true_positive + false_positive + false_negative).clip(lower=1)
test_aoi_metrics["precision"] = true_positive / (true_positive + false_positive).clip(lower=1)
test_aoi_metrics["recall"] = true_positive / (true_positive + false_negative).clip(lower=1)
test_aoi_metrics["f1"] = 2 * true_positive / (2 * true_positive + false_positive + false_negative).clip(lower=1)
test_aoi_metrics["accuracy"] = (true_positive + true_negative) / test_aoi_metrics[confusion_columns].sum(axis=1).clip(lower=1)
test_aoi_metrics.insert(0, "split", "test")
test_aoi_metrics.to_csv(test_results_directory / "test_metrics_by_aoi.csv", index=False)

test_aoi_results = test_aoi_metrics.loc[
    test_aoi_metrics["threshold"].eq(test_prediction_threshold)
    & test_aoi_metrics["alignment"].eq(test_alignment)
].set_index("area_id")[["crops", "iou", "precision", "recall", "f1", "accuracy", *confusion_columns]]
print(f"Step 185,000 | test | threshold {test_prediction_threshold} | {test_alignment}")
print(f"{len(test_aoi_results):,} AOIs; {test_aoi_results['crops'].sum():,} center crops")
display(test_aoi_results)


# %% [markdown]
# ## Five-panel views from the matched student test dataset
#
# Run the following three cells independently of training. They use
# [`angusmcb/sentinel2-teacher-test-by-date-600m`](https://huggingface.co/datasets/angusmcb/sentinel2-teacher-test-by-date-600m)
# at pinned revision `676ff12066119343317e36783b5d7d4e6ac24c09` (3,063 dated records,
# 2,962 teacher windows in Aweil and Juba West). The two Parquet files are cached
# locally under `cache/sentinel2-teacher-test-by-date-600m/data/` (about 520 MB).
# The full training dataset is not needed.
#
# Select 400 different windows per AOI (800 total), retaining the earlier
# 200 per AOI and adding 200 uniformly random unused windows per AOI (seed 20261109); an additional
# criterion ensures a partially masked example per AOI where available. All views
# are saved, but only three per AOI are embedded to keep the notebook manageable. Selection never uses model performance. Edit `view_record_ids` to
# choose exact records. All selected inputs must be ready. The record's saved
# OSM polygons already include the original label shifts; no shift is reapplied.
# The saved `evaluation_mask` supplies the gray exclusion mask, including date
# support and invalid-input exclusions. This is a visualization, not a new metric
# or a threshold-selection run.
#
# Rows show **Esri → Esri + OSM labels/mask → Esri + teacher predictions → native
# S2 RGB → S2 + student predictions**. Both probability cutoffs remain **0.35**;
# fluorescent pink is fully opaque. Reference OSM labels are binary polygons.
# The teacher is the published `hot-z17-resnet18-footprints` checkpoint
# `734c4f9a7a6057e2f4f7b186d4cbf0dea66eae74`; the student remains step 185,000.
# Unlike the previous views, every OSM label and mask now comes from the same
# matched test record as its image. The teacher consumes that original 256×256
# image. Student inputs cover 600 m at 10 m, resized only in memory to 4 m and
# padded to 160×160; probabilities are projected back to the original Esri grid
# before thresholding. No translation search is applied.
#
# S2 RGB uses the newest capture's original 10 m samples. Their pixel corners are
# projected to the Esri grid and drawn as solid pixel cells without interpolation.
# The five panels show the **original Esri tile footprint**, rather than the full
# 600 m context. The overall title identifies the AOI and window; imagery dates appear under the panel headings.
# **Esri imagery date** is the `capture_date` resolved from the same-release mosaic
# footprints for this record's unmasked date portion. It is **not** `release_date`,
# which is the Wayback publication date; mixed-date tiles can show other imagery
# dates outside the record mask. The S2 RGB titles give `datetimes[0]`, the actual
# UTC acquisition date of the newest input capture shown in the background.
# Predictions consume all four captures. The selection CSV retains both Esri dates
# and the full S2 RGB acquisition timestamp.
# Only five-panel PNGs go in
# `runs/sentinel2-training-test-iou-20261020/results/test_rgb_crops/aweil/` and
# `runs/sentinel2-training-test-iou-20261020/results/test_rgb_crops/juba west/`.
# Names begin with the four-digit window ID, followed by the imagery date.
# Ranked selections refer to these same files without duplicate copies.
# The previous views are retained in the parent directory.
#
#
# Rebuilt on 9 November 2026 against the pinned published revision. Its two test
# Parquet file identities are identical to the original revision; the added
# validation split is not used for these views.
#
#
# IoU and F1 compare both models to the stored OSM reference on the same
# `evaluation_mask`, excluding the documented four-native-pixel border. Both
# prediction cutoffs are 0.35. Summaries pool confusion counts (micro scores),
# rather than averaging per-image scores. Undefined per-image scores are NaN.
# These scores describe the displayed windows (the earlier density selection plus random additions), not the full
# test split. Metrics, summary, and selection CSVs are saved in the parent folder
# with the `matched_teacher_test_600m_` prefix, outside the image-only folder.
#
#
# Panel subtitles show the Esri imagery date, teacher IoU/F1, S2 RGB acquisition
# date, and student IoU/F1. The overall title contains only AOI and window ID, with
# minimal spacing between the title and panel headings. Every panel has an
# explicitly square plotting box. S2 dates are displayed without the UTC suffix;
# the timestamps remain UTC in the selection CSV.
# Random sampling reduces selection-order clustering but imposes no minimum
# spatial separation between windows.
#

# %%
from pathlib import Path
from io import BytesIO
import json

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import pyarrow.parquet as parquet
from PIL import Image as PILImage
import torch
import torch.nn.functional as F
from safetensors.torch import load_file
from affine import Affine
from pyproj import Transformer
from rasterio.warp import reproject, Resampling
from torchvision.transforms.v2 import functional as TF

from ssd_rs.inference.l2a_hrnet import load_checkpoint
from ssd_rs.inference.matched_teacher_test import (
    ResNet18UNet, native_observation, native_tensor, tile_bounds, matched_add_masks,
)

repository_directory = Path.cwd()
if repository_directory.name == "notebooks":
    repository_directory = repository_directory.parent
view_dataset_revision = "676ff12066119343317e36783b5d7d4e6ac24c09"
view_dataset_directory = repository_directory / "cache/sentinel2-teacher-test-by-date-600m/data"
view_output_directory = repository_directory / "runs/sentinel2-training-test-iou-20261020/results/test_rgb_crops"
view_output_directory.mkdir(parents=True, exist_ok=True)
view_device = "cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu"
view_student, view_student_info = load_checkpoint(
    repository_directory / "models/sentinel2-teacher-step185000/model.pt", device=view_device,
)
assert view_student_info["step"] == 185000
view_teacher_directory = repository_directory / "models/esri-z17-teacher"
view_teacher_config = json.loads((view_teacher_directory / "config.json").read_text())
view_teacher = ResNet18UNet(base=view_teacher_config["base"])
view_teacher.load_state_dict(load_file(str(view_teacher_directory / "model.safetensors")), strict=True)
view_teacher.to(view_device).eval()
print(f"Student step {view_student_info['step']:,} and Esri teacher ready on {view_device}")


# %%
view_record_ids = []  # Optional exact record IDs from the new test dataset.
view_count_per_aoi = 400
view_random_seed = 20261109
view_aoi_names = {"hot-58879-v1": "Aweil", "hot-39969-v1": "Juba West"}
view_scalar_columns = ["record_id", "teacher_index", "source_id", "capture_date", "building_count", "masked_fraction", "status", "student_score_overlap", "student_context_overlap", "release_id", "release_date", "datetimes"]
view_files = sorted(view_dataset_directory.glob("test-*.parquet"))
view_metadata = pd.concat([
    parquet.read_table(filename, columns=view_scalar_columns).to_pandas().assign(parquet_file=str(filename))
    for filename in view_files
], ignore_index=True)
assert len(view_metadata) == 3063, "Expected the pinned matched test dataset"
view_metadata["s2_rgb_acquired_at"] = pd.to_datetime(view_metadata["datetimes"].map(lambda values: values[0]), utc=True)
# Preserve the twelve previous examples when expanding, as well as on subsequent reruns.
previous_selection_path = view_output_directory / "matched_teacher_test_600m_selection.csv"
previous_selection = pd.read_csv(previous_selection_path) if previous_selection_path.exists() else pd.DataFrame(columns=["record_id"])
if view_record_ids:
    view_selection = view_metadata.set_index("record_id").loc[view_record_ids].reset_index()
else:
    selected_groups = []
    for source_id in view_aoi_names:
        candidates = view_metadata.loc[view_metadata.source_id.eq(source_id) & view_metadata.status.eq("ready")]
        candidates = candidates.sort_values(["building_count", "record_id"]).drop_duplicates("teacher_index")
        retained = candidates.loc[candidates.record_id.isin(previous_selection.record_id)].head(view_count_per_aoi)
        remaining = candidates.loc[~candidates.teacher_index.isin(retained.teacher_index)]
        count = min(view_count_per_aoi - len(retained), len(remaining))
        added = remaining.sample(n=count, random_state=view_random_seed)
        added = added.assign(selection_group="random_addition")
        if "selection_group" not in retained:
            retained = retained.assign(selection_group="previous_selection")
        chosen = pd.concat([retained, added]).copy()
        partial = candidates.loc[candidates.masked_fraction.between(0.05, 0.80)]
        if not partial.empty and not chosen.masked_fraction.gt(0.05).any():
            partial = partial.loc[~partial.teacher_index.isin(chosen.teacher_index)]
            if not partial.empty:
                chosen = pd.concat([chosen.iloc[1:], partial.iloc[[len(partial) // 2]]])
        selected_groups.append(chosen)
    view_selection = pd.concat(selected_groups, ignore_index=True)
assert view_selection.status.eq("ready").all()
assert not view_selection.teacher_index.duplicated().any(), "Choose distinct spatial windows for the contact sheet"
view_selection["aoi"] = view_selection.source_id.map(view_aoi_names)
view_selection = view_selection.groupby("aoi", group_keys=False).sample(frac=1, random_state=view_random_seed)
view_selection["dataset_revision"] = view_dataset_revision
view_selection.drop(columns="parquet_file").to_csv(view_output_directory / "matched_teacher_test_600m_selection.csv", index=False)
# Only materialize the selected records with their imagery and polygons.
view_records_by_id = {}
for filename, group in view_selection.groupby("parquet_file"):
    table = parquet.read_table(filename, filters=[("record_id", "in", group.record_id.tolist())])
    view_records_by_id.update({row["record_id"]: row for row in table.to_pylist()})
view_records = [view_records_by_id[record_id] for record_id in view_selection.record_id]
# Save all images but embed only three examples per AOI to keep this notebook small.
view_display_ids = set()
for _, group in view_selection.groupby("aoi"):
    view_display_ids.update(group.iloc[np.unique([0, len(group) // 2, len(group) - 1])].record_id)
display(view_selection[["record_id", "aoi", "capture_date", "release_date", "s2_rgb_acquired_at", "building_count", "masked_fraction"]])


# %%
view_threshold = 0.35
view_pink = (1, 0.08, 0.65)
view_metric_rows = []
for view_number, record in enumerate(view_records, start=1):
    s2_rgb_date = pd.Timestamp(record["datetimes"][0]).strftime("%Y-%m-%d")
    image = PILImage.open(BytesIO(record["image"]["bytes"])).convert("RGB")
    reference = np.asarray(matched_add_masks({**record, "image": image})["labels"]).astype(bool)
    valid = np.asarray(PILImage.open(BytesIO(record["evaluation_mask"]["bytes"]))).astype(bool)
    frames = np.stack([native_tensor(payload, grid, record["read_bounds"])
                       for payload, grid in zip(record["native_frames"], record["native_grids"])])
    assert frames.shape == (4, 12, 60, 60)
    # Native values for display, before the model's tensor resize or gap filling.
    raw_latest, raw_invalid = native_observation(record["native_frames"][0], record["native_grids"][0], record["read_bounds"])
    native_rgb = np.clip(raw_latest[[3, 2, 1]].transpose(1, 2, 0) / 10000 / 0.30, 0, 1)
    rgb_alpha = (~raw_invalid[[3, 2, 1]].any(axis=0)).astype(float)
    native_rgba = np.dstack([native_rgb, rgb_alpha])
    values = torch.as_tensor(frames.astype(np.float32), device=view_device) / 10000
    values = F.pad(TF.resize(values, [150, 150], antialias=True), (5, 5, 5, 5), mode="replicate")[None]
    teacher_values = torch.from_numpy(np.asarray(image).copy()).permute(2, 0, 1)[None].to(view_device, dtype=torch.float32) / 255
    with torch.inference_mode():
        student_logits = view_student(values)
        teacher_probability = view_teacher(teacher_values).sigmoid()[0, 0].cpu().numpy()
    assert student_logits.shape == (1, 1, 640, 640)
    student_probability_utm = student_logits[0, 0, 20:-20, 20:-20].sigmoid().cpu().numpy()
    left, bottom, right, top = record["read_bounds"]
    west, south, east, north = tile_bounds(record["tile_x"], record["tile_y"], record["zoom"])
    tile_transform = Affine((east-west)/256, 0, west, 0, (south-north)/256, north)
    student_probability = np.full((256, 256), np.nan, np.float32)
    reproject(student_probability_utm, student_probability,
              src_transform=Affine(1, 0, left, 0, -1, top), src_crs=f"EPSG:{record['epsg']}",
              dst_transform=tile_transform, dst_crs="EPSG:3857", resampling=Resampling.bilinear, dst_nodata=np.nan)
    assert np.isfinite(student_probability[valid]).all()
    # Same native OSM reference and scoring support for both frozen models.
    score_valid = valid.copy()
    score_valid[:4] = score_valid[-4:] = False
    score_valid[:, :4] = score_valid[:, -4:] = False
    for model_name, probability in [("teacher", teacher_probability), ("student", student_probability)]:
        assert np.isfinite(probability[score_valid]).all()
        prediction = probability >= view_threshold
        tp = int((prediction & reference & score_valid).sum())
        fp = int((prediction & ~reference & score_valid).sum())
        fn = int((~prediction & reference & score_valid).sum())
        tn = int((~prediction & ~reference & score_valid).sum())
        view_metric_rows.append(dict(
            record_id=record["record_id"], aoi=view_aoi_names[record["source_id"]],
            model=model_name, threshold=view_threshold, pixels=int(score_valid.sum()),
            tp=tp, fp=fp, fn=fn, tn=tn,
            iou=tp / (tp + fp + fn) if tp + fp + fn else np.nan,
            f1=2 * tp / (2 * tp + fp + fn) if 2 * tp + fp + fn else np.nan,
            dataset_revision=view_dataset_revision,
        ))
    # Project every 10 m pixel corner; pcolormesh preserves source pixel values.
    xs, ys = np.meshgrid(np.arange(left, right + 1, 10), np.arange(top, bottom - 1, -10))
    mercator_x, mercator_y = Transformer.from_crs(record["epsg"], 3857, always_xy=True).transform(xs, ys)
    pixel_x = (mercator_x - west) / (east - west) * 256
    pixel_y = (north - mercator_y) / (north - south) * 256
    figure, axes = plt.subplots(1, 5, figsize=(25, 5.5))
    figure.subplots_adjust(left=0.01, right=0.99, bottom=0.02, top=0.86, wspace=0.10)
    for axis in axes[:3]:
        axis.imshow(image, extent=(0, 256, 256, 0), interpolation="nearest")
    for axis in axes[3:]:
        axis.pcolormesh(pixel_x, pixel_y, native_rgba, shading="flat", antialiased=False, zorder=0)
    shade = np.zeros((256, 256, 4), dtype=np.float32)
    shade[..., :3] = 0.4
    shade[..., 3] = (~valid) * 0.75
    for axis in (axes[1], axes[2], axes[4]):
        axis.imshow(shade, extent=(0, 256, 256, 0), interpolation="nearest", zorder=1)
    for axis, mask in [(axes[1], reference), (axes[2], teacher_probability >= view_threshold), (axes[4], student_probability >= view_threshold)]:
        overlay = np.zeros((256, 256, 4), dtype=np.float32)
        overlay[..., :3] = view_pink
        overlay[..., 3] = mask & valid
        axis.imshow(overlay, extent=(0, 256, 256, 0), interpolation="nearest", zorder=2)
    for axis in axes:
        axis.set(xlim=(0, 256), ylim=(256, 0))
        axis.set_aspect("equal", adjustable="box")
        axis.set_box_aspect(1)
        axis.axis("off")
    teacher_scores, student_scores = view_metric_rows[-2:]
    titles = [
        f"Original Esri reference\nImagery date {record['capture_date']}",
        "Esri + OSM labels and mask",
        f"Esri + teacher predictions ≥ {view_threshold:.2f}\nIoU {teacher_scores['iou']:.3f} · F1 {teacher_scores['f1']:.3f}",
        f"Sentinel-2 RGB — native 10 m pixels\nAcquired {s2_rgb_date}",
        f"S2 student predictions ≥ {view_threshold:.2f}\nIoU {student_scores['iou']:.3f} · F1 {student_scores['f1']:.3f}",
    ]
    for axis, title in zip(axes, titles):
        axis.set_title(title)
    caption = f"{view_aoi_names[record['source_id']]} · Window {record['teacher_index']}"
    figure.suptitle(caption, y=0.965)
    stem = f"{record['teacher_index']:04d}_{record['capture_date']}"
    aoi_output_directory = view_output_directory / view_aoi_names[record["source_id"]].lower()
    aoi_output_directory.mkdir(exist_ok=True)
    figure.savefig(aoi_output_directory / f"{stem}.png", dpi=180)
    if record["record_id"] in view_display_ids:
        plt.show()
    plt.close(figure)
    if view_number % 10 == 0 or view_number == len(view_records):
        print(f"Saved {view_number}/{len(view_records)} views; latest: {stem}", flush=True)
print(f"Saved {len(view_records)} five-panel views to {view_output_directory}")

view_metrics_path = view_output_directory / "matched_teacher_test_600m_metrics.csv"
previous_view_metrics = pd.read_csv(view_metrics_path) if view_metrics_path.exists() else pd.DataFrame()
view_metrics = pd.concat([previous_view_metrics, pd.DataFrame(view_metric_rows)], ignore_index=True).drop_duplicates(["record_id", "model"], keep="last")
view_metrics.to_csv(view_metrics_path, index=False)


# %%
view_metrics = pd.read_csv(view_output_directory / "matched_teacher_test_600m_metrics.csv")
view_summary_rows = []
for aoi, frame in [("All displayed windows", view_metrics), *list(view_metrics.groupby("aoi"))]:
    for model_name, group in frame.groupby("model"):
        tp, fp, fn, tn = map(int, group[["tp", "fp", "fn", "tn"]].sum())
        view_summary_rows.append(dict(
            aoi=aoi, model=model_name, windows=len(group), pixels=int(group.pixels.sum()),
            tp=tp, fp=fp, fn=fn, tn=tn,
            iou=tp / (tp + fp + fn) if tp + fp + fn else np.nan,
            f1=2 * tp / (2 * tp + fp + fn) if 2 * tp + fp + fn else np.nan,
        ))
view_summary = pd.DataFrame(view_summary_rows)
view_summary.to_csv(view_output_directory / "matched_teacher_test_600m_summary.csv", index=False)
display(view_summary[["aoi", "model", "windows", "iou", "f1"]])


# %% [markdown]
# ### Rank the full test split and add missing best panels
#
# Run model setup, the full-test scoring cell, and the ranking cell below. Every
# one of the 3,063 dated test records (2,962 windows) is scored for both frozen
# models at 0.35 on the same evaluation mask and four-pixel border exclusion.
# Previously computed scores at those settings are reused. Full scores are saved
# outside the image folders. IoU and F1 have the same ordering; undefined scores
# are excluded and ties use record ID.
#
# The ranking cell saves **all ranks** plus the top 25 per AOI/model. It prepares
# `view_records` with only the best records whose panels are missing. Run the
# existing five-panel plotting cell above again to create these additional images;
# existing images stay in place. No extra image folders or duplicate ranked copies
# are created. The ranking CSV includes the zero-padded image filenames.
#

# %%
# Score every dated test record, reusing previously calculated scores at the same frozen settings.
view_aoi_names = {"hot-58879-v1": "Aweil", "hot-39969-v1": "Juba West"}
full_test_metrics_path = view_output_directory / "matched_teacher_test_600m_full_test_metrics.csv"
full_test_metadata = pd.concat([
    parquet.read_table(filename, columns=["record_id", "teacher_index", "source_id", "status", "capture_date"]).to_pandas()
    for filename in sorted(view_dataset_directory.glob("test-*.parquet"))
], ignore_index=True)
assert len(full_test_metadata) == 3063 and full_test_metadata.status.eq("ready").all()
existing_metrics_path = full_test_metrics_path if full_test_metrics_path.exists() else view_output_directory / "matched_teacher_test_600m_metrics.csv"
existing_metrics = pd.read_csv(existing_metrics_path)
assert existing_metrics.threshold.eq(0.35).all()
assert existing_metrics.dataset_revision.eq(view_dataset_revision).all()
complete_records = existing_metrics.groupby("record_id").model.agg(set)
complete_record_ids = set(complete_records.index[complete_records.map(lambda models: models == {"teacher", "student"})])
assert complete_record_ids.issubset(set(full_test_metadata.record_id))
view_threshold = 0.35
view_metric_rows = existing_metrics.to_dict("records")
def unscored_test_records():
    for filename in sorted(view_dataset_directory.glob("test-*.parquet")):
        for batch in parquet.ParquetFile(filename).iter_batches(batch_size=32):
            for row in batch.to_pylist():
                if row["record_id"] not in complete_record_ids:
                    yield row
remaining_record_count = len(full_test_metadata) - len(complete_record_ids)
print(f"Already scored {len(complete_record_ids)}; scoring remaining {remaining_record_count} records", flush=True)
for view_number, record in enumerate(unscored_test_records(), start=1):
    image = PILImage.open(BytesIO(record["image"]["bytes"])).convert("RGB")
    reference = np.asarray(matched_add_masks({**record, "image": image})["labels"]).astype(bool)
    valid = np.asarray(PILImage.open(BytesIO(record["evaluation_mask"]["bytes"]))).astype(bool)
    frames = np.stack([native_tensor(payload, grid, record["read_bounds"])
                       for payload, grid in zip(record["native_frames"], record["native_grids"])])
    assert frames.shape == (4, 12, 60, 60)
    values = torch.as_tensor(frames.astype(np.float32), device=view_device) / 10000
    values = F.pad(TF.resize(values, [150, 150], antialias=True), (5, 5, 5, 5), mode="replicate")[None]
    teacher_values = torch.from_numpy(np.asarray(image).copy()).permute(2, 0, 1)[None].to(view_device, dtype=torch.float32) / 255
    with torch.inference_mode():
        student_logits = view_student(values)
        teacher_probability = view_teacher(teacher_values).sigmoid()[0, 0].cpu().numpy()
    assert student_logits.shape == (1, 1, 640, 640)
    student_probability_utm = student_logits[0, 0, 20:-20, 20:-20].sigmoid().cpu().numpy()
    left, bottom, right, top = record["read_bounds"]
    west, south, east, north = tile_bounds(record["tile_x"], record["tile_y"], record["zoom"])
    tile_transform = Affine((east-west)/256, 0, west, 0, (south-north)/256, north)
    student_probability = np.full((256, 256), np.nan, np.float32)
    reproject(student_probability_utm, student_probability,
              src_transform=Affine(1, 0, left, 0, -1, top), src_crs=f"EPSG:{record['epsg']}",
              dst_transform=tile_transform, dst_crs="EPSG:3857", resampling=Resampling.bilinear, dst_nodata=np.nan)
    assert np.isfinite(student_probability[valid]).all()
    # Same native OSM reference and scoring support for both frozen models.
    score_valid = valid.copy()
    score_valid[:4] = score_valid[-4:] = False
    score_valid[:, :4] = score_valid[:, -4:] = False
    for model_name, probability in [("teacher", teacher_probability), ("student", student_probability)]:
        assert np.isfinite(probability[score_valid]).all()
        prediction = probability >= view_threshold
        tp = int((prediction & reference & score_valid).sum())
        fp = int((prediction & ~reference & score_valid).sum())
        fn = int((~prediction & reference & score_valid).sum())
        tn = int((~prediction & ~reference & score_valid).sum())
        view_metric_rows.append(dict(
            record_id=record["record_id"], aoi=view_aoi_names[record["source_id"]],
            model=model_name, threshold=view_threshold, pixels=int(score_valid.sum()),
            tp=tp, fp=fp, fn=fn, tn=tn,
            iou=tp / (tp + fp + fn) if tp + fp + fn else np.nan,
            f1=2 * tp / (2 * tp + fp + fn) if 2 * tp + fp + fn else np.nan,
            dataset_revision=view_dataset_revision,
        ))

    if view_number % 100 == 0 or view_number == remaining_record_count:
        pd.DataFrame(view_metric_rows).to_csv(full_test_metrics_path, index=False)
        print(f"Scored {len(complete_record_ids) + view_number}/{len(full_test_metadata)} test records", flush=True)
full_test_metrics = pd.DataFrame(view_metric_rows)
assert len(full_test_metrics) == 2 * len(full_test_metadata)
assert full_test_metrics.groupby("record_id").model.nunique().eq(2).all()
full_test_metrics.to_csv(full_test_metrics_path, index=False)


# %%
top_view_count = 25
full_test_metrics = pd.read_csv(view_output_directory / "matched_teacher_test_600m_full_test_metrics.csv")
assert full_test_metrics.record_id.nunique() == 3063
full_rankings = []
for (aoi, model_name), group in full_test_metrics.groupby(["aoi", "model"]):
    selected = group.dropna(subset=["iou", "f1"]).sort_values(
        ["iou", "f1", "record_id"], ascending=[False, False, True]
    ).copy()
    selected["rank"] = range(1, len(selected) + 1)
    full_rankings.append(selected)
full_rankings = pd.concat(full_rankings, ignore_index=True)
full_rankings = full_rankings.merge(full_test_metadata[["record_id", "teacher_index", "capture_date"]], on="record_id", validate="many_to_one")
full_rankings["image_file"] = [
    f"{row.aoi.lower()}/{row.teacher_index:04d}_{row.capture_date}.png"
    for row in full_rankings.itertuples()
]
full_rankings.to_csv(view_output_directory / "matched_teacher_test_600m_full_test_rankings.csv", index=False)
top_view_rankings = full_rankings.loc[full_rankings["rank"].le(top_view_count)]
top_view_rankings.to_csv(view_output_directory / "matched_teacher_test_600m_top_scores.csv", index=False)
missing_best_ids = set(top_view_rankings.loc[
    ~top_view_rankings.image_file.map(lambda name: (view_output_directory / name).is_file()), "record_id"
])
view_records = []
for filename in sorted(view_dataset_directory.glob("test-*.parquet")):
    if missing_best_ids:
        view_records.extend(parquet.read_table(filename, filters=[("record_id", "in", sorted(missing_best_ids))]).to_pylist())
view_records.sort(key=lambda row: (row["source_id"], row["teacher_index"], str(row["capture_date"])))
view_display_ids = {row["record_id"] for row in view_records[:4]}
print(f"Full test ranked; {len(missing_best_ids)} additional five-panel views to render", flush=True)
display(top_view_rankings[["aoi", "model", "rank", "record_id", "iou", "f1", "image_file"]])


# %%
import os
import json
from pathlib import Path
import shutil
import time
from datetime import datetime, timezone

import ipywidgets as widgets
import imagecodecs
import albumentations as A
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
import timm
from datasets import Dataset, DatasetDict, concatenate_datasets, load_dataset, load_from_disk
from huggingface_hub import HfApi
from huggingface_hub.utils import RepositoryNotFoundError
from IPython.display import display
from torch.utils.data import ConcatDataset, DataLoader, WeightedRandomSampler
from tqdm.auto import tqdm
from torchvision.transforms.v2 import RandomCrop
from torchvision.transforms.v2 import functional as TF


# %% [markdown]
# ## Geometry
#
# A 96-pixel input crop covers 384 m at 4 m/pixel and has a 384-pixel 1 m
# target. Two residual decoder blocks double the fused feature grid from 4 m
# to 1 m. Native imagery and labels stay unchanged on disk. Crop size and
# translation radius are editable in the experiment settings below.

# %%
STORED_FRAMES = 16
BANDS = 12
NATIVE_SIZE = 50
UPSAMPLED_SIZE = 125
OUTPUT_SCALE = 4
TEACHER_SIZE = UPSAMPLED_SIZE * OUTPUT_SCALE
DEVICE = "cuda"

torch.manual_seed(42)
torch.backends.cudnn.benchmark = True


# %% [markdown]
# ## Load the authoritative dataset splits
#
# The prepared Arrow cache follows the kernel’s `HF_DATASETS_CACHE`; use node-local
# storage for training. Confirm a GPU kernel before preparing the dataset.
# The existing train, validation,
# and protected test assignments are used unchanged.

# %%
DATASET_REPOSITORY = "angusmcb/sentinel2-l2a-16-gee"
HARD_EMPTY_REPOSITORY = "angusmcb/sentinel2-hard-empty"


def load_training_records(repository):
    # On Slurm, the launcher can stage the existing pinned Arrow shards once.
    if repository == "angusmcb/sentinel2-l2a-16-gee":
        staged = os.environ.get("SSD_RS_STUDENT_ARROW")
        if staged:
            return DatasetDict({
                split: concatenate_datasets([
                    Dataset.from_file(str(path))
                    for path in sorted(Path(staged).glob(f"sentinel2-l2a-16-gee-{split}-*.arrow"))
                ])
                for split in ("train", "validation")
            })
    elif repository == "angusmcb/sentinel2-hard-empty":
        staged = os.environ.get("SSD_RS_HARD_EMPTY_ARROW")
        if staged:
            return load_from_disk(staged)
    return load_dataset(repository, num_proc=1)


records = load_training_records(DATASET_REPOSITORY)

# %% [markdown]
# ## Prepare training batches
#
# Keep the compressed Sentinel-2 frames in Arrow. Data-loader workers decode
# each sampled stack and teacher PNG when a batch is fetched. This avoids the
# dataset-wide Array4D map and its larger Arrow cache. The Arrow column is a
# single binary value per record, so decoding yields flat bytes; reshape
# restores the stored `(16, 12, 50, 50)` dimensions, then selects the four
# configured captures before tensor transfer. Batch preparation
# then transfers tensors to the GPU, converts DN to reflectance and upsamples.
#
# Training workers independently sample one of the eight D4 square symmetries
# per record (including identity). All selected captures and the full teacher
# label share that transform before GPU resize and random cropping. D4 does not
# interpolate pixel values. Validation uses the original unaugmented records.

# %%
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
    batch["hard_empty_draws"] = sum(record.get("is_hard_empty", False) for record in records)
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


model_records = records.select_columns(["sentinel2_frames", "building_presence", "area_id"])
eval_dataset = model_records["validation"]

# %% [markdown]
# ## Model: temporal HRNet-W18 or compact U-Net
#
# HRNet uses depthwise temporal fusion between stages and an ImageNet encoder.
# The U-Net stacks selected captures as input channels, uses widths 32/64/128/256,
# and decodes to 1 m with two additional 2x upsampling blocks. It trains from
# scratch; HRNet checkpoints cannot initialize it. Both output presence logits.
# Use `MODEL_ARCHITECTURE` below to select the model; compare `records_per_second`
# in training history with the same captures, crop, GPU count and batch size.
# This also changes temporal fusion and pretraining, so it is a speed baseline,
# not an architecture-only accuracy comparison.
#
# `TEMPORAL_FUSION="google"` uses the §5.2 depth multiplier equal to the capture count, reshapes before channel mixing, and adds a separate residual update per capture after each HRNet multiresolution module/branch. `"broadcast"` preserves the existing implementation and checkpoint compatibility. Changing fusion via `START_CHECKPOINT` transfers encoder/decoder/output weights and initializes new fusion weights; use the matching option for inspection or optimizer resume. This adapts the paper to our selected capture count; it does not reproduce all its training/data choices.

# %%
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


# %% [markdown]
# ## Experiment settings: fresh, resume, or branch
#
# `unet_resnet18` uses a ResNet-18 encoder with optional ImageNet initialization.
# `IMAGENET_INITIALIZATION=False` gives the same architecture with random weights.
# timm adapts the RGB input convolution to the stacked multispectral channels;
# its stride is reduced and max-pooling removed to preserve the 4 m feature grid.
# Both variants use the same channel-averaged ImageNet input scaling and random
# U-Net decoder. This is a different architecture from the original compact `unet`,
# whose existing weights remain compatible only with `MODEL_ARCHITECTURE="unet"`.
# Loading or resuming a checkpoint does not download or replace encoder weights.
#
# Prepare the dataset and definitions above once. For each experiment, edit this
# cell and rerun from here through training; loaders and the model are rebuilt.
# Four captures with the original 360/180/90 decoder are used for training and
# validation. Batch four with BF16 autocast and FP32 loss runs on both A100
# and RTX PRO 4500. Model parameters and Adam state remain FP32. Compilation is
# left disabled because profiling changed predictions and alignment choices.
#
# - Fresh run: leave both checkpoint paths as `None`.
# - Interrupted run: set `RESUME_CHECKPOINT` to its `last_checkpoint.pt`. This
#   restores weights, Adam, scaler, history and completed steps in the same run.
#   `TRAIN_STEPS` is the total target, not additional steps; it may be increased.
#   Keep the other scientific settings unchanged. Data loading starts a newly
#   shuffled pass, so this resumes training state rather than reproducing the
#   exact interrupted minibatch order. Recovery starts at the last saved boundary,
#   up to REPORT_EVERY_STEPS updates behind.
# - New experiment: set `START_CHECKPOINT = selected_checkpoint_path` or a saved
#   `steps/step_XXXXXX.pt` path, set `RESUME_CHECKPOINT = None`, and edit parameters.
#   This loads weights only, resets Adam/scaler and step numbering, and creates a
#   new run directory. The source checkpoint is preserved. Earlier epoch-based
#   checkpoints may also supply weights when the architecture is compatible.
#
# Validation runs every REPORT_EVERY_STEPS completed optimizer steps and at the final step.
# Each boundary prints progress, saves a weights checkpoint for later branching,
# and updates an atomic restart checkpoint. Keep validation settings fixed when
# comparing experiments. `TRAIN_STEPS` is an editable total optimizer-step budget.
#
# To change the model or loss, rerun its definition cell before initialization.
# For HRNet, changing capture count transfers spatial weights and initializes
# fresh temporal fusion. U-Net stacks captures as channels, so changing its capture
# count requires training from scratch. Select the checkpoint's architecture for
# inspection or continuation.
# Spatial model dimensions must remain compatible with the chosen checkpoint.
#
# Each checkpoint retains compact scalar summaries: train/validation loss,
# fixed-threshold aligned/unshifted IoU, best swept IoU and its threshold, and
# empty-crop/pixel false-positive rates at the fixed and best thresholds. The
# sweep accumulates integer histograms during normal validation; no second
# inference pass or full prediction cache is needed. Detailed sweep/translation
# reports are optional analysis cells for a selected checkpoint after training.
#
# Choose `LOSS_TYPE="kld"` and `USE_DICE_LOSS=False` for the presence loss in
# [Open Buildings Eq. (2)](https://arxiv.org/html/2310.11622v3#S6): clip both soft
# label and sigmoid prediction to [1e-7, 1-1e-7], compute Bernoulli KL(label ||
# prediction), add 1e-7, then raise **each pixel** to gamma=0.25 before averaging.
# The calculation is FP32 even with BF16 forward passes. MSE registration selects
# the label translation before either loss is computed; it does not minimize KLD.
# No Dice is added in KLD mode. This dataset has only the presence task, so the
# paper's height-label masking is not applicable. Changing the loss requires a
# new run or a weights-only branch (`START_CHECKPOINT`), rather than optimizer resume.
# The BCE, Dice-density and focal-KLD viewer maps all use aligned soft labels.
#

# %%
TEMPORAL_FUSION = "broadcast"  # HRNet: "broadcast" (existing checkpoints) or "google".
MODEL_ARCHITECTURE = "hrnet_w18"  # "unet", "unet_resnet18", or "hrnet_w18".
IMAGENET_INITIALIZATION = MODEL_ARCHITECTURE != "unet"  # Set False for the same encoder from scratch.
INSPECT_CHECKPOINT = (Path.home() / "runs/sentinel2-l2a-16-hrnet-w18-1m"
                      / "20261012T150745739217Z/steps/step_185000.pt")  # Best: step 185,000.
START_CHECKPOINT = None  # Same-architecture weights only: Path("runs/.../steps/step_005000.pt").
RESUME_CHECKPOINT = None  # Same run: Path("runs/.../last_checkpoint.pt").
CAPTURE_INDICES = [0, 1, 2, 3]  # Validation: the four most recent stored captures.
RANDOM_TRAINING_CAPTURES = False  # Train on a fresh, ordered subset of 4 of 16 per record.
FRAMES = len(CAPTURE_INDICES)
TRAIN_STEPS = 200_000  # Total completed optimizer steps for this run.
REPORT_EVERY_STEPS = 5_000  # Print, validate and save; also at the final step.
GPU_COUNT = 1  # Single-GPU inspection; saved training used four GPUs.
BATCH_SIZE = 16  # Per GPU; global batch 64 on four GPUs (2026-10-12 throughput benchmark).
EVAL_BATCH_SIZE = 16
NUM_WORKERS = 0  # Single-process loading for interactive inspection.
LEARNING_RATE = 3e-4
LOSS_TYPE = "bce"  # "bce" or Google/Open Buildings focal "kld" (epsilon=1e-7, gamma=0.25).
USE_DICE_LOSS = True  # Optional addition to BCE only; keep False with paper KLD.
DENSE_PIXEL_THRESHOLD = 5_000
MEDIUM_PIXEL_THRESHOLD = 500
HARD_EMPTY_FRACTION = 0.0  # Set 0.10 for ten percent of training draws from hard-empty.
DENSE_RECORD_FRACTION = 0.30
MEDIUM_RECORD_FRACTION = 0.30
SPARSE_RECORD_FRACTION = 0.30
EMPTY_RECORD_FRACTION = 0.10
CROP_SIZE = 96
MAX_TRANSLATION_PIXELS = 6
PRESENCE_THRESHOLD = 0.5
CHECKPOINT_SELECTION = "validation_aligned_iou"  # Or "validation_loss".
MODEL_REPOSITORY = f"angusmcb/sentinel2-l2a-16-{MODEL_ARCHITECTURE.replace('_', '-')}-1m"
PUSH_TO_HUB = False

# Release the previous experiment's persistent workers before rebuilding loaders.
train_iterator = None
train_dataloader = eval_dataloader = hard_empty_eval_dataloader = None




# %% [markdown]
# ## Rebuild the experiment loaders
#
# Training samples with replacement from disjoint bands: 30% above 5,000 positive
# pixels, 30% from 501–5,000, 30% from 1–500, and 10% empty (zero positives). Each record is equally likely
# within its band. These are expected proportions over draws, not exact quotas
# in each batch. Counts use the dataset's full-tile `positive_pixels` metadata
# (teacher values >34/100), before random cropping; an individual crop may have
# fewer positives. With `HARD_EMPTY_FRACTION=0.10`, the hard-empty dataset
# supplies 10% of draws. The remaining 90% keep the base dataset's density
# balance, giving overall weights of 27%, 27%, 27%, 9%, and 10% hard-empty.
# Each dataset's complete validation split is evaluated separately. Hard-empty
# validation tracks false-positive pixel counts and rates at 0.35, 0.50 and 0.60.
#
# The stored stack remains sixteen captures. With `RANDOM_TRAINING_CAPTURES=True`,
# training draws four distinct captures independently per record, sorted in stored
# order (most recent first). The draw repeats whenever a record is sampled, using
# the DataLoader worker NumPy random stream. Validation and inspection always use
# `CAPTURE_INDICES=[0, 1, 2, 3]`, the four most recent. Only four captures reach the GPU.
# Changing this augmentation requires a new run or weights-only branch.

# %%
def build_training_data(base_records, hard_empty_records, hard_empty_fraction):
    if not 0 <= hard_empty_fraction <= 1:
        raise ValueError("HARD_EMPTY_FRACTION must be between 0 and 1.")
    if hard_empty_fraction and (hard_empty_records is None or not len(hard_empty_records["train"])):
        raise ValueError("A positive hard-empty fraction requires hard-empty training records.")
    if not 0 <= MEDIUM_PIXEL_THRESHOLD < DENSE_PIXEL_THRESHOLD:
        raise ValueError("Pixel thresholds must define increasing, disjoint bands.")

    columns = ["sentinel2_frames", "building_presence", "area_id"]
    base_train = base_records["train"]
    counts = np.asarray(base_train["positive_pixels"], dtype=np.int64)
    groups = [
        counts > DENSE_PIXEL_THRESHOLD,
        (counts > MEDIUM_PIXEL_THRESHOLD) & (counts <= DENSE_PIXEL_THRESHOLD),
        (counts > 0) & (counts <= MEDIUM_PIXEL_THRESHOLD),
        counts == 0,
    ]
    fractions = np.array([DENSE_RECORD_FRACTION, MEDIUM_RECORD_FRACTION,
                          SPARSE_RECORD_FRACTION, EMPTY_RECORD_FRACTION])
    if (fractions < 0).any() or not np.isclose(fractions.sum(), 1):
        raise ValueError("Base sampling fractions must be nonnegative and sum to one.")
    base_weights = np.zeros(len(base_train), dtype=np.float64)
    for group, fraction in zip(groups, fractions * (1 - hard_empty_fraction)):
        if fraction > 0 and not group.any():
            raise ValueError("A requested base sampling band contains no training records.")
        if group.any():
            base_weights[group] = fraction / group.sum()

    train = base_train.select_columns(columns)
    if hard_empty_records is not None:
        hard_train = hard_empty_records["train"].select_columns(columns)
        hard_train = hard_train.add_column("is_hard_empty", [True] * len(hard_train))
        train = ConcatDataset([train, hard_train])
        base_weights = np.concatenate([base_weights, np.full(len(hard_train), hard_empty_fraction / len(hard_train))])
    return train, base_weights


hard_empty_records = load_training_records(HARD_EMPTY_REPOSITORY) if HARD_EMPTY_FRACTION else None
sampling_fractions = [DENSE_RECORD_FRACTION, MEDIUM_RECORD_FRACTION,
                      SPARSE_RECORD_FRACTION, EMPTY_RECORD_FRACTION]
train_dataset, sampling_weights = build_training_data(records, hard_empty_records, HARD_EMPTY_FRACTION)
training_sampler = WeightedRandomSampler(
    torch.as_tensor(sampling_weights, dtype=torch.double),
    num_samples=len(train_dataset), replacement=True,
)
print(f"Training draws: {1-HARD_EMPTY_FRACTION:.1%} base, {HARD_EMPTY_FRACTION:.1%} hard-empty")

train_dataloader = DataLoader(
    train_dataset,
    batch_size=BATCH_SIZE,
    sampler=training_sampler,
    num_workers=NUM_WORKERS,
    pin_memory=True,
    persistent_workers=NUM_WORKERS > 0,
    collate_fn=collate_training_records,
)
eval_dataloader = DataLoader(
    eval_dataset, batch_size=EVAL_BATCH_SIZE, num_workers=NUM_WORKERS,
    pin_memory=True, persistent_workers=NUM_WORKERS > 0, collate_fn=collate_model_records,
)
if hard_empty_records is not None:
    hard_empty_eval_dataloader = DataLoader(
        hard_empty_records["validation"].select_columns(["sentinel2_frames", "building_presence", "area_id"]),
        batch_size=EVAL_BATCH_SIZE, num_workers=NUM_WORKERS, pin_memory=True,
        persistent_workers=NUM_WORKERS > 0, collate_fn=collate_model_records,
    )

# %% [markdown]
# ## Initialize weights and training state

# %%
if sum(path is not None for path in (INSPECT_CHECKPOINT, START_CHECKPOINT, RESUME_CHECKPOINT)) > 1:
    raise ValueError("Choose INSPECT_CHECKPOINT, START_CHECKPOINT or RESUME_CHECKPOINT.")
if TRAIN_STEPS < 1 or REPORT_EVERY_STEPS < 1:
    raise ValueError("Step counts must be positive.")
if LOSS_TYPE not in ("bce", "kld"):
    raise ValueError(LOSS_TYPE)
if LOSS_TYPE == "kld" and USE_DICE_LOSS:
    raise ValueError("Paper KLD uses no Dice term; set USE_DICE_LOSS=False.")
if CHECKPOINT_SELECTION not in ("validation_loss", "validation_aligned_iou"):
    raise ValueError(CHECKPOINT_SELECTION)

if GPU_COUNT < 1 or (DEVICE == "cuda" and GPU_COUNT > torch.cuda.device_count()):
    raise ValueError(f"GPU_COUNT={GPU_COUNT}; only {torch.cuda.device_count()} CUDA GPUs are visible.")

inspection_checkpoint_path = None if INSPECT_CHECKPOINT is None else Path(INSPECT_CHECKPOINT).resolve()
starting_checkpoint_path = None if START_CHECKPOINT is None else Path(START_CHECKPOINT).resolve()
resume_checkpoint_path = None if RESUME_CHECKPOINT is None else Path(RESUME_CHECKPOINT).resolve()
training_config = {
    "train_steps": TRAIN_STEPS, "report_every_steps": REPORT_EVERY_STEPS,
    "capture_indices": list(CAPTURE_INDICES),
    "random_training_captures": RANDOM_TRAINING_CAPTURES,
    "training_augmentation": "Albumentations D4; shared across captures and teacher",
    "sampling": {
        "positive_pixel_count": "stored positive_pixels (teacher value >34/100; full tile)",
        "dense_threshold": DENSE_PIXEL_THRESHOLD, "medium_threshold": MEDIUM_PIXEL_THRESHOLD,
        "bands": ["dense", "medium", "sparse_positive", "empty"],
        "fractions": sampling_fractions, "replacement": True,
    },
    "batch_size": BATCH_SIZE, "eval_batch_size": EVAL_BATCH_SIZE,
    "learning_rate": LEARNING_RATE, "crop_size_4m": CROP_SIZE,
    "output_scale": OUTPUT_SCALE, "max_translation_pixels_1m": MAX_TRANSLATION_PIXELS,
    "presence_threshold": PRESENCE_THRESHOLD,
    "iou_alignment": "per-crop minimum soft-probability MSE",
    "checkpoint_selection": CHECKPOINT_SELECTION,
    "precision": "bfloat16 autocast; FP32 loss; no gradient scaling",
    "use_dice_loss": USE_DICE_LOSS, "loss_type": LOSS_TYPE,
}
if globals().get("HARD_EMPTY_FRACTION", 0):
    training_config["hard_empty"] = {"repository": HARD_EMPTY_REPOSITORY, "train_fraction": HARD_EMPTY_FRACTION}
if MODEL_ARCHITECTURE == "hrnet_w18":
    training_config["temporal_fusion"] = globals().get("TEMPORAL_FUSION", "broadcast")
if MODEL_ARCHITECTURE == "unet_resnet18":
    training_config["imagenet_initialization"] = IMAGENET_INITIALIZATION
if LOSS_TYPE == "kld":
    training_config.update(kld_epsilon=1e-7, kld_gamma=0.25)
if GPU_COUNT > 1:
    training_config["gpu_count"] = GPU_COUNT
    training_config["global_batch_size"] = GPU_COUNT * BATCH_SIZE
    training_config["batchnorm"] = "ordinary BatchNorm per GPU"
model = build_model(
    frames=FRAMES, bands=BANDS,
    pretrained=IMAGENET_INITIALIZATION and all(
        path is None for path in (inspection_checkpoint_path, starting_checkpoint_path, resume_checkpoint_path)
    ),
).to("cpu" if GPU_COUNT > 1 else DEVICE, memory_format=torch.channels_last)
optimizer = torch.optim.Adam(model.parameters(), lr=LEARNING_RATE, fused=DEVICE == "cuda" and GPU_COUNT == 1)
scaler = torch.amp.GradScaler("cuda", enabled=False)  # BF16 does not need loss scaling.
history = []
global_step = 0
starting_step = None
best_values = {"validation_loss": float("inf"), "validation_aligned_iou": -float("inf")}
best_steps = {key: None for key in best_values}

if inspection_checkpoint_path is not None:
    checkpoint = torch.load(inspection_checkpoint_path, map_location="cpu", weights_only=False)
    if checkpoint["model"]["backbone"] != MODEL_ARCHITECTURE:
        raise ValueError("Checkpoint architecture differs; choose matching MODEL_ARCHITECTURE or train from scratch.")
    if MODEL_ARCHITECTURE == "hrnet_w18" and checkpoint["training_config"].get("temporal_fusion", "broadcast") != TEMPORAL_FUSION:
        raise ValueError("Choose the checkpoint's TEMPORAL_FUSION for inspection; use START_CHECKPOINT to change fusion.")
    model.load_state_dict(checkpoint["model_state"])
    global_step = checkpoint["step"]
    RUN_ID = checkpoint["run_id"]
    run_directory = inspection_checkpoint_path.parent
    if run_directory.name == "steps":
        run_directory = run_directory.parent
    history_path = run_directory / "history.csv"
    history = (pd.read_csv(history_path).to_dict("records") if history_path.exists()
               else checkpoint.get("history", []))
    best_values = checkpoint.get("best_values", best_values)
    best_steps = checkpoint.get("best_steps", best_steps)
    model.eval()
    print(f"Inspecting {inspection_checkpoint_path}; optimizer/scaler state is not restored.")
    if "scaler_state" in checkpoint:
        print(f"Saved gradient scale: {checkpoint['scaler_state'].get('scale')}")
    del checkpoint
elif resume_checkpoint_path is not None:
    checkpoint = torch.load(resume_checkpoint_path, map_location="cpu", weights_only=False)
    if checkpoint["model"]["backbone"] != MODEL_ARCHITECTURE:
        raise ValueError("Checkpoint architecture differs; choose matching MODEL_ARCHITECTURE or train from scratch.")
    if "optimizer_state" not in checkpoint or "scaler_state" not in checkpoint:
        raise ValueError("Resume requires last_checkpoint.pt; use START_CHECKPOINT for weights-only files.")
    # Extend the total step budget if needed. Other scientific changes are branches.
    previous_config = checkpoint["training_config"]
    changed = [key for key in training_config if key != "train_steps"
               and training_config[key] != previous_config.get(key, {"use_dice_loss": True, "loss_type": "bce", "temporal_fusion": "broadcast", "random_training_captures": False}.get(key))]
    if changed:
        raise ValueError(f"Resume settings changed: {changed}. Use START_CHECKPOINT for a new experiment.")
    model.load_state_dict(checkpoint["model_state"])
    optimizer.load_state_dict(checkpoint["optimizer_state"])
    scaler.load_state_dict(checkpoint["scaler_state"])
    global_step = checkpoint["step"]
    history = checkpoint["history"]
    best_values, best_steps = checkpoint["best_values"], checkpoint["best_steps"]
    RUN_ID = checkpoint["run_id"]
    run_directory = resume_checkpoint_path.parent
    starting_checkpoint_path = checkpoint["starting_checkpoint"]
    starting_step = checkpoint["starting_step"]
    del checkpoint
else:
    if starting_checkpoint_path is not None:
        checkpoint = torch.load(starting_checkpoint_path, map_location="cpu", weights_only=False)
        if checkpoint["model"]["backbone"] != MODEL_ARCHITECTURE:
            raise ValueError("Checkpoint architecture differs; choose matching MODEL_ARCHITECTURE or train from scratch.")
        same_fusion = checkpoint["training_config"].get("temporal_fusion", "broadcast") == globals().get("TEMPORAL_FUSION", "broadcast")
        if checkpoint["model"]["frames"] == FRAMES and (MODEL_ARCHITECTURE != "hrnet_w18" or same_fusion):
            model.load_state_dict(checkpoint["model_state"])
        else:
            if MODEL_ARCHITECTURE in {"unet", "unet_resnet18"}:
                raise ValueError("U-Net capture count changed; train from scratch with START_CHECKPOINT=None.")
            # Keep spatial weights when changing capture count or temporal fusion.
            for name in ("encoder", "decoder", "presence"):
                prefix = f"{name}."
                getattr(model, name).load_state_dict({
                    key.removeprefix(prefix): value
                    for key, value in checkpoint["model_state"].items() if key.startswith(prefix)
                })
            print(f"Transferred spatial weights; initialized fresh temporal fusion for {FRAMES} captures.")
        starting_step = checkpoint.get("step")
        del checkpoint
    RUN_ID = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")
    run_directory = Path("runs") / MODEL_REPOSITORY.split("/")[-1] / RUN_ID
    run_directory.mkdir(parents=True, exist_ok=False)
step_directory = run_directory / "steps"
step_directory.mkdir(exist_ok=True)
print(f"Run: {run_directory}; completed steps: {global_step}/{TRAIN_STEPS}")
initial_weights = "ImageNet encoder" if IMAGENET_INITIALIZATION else "random initialization"
print(f"Model: {MODEL_ARCHITECTURE}; weights: {inspection_checkpoint_path or starting_checkpoint_path or resume_checkpoint_path or initial_weights}")


# %% [markdown]
# ## Validation metrics
#
# Following [Google's registration-aware loss](https://arxiv.org/html/2310.11622v3#S6),
# every crop keeps a 12-pixel label margin (12 m on this 1 m grid). Before
# the selected loss is calculated, an exhaustive translation search independently selects
# the integer target translation with the lowest prediction-label MSE for each
# tile. The label supplies real context for every candidate; no translated edge
# is padded or wrapped. The alignment choice is discrete and is not
# differentiated through.
#
# Validation loss, aligned IoU, precision, recall and F1 use the same MSE-selected
# target translation as training. Alignment is selected from soft probabilities
# before thresholding, rather than maximizing IoU. Unshifted IoU and empty-crop
# false positives retain the centre label as geolocation diagnostics.
# Training timings exclude validation and checkpoint writes. Best validation loss and fixed-threshold aligned IoU are saved
# separately. Aligned IoU selects the checkpoint used in subsequent analysis by
# default; CHECKPOINT_SELECTION can instead select validation loss.
#
# Validation also records aligned/unshifted mean pixelwise BCE against the soft teacher, independently of the binary thresholds. Dice is reported separately as the crop-weighted mean of batch Dice losses used in validation. The existing `loss` still denotes the chosen training objective (BCE+Dice when enabled); historical combined losses cannot be relabelled as BCE.

# %%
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
        "aligned_f1": 2 * intersection / max(predicted_positive + target_positive, 1),
        "unshifted_iou": unshifted_intersection / max(unshifted_union, 1),
        "empty_crop_false_positive_rate": empty_crops_with_predictions / max(empty_crops, 1),
        "empty_pixel_false_positive_rate": empty_predicted_pixels / max(empty_pixels, 1),
    }


@torch.inference_mode()
def evaluate_hard_empty(dataloader):
    """Score false positives on the same centre crop used for base validation."""
    model.eval()
    thresholds = torch.tensor([0.35, 0.50, 0.60], device=DEVICE)
    false_pixels = torch.zeros(3, dtype=torch.int64, device=DEVICE)
    false_crops = torch.zeros_like(false_pixels)
    bce_sum = torch.zeros((), device=DEVICE)
    crops = pixels = 0
    for batch in dataloader:
        images, targets = center_crop_batch(*prepare_batch(batch))
        if targets.any():
            raise ValueError("Expected all-zero hard-empty validation targets.")
        with torch.autocast(DEVICE, dtype=torch.bfloat16, enabled=DEVICE == "cuda"):
            logits = model(images)
        logits = logits.float()
        if not torch.isfinite(logits).all():
            raise FloatingPointError("Nonfinite hard-empty validation logits.")
        probabilities = logits.sigmoid().flatten(1)
        positives = probabilities.unsqueeze(-1) >= thresholds
        false_pixels += positives.sum(dim=(0, 1))
        false_crops += positives.any(dim=1).sum(dim=0)
        bce_sum += F.softplus(logits).sum()
        crops += len(images)
        pixels += logits.numel()
    if not crops:
        raise ValueError("Hard-empty validation requires at least one record.")
    metrics = {"crops": crops, "pixels": pixels, "bce": float(bce_sum) / pixels}
    for cutoff, pixel_count, crop_count in zip(("035", "050", "060"), false_pixels.tolist(), false_crops.tolist()):
        metrics[f"false_positive_pixels_{cutoff}"] = pixel_count
        metrics[f"pixel_false_positive_rate_{cutoff}"] = pixel_count / pixels
        metrics[f"crop_false_positive_rate_{cutoff}"] = crop_count / crops
    return metrics


# %% [markdown]
# ## Train in optimizer steps
#
# Cycle through shuffled training passes until the step budget is reached. Full
# validation and checkpoint selection use the existing metrics and label alignment.

# %% [markdown]
# ## Multi-GPU training support
#
# `GPU_COUNT=1` uses the ordinary notebook loop below. With multiple GPUs, the
# notebook starts one DDP worker per GPU and streams progress back here. Workers
# use independent weighted draws and D4 transforms, ordinary local BatchNorm without
# per-step running-statistic broadcasts, and static DDP gradient buckets. They use
# the selected pixelwise loss (plus optional global Dice). Only rank zero validates the complete validation split and
# writes checkpoints; other ranks wait. No protected test records are evaluated.
#
# The launch cell snapshots the current model/batch/validation definitions and
# settings into the persistent run directory. This works with a local notebook
# connected to a remote kernel; no new package or notebook copy on HPC is needed.
# The parent model stays on CPU while workers train. `NUM_WORKERS` is per GPU:
# allow enough CPUs and host RAM (normally at least 64 GiB for full-data jobs).
# Interrupting the launch stops its workers; resume uses the latest saved boundary.
#
# Changing GPU count changes global batch and is a new experiment via
# `START_CHECKPOINT`. Single-GPU analysis can load every multi-GPU weights file.
# The worker definition below is only used for multi-GPU training.

# %%
def training_definition_source(definition):
    """Read classes through their methods because notebook classes have no module file."""
    import ast
    import inspect

    if inspect.isclass(definition):
        source = "".join(inspect.findsource(definition.__init__)[0])
        matches = [node for node in ast.parse(source).body
                   if isinstance(node, ast.ClassDef) and node.name == definition.__name__]
        if len(matches) != 1:
            raise ValueError(f"Cannot export notebook class {definition.__name__}")
        return ast.get_source_segment(source, matches[0])
    return inspect.getsource(definition)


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

    records = load_training_records(DATASET_REPOSITORY)
    hard_empty_records = load_training_records(HARD_EMPTY_REPOSITORY) if HARD_EMPTY_FRACTION else None
    train_dataset, weights = build_training_data(records, hard_empty_records, HARD_EMPTY_FRACTION)
    sampler = WeightedRandomSampler(
        torch.as_tensor(weights, dtype=torch.double), len(train_dataset), replacement=True,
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
    hard_empty_loader = None
    if rank == 0:
        eval_loader = DataLoader(
            records["validation"].select_columns([
                "sentinel2_frames", "building_presence", "area_id",
            ]), batch_size=EVAL_BATCH_SIZE, collate_fn=collate_model_records, **loader_options,
        )
        if hard_empty_records is not None:
            hard_empty_loader = DataLoader(
                hard_empty_records["validation"].select_columns(["sentinel2_frames", "building_presence", "area_id"]),
                batch_size=EVAL_BATCH_SIZE, collate_fn=collate_model_records, **loader_options,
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
    records_seen = hard_empty_draws = 0
    if rank == 0 and hard_empty_loader is not None and global_step == 0:
        baseline = evaluate_hard_empty(hard_empty_loader)
        (run_directory / "hard_empty_baseline.json").write_text(json.dumps(baseline, indent=2) + "\n")
        print(f"Starting checkpoint hard-empty validation: {baseline}", flush=True)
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
            hard_empty_draws += batch["hard_empty_draws"]
            if global_step % REPORT_EVERY_STEPS != 0 and global_step != TRAIN_STEPS:
                continue
            torch.cuda.synchronize()
            training_seconds = torch.tensor(time.perf_counter() - interval_started, device="cuda")
            distributed.all_reduce(training_seconds, op=distributed.ReduceOp.MAX)
            distributed.all_reduce(train_loss_sum)
            hard_empty_count = torch.tensor(hard_empty_draws, device="cuda")
            distributed.all_reduce(hard_empty_count)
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
                if hard_empty_loader is not None:
                    hard_empty_validation = evaluate_hard_empty(hard_empty_loader)
                    row.update({f"validation_hard_empty_{key}": value for key, value in hard_empty_validation.items()})
                    row["train_hard_empty_fraction"] = int(hard_empty_count) / (records_seen * gpu_count)
                    checkpoint["validation_hard_empty"] = hard_empty_validation
                    print(f"step {global_step:,}: hard-empty validation {hard_empty_validation}; "
                          f"training share={row['train_hard_empty_fraction']:.2%}", flush=True)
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
                      f"aligned precision={validation['aligned_precision']:.4f}, "
                      f"aligned recall={validation['aligned_recall']:.4f}, "
                      f"aligned F1={validation['aligned_f1']:.4f}, "
                      f"empty-crop FP={validation['empty_crop_false_positive_rate']:.2%}", flush=True)
            distributed.barrier()
            train_loss_sum.zero_()
            records_seen = hard_empty_draws = 0
            interval_started = time.perf_counter()
    finally:
        distributed.destroy_process_group()


def launch_distributed_training():
    """Export current definitions/state, run torchrun, and restore notebook analysis state."""
    import inspect
    import subprocess
    import sys

    definitions = [collate_model_records, collate_training_records, prepare_batch,
                   random_crop_batch, center_crop_batch, TemporalFusion, GoogleTemporalFusion, DecoderBlock,
                   TemporalHRNet, TemporalUNet, TemporalResNetUNet, build_model, soft_dice, align_targets_by_mse,
                   focal_kld, base_presence_loss, presence_loss,
                   load_training_records, build_training_data, validation_threshold_counts,
                   evaluate, evaluate_hard_empty, save_checkpoint, distributed_training_worker]
    setting_names = ["DATASET_REPOSITORY", "TEMPORAL_FUSION", "MODEL_ARCHITECTURE", "IMAGENET_INITIALIZATION", "STORED_FRAMES", "BANDS", "NATIVE_SIZE", "UPSAMPLED_SIZE",
                     "OUTPUT_SCALE", "TEACHER_SIZE", "DEVICE", "CAPTURE_INDICES", "RANDOM_TRAINING_CAPTURES", "FRAMES",
                     "TRAIN_STEPS", "REPORT_EVERY_STEPS", "BATCH_SIZE", "EVAL_BATCH_SIZE",
                     "NUM_WORKERS", "LEARNING_RATE", "LOSS_TYPE", "USE_DICE_LOSS", "DENSE_PIXEL_THRESHOLD",
                     "MEDIUM_PIXEL_THRESHOLD", "DENSE_RECORD_FRACTION", "MEDIUM_RECORD_FRACTION",
                     "SPARSE_RECORD_FRACTION", "EMPTY_RECORD_FRACTION", "CROP_SIZE", "MAX_TRANSLATION_PIXELS",
                     "PRESENCE_THRESHOLD"]
    imports = """import os, json, sys, time
from pathlib import Path
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
import imagecodecs
import albumentations as A
import timm
from datasets import Dataset, DatasetDict, concatenate_datasets, load_dataset, load_from_disk
from torch.utils.data import ConcatDataset, DataLoader, WeightedRandomSampler
from torchvision.transforms.v2 import RandomCrop
from torchvision.transforms.v2 import functional as TF
from tqdm.auto import tqdm
"""
    settings = {name: globals()[name] for name in setting_names}
    settings.update(HARD_EMPTY_FRACTION=globals().get("HARD_EMPTY_FRACTION", 0.0),
                    HARD_EMPTY_REPOSITORY=globals().get("HARD_EMPTY_REPOSITORY", "angusmcb/sentinel2-hard-empty"))
    settings_source = "\n".join(f"{name} = {value!r}" for name, value in settings.items())
    source = imports + settings_source + "\n\n" + "\n\n".join(
        training_definition_source(definition) for definition in definitions
    ) + '\n\nif __name__ == "__main__":\n    distributed_training_worker()\n'
    worker_path = (run_directory / "distributed_worker.py").resolve()
    worker_path.write_text(source)
    launch_path = (run_directory / "launch_checkpoint.pt").resolve()
    save_checkpoint({
        "model_state": model.state_dict(), "optimizer_state": optimizer.state_dict(),
        "scaler_state": scaler.state_dict(), "step": global_step, "history": history,
        "best_values": best_values, "best_steps": best_steps, "run_id": RUN_ID,
        "training_config": training_config, "dataset": DATASET_REPOSITORY,
        "model": {"backbone": MODEL_ARCHITECTURE, "frames": FRAMES, "in_channels": BANDS},
        "starting_checkpoint": str(starting_checkpoint_path) if starting_checkpoint_path else None,
        "starting_step": starting_step,
    }, launch_path)
    torch.cuda.empty_cache()
    command = [sys.executable, "-m", "torch.distributed.run", "--standalone",
               f"--nproc-per-node={GPU_COUNT}", str(worker_path), str(launch_path)]
    print(f"Starting {GPU_COUNT} workers; definitions and initial state saved in {run_directory}")
    with subprocess.Popen(command, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                          text=True, bufsize=1) as process:
        try:
            for line in process.stdout:
                print(line, end="", flush=True)
            if process.wait() != 0:
                raise RuntimeError(f"Multi-GPU training failed. Resume {run_directory / 'last_checkpoint.pt'} "
                                   "or launch_checkpoint.pt if no boundary was saved.")
        except BaseException:
            if process.poll() is None:
                process.terminate()
                process.wait()
            raise
    checkpoint = torch.load(run_directory / "last_checkpoint.pt", map_location="cpu", weights_only=False)
    model.load_state_dict(checkpoint["model_state"])
    model.to(DEVICE, memory_format=torch.channels_last)
    # Recreate Adam against the moved parameters if the researcher inspects state.
    updated_optimizer = torch.optim.Adam(model.parameters(), lr=LEARNING_RATE, fused=True)
    updated_optimizer.load_state_dict(checkpoint["optimizer_state"])
    scaler.load_state_dict(checkpoint["scaler_state"])
    globals().update(global_step=checkpoint["step"], history=checkpoint["history"],
                     best_values=checkpoint["best_values"], best_steps=checkpoint["best_steps"],
                     optimizer=updated_optimizer)
    launch_path.unlink()  # last_checkpoint.pt now contains the complete restart state.



# %%
def save_checkpoint(payload, path):
    # Keep the previous complete checkpoint if writing is interrupted.
    temporary_path = path.with_suffix(".tmp")
    torch.save(payload, temporary_path)
    temporary_path.replace(path)


if inspection_checkpoint_path is not None:
    print("Inspection only: training skipped.")
elif GPU_COUNT > 1:
    launch_distributed_training()
else:
    train_iterator = None
    interval_started = time.perf_counter()
    train_loss = 0.0
    records_seen = hard_empty_draws = 0
    hard_empty_loader = globals().get("hard_empty_eval_dataloader")
    if hard_empty_loader is not None and global_step == 0:
        baseline = evaluate_hard_empty(hard_empty_loader)
        (run_directory / "hard_empty_baseline.json").write_text(json.dumps(baseline, indent=2) + "\n")
        print(f"Starting checkpoint hard-empty validation: {baseline}", flush=True)
    while global_step < TRAIN_STEPS:
        if train_iterator is None:
            train_iterator = iter(train_dataloader)
        try:
            batch = next(train_iterator)
        except StopIteration:
            train_iterator = iter(train_dataloader)
            batch = next(train_iterator)
        model.train()
        images, target_windows = random_crop_batch(*prepare_batch(batch))
        optimizer.zero_grad(set_to_none=True)
        with torch.autocast(DEVICE, dtype=torch.bfloat16, enabled=DEVICE == "cuda"):
            logits = model(images)
            aligned_targets = align_targets_by_mse(logits, target_windows)
            loss = presence_loss(logits, aligned_targets)
        if not torch.isfinite(loss):
            raise FloatingPointError("Nonfinite training loss; stopping before the optimizer update.")
        scale_before = scaler.get_scale()
        scaler.scale(loss).backward()
        # Scaling is disabled for BF16; check the unscaled gradient norm without clipping.
        torch.nn.utils.clip_grad_norm_(model.parameters(), float("inf"), error_if_nonfinite=True)
        scaler.step(optimizer)
        scaler.update()
        if scaler.get_scale() <= 0:
            raise FloatingPointError("Gradient scale collapsed to zero; stopping training.")
        if scaler.get_scale() < scale_before:
            continue  # An overflow skips the optimizer update; do not count it as a step.
        global_step += 1
        train_loss += loss.item() * len(images)
        records_seen += len(images)
        if hard_empty_loader is not None:
            hard_empty_draws += batch["hard_empty_draws"]
        if global_step % REPORT_EVERY_STEPS != 0 and global_step != TRAIN_STEPS:
            continue

        if DEVICE == "cuda":
            torch.cuda.synchronize()
        training_seconds = time.perf_counter() - interval_started
        print(
            f"step {global_step:,}/{TRAIN_STEPS:,}: loss={train_loss / records_seen:.4f}, "
            f"{records_seen / training_seconds:.2f} records/s; validating...", flush=True,
        )
        validation_metrics = evaluate()
        row = {
            "step": global_step, "loss": train_loss / records_seen,
            **{f"validation_{key}": value for key, value in validation_metrics.items()},
            "training_seconds": training_seconds,
            "records_per_second": records_seen / training_seconds,
            "learning_rate": optimizer.param_groups[0]["lr"],
        }
        hard_empty_validation = None
        if hard_empty_loader is not None:
            hard_empty_validation = evaluate_hard_empty(hard_empty_loader)
            row.update({f"validation_hard_empty_{key}": value for key, value in hard_empty_validation.items()})
            row["train_hard_empty_fraction"] = hard_empty_draws / records_seen
            print(f"step {global_step:,}: hard-empty validation {hard_empty_validation}; "
                  f"training share={row['train_hard_empty_fraction']:.2%}", flush=True)
        history.append(row)
        improved = []
        for metric, value in (("validation_loss", validation_metrics["loss"]),
                              ("validation_aligned_iou", validation_metrics["aligned_iou"])):
            better = value < best_values[metric] if metric == "validation_loss" else value > best_values[metric]
            if better:
                best_values[metric], best_steps[metric] = value, global_step
                improved.append(metric)
        checkpoint = {
            "model_state": {name: value.detach().cpu().clone() for name, value in model.state_dict().items()},
            "step": global_step, "validation": validation_metrics, "run_id": RUN_ID,
            "dataset": DATASET_REPOSITORY,
            "model": {"backbone": MODEL_ARCHITECTURE, "frames": FRAMES, "in_channels": BANDS},
            "training_config": training_config,
            "starting_checkpoint": str(starting_checkpoint_path) if starting_checkpoint_path else None,
            "starting_step": starting_step,
        }
        if hard_empty_validation is not None:
            checkpoint["validation_hard_empty"] = hard_empty_validation
        save_checkpoint(checkpoint, step_directory / f"step_{global_step:06d}.pt")
        for metric in improved:
            save_checkpoint(checkpoint, run_directory / f"best_{metric}_checkpoint.pt")
        save_checkpoint(
            {**checkpoint, "optimizer_state": optimizer.state_dict(), "scaler_state": scaler.state_dict(),
             "history": history, "best_values": best_values, "best_steps": best_steps},
            run_directory / "last_checkpoint.pt",
        )
        pd.DataFrame(history).to_csv(run_directory / "history.csv", index=False)

        print(
            f"step {global_step:,}: val loss={validation_metrics['loss']:.4f}, "
            f"aligned IoU={validation_metrics['aligned_iou']:.4f}, "
            f"best swept IoU={validation_metrics['best_swept_iou']:.4f} "
            f"at {validation_metrics['best_swept_threshold']:.3f}, "
            f"unshifted IoU={validation_metrics['unshifted_iou']:.4f}, "
            f"aligned precision={validation_metrics['aligned_precision']:.4f}, "
            f"aligned recall={validation_metrics['aligned_recall']:.4f}, "
            f"aligned F1={validation_metrics['aligned_f1']:.4f}, "
            f"empty-crop FP={validation_metrics['empty_crop_false_positive_rate']:.2%}"
            + (f" — improved {', '.join(improved)}" if improved else ""), flush=True,
        )
        train_loss = 0.0
        records_seen = hard_empty_draws = 0
        interval_started = time.perf_counter()


# %% [markdown]
# ## Select weights for analysis
#
# During inspection, keep the explicitly chosen checkpoint. Otherwise, load
# the checkpoint selected by validation after training.

# %%
selected_checkpoint_path = (inspection_checkpoint_path if inspection_checkpoint_path is not None else
                            step_directory / f"step_{best_steps[CHECKPOINT_SELECTION]:06d}.pt")
selected_checkpoint = torch.load(selected_checkpoint_path, map_location="cpu", weights_only=False)
model.load_state_dict(selected_checkpoint["model_state"])
model.to(DEVICE, memory_format=torch.channels_last)
model.eval()
if inspection_checkpoint_path is None:
    save_checkpoint(
        {**selected_checkpoint, "selection_metric": CHECKPOINT_SELECTION,
         "best_steps": best_steps, "best_values": best_values},
        run_directory / "best_checkpoint.pt",
    )
print(f"Analysis weights: {selected_checkpoint_path}; step {selected_checkpoint['step']:,}")

# %% [markdown]
# ## Fixed-threshold metrics for every saved checkpoint
#
# Evaluate the same full validation split and centre crops at prediction thresholds 0.35 and 0.50. Teacher cutoff remains 0.50; MSE alignment is chosen from soft predictions before thresholding. This takes one forward pass per checkpoint and saves compact results after each one, so reruns reuse completed checkpoints. Training and checkpoint selection are unchanged.
#

# %%
CHECKPOINT_THRESHOLDS = [0.35, 0.5]
checkpoint_metrics_path = run_directory / "checkpoint_validation_metrics.csv"


@torch.inference_mode()
def checkpoint_presence_metrics(dataloader=None):
    # Micro metrics over aligned pixels, with a fixed teacher cutoff.
    if dataloader is None:
        dataloader = eval_dataloader
    counts = torch.zeros((len(CHECKPOINT_THRESHOLDS), 4), dtype=torch.int64, device=DEVICE)
    model.eval()
    for batch in dataloader:
        images, target_windows = center_crop_batch(*prepare_batch(batch))
        with torch.autocast(DEVICE, dtype=torch.bfloat16, enabled=DEVICE == "cuda"):
            logits = model(images)
        target = align_targets_by_mse(logits, target_windows) >= PRESENCE_THRESHOLD
        probabilities = logits.sigmoid()
        for index, threshold in enumerate(CHECKPOINT_THRESHOLDS):
            prediction = probabilities >= threshold
            counts[index] += torch.stack([
                (prediction & target).sum(), (prediction & ~target).sum(),
                (~prediction & target).sum(), (~prediction & ~target).sum(),
            ])
    rows = []
    for threshold, (true_positive, false_positive, false_negative, true_negative) in zip(
        CHECKPOINT_THRESHOLDS, counts.cpu().tolist()
    ):
        rows.append({
            "threshold": threshold,
            "iou": true_positive / max(true_positive + false_positive + false_negative, 1),
            "precision": true_positive / max(true_positive + false_positive, 1),
            "recall": true_positive / max(true_positive + false_negative, 1),
            "f1": 2 * true_positive / max(2 * true_positive + false_positive + false_negative, 1),
            "accuracy": (true_positive + true_negative) / max(true_positive + false_positive + false_negative + true_negative, 1),
            "true_positive": true_positive, "false_positive": false_positive,
            "false_negative": false_negative, "true_negative": true_negative,
        })
    return rows


checkpoint_metrics = (pd.read_csv(checkpoint_metrics_path) if checkpoint_metrics_path.exists()
                      else pd.DataFrame())
try:
    for checkpoint_path in sorted(step_directory.glob("step_*.pt")):
        checkpoint_step = int(checkpoint_path.stem.split("_")[-1])
        if not checkpoint_metrics.empty:
            completed_thresholds = checkpoint_metrics.loc[
                checkpoint_metrics["step"] == checkpoint_step, "threshold"
            ].tolist()
            if all(threshold in completed_thresholds for threshold in CHECKPOINT_THRESHOLDS):
                continue
        checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
        model.load_state_dict(checkpoint["model_state"])
        del checkpoint
        rows = [{"step": checkpoint_step, **row} for row in checkpoint_presence_metrics()]
        checkpoint_metrics = pd.concat([checkpoint_metrics, pd.DataFrame(rows)], ignore_index=True)
        checkpoint_metrics = checkpoint_metrics.drop_duplicates(["step", "threshold"], keep="last").sort_values(["step", "threshold"])
        temporary_path = checkpoint_metrics_path.with_suffix(".tmp.csv")
        checkpoint_metrics.to_csv(temporary_path, index=False)
        temporary_path.replace(checkpoint_metrics_path)
        print(f"Saved validation metrics for step {checkpoint_step:,}", flush=True)
finally:
    model.load_state_dict(selected_checkpoint["model_state"])
    model.eval()  # Keep the selected viewer weights after the checkpoint comparison.

display(checkpoint_metrics)


# %% [markdown]
# ## Training-set IoU for the saved checkpoints
#
# Training IoU was not recorded during this run. This cell evaluates all saved
# checkpoints on a fixed random sample of 10,000 training records (seed 42), once each, without sampling or augmentation.
# It uses the same centre crop, soft MSE alignment, teacher cutoff 0.50 and fixed
# prediction thresholds as validation. These are retrospective evaluation metrics,
# not averages over the random crops seen during training. Run after the model,
# checkpoint selection and fixed-threshold evaluation cells above. Results are
# saved after each checkpoint; reruns reuse completed steps.

# %%
training_metrics_path = run_directory / "checkpoint_training_metrics.csv"
training_metrics = (pd.read_csv(training_metrics_path) if training_metrics_path.exists()
                    else pd.DataFrame())
training_evaluation_loader = DataLoader(
    train_dataset.select(np.sort(np.random.default_rng(42).choice(len(train_dataset), 10_000, replace=False))),
    batch_size=EVAL_BATCH_SIZE, shuffle=False,
    num_workers=NUM_WORKERS, pin_memory=DEVICE == "cuda", collate_fn=collate_model_records,
)
try:
    for checkpoint_path in sorted(step_directory.glob("step_*.pt")):
        checkpoint_step = int(checkpoint_path.stem.split("_")[-1])
        if not training_metrics.empty:
            completed = training_metrics.loc[training_metrics["step"].eq(checkpoint_step), "threshold"]
            if all(threshold in completed.values for threshold in CHECKPOINT_THRESHOLDS):
                continue
        checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
        model.load_state_dict(checkpoint["model_state"])
        del checkpoint
        rows = [{"step": checkpoint_step, **row}
                for row in checkpoint_presence_metrics(training_evaluation_loader)]
        training_metrics = pd.concat([training_metrics, pd.DataFrame(rows)], ignore_index=True)
        training_metrics = training_metrics.drop_duplicates(["step", "threshold"], keep="last").sort_values(["step", "threshold"])
        temporary_path = training_metrics_path.with_suffix(".tmp.csv")
        training_metrics.to_csv(temporary_path, index=False)
        temporary_path.replace(training_metrics_path)
        print(f"Saved training metrics for step {checkpoint_step:,}", flush=True)
finally:
    model.load_state_dict(selected_checkpoint["model_state"])
    model.eval()


# %% [markdown]
# ## Quick validation samples
#
# Run this cell after loading the selected weights for a few samples without a
# full validation scan. Edit the four indices to inspect other records.

# %%
sample_indices = [0, 1, 2, 3]
sample_records = [eval_dataset[index] for index in sample_indices]
sample_images, sample_windows = center_crop_batch(*prepare_batch(collate_model_records(sample_records)))
model.eval()
with torch.inference_mode(), torch.autocast(DEVICE, dtype=torch.bfloat16, enabled=DEVICE == "cuda"):
    sample_logits = model(sample_images)
sample_probabilities = sample_logits.float().sigmoid().detach().cpu().numpy()[:, 0]
sample_targets = TF.center_crop(sample_windows, [CROP_SIZE * OUTPUT_SCALE] * 2).cpu().numpy()[:, 0]
figure, axes = plt.subplots(len(sample_indices), 2, figsize=(8, 3 * len(sample_indices)), squeeze=False)
for row, (index, teacher, probability) in enumerate(zip(sample_indices, sample_targets, sample_probabilities)):
    axes[row, 0].imshow(teacher, cmap="Greens", vmin=0, vmax=1)
    axes[row, 0].set_title(f"Validation {index}: centre teacher")
    axes[row, 1].imshow(probability, cmap="magma", vmin=0, vmax=1)
    axes[row, 1].set_title("Predicted probability")
    for axis in axes[row]:
        axis.axis("off")
plt.tight_layout()
plt.show()


# %% [markdown]
# ## Validation threshold sweep
#
# Sweep the prediction threshold on the selected checkpoint. IoU, Dice,
# precision, recall and F1 use the MSE-aligned teacher, with the translation held
# fixed across thresholds. Unshifted IoU and empty-crop false positives remain
# geolocation diagnostics. The teacher threshold remains PRESENCE_THRESHOLD=0.5.

# %%
@torch.inference_mode()
def validation_checkpoint_reports(thresholds=np.arange(0.05, 0.81, 0.025)):
    model.eval()
    thresholds = np.asarray(thresholds, dtype=np.float32)
    threshold_tensor = torch.as_tensor(thresholds, device=DEVICE)
    # Keep compact counts, not a second in-memory copy of every validation crop.
    aligned_counts = torch.zeros((4, len(thresholds) + 1), dtype=torch.int64, device=DEVICE)
    unshifted_counts = torch.zeros_like(aligned_counts)
    target_positive = unshifted_positive = n_empty_crops = 0
    translation_rows = []

    for batch in eval_dataloader:
        images, target_windows = center_crop_batch(*prepare_batch(batch))
        targets = TF.center_crop(target_windows, [CROP_SIZE * OUTPUT_SCALE] * 2)
        with torch.autocast(DEVICE, dtype=torch.bfloat16, enabled=DEVICE == "cuda"):
            logits = model(images)
        aligned_targets, offsets = align_targets_by_mse(logits, target_windows, return_offsets=True)
        probabilities = logits.sigmoid()
        predictions = probabilities >= PRESENCE_THRESHOLD
        aligned_masks = aligned_targets >= PRESENCE_THRESHOLD
        unshifted_masks = targets >= PRESENCE_THRESHOLD
        dimensions = (1, 2, 3)
        aligned_iou = (predictions & aligned_masks).sum(dim=dimensions) / (
            predictions | aligned_masks
        ).sum(dim=dimensions).clamp_min(1)
        unshifted_iou = (predictions & unshifted_masks).sum(dim=dimensions) / (
            predictions | unshifted_masks
        ).sum(dim=dimensions).clamp_min(1)
        for area_id, offset, labelled_pixels, aligned_value, unshifted_value in zip(
            batch["area_id"], offsets.cpu().tolist(),
            (target_windows >= PRESENCE_THRESHOLD).sum(dim=dimensions).cpu().tolist(),
            aligned_iou.cpu().tolist(), unshifted_iou.cpu().tolist(),
        ):
            translation_rows.append({
                "area_id": area_id, "dy": offset[0], "dx": offset[1],
                "label_window_pixels": labelled_pixels,
                "aligned_iou": aligned_value, "unshifted_iou": unshifted_value,
            })
        empty_crops = unshifted_masks.sum(dim=dimensions) == 0
        aligned_counts += validation_threshold_counts(probabilities, aligned_masks, empty_crops, threshold_tensor)
        unshifted_counts += validation_threshold_counts(probabilities, unshifted_masks, empty_crops, threshold_tensor)
        target_positive += int(aligned_masks.sum())
        unshifted_positive += int(unshifted_masks.sum())
        n_empty_crops += int(empty_crops.sum())

    aligned_sweep = aligned_counts.flip(1).cumsum(1).flip(1)[:, 1:].cpu().numpy()
    unshifted_sweep = unshifted_counts.flip(1).cumsum(1).flip(1)[:, 1:].cpu().numpy()
    empty_total_pixels = n_empty_crops * (CROP_SIZE * OUTPUT_SCALE) ** 2
    rows = []
    for index, threshold in enumerate(thresholds):
        predicted_positive, intersection, empty_predicted_pixels, empty_crops_with_predictions = (
            int(value) for value in aligned_sweep[:, index]
        )
        union = predicted_positive + target_positive - intersection
        unshifted_intersection = int(unshifted_sweep[1, index])
        rows.append({
            "threshold": float(threshold),
            "iou": intersection / max(union, 1),
            "unshifted_iou": unshifted_intersection / max(predicted_positive + unshifted_positive - unshifted_intersection, 1),
            "dice": 2 * intersection / max(predicted_positive + target_positive, 1),
            "precision": intersection / max(predicted_positive, 1),
            "recall": intersection / max(target_positive, 1),
            "f1": 2 * intersection / max(predicted_positive + target_positive, 1),
            "empty_crop_fp_rate": empty_crops_with_predictions / max(n_empty_crops, 1),
            "empty_pixel_fp_rate": empty_predicted_pixels / max(empty_total_pixels, 1),
            "predicted_positive_pixels": predicted_positive,
            "target_positive_pixels": target_positive,
        })
    return pd.DataFrame(rows), pd.DataFrame(translation_rows)


# %%
analysis_directory = step_directory / f"step_{selected_checkpoint['step']:06d}"
if not (analysis_directory / "validation_threshold_sweep.csv").exists() or not (
    analysis_directory / "validation_translations.csv"
).exists():
    # Older checkpoints can be analysed once; later plotting reruns read the CSVs.
    threshold_results, translation_report = validation_checkpoint_reports()
    analysis_directory.mkdir(exist_ok=True)
    threshold_results.to_csv(analysis_directory / "validation_threshold_sweep.csv", index=False)
    translation_report.to_csv(analysis_directory / "validation_translations.csv", index=False)
threshold_results = pd.read_csv(analysis_directory / "validation_threshold_sweep.csv")
# Binary pixel F1 equals Dice; reuse saved sweeps without another inference pass.
threshold_results["f1"] = threshold_results["dice"]
translation_report = pd.read_csv(analysis_directory / "validation_translations.csv")


# Best thresholds according to IoU and Dice
best_iou_row = threshold_results.loc[
    threshold_results["iou"].idxmax()
]
best_dice_row = threshold_results.loc[
    threshold_results["dice"].idxmax()
]

print(
    f"Best aligned IoU threshold: {best_iou_row['threshold']:.3f}\n"
    f"  Aligned IoU: {best_iou_row['iou']:.4f}\n"
    f"  Dice:      {best_iou_row['dice']:.4f}\n"
    f"  Precision: {best_iou_row['precision']:.4f}\n"
    f"  Recall:    {best_iou_row['recall']:.4f}\n"
    f"  F1:        {best_iou_row['f1']:.4f}\n"
    f"  Empty FP:  {best_iou_row['empty_crop_fp_rate']:.2%}"
)

print(
    f"\nBest aligned Dice threshold: {best_dice_row['threshold']:.3f}\n"
    f"  Aligned IoU: {best_dice_row['iou']:.4f}\n"
    f"  Dice:      {best_dice_row['dice']:.4f}\n"
    f"  Precision: {best_dice_row['precision']:.4f}\n"
    f"  Recall:    {best_dice_row['recall']:.4f}\n"
    f"  F1:        {best_dice_row['f1']:.4f}\n"
    f"  Empty FP:  {best_dice_row['empty_crop_fp_rate']:.2%}"
)

display(
    threshold_results[
        [
            "threshold",
            "iou",
            "unshifted_iou",
            "dice",
            "precision",
            "recall",
            "f1",
            "empty_crop_fp_rate",
        ]
    ].round(4)
)

# Plot threshold-dependent metrics
plt.figure(figsize=(10, 6))

for metric in ("iou", "dice", "precision", "recall", "f1", "unshifted_iou"):
    plt.plot(
        threshold_results["threshold"],
        threshold_results[metric],
        marker="o",
        label=metric if metric == "unshifted_iou" else f"aligned {metric}",
    )

plt.axvline(
    best_iou_row["threshold"],
    linestyle="--",
    label=f"best aligned IoU = {best_iou_row['threshold']:.3f}",
)

plt.xlabel("Prediction threshold")
plt.ylabel("Score")
plt.title("Aligned validation metrics and unshifted IoU vs prediction threshold")
plt.grid(alpha=0.25)
plt.legend()
plt.show()

# Separate plot for empty-crop false positives because it is on a
# somewhat different scale/interpretation.
plt.figure(figsize=(10, 5))
plt.plot(
    threshold_results["threshold"],
    100 * threshold_results["empty_crop_fp_rate"],
    marker="o",
)
plt.axvline(
    best_iou_row["threshold"],
    linestyle="--",
)
plt.xlabel("Prediction threshold")
plt.ylabel("Empty crops with ≥1 predicted pixel (%)")
plt.title("Empty-crop false positives vs prediction threshold")
plt.grid(alpha=0.25)
plt.show()

# %% [markdown]
# ## Validation translation analysis
#
# Inspect the displacement selected by the registration loss on the checkpoint
# used for validation. Empty label windows contain no alignment signal and are
# excluded from the offset summaries. Aligned and unshifted IoU show how much
# the selected registration changes overlap.

# %%
translation_report = pd.read_csv(analysis_directory / "validation_translations.csv")
translation_report.to_csv(run_directory / "validation_translations.csv", index=False)
for name, subset in {
    "labelled": translation_report.loc[translation_report.label_window_pixels > 0],
    "matched (aligned IoU >= 0.5)": translation_report.loc[
        (translation_report.label_window_pixels > 0) & (translation_report.aligned_iou >= 0.5)
    ],
}.items():
    print(f"{name}: {len(subset)} validation crops")
    if subset.empty:
        continue
    print(f"  zero shift: {((subset.dy == 0) & (subset.dx == 0)).mean():.1%}; "
          f"mean |dy|={subset.dy.abs().mean():.2f} m; "
          f"mean |dx|={subset.dx.abs().mean():.2f} m")
    translation_grid = pd.crosstab(subset.dy, subset.dx).reindex(
        index=range(-MAX_TRANSLATION_PIXELS, MAX_TRANSLATION_PIXELS + 1),
        columns=range(-MAX_TRANSLATION_PIXELS, MAX_TRANSLATION_PIXELS + 1),
        fill_value=0,
    )
    figure, axis = plt.subplots(figsize=(6, 5), constrained_layout=True)
    heatmap = axis.imshow(translation_grid.to_numpy(), origin="lower")
    tick_positions = range(0, len(translation_grid), 4)
    axis.set_xticks(list(tick_positions), [translation_grid.columns[i] for i in tick_positions])
    axis.set_yticks(list(tick_positions), [translation_grid.index[i] for i in tick_positions])
    axis.set(xlabel="dx (1 m pixels)", ylabel="dy (1 m pixels)", title=f"Chosen translations: {name}")
    figure.colorbar(heatmap, ax=axis, label="crops")
    plt.show()


# %% [markdown]
# ## Stage the selected weights and training reports for Hugging Face
#
# The run directory retains both best checkpoints and the last optimizer state.
# The Hub candidate contains only the automatically selected inference weights,
# the notebook source, and the training and validation reports. The repository
# stays private. Existing repositories receive a candidate pull request.

# %%
if inspection_checkpoint_path is not None:
    print("Inspection only: Hub staging skipped.")
else:
    upload_directory = run_directory / "hub_candidate"
    upload_directory.mkdir()
    shutil.copy2(run_directory / "best_checkpoint.pt", upload_directory / "model.pt")
    shutil.copy2(Path("notebooks/train_sentinel2_l2a_16.py"), upload_directory / "train_sentinel2_l2a_16.py")
    training_data_directory = upload_directory / "training_data"
    training_data_directory.mkdir()
    pd.DataFrame(history).to_csv(training_data_directory / "history.csv", index=False)
    threshold_results.to_csv(training_data_directory / "validation_threshold_sweep.csv", index=False)
    translation_report.to_csv(training_data_directory / "validation_translations.csv", index=False)
    (training_data_directory / "run_metadata.json").write_text(json.dumps({
        "run_id": RUN_ID,
        "dataset_repository": "angusmcb/sentinel2-l2a-16",
        "model_repository": MODEL_REPOSITORY,
        "selection_metric": CHECKPOINT_SELECTION,
        "training_config": selected_checkpoint["training_config"],
        "starting_checkpoint": selected_checkpoint["starting_checkpoint"],
        "selected_step": selected_checkpoint["step"],
        "best_steps": best_steps,
        "best_values": best_values,
        "dataset_split_sizes": {split: len(records[split]) for split in ("train", "validation", "test")},
        "presence_threshold": PRESENCE_THRESHOLD,
        "translation_radius_1m_pixels": MAX_TRANSLATION_PIXELS,
        "iou_alignment": "per-crop minimum soft-probability MSE",
    }, indent=2))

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
            commit_message=f"Sentinel-2 L2A 1 m HRNet candidate {RUN_ID} step {selected_checkpoint['step']}",
        )
        print(f"Hub candidate: {hub_result.pr_url or hub_result.commit_url}")
    else:
        print(f"Staged selected weights and reports at {upload_directory}")

# %% [markdown]
# ## Stratified validation prediction viewer
#
# Browse empty, sparse (1–2048 positive pixels), and resolved (2049+ pixels)
# validation centre crops from worst to best aligned IoU. Ranking starts at the
# validation-selected prediction threshold, which can then be changed interactively.
# The top row shows the reference JPEG (where available) and Sentinel-2 RGB
# from stored capture position 1 (zero-based). RGB uses B04/B03/B02, the same
# centre crop as the prediction, and a fixed 0–0.3 reflectance display stretch.
# Esri records also show their JPEG crop underneath the aligned teacher.
# Green outlines are the MSE-aligned teacher and magenta outlines are the model
# prediction. Unshifted IoU is retained in the scores and displayed for comparison.
# The third row pairs the green/magenta overlay with the aligned soft teacher subtracted from the prediction
# probability, without thresholding; red indicates excess prediction and blue a
# deficit. All crop panels use the same top-to-bottom raster coordinates.
#
# The fourth row shows BCE against the aligned soft teacher, computed directly
# from FP32 logits, and a Dice loss density. Dice couples all pixels: the density
# is `N * (p + y - 2*p*y) / (sum(p) + sum(y) + 1)`, so its image mean equals
# the crop's smoothed Dice loss. This is a contribution visualization, not an
# independent per-pixel Dice loss or the global training-batch Dice. A fifth row
# shows raw KL alongside the paper's pixelwise focal KLD against the same soft teacher.
# The gamma slider changes the displayed focal power (default 0.25); epsilon stays
# 1e-7. It does not change raw KL, training, alignment or checkpoint selection. All maps
# use soft targets and do not change with the viewer's prediction threshold.

# %%
@torch.inference_mode()
def score_validation_crops():
    rows = []
    model.eval()
    prediction_threshold = float(best_iou_row["threshold"])
    for dataset_index, record in enumerate(eval_dataset):
        images, target_windows = center_crop_batch(*prepare_batch(collate_model_records([record])))
        targets = TF.center_crop(target_windows, [CROP_SIZE * OUTPUT_SCALE] * 2)
        with torch.autocast(DEVICE, dtype=torch.bfloat16, enabled=DEVICE == "cuda"):
            logits = model(images)
        aligned_targets = align_targets_by_mse(logits, target_windows)
        probability = logits.sigmoid()[0, 0]
        target = aligned_targets[0, 0] >= PRESENCE_THRESHOLD
        unshifted_target = targets[0, 0] >= PRESENCE_THRESHOLD
        prediction = probability >= prediction_threshold
        target_pixels = int(unshifted_target.sum())
        intersection = int((prediction & target).sum())
        union = int((prediction | target).sum())
        stratum = "empty" if target_pixels == 0 else "sparse (1–2048 px)"
        if target_pixels > 2048:
            stratum = "resolved (2049+ px)"
        rows.append(
            {
                "dataset_index": dataset_index,
                "record_index": dataset_index,
                "area_id": record["area_id"],
                "stratum": stratum,
                "target_pixels": target_pixels,
                "predicted_pixels": int(prediction.sum()),
                "tile_iou": intersection / max(union, 1) if target_pixels else np.nan,
                "unshifted_iou": int((prediction & unshifted_target).sum())
                / max(int((prediction | unshifted_target).sum()), 1) if target_pixels else np.nan,
            }
        )
    return pd.DataFrame(rows)


validation_viewer_scores = score_validation_crops()
display(
    validation_viewer_scores.groupby("stratum", sort=False)
    .agg(crops=("dataset_index", "size"), mean_aligned_iou=("tile_iou", "mean"),
         mean_unshifted_iou=("unshifted_iou", "mean"))
    .round(4)
)

viewer_strata = [
    stratum
    for stratum in ("empty", "sparse (1–2048 px)", "resolved (2049+ px)")
    if validation_viewer_scores["stratum"].eq(stratum).any()
]
viewer_state = {"rows": None, "cache_key": None, "cache": None, "render_count": 0}
viewer_stratum = widgets.Dropdown(options=viewer_strata, description="Stratum")
viewer_order = widgets.Dropdown(
    options=[("Most errors first", True), ("Fewest errors first", False)], description="Order"
)
viewer_position = widgets.IntSlider(
    value=1,
    min=1,
    max=1,
    continuous_update=False,
    description="Crop",
    layout=widgets.Layout(width="550px"),
)
viewer_threshold = widgets.FloatSlider(
    value=float(best_iou_row["threshold"]),
    min=0.05,
    max=0.95,
    step=0.05,
    continuous_update=False,
    description="Threshold",
    readout_format=".2f",
    layout=widgets.Layout(width="550px"),
)
viewer_kld_gamma = widgets.FloatSlider(
    value=0.25, min=0.05, max=2.0, step=0.05,
    description="KLD gamma", readout_format=".2f", continuous_update=False,
    layout=widgets.Layout(width="550px"),
)
viewer_details = widgets.HTML()
viewer_output = widgets.Output()
viewer_refresh = widgets.Button(description="Refresh", icon="refresh")


@torch.inference_mode()
def load_validation_viewer_crop(dataset_index):
    if viewer_state["cache_key"] == dataset_index:
        return viewer_state["cache"]
    record = eval_dataset[int(dataset_index)]
    images, target_windows = center_crop_batch(*prepare_batch(collate_model_records([record])))
    targets = TF.center_crop(target_windows, [CROP_SIZE * OUTPUT_SCALE] * 2)
    with torch.autocast(DEVICE, dtype=torch.bfloat16, enabled=DEVICE == "cuda"):
        logits = model(images)
    aligned_targets = align_targets_by_mse(logits, target_windows)
    probability = logits[0, 0].float().sigmoid().cpu().numpy()
    bce_image = F.binary_cross_entropy_with_logits(
        logits[0, 0].float(), aligned_targets[0, 0].float(), reduction="none",
    ).cpu().numpy()
    cached_logits = logits[0, 0].float().cpu()
    # Stored capture position 1 (zero-based), RGB = B04/B03/B02.
    sentinel_stack = np.frombuffer(
        imagecodecs.zstd_decode(record["sentinel2_frames"]), dtype=np.uint16,
    ).reshape(STORED_FRAMES, BANDS, NATIVE_SIZE, NATIVE_SIZE)
    sentinel_rgb = torch.from_numpy(sentinel_stack[1, [3, 2, 1]].copy()).float() / 10_000
    sentinel_rgb = TF.center_crop(
        TF.resize(sentinel_rgb, [UPSAMPLED_SIZE, UPSAMPLED_SIZE]), [CROP_SIZE, CROP_SIZE],
    ).permute(1, 2, 0).numpy()
    sentinel_rgb = np.clip(sentinel_rgb / 0.3, 0, 1)  # Display reflectance 0–0.3 as RGB 0–1.
    original_image = records["validation"][int(dataset_index)]["original_image"]
    jpeg_crop = None
    if original_image is not None:
        top = left = (UPSAMPLED_SIZE - CROP_SIZE) // 2
        jpeg_crop = TF.crop(
            original_image,
            round(original_image.height * top / UPSAMPLED_SIZE),
            round(original_image.width * left / UPSAMPLED_SIZE),
            round(original_image.height * CROP_SIZE / UPSAMPLED_SIZE),
            round(original_image.width * CROP_SIZE / UPSAMPLED_SIZE),
        )
    values = (
        np.asarray(original_image) if original_image is not None else None,
        np.asarray(jpeg_crop) if jpeg_crop is not None else None,
        aligned_targets[0, 0].cpu().numpy(),
        probability,
        targets[0, 0].cpu().numpy(),
        bce_image,
        cached_logits,
        sentinel_rgb,
    )
    viewer_state["cache_key"], viewer_state["cache"] = dataset_index, values
    return values


def render_validation_viewer():
    rows = viewer_state["rows"]
    if rows is None or not len(rows):
        viewer_details.value = "<i>No validation crops in this stratum.</i>"
        viewer_output.clear_output(wait=True)
        return
    row = rows.iloc[viewer_position.value - 1]
    dataset_index = int(row["dataset_index"])
    original_image, jpeg_crop, teacher, probability, unshifted_teacher, bce_image, cached_logits, sentinel_rgb = load_validation_viewer_crop(
        dataset_index
    )
    epsilon = 1e-7
    gamma = float(viewer_kld_gamma.value)
    teacher_tensor = torch.from_numpy(teacher)
    kld_image = focal_kld(cached_logits, teacher_tensor, epsilon=epsilon, gamma=gamma).numpy()
    raw_kl_image = (focal_kld(cached_logits, teacher_tensor, epsilon=epsilon, gamma=1.0)
                    - epsilon).clamp_min(0).numpy()
    # A crop Dice loss is global; distribute its numerator across pixels.
    # Multiplying by pixel count makes the image mean equal the crop loss.
    dice_image = probability.size * (probability + teacher - 2 * probability * teacher) / (
        probability.sum(dtype=np.float64) + teacher.sum(dtype=np.float64) + 1.0
    )
    target = teacher >= PRESENCE_THRESHOLD
    prediction = probability >= viewer_threshold.value
    intersection = int((prediction & target).sum())
    union = int((prediction | target).sum())
    displayed_iou = intersection / union if target.any() and union else np.nan
    unshifted_target = unshifted_teacher >= PRESENCE_THRESHOLD
    unshifted_union = int((prediction | unshifted_target).sum())
    unshifted_iou = (int((prediction & unshifted_target).sum()) / unshifted_union
                     if unshifted_target.any() and unshifted_union else np.nan)
    viewer_state["render_count"] += 1
    image_details = (
        f"full-resolution JPEG {original_image.shape[1]}×{original_image.shape[0]} px"
        if original_image is not None else "reference JPEG unavailable"
    )
    viewer_details.value = (
        f"<b>{viewer_position.value}/{len(rows)}</b> — validation index {dataset_index:,} — "
        f"record {int(row['record_index']):,} — area {row['area_id']} — "
        f"{image_details}<br>"
        f"teacher {int(target.sum()):,} px — prediction {int(prediction.sum()):,} px — "
        f"aligned IoU at {viewer_threshold.value:.2f}: {displayed_iou:.3f} — "
        f"unshifted IoU: {unshifted_iou:.3f} — "
        f"render {viewer_state['render_count']}"
    )
    figure, panels = plt.subplot_mosaic(
        [["reference", "sentinel_rgb"], ["teacher", "probability"],
         ["overlay", "difference"],
         ["bce", "dice"], ["raw_kl", "kld"]],
        figsize=(12, 24), constrained_layout=True,
    )
    axes = [panels[name] for name in ("reference", "teacher", "probability", "overlay", "difference", "bce", "dice", "kld", "raw_kl")]
    height, width = teacher.shape
    extent = (-0.5, width - 0.5, height - 0.5, -0.5)
    panels["sentinel_rgb"].imshow(sentinel_rgb, origin="upper", extent=extent)
    panels["sentinel_rgb"].set_title("Sentinel-2 RGB — capture position 1 (B04/B03/B02)")
    panels["sentinel_rgb"].axis("off")
    if original_image is not None:
        axes[0].imshow(original_image, origin="upper")
        axes[0].set_title("Full-resolution JPEG")
        axes[1].imshow(jpeg_crop, origin="upper", extent=extent)
    else:
        axes[0].text(0.5, 0.5, "No reference JPEG", ha="center", va="center")
        axes[0].set_title("Reference image unavailable")
    axes[1].imshow(
        teacher,
        cmap="Greens",
        alpha=0.6,
        vmin=0,
        vmax=1,
        origin="upper", extent=extent,
    )
    axes[1].set_title("MSE-aligned soft teacher" if jpeg_crop is None else "JPEG crop + MSE-aligned soft teacher")
    probability_image = axes[2].imshow(probability, cmap="magma", vmin=0, vmax=1, origin="upper", extent=extent)
    axes[2].set_title("Predicted probability")
    figure.colorbar(probability_image, ax=axes[2], fraction=0.046)
    if jpeg_crop is not None:
        axes[3].imshow(jpeg_crop, origin="upper", extent=extent)
    if target.any():
        axes[3].contour(target, levels=[0.5], colors=["lime"], linewidths=1.2,
                        origin="upper", extent=extent)
    if prediction.any():
        axes[3].contour(prediction, levels=[0.5], colors=["magenta"], linewidths=1.2,
                        origin="upper", extent=extent)
    axes[3].set_title("Green=aligned teacher; magenta=prediction")
    difference_image = axes[4].imshow(
        probability - teacher, cmap="RdBu_r", vmin=-1, vmax=1,
        origin="upper", extent=extent,
    )
    axes[4].set_title("Prediction probability − aligned soft teacher (red=excess, blue=deficit)")
    figure.colorbar(difference_image, ax=axes[4], fraction=0.025)
    for axis, loss_image, title in (
        (axes[5], bce_image, "Pixelwise BCE"),
        (axes[6], dice_image, "Crop Dice loss density"),
        (axes[7], kld_image, f"Focal KLD (gamma={gamma:.2f}, epsilon={epsilon:.0e})"),
        (axes[8], raw_kl_image, f"Raw KL (epsilon={epsilon:.0e})"),
    ):
        heatmap = axis.imshow(loss_image, cmap="inferno", vmin=0, origin="upper", extent=extent)
        axis.set_title(f"{title} (mean={loss_image.mean():.4f})")
        figure.colorbar(heatmap, ax=axis, fraction=0.046)
    # Contours alone otherwise autoscale with y increasing upward on OBT records.
    for axis in axes[1:]:
        axis.set_xlim(extent[:2])
        axis.set_ylim(extent[2:])
        axis.set_aspect("equal")
    for axis in axes:
        axis.axis("off")
    viewer_output.clear_output(wait=True)
    with viewer_output:
        display(figure)
        plt.close(figure)


def refresh_validation_viewer(*_):
    rows = validation_viewer_scores.loc[
        validation_viewer_scores["stratum"].eq(viewer_stratum.value)
    ].copy()
    if viewer_stratum.value == "empty":
        rows = rows.sort_values("predicted_pixels", ascending=not viewer_order.value)
    else:
        rows = rows.sort_values("tile_iou", ascending=viewer_order.value)
    viewer_state["rows"] = rows.reset_index(drop=True)
    viewer_position.max = max(1, len(rows))
    viewer_position.value = 1
    viewer_state["cache_key"] = None
    render_validation_viewer()


def handle_viewer_selection(change):
    if change["name"] == "value":
        refresh_validation_viewer()


def handle_viewer_display(change):
    if change["name"] == "value":
        render_validation_viewer()


def handle_viewer_refresh(_):
    render_validation_viewer()


for control in (viewer_stratum, viewer_order):
    control.observe(handle_viewer_selection, names="value")
for control in (viewer_position, viewer_threshold, viewer_kld_gamma):
    control.observe(handle_viewer_display, names="value")
viewer_refresh.on_click(handle_viewer_refresh)
display(
    widgets.VBox(
        [
            widgets.HBox([viewer_stratum, viewer_order, viewer_refresh]),
            viewer_position,
            viewer_threshold,
            viewer_kld_gamma,
            widgets.HTML("Viewer gamma changes the focal KLD map only; epsilon stays 1e-7 and training is unchanged. Each map has its own colour scale."),
            viewer_details,
            viewer_output,
        ]
    )
)
refresh_validation_viewer()

# %% [markdown]
# ## Comparison with Open Buildings Temporal
#
# [Sirko et al., arXiv:2310.11622v3](../report/references/obt%20-%202310.11622v3.pdf)
# used 32 Sentinel-2 L1C frames, 13 bands plus per-frame time, solar and viewing
# metadata, and roughly 12.5 million teacher-labelled training examples. Its
# student was trained for 500,000 Adam steps with batch size 256. This experiment
# uses 16 L2A frames, 12 bands without metadata, a smaller South Sudan-focused
# dataset, and an editable optimizer-step budget. Fewer independent scenes and optimizer updates are a
# likely major limit, especially for rare small tukuls.
#
# The paper used 50 cm labels, three decoder upsampling blocks and a focal KLD
# loss on soft teacher probabilities. Here the target is 1 m. Select `LOSS_TYPE="kld"`
# with Dice off to use its presence loss; BCE with optional Dice remains available.
# Output geometry, architecture and dataset still differ. These are material
# differences, but the paper's resolution ablation found 4 m labels close to
# 50 cm labels; increasing output resolution alone may have limited benefit.
# Its grayscale super-resolution output also helped register training labels;
# this model has no such registration signal. The translation report above can
# reveal whether chosen offsets cluster at the search boundary or remain large
# even on well-matched crops.
#
# The paper reports tuned mIoU against human-drawn building polygons after
# registration. This notebook prioritises MSE-aligned micro IoU against teacher
# probabilities thresholded at 0.5, retaining unshifted IoU as a diagnostic.
# Different labels and aggregation still prevent direct numerical comparison.
# The earlier 4 m run reached 0.1539 validation IoU on a validation set with only
# eight resolved centre crops; the 1 m model has not yet been trained and should
# be judged by its own selected checkpoint and stratified predictions. If its
# translation report shows substantial offsets, inspect teacher/JPEG/Sentinel-2
# alignment before changing the architecture. If offsets are small but sparse
# recall remains low, prioritise more diverse positive training and validation
# areas, then test the paper's focal KLD and temporal metadata in isolation.

# %% [markdown]
# ## Independent test-split registration comparison
#
# Run this separately after choosing checkpoints on validation. Compare no shift and ±4/6/12 pixels on identical centre crops. Teacher cutoffs 0.35/0.5 and prediction threshold 0.5 / the validation-selected threshold are reported separately. Test scores do not select the training registration or stopping point. This reads saved worker definitions and does not change the viewer model or training settings.

# %%
"""Frozen-checkpoint registration comparison on the dataset's existing test split."""
from pathlib import Path
import json,time
import numpy as np
import pandas as pd
import torch
from datasets import load_dataset
from torch.utils.data import DataLoader

registration_radii = [0, 4, 6, 12]
registration_checkpoints = {
    'hrnet_original': Path.home()/'runs/sentinel2-l2a-16-hrnet-w18-1m/20261008T224734898107Z/best_validation_aligned_iou_checkpoint.pt',
    'hrnet_improved': Path.home()/'runs/sentinel2-l2a-16-hrnet-w18-1m/20261009T170338720938Z/best_validation_aligned_iou_checkpoint.pt',
    'unet_batch256': Path.home()/'runs/sentinel2-l2a-16-unet-resnet18-1m/20261009T213634237071Z/best_validation_aligned_iou_checkpoint.pt',
    'unet_batch16': Path.home()/'runs/sentinel2-l2a-16-unet-resnet18-1m/20261009T214216611187Z/best_validation_aligned_iou_checkpoint.pt',
}
registration_output = Path.home()/'ssd_rs-state/sentinel2-registration-test-20261010'
registration_output.mkdir(parents=True,exist_ok=True)
# Test assignments are unchanged. No test-based threshold or checkpoint selection.
registration_records = load_dataset(DATASET_REPOSITORY,split='test',num_proc=1).select_columns(['sentinel2_frames','building_presence','area_id'])
registration_results = []
for model_name, checkpoint_path in registration_checkpoints.items():
    checkpoint = torch.load(checkpoint_path,map_location='cpu',weights_only=False)
    scope = {'__name__':'registration_diagnostic'}
    # Both HRNet weight sets use the same current BF16-compatible definitions.
    worker_path = (registration_checkpoints['hrnet_improved'].parent if model_name.startswith('hrnet_') else checkpoint_path.parent)/'distributed_worker.py'
    exec(compile(worker_path.read_text(),str(worker_path),'exec'),scope)
    network = scope['build_model'](frames=scope['FRAMES'],bands=scope['BANDS'],pretrained=False)
    network.load_state_dict(checkpoint['model_state'])
    network.to('cuda',memory_format=torch.channels_last).eval()
    loader = DataLoader(registration_records,batch_size=8,num_workers=2,collate_fn=scope['collate_model_records'],pin_memory=True)
    # Keep the exact validation-selected threshold; do not optimize on test.
    prediction_thresholds = [.5,float(checkpoint['validation']['best_swept_threshold'])]
    counts = {(radius,teacher_cutoff,threshold):np.zeros(7,dtype=np.int64)
              for radius in registration_radii for teacher_cutoff in [.35,.5] for threshold in prediction_thresholds}
    offsets = {radius:{} for radius in registration_radii}
    errors = {radius:0. for radius in registration_radii}
    alignment_seconds = {radius:0. for radius in registration_radii}
    seen = 0
    started = time.monotonic()
    with torch.inference_mode():
        for batch in loader:
            images, labels = scope['prepare_batch'](batch)
            # A common centre crop means every radius sees identical predictions/pixels.
            scope['MAX_TRANSLATION_PIXELS'] = 12
            images, largest_window = scope['center_crop_batch'](images,labels)
            with torch.autocast('cuda',dtype=torch.bfloat16):
                logits = network(images)
            logits = logits.float()
            if not torch.isfinite(logits).all():raise FloatingPointError('Nonfinite frozen-model logits')
            probability = logits.sigmoid()
            for radius in registration_radii:
                scope['MAX_TRANSLATION_PIXELS'] = radius
                crop = 12-radius
                window = largest_window if crop==0 else largest_window[...,crop:-crop,crop:-crop]
                torch.cuda.synchronize(); alignment_started = time.monotonic()
                aligned, shifts = scope['align_targets_by_mse'](logits,window,return_offsets=True)
                torch.cuda.synchronize(); alignment_seconds[radius] += time.monotonic()-alignment_started
                errors[radius] += float((probability-aligned).square().flatten(1).mean(1).sum())
                for dy,dx in shifts.cpu().tolist():
                    key=f'{dy},{dx}';offsets[radius][key]=offsets[radius].get(key,0)+1
                for teacher_cutoff in [.35,.5]:
                    mask = aligned>=teacher_cutoff
                    # Empty-crop FP uses the unshifted target, consistent with training reports.
                    centre = scope['TF'].center_crop(largest_window,list(logits.shape[-2:]))
                    empty = ~(centre>=teacher_cutoff).flatten(1).any(1)
                    for threshold in prediction_thresholds:
                        prediction = probability>=threshold
                        counts[radius,teacher_cutoff,threshold] += np.array([
                            int((prediction&mask).sum()),int((prediction|mask).sum()),
                            int(prediction.sum()),int(mask.sum()),int(empty.sum()),
                            int(prediction[empty].flatten(1).any(1).sum()),int(prediction[empty].sum())])
            seen += len(images)
            if seen%256==0:print(model_name,'TEST_CROPS',seen,flush=True)
    for (radius,teacher_cutoff,threshold),values in counts.items():
        intersection,union,predicted,target,empty,empty_crops,empty_pixels = values.tolist()
        boundary = sum(n for key,n in offsets[radius].items() if radius>0 and max(abs(int(x)) for x in key.split(','))==radius)
        registration_results.append(dict(model=model_name,checkpoint=str(checkpoint_path),step=checkpoint['step'],split='test',crops=seen,
            radius_pixels=radius,teacher_cutoff=teacher_cutoff,prediction_threshold=threshold,
            threshold_source='fixed_0.5' if threshold==.5 else 'selected_on_validation',
            iou=intersection/max(union,1),precision=intersection/max(predicted,1),recall=intersection/max(target,1),
            f1=2*intersection/max(predicted+target,1),
            empty_crop_false_positive_rate=empty_crops/max(empty,1),empty_pixel_false_positive_rate=empty_pixels/max(empty*logits.shape[-1]*logits.shape[-2],1),
            soft_mse=errors[radius]/seen,boundary_fraction=boundary/seen,
            alignment_seconds=alignment_seconds[radius],model_seconds=time.monotonic()-started))
    pd.DataFrame(registration_results).to_csv(registration_output/'registration_metrics.csv',index=False)
    (registration_output/f'{model_name}-offsets.json').write_text(json.dumps(offsets,indent=2))
    print('MODEL_REGISTRATION_COMPLETE',model_name,seen,flush=True)
    del network,checkpoint,scope,loader
    torch.cuda.empty_cache()
print('REGISTRATION_TEST_COMPLETE',flush=True)


# %% [markdown] tags=["matched-teacher-test"]
# ## Matched Esri teacher test: Aweil and Juba West
#
# Run the model-definition cell above, then these cells. This section is independent of training and evaluates the frozen **185,000-step** checkpoint. Each record is one teacher window/date part with four preceding Sentinel-2 captures. Date masks partition the original teacher support; the saved `evaluation_mask` excludes missing input pixels. Inputs remain 600 m square, with nearest valid band filling only in memory (at most two invalid 10 m locations per record).
#
# HRNet receives a 150×150 input at 4 m, padded by five pixels per side to 160×160. Its output is cropped back to 600×600 at 1 m, then probabilities are projected onto the original Esri tile grid. Reference rasterization matches the teacher's 4× supersampling and small-building fallback. Scores use a four-pixel outer tile halo, **no translation search**, and fixed thresholds 0.35, 0.5 and the checkpoint's validation-selected threshold. No test threshold is selected. Results include all records and a subset excluding student score/context overlaps.

# %% tags=["matched-teacher-test"]
from io import BytesIO
import json
import math
import os
import imagecodecs
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
import timm
from pathlib import Path
from PIL import Image as PILImage
from affine import Affine
from shapely import from_wkt
from rasterio.features import rasterize
from rasterio.warp import reproject, Resampling
from datasets import load_from_disk, Image as DatasetImage
from torchvision.transforms.v2 import functional as TF
from tqdm.auto import tqdm

MATCHED_TEST_PATH = Path(os.environ.get("MATCHED_TEST_PATH", str(Path.home() / "scratch/ssd_rs/data/datasets/sentinel2-teacher-test-by-date-600m")))
MATCHED_CHECKPOINT = Path(os.environ.get("MATCHED_CHECKPOINT", str(Path.home() / "runs/sentinel2-l2a-16-hrnet-w18-1m/20261012T150745739217Z/steps/step_185000.pt")))
MATCHED_OUTPUT = Path(os.environ.get("MATCHED_OUTPUT", str(Path.home() / "reports/sentinel2-teacher-test-step185000")))
MATCHED_OUTPUT.mkdir(parents=True, exist_ok=True)
matched_records = load_from_disk(str(MATCHED_TEST_PATH))["test"]
for name in ("image", "date_mask", "evaluation_mask", "invalid_pixel_mask"):
    matched_records = matched_records.cast_column(name, DatasetImage(decode=False))
matched_checkpoint = torch.load(MATCHED_CHECKPOINT, map_location="cpu", weights_only=False)
assert matched_checkpoint["step"] == 185000
assert matched_checkpoint["model"] == {"backbone": "hrnet_w18", "frames": 4, "in_channels": 12}
assert matched_checkpoint["training_config"]["temporal_fusion"] == "broadcast"
matched_device = "cuda" if torch.cuda.is_available() else "cpu"
matched_model = TemporalHRNet(frames=4, bands=12, pretrained=False).to(matched_device).eval()
matched_model.load_state_dict(matched_checkpoint["model_state"])
matched_thresholds = sorted(set([0.35, 0.5, round(float(matched_checkpoint["validation"]["best_swept_threshold"]), 6)]))
print(f"Checkpoint step {matched_checkpoint['step']}; {len(matched_records):,} dated records; thresholds {matched_thresholds}")

# %% tags=["matched-teacher-test"]
from ssd_rs.inference.matched_teacher_test import (
    native_observation, native_tensor, tile_bounds, matched_add_masks,
)

def matched_probability(record, return_native=False):
    frames = np.stack([native_tensor(payload, grid, record['read_bounds'])
                       for payload, grid in zip(record['native_frames'], record['native_grids'])])
    assert frames.shape == (4, 12, 60, 60)
    values = torch.as_tensor(frames.astype(np.float32), device=matched_device) / 10000
    values = TF.resize(values, [150, 150], antialias=True)
    values = F.pad(values, (5, 5, 5, 5), mode='replicate').unsqueeze(0)
    with torch.inference_mode(), torch.autocast(device_type=matched_device, dtype=torch.bfloat16, enabled=matched_device == 'cuda'):
        output = matched_model(values)
    assert output.shape == (1, 1, 640, 640)
    probability = output[0, 0, 20:-20, 20:-20].float().sigmoid().cpu().numpy()
    left, bottom, right, top = record['read_bounds']
    west, south, east, north = tile_bounds(record['tile_x'], record['tile_y'], record['zoom'])
    destination = np.full((256, 256), np.nan, np.float32)
    reproject(probability, destination,
              src_transform=Affine(1, 0, left, 0, -1, top), src_crs=f"EPSG:{record['epsg']}",
              dst_transform=Affine((east-west)/256, 0, west, 0, (south-north)/256, north),
              dst_crs='EPSG:3857', resampling=Resampling.bilinear, dst_nodata=np.nan)
    return (destination, probability) if return_native else destination



# %% tags=["matched-teacher-test"]
matched_results = []
matched_preview_ids = {'1:2025-06-13', '2355:2025-01-30', '2355:2025-03-03', '2825:2025-01-30'}
for record in tqdm(matched_records, desc="Matched teacher test"):
    assert record['status'] == 'ready'
    image = PILImage.open(BytesIO(record['image']['bytes'])).convert('RGB')
    target = np.asarray(matched_add_masks({**record, 'image': image})['labels']).astype(bool)
    valid = np.asarray(PILImage.open(BytesIO(record['evaluation_mask']['bytes']))).astype(bool)
    valid[:4] = False
    valid[-4:] = False
    valid[:, :4] = False
    valid[:, -4:] = False
    probability = matched_probability(record)
    assert np.isfinite(probability[valid]).all(), record['record_id']
    for threshold in matched_thresholds:
        prediction = probability >= threshold
        matched_results.append({
            **{key: record[key] for key in ['record_id', 'teacher_index', 'source_id', 'capture_date', 'student_score_overlap', 'student_context_overlap']},
            'aoi': {'hot-58879-v1': 'Aweil', 'hot-39969-v1': 'Juba West'}[record['source_id']], 'threshold': threshold, 'pixels': int(valid.sum()),
            'tp': int((prediction & target & valid).sum()),
            'fp': int((prediction & ~target & valid).sum()),
            'fn': int((~prediction & target & valid).sum()),
            'tn': int((~prediction & ~target & valid).sum()),
        })
    if record['record_id'] in matched_preview_ids:
        np.savez_compressed(MATCHED_OUTPUT / (record['record_id'].replace(':', '_') + '.npz'),
                            image=np.asarray(image), probability=probability, target=target, valid=valid)
matched_results = pd.DataFrame(matched_results)
matched_results.to_csv(MATCHED_OUTPUT / 'record-metrics.csv', index=False)
print(f"Scored {matched_results.record_id.nunique():,} dated records / {matched_results.teacher_index.nunique():,} teacher windows")

# %% tags=["matched-teacher-test"]
matched_summaries = []
for subset, selected in [('all', matched_results), ('no_student_overlap', matched_results.loc[~(matched_results.student_score_overlap | matched_results.student_context_overlap)])]:
    for aoi, group in [('overall', selected), *list(selected.groupby('aoi'))]:
        for threshold, rows in group.groupby('threshold'):
            counts = rows[['tp', 'fp', 'fn', 'tn']].sum()
            tp, fp, fn, tn = counts
            matched_summaries.append(dict(subset=subset, aoi=aoi, threshold=threshold,
                records=len(rows), windows=rows.teacher_index.nunique(), **counts.to_dict(),
                iou=tp / (tp+fp+fn) if tp+fp+fn else float('nan'),
                precision=tp / (tp+fp) if tp+fp else float('nan'),
                recall=tp / (tp+fn) if tp+fn else float('nan'),
                f1=2*tp / (2*tp+fp+fn) if 2*tp+fp+fn else float('nan')))
matched_summary = pd.DataFrame(matched_summaries)
matched_summary.to_csv(MATCHED_OUTPUT / 'summary.csv', index=False)
print(matched_summary[['subset', 'aoi', 'threshold', 'records', 'windows', 'iou', 'precision', 'recall', 'f1']].to_string(index=False))

# %% tags=["matched-teacher-test"]
import matplotlib.pyplot as plt

matched_preview_files = sorted(MATCHED_OUTPUT.glob('*.npz'))
matched_preview_figure, matched_preview_axes = plt.subplots(len(matched_preview_files), 3, figsize=(12, 4 * len(matched_preview_files)), squeeze=False)
for axes, filename in zip(matched_preview_axes, matched_preview_files):
    with np.load(filename, allow_pickle=False) as example:
        axes[0].imshow(example['image'])
        axes[0].set_title(filename.stem + '\nEsri image')
        axes[1].imshow(example['image'])
        reference_overlay = np.zeros((*example['target'].shape, 4))
        reference_overlay[..., :3] = [1, 0.15, 0.1]
        reference_overlay[..., 3] = example['target'] * 0.7
        axes[1].imshow(reference_overlay)
        axes[1].set_title('Reference buildings')
        axes[2].imshow(example['probability'], vmin=0, vmax=1, cmap='magma')
        axes[2].set_title('Student building probability')
        shade = np.zeros((*example['valid'].shape, 4))
        shade[..., :3] = 0.5
        shade[..., 3] = ~example['valid'] * 0.75
        for axis in axes:
            axis.imshow(shade)
            axis.axis('off')
matched_preview_figure.suptitle('Step 185,000 — matched Esri test (unscored pixels shaded)')
matched_preview_figure.tight_layout()
matched_preview_figure.savefig(MATCHED_OUTPUT / 'examples.png', dpi=140)
plt.show()

# %% [markdown] tags=["matched-translation-test"]
# ## Matched teacher test: translation sensitivity
#
# Rerun the matched model/setup and helper cells above before this section; the helper now also returns the native 1 m prediction.
#
# For each dated record, exhaustively search 169 integer UTM translations (east and north −6…+6 m) of the **prediction**, selecting minimum probability-to-binary-reference MSE. This follows the checkpoint's soft-probability MSE selection principle; here references are original binary HOT footprints, rather than soft teacher predictions. Positive offsets move predicted features east/north. Keep labels and the saved evaluation mask fixed, including the same four-pixel outer tile halo. All candidates therefore use identical native teacher pixels; mixed-date parts retain disjoint support. Hold the selected offset fixed across thresholds. Zero wins exact ties. Report unshifted metrics alongside aligned diagnostics and the frequency of offsets on the search boundary. This tests sensitivity to registration; it does not change the primary unshifted accuracy estimate.

# %% tags=["matched-translation-test"]
MATCHED_TRANSLATION_METRES = 6

def matched_translation_search(record, native_probability, unshifted, target, valid):
    """Shift the 1 m prediction's UTM origin; keep teacher labels/support fixed."""
    if not valid.any():
        return unshifted, 0, 0, float('nan'), float('nan')
    left, bottom, right, top = record['read_bounds']
    west, south, east, north = tile_bounds(record['tile_x'], record['tile_y'], record['zoom'])
    destination_transform = Affine((east-west)/256, 0, west, 0, (south-north)/256, north)
    best_probability = unshifted.copy()
    baseline_error = float(np.mean((unshifted[valid] - target[valid]) ** 2))
    best_error = baseline_error
    best_east = best_north = 0
    for north_metres in range(-MATCHED_TRANSLATION_METRES, MATCHED_TRANSLATION_METRES + 1):
        for east_metres in range(-MATCHED_TRANSLATION_METRES, MATCHED_TRANSLATION_METRES + 1):
            if east_metres == north_metres == 0:
                continue
            candidate = np.full((256, 256), np.nan, np.float32)
            reproject(native_probability, candidate,
                src_transform=Affine(1, 0, left + east_metres, 0, -1, top + north_metres),
                src_crs=f"EPSG:{record['epsg']}", dst_transform=destination_transform,
                dst_crs='EPSG:3857', resampling=Resampling.bilinear, dst_nodata=np.nan)
            assert np.isfinite(candidate[valid]).all()
            error = float(np.mean((candidate[valid] - target[valid]) ** 2))
            if error < best_error:
                best_error = error
                best_probability = candidate
                best_east, best_north = east_metres, north_metres
    return best_probability, best_east, best_north, baseline_error, best_error


# %% tags=["matched-translation-test"]
from collections import deque
from concurrent.futures import ThreadPoolExecutor

def matched_score_translations(record, target, valid, unshifted, native_probability):
    aligned, east, north, baseline_mse, aligned_mse = matched_translation_search(
        record, native_probability, unshifted, target, valid)
    metadata = {key: record[key] for key in ['record_id', 'teacher_index', 'source_id', 'capture_date', 'student_score_overlap', 'student_context_overlap']}
    metadata['aoi'] = {'hot-58879-v1': 'Aweil', 'hot-39969-v1': 'Juba West'}[record['source_id']]
    offset_row = dict(**metadata, east_metres=east, north_metres=north,
        boundary=abs(east) == MATCHED_TRANSLATION_METRES or abs(north) == MATCHED_TRANSLATION_METRES,
        unshifted_mse=baseline_mse, aligned_mse=aligned_mse, pixels=int(valid.sum()))
    result_rows = []
    for alignment, probability in [('unshifted', unshifted), ('aligned_6m', aligned)]:
        for threshold in matched_thresholds:
            prediction = probability >= threshold
            result_rows.append(dict(**metadata, alignment=alignment,
                threshold=threshold, pixels=int(valid.sum()),
                tp=int((prediction & target & valid).sum()), fp=int((prediction & ~target & valid).sum()),
                fn=int((~prediction & target & valid).sum()), tn=int((~prediction & ~target & valid).sum())))
    return result_rows, offset_row

matched_translation_results = []
matched_offsets = []
# Four CPU searches overlap the next GPU inference; keep at most four arrays queued.
with ThreadPoolExecutor(max_workers=4) as searches:
    pending = deque()
    for record_index, record in enumerate(tqdm(matched_records, desc='Matched test ±6 m translation search')):
        assert record['status'] == 'ready'
        image = PILImage.open(BytesIO(record['image']['bytes'])).convert('RGB')
        target = np.asarray(matched_add_masks({**record, 'image': image})['labels']).astype(bool)
        valid = np.asarray(PILImage.open(BytesIO(record['evaluation_mask']['bytes']))).astype(bool)
        valid[:4] = valid[-4:] = False
        valid[:, :4] = valid[:, -4:] = False
        unshifted, native_probability = matched_probability(record, return_native=True)
        pending.append(searches.submit(matched_score_translations, record, target, valid, unshifted, native_probability))
        if len(pending) >= 4:
            result_rows, offset_row = pending.popleft().result()
            matched_translation_results.extend(result_rows)
            matched_offsets.append(offset_row)
        if record_index % 100 == 0:
            print(f'Translation search: inferred {record_index + 1}/{len(matched_records)} records', flush=True)
    for result in pending:
        result_rows, offset_row = result.result()
        matched_translation_results.extend(result_rows)
        matched_offsets.append(offset_row)
matched_translation_results = pd.DataFrame(matched_translation_results)
matched_offsets = pd.DataFrame(matched_offsets)
matched_translation_results.to_csv(MATCHED_OUTPUT / 'translation-record-metrics.csv', index=False)
matched_offsets.to_csv(MATCHED_OUTPUT / 'translation-offsets.csv', index=False)
print(f'Scored {matched_offsets.record_id.nunique():,} dated records; boundary offsets {matched_offsets.boundary.mean():.2%}')

# %% tags=["matched-translation-test"]
matched_translation_summaries = []
for subset, selected in [('all', matched_translation_results), ('no_student_overlap', matched_translation_results.loc[~(matched_translation_results.student_score_overlap | matched_translation_results.student_context_overlap)])]:
    for aoi, group in [('overall', selected), *list(selected.groupby('aoi'))]:
        for (alignment, threshold), rows in group.groupby(['alignment', 'threshold']):
            counts = rows[['tp', 'fp', 'fn', 'tn']].sum()
            tp, fp, fn, tn = counts
            matched_translation_summaries.append(dict(subset=subset, aoi=aoi, alignment=alignment, threshold=threshold,
                records=len(rows), windows=rows.teacher_index.nunique(), **counts.to_dict(),
                iou=tp / (tp+fp+fn) if tp+fp+fn else float('nan'),
                precision=tp / (tp+fp) if tp+fp else float('nan'),
                recall=tp / (tp+fn) if tp+fn else float('nan'),
                f1=2*tp / (2*tp+fp+fn) if 2*tp+fp+fn else float('nan')))
matched_translation_summary = pd.DataFrame(matched_translation_summaries)
matched_translation_summary.to_csv(MATCHED_OUTPUT / 'translation-summary.csv', index=False)
print(matched_translation_summary[['subset', 'aoi', 'alignment', 'threshold', 'iou', 'precision', 'recall', 'f1']].to_string(index=False))
print(matched_offsets.groupby('aoi').agg(records=('record_id', 'size'), boundary_fraction=('boundary', 'mean'), median_east=('east_metres', 'median'), median_north=('north_metres', 'median')).to_string())

# %% tags=["matched-translation-test"]
import matplotlib.pyplot as plt

matched_reference_positive = (matched_translation_results.loc[
    matched_translation_results.alignment.eq('unshifted') & matched_translation_results.threshold.eq(0.5)
].set_index('record_id').eval('tp + fn') > 0)
matched_nonempty_offsets = matched_offsets.loc[matched_offsets.record_id.map(matched_reference_positive)]
matched_offset_figure, matched_offset_axes = plt.subplots(1, 2, figsize=(10, 4), constrained_layout=True)
for axis, (aoi, rows) in zip(matched_offset_axes, matched_nonempty_offsets.groupby('aoi')):
    counts = pd.crosstab(rows.north_metres, rows.east_metres).reindex(index=range(-6, 7), columns=range(-6, 7), fill_value=0)
    plotted = axis.imshow(counts, origin='lower', extent=(-6.5, 6.5, -6.5, 6.5), cmap='viridis')
    axis.set_title(f'{aoi}: reference buildings present\n{rows.boundary.mean():.1%} on ±6 m boundary')
    axis.set_xlabel('Prediction shift east (m)')
    axis.set_ylabel('Prediction shift north (m)')
    matched_offset_figure.colorbar(plotted, ax=axis, label='Dated records')
matched_offset_figure.savefig(MATCHED_OUTPUT / 'translation-offsets.png', dpi=150)
plt.show()
