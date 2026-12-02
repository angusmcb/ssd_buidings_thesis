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
#     display_name: ssd-rs
#     language: python
#     name: python3
# ---

# %% [markdown]
# # How much does rasterization change IoU?
#
# Rasterize the **same polygon** twice on the **same 1 m grid**, using
# `rasterio.features.rasterize`, as in `train_highres_model.ipynb`:
# - `all_touched=True`: include every pixel touched by the polygon.
# - `all_touched=False`: use the default polygon pixel-center rule.
#
# Compare the two binary masks with IoU = intersection pixels / union pixels.
# This measures disagreement caused by the rasterization rule alone; there is
# no model prediction or geometric displacement. We rasterize directly at 1 m,
# without the training notebook's supersampling and pooling.
#
# Standalone dependencies: `numpy pandas matplotlib rasterio shapely`.

# %%
import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap
import numpy as np
import pandas as pd
from rasterio.features import rasterize
from rasterio.transform import Affine, from_origin
from shapely.affinity import rotate
from shapely.geometry import Point, box

# %% [markdown]
# ## Paired 4 m and 8 m shapes in local metre coordinates
#
# Compare 4 m and 8 m diameter circles, side-by-side squares of those side
# lengths, and the same squares rotated 45° about their centers.
# Change `center_x, center_y` to explore placement relative to the pixel grid.
# The quarter-metre offset avoids putting the unrotated square edges or pixel
# centers exactly on polygon boundaries.

# %%
center_x, center_y = 0.25, 0.25
square_4m = box(center_x - 2, center_y - 2, center_x + 2, center_y + 2)
square_8m = box(center_x - 4, center_y - 4, center_x + 4, center_y + 4)
polygons = {
    "Tukul (4 m diameter)": Point(center_x, center_y).buffer(2, quad_segs=64),
    "Tukul (8 m diameter)": Point(center_x, center_y).buffer(4, quad_segs=64),
    "Square (4 × 4 m)": square_4m,
    "Square (8 × 8 m)": square_8m,
    "Square (4 × 4 m), rotated 45°": rotate(square_4m, 45, origin=(center_x, center_y)),
    "Square (8 × 8 m), rotated 45°": rotate(square_8m, 45, origin=(center_x, center_y)),
}

# A shared canvas with 1 × 1 m pixels.
transform = from_origin(-16, 16, 1, 1)
out_shape = (32, 32)

# %%
masks = {}
rows = []
for name, polygon in polygons.items():
    masks[name] = {
        rule: rasterize(
            [(polygon, 1)],
            out_shape=out_shape,
            transform=transform,
            fill=0,
            dtype="uint8",
            all_touched=all_touched,
        ).astype(bool)
        for rule, all_touched in [("Pixel center", False), ("All touched", True)]
    }
    center = masks[name]["Pixel center"]
    touched = masks[name]["All touched"]
    intersection = np.count_nonzero(center & touched)
    union = np.count_nonzero(center | touched)
    rows.append({
        "Shape": name,
        "Pixel center (m²)": center.sum(),
        "All touched (m²)": touched.sum(),
        "Intersection (pixels)": intersection,
        "Union (pixels)": union,
        "IoU": intersection / union,
    })

results = pd.DataFrame(rows).set_index("Shape")
results.round(3)

# %% [markdown]
# ## Inspect the masks
#
# Overlay both strategies: blue for pixel center only, orange for all touched
# only, and purple where both include the pixel. The black outline is the polygon.
# Every grid square is 1 m². Smaller shapes have more boundary pixels relative
# to their area, so the inclusion rule can have a larger effect on their IoU.
# These values describe this grid placement, not a universal IoU ceiling.
# White text gives IoU between pixel center and all touched.

# %%
colors = ["white", "#377eb8", "#ff7f00", "#984ea3"]
figure, axes = plt.subplots(1, 6, figsize=(24, 4), layout="constrained")
for axis, (name, polygon) in zip(axes, polygons.items()):
    minimum_x, minimum_y, maximum_x, maximum_y = polygon.bounds
    # 0 = neither, 1 = center only, 2 = touched only, 3 = both.
    overlay = masks[name]["Pixel center"].astype(int) + 2 * masks[name]["All touched"]
    axis.imshow(
        overlay, extent=(-16, 16, -16, 16), origin="upper",
        cmap=ListedColormap(colors), vmin=0, vmax=3, interpolation="nearest",
    )
    axis.plot(*polygon.exterior.xy, color="black", linewidth=1.5)
    axis.set_xticks(np.arange(-16, 17), minor=True)
    axis.set_yticks(np.arange(-16, 17), minor=True)
    axis.grid(which="both", color="gray", alpha=0.4)
    axis.set_xlim(np.floor(minimum_x) - 1, np.ceil(maximum_x) + 1)
    axis.set_ylim(np.floor(minimum_y) - 1, np.ceil(maximum_y) + 1)
    axis.set_aspect("equal")
    axis.text(
        center_x, center_y, f"{results.loc[name, 'IoU']:.3f}",
        color="white", ha="center", va="center", fontsize=22, weight="bold",
    )
    axis.set_yticklabels([])
    axis.set_xticklabels([])
    #axis.set_xlabel("metres")
    #axis.set_ylabel("metres")
plt.show()

# %% [markdown]
# ## Add the training rasterization rule
#
# `train_highres_model.ipynb` uses `TARGET_SUPERSAMPLE = 4`: rasterize with the
# pixel-center rule on a 4× finer grid, then max-pool each 4 × 4 block. Here that
# means 25 cm subpixels pooled to 1 m pixels. This applies the training rule at
# our experimental resolution; the model uses its imagery's native pixel size.
# The training code's tight windows only reduce work. These shapes are fully
# inside a valid canvas and large enough that its empty-mask centroid fallback
# is not needed.
#
# Keep the original six images above. In the new six images below, purple is
# the original pixel-center mask, green shows extra pixels included by training,
# and orange shows remaining pixels included only by all touched. For these
# shapes, the center mask is contained in the training mask, which is contained
# in the all-touched mask. Black is the original polygon outline.
# White text gives IoU between training and all touched; the table also reports
# training versus pixel center.

# %%
supersample = 4
training_masks = {}
training_rows = []
for name, polygon in polygons.items():
    high_mask = rasterize(
        [(polygon, 1)],
        out_shape=(out_shape[0] * supersample, out_shape[1] * supersample),
        transform=transform * Affine.scale(1 / supersample, 1 / supersample),
        fill=0,
        dtype="uint8",
        all_touched=False,
    )
    training = high_mask.reshape(
        out_shape[0], supersample, out_shape[1], supersample,
    ).max(axis=(1, 3)).astype(bool)
    training_masks[name] = training
    center = masks[name]["Pixel center"]
    touched = masks[name]["All touched"]
    training_rows.append({
        "Shape": name,
        "Training (m²)": training.sum(),
        "Training vs pixel center IoU": (training & center).sum() / (training | center).sum(),
        "Training vs all touched IoU": (training & touched).sum() / (training | touched).sum(),
    })

training_results = pd.DataFrame(training_rows).set_index("Shape")
training_results.round(3)

# %%
training_colors = ["white", "#377eb8", "#ff7f00", "#984ea3", "#4daf4a"]
figure, axes = plt.subplots(1, 6, figsize=(24, 4), layout="constrained")
for axis, (name, polygon) in zip(axes, polygons.items()):
    minimum_x, minimum_y, maximum_x, maximum_y = polygon.bounds
    # Keep the original colors; green adds training pixels outside the center mask.
    overlay = masks[name]["Pixel center"].astype(int) + 2 * masks[name]["All touched"]
    overlay[training_masks[name] & ~masks[name]["Pixel center"]] = 4
    axis.imshow(
        overlay, extent=(-16, 16, -16, 16), origin="upper",
        cmap=ListedColormap(training_colors), vmin=0, vmax=4, interpolation="nearest",
    )
    axis.plot(*polygon.exterior.xy, color="black", linewidth=1.5)
    axis.set_xticks(np.arange(-16, 17), minor=True)
    axis.set_yticks(np.arange(-16, 17), minor=True)
    axis.grid(which="both", color="gray", alpha=0.4)
    axis.set_xlim(np.floor(minimum_x) - 1, np.ceil(maximum_x) + 1)
    axis.set_ylim(np.floor(minimum_y) - 1, np.ceil(maximum_y) + 1)
    axis.set_aspect("equal")
    axis.text(
        center_x, center_y, f"{training_results.loc[name, 'Training vs all touched IoU']:.3f}",
        color="white", ha="center", va="center", fontsize=22, weight="bold",
    )
    axis.set_yticklabels([])
    axis.set_xticklabels([])
    #axis.set_xlabel("metres")
    #axis.set_ylabel("metres")
plt.show()
