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
# # Temporal-stack age: 2016, 2019 and 2026
#
# Run the cells below in Jupyter. Only Matplotlib is required; the measured
# statistics are included here, so there are no downloads or external data files.
#
# Age is the number of calendar days between 30 June of the target year and the
# **oldest capture in each complete four-image stack**. Each 1 km selection cell
# gets one observation, across all 106 published MGRS tiles. Incomplete stacks
# are excluded. Boxes span Q1–Q3; middle lines mark medians; whiskers end at the
# **5th and 95th percentiles**, rather than the minimum and maximum or 1.5 IQR.
#
# Source: the published `angusmcb/buildings/building_presence_stac` selection
# tables, analysed in `reports/building-presence-stack-age-20261104/analyse.py`.
# The analysis and full statistics are retained in that report directory.

# %%
import matplotlib.pyplot as plt
from pathlib import Path

# %%
# Measured ages in days. Edit these values to plot another experiment.
statistics = [
    dict(label="2016-06-30", whislo=58, q1=82, med=108, q3=145, whishi=191),
    dict(label="2019-06-30", whislo=40, q1=55, med=68, q3=87, whishi=112),
    dict(label="2026-06-30", whislo=13, q1=22, med=35, q3=52, whishi=80),
]
colours = ["#918E82", "#918E82", "#918E82"]

# %%
fig, ax = plt.subplots(figsize=(10, 5.2), layout="constrained")
artists = ax.bxp(
    statistics,
    showfliers=False,
    patch_artist=True,
    widths=0.4,
    boxprops=dict(linewidth=1.5),
    medianprops=dict(color="#141714", linewidth=2),
    whiskerprops=dict(color="#585b57", linewidth=1.5),
    capprops=dict(color="#585b57", linewidth=1.5),
)
for box, colour in zip(artists["boxes"], colours):
    box.set_facecolor(colour)
    box.set_alpha(0.75)

for position, values in enumerate(statistics, start=1):
    for key, offset in [("whislo", -3), ("whishi", 3)]:
        ax.annotate(
            f"{values[key]:.0f}",
            (position, values[key]),
            xytext=(0, offset),
            textcoords="offset points",
            ha="center",
            va="top" if offset < 0 else "bottom",
            fontsize=10,
            color="#454843",
        )
    ax.annotate(
        f"{values['med']:.0f}",
        (position + 0.23, values["med"]),
        ha="left", va="center", fontsize=10,
    )

ax.set_ylim(0, max(values["whishi"] for values in statistics) * 1.12)
ax.set_ylabel("Age of oldest capture before nominal date (days)")
ax.set_xlabel("Nominal date")
#ax.set_title("Temporal-stack age: 2016, 2019 and 2026", loc="left", fontweight="bold", pad=16)
ax.set_axisbelow(True)
ax.yaxis.grid(True, color="#e3e5e2", linewidth=0.8)
ax.spines[["top", "right"]].set_visible(False)
# fig.text(
#     0.02, -0.10,
#     "Boxes: 25th–75th percentiles · Whiskers: 5th–95th percentiles\n"
#     "Complete four-capture stacks; one observation per 1 km selection cell.",
#     fontsize=9, color="#555951",
# )
plt.show()

# %% [markdown]
# Optional: run the next cell to export the figure. Change the output directory
# to choose where the files are saved, relative to the notebook's working directory.

# %%
output_directory = Path("stack-age-figures")
output_directory.mkdir(exist_ok=True)
for extension in ["png", "svg", "pdf"]:
    fig.savefig(
        output_directory / f"stack-age-boxplot.{extension}",
        dpi=200, bbox_inches="tight", facecolor="white",
    )
print(output_directory.resolve())
