#!/usr/bin/env bash
# Cached full ESRI build: 2026-10-12 job 13503201, 8h56m, peak RSS 60.8 GiB.
# Eight CPUs: 18.2% CPU efficiency, with measured I/O overlap benefit; no GPU.
# 80 GiB gives 31.6% headroom over observed RSS. Shared frames permit reruns.
# Four days remains the ceiling: cold Earth Engine/network time is uncalibrated.
# Submit with argument "smoke" for two latest-date records, without publication.
#SBATCH --job-name=student-dataset
#SBATCH --partition=public-cpu
#SBATCH --cpus-per-task=8
#SBATCH --mem=80G
#SBATCH --time=4-00:00:00
#SBATCH --output=%x-%j.out

set -euo pipefail
repo_dir=$(git -C "${SLURM_SUBMIT_DIR:?submit from the repository}" rev-parse --show-toplevel)
image=$(readlink -f "$HOME/containers/ssd-rs-latest.sif")
scratch_real=$(readlink -f "$HOME/scratch")
export SSD_RS_CACHE_DIR="${SSD_RS_CACHE_DIR:-$HOME/scratch/ssd_rs/cache}"
export APPTAINERENV_HF_HOME="$HOME/scratch/ssd_rs/cache/huggingface"
export APPTAINERENV_TMPDIR="/scratch/$USER/$SLURM_JOB_ID"
export GOOGLE_APPLICATION_CREDENTIALS="$HOME/google-auth.json"
export APPTAINERENV_GOOGLE_APPLICATION_CREDENTIALS="$GOOGLE_APPLICATION_CREDENTIALS"
export PYTHONUNBUFFERED=1
mkdir -p "$SSD_RS_CACHE_DIR" "$APPTAINERENV_TMPDIR"
echo "job=$SLURM_JOB_ID commit=$(git -C "$repo_dir" rev-parse HEAD) image=$image"
cat "$HOME/containers/ssd-rs-latest.manifest.json"
df -h "$scratch_real"
cd "$repo_dir"
if [[ "${1:-}" == smoke ]]; then
  apptainer exec --bind "$scratch_real" --bind /scratch --bind "$repo_dir" "$image" python -u - <<'PY'
import json
import old_imagery
import morecantile
from pathlib import Path
from shapely.geometry import MultiPoint
import sqlite3
with open("notebooks/build_student_dataset.ipynb") as stream:
    notebook = json.load(stream)
namespace = {"__name__": "__main__"}
for index, cell in enumerate(notebook["cells"]):
    if cell["cell_type"] != "code" or index >= 23:
        continue
    if index == 14:
        namespace["records"] = namespace["records"].sort_values("capture_date").tail(2).copy()
    print(f"Executing smoke cell {index}", flush=True)
    exec(compile("".join(cell["source"]), f"student-smoke-cell-{index}", "exec"), namespace)
    if index == 3:
        namespace["UPLOAD_TO_HF"] = False
records = namespace["records"]
assert len(records) == 2, f"Expected two complete records; found {len(records)}"
for row in records.itertuples(index=False):
    example, *_ = namespace["encode_record"](row)
    assert example is not None, "Smoke sample has NoData labels"
    stack = namespace["imagecodecs"].zstd_decode(example["sentinel2_frames"])
    assert len(stack) == 16 * 12 * 50 * 50 * 2
    print(f"Verified {row.record_id}: complete Sentinel stack and aligned label", flush=True)
# Two native Esri tiles are at most a few hundred KiB; exercise the same writer
# and persistent response cache without publishing any smoke output.
tile_matrix = morecantile.tms.get("WebMercatorQuad")
area = namespace["area_layers"][0].to_crs(4326).geometry.iloc[0]
tile = tile_matrix.tile(area.centroid.x, area.centroid.y, 17)
points = []
for column in (tile.x, tile.x + 1):
    bounds = tile_matrix.bounds(column, tile.y, 17)
    points.append(((bounds.left + bounds.right) / 2, (bounds.bottom + bounds.top) / 2))
output = namespace["CACHE_ROOT"] / f"student-esri-smoke-{namespace['os'].environ['SLURM_JOB_ID']}.gpkg"
old_imagery.download_geopackage(
    MultiPoint(points), 17, output=output, provider="esri",
    esri_wayback_release_id="WB_2026_R05", table_name="esri_wayback",
    cache_dir=namespace["CACHE_ROOT"] / "old-imagery", max_tiles=2,
    include_metadata=False, build_overviews=False, mode="replace",
)
with sqlite3.connect(output) as connection:
    assert connection.execute("PRAGMA quick_check").fetchone() == ("ok",)
    assert connection.execute("SELECT COUNT(*) FROM esri_wayback").fetchone()[0] == 2
output.unlink()
print("ESRI_SMOKE_OK", flush=True)
print("STUDENT_SMOKE_OK", flush=True)
PY
else
  apptainer exec --bind "$scratch_real" --bind /scratch --bind "$repo_dir" "$image" \
    python -u notebooks/build_student_dataset.py
  echo "completed_student_dataset_build"
fi
