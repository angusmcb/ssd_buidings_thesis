#!/usr/bin/env bash
# UNCALIBRATED newest-first CS screening + missing exact spectral observations.
# Stop per cell after4 usable captures; older QA only on spectral rejection.
# Exact10m threshold in20km batches: two pilots6.01/2.55s,3200bytes each.
# Sample24cases selected identical4 with127/756 QA checks (83%fewer);
# this is not a national ETA. Reuse cancelled13972934's completed QA grids.
# 4CPU/16GiB,8QA/32spectralIOworkers90QPS,96h HARD CEILING, no GPU.
# Interleave planning/downloads one tile at a time; no inference/publication.
# On EE allocation errors, retry once then split the affected native-QA rectangle.
#SBATCH --job-name=cs060-download
#SBATCH --partition=public-cpu
#SBATCH --account=giulani
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --time=4-00:00:00
#SBATCH --output=%x-%j.out
set -euo pipefail
scratch_real=$(readlink -f "$HOME/scratch")
manifest="$HOME/containers/ssd-rs-latest.manifest.json"
image_name="ssd-rs-b85827432823.sif"
image="$HOME/containers/$image_name"
run_dir="$HOME/runs/sentinel2-cloud-score-downloads/$SLURM_JOB_ID"
local_root="/scratch/$USER/$SLURM_JOB_ID/cs060-downloads"
mkdir -p "$run_dir" "$local_root"
cp "${SLURM_SUBMIT_DIR:?}/download.ipynb" "$run_dir/source.ipynb"
cp "${SLURM_SUBMIT_DIR:?}/pilot.json" "$run_dir/pilot-reference.json"
cp "$manifest" "$run_dir/runtime.json"
cp "${BASH_SOURCE[0]}" "$run_dir/launcher.sbatch"
sha256sum "$run_dir/source.ipynb" "$image" > "$run_dir/source-runtime.sha256"
printf '42a2572015fcb560e83b4bf40e2d976e10af02b35c1124ba4602d1f4743fefda  %s\n' "$image" | sha256sum --check
export APPTAINERENV_SSD_RS_DOWNLOAD_REPORT="$run_dir"
export APPTAINERENV_SSD_RS_DOWNLOAD_LOCAL="$local_root"
export APPTAINERENV_GOOGLE_APPLICATION_CREDENTIALS="$HOME/google-auth.json"
export APPTAINERENV_OMP_NUM_THREADS=1
export APPTAINERENV_OPENBLAS_NUM_THREADS=1
export APPTAINERENV_MPLCONFIGDIR="$local_root/matplotlib"
export APPTAINERENV_PYTHONUNBUFFERED=1
printf 'job=%s image=%s report=%s\n' "$SLURM_JOB_ID" "$image" "$run_dir"
cat "$run_dir/source-runtime.sha256"
df -h /scratch "$scratch_real" "$HOME"
cd "$run_dir"
apptainer exec --bind "$scratch_real" --bind /scratch "$image" \
 python -m nbconvert --to notebook --execute --ExecutePreprocessor.timeout=-1 \
 --output executed.ipynb --output-dir "$run_dir" "$run_dir/source.ipynb" 2>&1 | tee "$run_dir/build.log"
test -s "$run_dir/summary.json"
du -sh "$local_root" "$run_dir" "$scratch_real/ssd_rs/cache/sentinel2-window-native-v1"
# Success means all complete final stacks are verified; no recovery copy remains.
[[ "$local_root" == "/scratch/$USER/$SLURM_JOB_ID/cs060-downloads" ]]
rm -rf -- "$local_root"
printf 'COMPLETED report=%s\n' "$run_dir/summary.json"
