#!/usr/bin/env bash
# Standalone notebook: separate SCL7 cache and exact selection comparison only.
# Measured 2026-10-27, job13903474: 31,311 acquisitions,106 tiles,2016/2019/2026.
# Full run18h12m21s, peak RSS4.42GiB,4CPUs,CPU efficiency6.85%; no GPU.
# Retain24h ceiling for network/metadata variance and8GiB for reader memory headroom.
# Four concurrent I/O readers; no lower-concurrency throughput measurement yet.
# Per-capture resumable checkpoints; no spectral imagery downloads/inference.
#SBATCH --job-name=quality-scl7
#SBATCH --partition=public-cpu
#SBATCH --account=giulani
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=8G
#SBATCH --time=1-00:00:00
#SBATCH --output=%x-%j.out
set -euo pipefail
scratch_real=$(readlink -f "$HOME/scratch")
manifest="$HOME/containers/ssd-rs-latest.manifest.json"
image_name=$(python3 -c 'import json,sys; print(json.load(open(sys.argv[1]))["immutable_image"])' "$manifest")
image="$HOME/containers/$image_name"
run_dir="$HOME/runs/quality-scl7-rebuild/$SLURM_JOB_ID"
local_root="/scratch/$USER/$SLURM_JOB_ID/quality-scl7"
notebook="${SLURM_SUBMIT_DIR:?}/rebuild.ipynb"
mkdir -p "$run_dir" "$local_root"
cp "$notebook" "$run_dir/source.ipynb"
cp "$manifest" "$run_dir/runtime.json"
cp "${BASH_SOURCE[0]}" "$run_dir/launcher.sbatch"
sha256sum "$run_dir/source.ipynb" "$image" > "$run_dir/source-runtime.sha256"
export APPTAINERENV_SSD_RS_QUALITY_SOURCE="$scratch_real/ssd_rs/cache/sentinel2-quality-masks/mpc-l2a-v1/latest"
export APPTAINERENV_SSD_RS_QUALITY_OUTPUT="$scratch_real/ssd_rs/cache/sentinel2-quality-masks/mpc-l2a-v2-scl7-2016-2019-2026"
export APPTAINERENV_SSD_RS_QUALITY_REPORT="$run_dir"
export APPTAINERENV_SSD_RS_QUALITY_LOCAL="$local_root"
export APPTAINERENV_SLURM_CPUS_PER_TASK="$SLURM_CPUS_PER_TASK"
export APPTAINERENV_OMP_NUM_THREADS=1
export APPTAINERENV_OPENBLAS_NUM_THREADS=1
export APPTAINERENV_MPLCONFIGDIR="$local_root/matplotlib"
export APPTAINERENV_PYTHONUNBUFFERED=1
printf 'job=%s image=%s\n' "$SLURM_JOB_ID" "$image"
cat "$run_dir/source-runtime.sha256"
df -h /scratch "$scratch_real" "$HOME"
cd "$run_dir"
apptainer exec --bind "$scratch_real" --bind /scratch "$image" \
 python -m nbconvert --to notebook --execute --ExecutePreprocessor.timeout=-1 \
 --output executed.ipynb --output-dir "$run_dir" "$run_dir/source.ipynb" 2>&1 | tee "$run_dir/build.log"
test -s "$run_dir/summary.json"
du -sh "$local_root" "$run_dir" "$scratch_real/ssd_rs/cache/sentinel2-quality-masks/mpc-l2a-v2-scl7-2016-2019-2026"
# Staged old cache and downloaded temporary COGs are reproducible local copies.
[[ "$local_root" == "/scratch/$USER/$SLURM_JOB_ID/quality-scl7" ]]
rm -rf -- "$local_root"
printf 'COMPLETED report=%s\n' "$run_dir/summary.json"
