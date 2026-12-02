#!/usr/bin/env bash
# UNCALIBRATED national class7 update:1,295,281 candidate misses/~259GiB newcache.
# 4CPU/16GiB,32I/O threads,90QPS; no GPU. Expected tens of hours, uncertain.
# 96h is a hard ceiling within public-cpu's4d maximum, not an ETA.
# One tile local at a time; coverage fallback can change candidate selections.
#SBATCH --job-name=scl7-download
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
image_name=$(python3 -c 'import json,sys; print(json.load(open(sys.argv[1]))["immutable_image"])' "$manifest")
image="$HOME/containers/$image_name"
run_dir="$HOME/runs/sentinel2-scl7-downloads/$SLURM_JOB_ID"
local_root="/scratch/$USER/$SLURM_JOB_ID/scl7-downloads"
mkdir -p "$run_dir" "$local_root"
cp "${SLURM_SUBMIT_DIR:?}/download.ipynb" "$run_dir/source.ipynb"
cp "$manifest" "$run_dir/runtime.json"
cp "${BASH_SOURCE[0]}" "$run_dir/launcher.sbatch"
sha256sum "$run_dir/source.ipynb" "$image" > "$run_dir/source-runtime.sha256"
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
[[ "$local_root" == "/scratch/$USER/$SLURM_JOB_ID/scl7-downloads" ]]
rm -rf -- "$local_root"
printf 'COMPLETED report=%s\n' "$run_dir/summary.json"
