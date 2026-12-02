#!/usr/bin/env bash
# Uncalibrated seven-release build; bulk SQLite files and HTTP cache use BeeGFS.
# Four days is a completion ceiling, not an expected runtime.
#SBATCH --job-name=student-esri-geopackages
#SBATCH --partition=public-cpu
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=4-00:00:00
#SBATCH --output=%x-%j.out

set -euo pipefail
repo_dir=$(git -C "${SLURM_SUBMIT_DIR:?submit from the repository}" rev-parse --show-toplevel)
image=$(readlink -f "$HOME/containers/ssd-rs-latest.sif")
scratch_real=$(readlink -f "$HOME/scratch")
export SSD_RS_DATA_DIR="${SSD_RS_DATA_DIR:-$HOME/scratch/ssd_rs/data}"
export SSD_RS_CACHE_DIR="${SSD_RS_CACHE_DIR:-$HOME/scratch/ssd_rs/cache}"
export APPTAINERENV_HF_HOME="$HOME/scratch/ssd_rs/cache/huggingface"
export APPTAINERENV_TMPDIR="/scratch/$USER/$SLURM_JOB_ID"
export PYTHONUNBUFFERED=1
mkdir -p "$SSD_RS_DATA_DIR" "$SSD_RS_CACHE_DIR" "$APPTAINERENV_TMPDIR"
echo "job=$SLURM_JOB_ID commit=$(git -C "$repo_dir" rev-parse HEAD) image=$image"
cat "$HOME/containers/ssd-rs-latest.manifest.json"
df -h "$scratch_real"
cd "$repo_dir"
apptainer exec --bind "$scratch_real" --bind /scratch --bind "$repo_dir" "$image" \
  python -u notebooks/download_student_esri_geopackages.py
