#!/usr/bin/env bash
# Build the portable history PBF used by the HOT/Esri rebuild notebook.
# Usage: sbatch sbatch/build_compact_hot_history.sbatch COVERAGE.geojson OUTPUT_DIR
#SBATCH --job-name=ssd-rs-compact-osm
#SBATCH --partition=public-short-cpu
#SBATCH --cpus-per-task=2
#SBATCH --mem=16G
#SBATCH --time=01:00:00
#SBATCH --output=%x-%j.out

set -euo pipefail

if [[ $# -ne 2 ]]; then
  echo "usage: $0 COVERAGE.geojson OUTPUT_DIR" >&2
  exit 2
fi

coverage="$1"
output_dir="$2"
source_pbf="${SSD_RS_AFRICA_BUILDING_HISTORY:-/srv/beegfs/scratch/users/m/mcbride5/openstreetmap/derived/africa-buildings-history.osh.pbf}"
source_manifest="${SSD_RS_AFRICA_BUILDING_HISTORY_MANIFEST:-${source_pbf}.manifest.json}"
history_valid_through="${SSD_RS_OSM_HISTORY_VALID_THROUGH:-2026-08-03T00:00:02Z}"
image="$HOME/containers/ssd-rs-latest.sif"
code_dir="${SSD_RS_CODE_DIR:-$HOME/ssd-rs-osm-history}"
scratch_real="$(readlink -f "$HOME/scratch")"
job_work="/scratch/${USER}/ssd-rs-compact-osm-${SLURM_JOB_ID}"
mkdir -p "$job_work" "$output_dir"
trap 'find "$job_work" -mindepth 1 -delete; rmdir "$job_work"' EXIT

echo "== Compact configured-project OSM history: job $SLURM_JOB_ID on $(hostname) =="
stat -c 'source_bytes=%s source=%n' "$source_pbf"
cp "$source_pbf" "$job_work/africa-buildings-history.osh.pbf"
cp "$source_manifest" "$job_work/source.manifest.json"
cp "$coverage" "$job_work/history_coverage.geojson"

apptainer exec --bind "$scratch_real" --bind "$job_work" \
  --bind "$code_dir:/workspace/ssd_rs" \
  --env PYTHONPATH=/workspace/ssd_rs/src "$image" \
  python /workspace/ssd_rs/scripts/build_compact_osm_history.py \
    --source "$job_work/africa-buildings-history.osh.pbf" \
    --source-manifest "$job_work/source.manifest.json" \
    --coverage "$job_work/history_coverage.geojson" \
    --output "$output_dir/regional-building-history.osh.pbf" \
    --history-valid-through "$history_valid_through"

cp "$coverage" "$output_dir/history_coverage.geojson"
echo "published compact history under $output_dir"
