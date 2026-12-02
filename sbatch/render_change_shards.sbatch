#!/usr/bin/env bash
# Future-run template; resource sizing awaits a representative shard benchmark.
# Supply partition, time, memory and CPUs explicitly after live capacity preflight.
# render PREPARED DURABLE_OUTPUT CODE_ROOT SHARD_COUNT [BLOCK_TILES]
# finish PREPARED DURABLE_OUTPUT CODE_ROOT SHARD_COUNT
# Render array: zero-based SLURM_ARRAY_TASK_ID, one independent SQLite per task.
#SBATCH --job-name=change-shards
#SBATCH --ntasks=1
#SBATCH --output=%x-%A_%a.out
set -euo pipefail
stage=${1:?render or finish}
prepared=$(realpath "${2:?prepared directory}")
durable=$(realpath -m "${3:?durable output directory}")
code_root=$(realpath "${4:?source snapshot root}")
shard_count=${5:?shard count}
block_tiles=${6:-8}
[[ "$stage" == render || "$stage" == finish ]]
[[ "$shard_count" =~ ^[1-9][0-9]*$ ]]
workers=${SLURM_CPUS_PER_TASK:?request CPUs explicitly}
job=${SLURM_JOB_ID:?run through Slurm}
local_root="/scratch/$USER/$job/change-shards"
mkdir -p "$local_root" "$durable"
filesystem=$(stat -f -c %T "$local_root")
case "$filesystem" in beegfs|nfs*|lustre) echo 'Expected node-local /scratch' >&2; exit 1;; esac
mkdir -p "$local_root/code/scripts" "$local_root/prepared" "$local_root/output" "$local_root/tmp"
cp "$code_root/scripts/"{build_stac_change_visualisation,change_archive,change_gti,change_shards}.py "$local_root/code/scripts/"
cp "$prepared/"{inputs,native-results}.json "$local_root/prepared/"
if [[ "$stage" == render ]]; then
    index=${SLURM_ARRAY_TASK_ID:?render requires a zero-based job array}
    [[ "$index" -lt "$shard_count" ]]
    shard=$(printf 'shard-%04d' "$index")
    mkdir -p "$local_root/prepared/native" "$durable/shards/$shard" "$local_root/output/$shard"
    rsync -a "$prepared/native/" "$local_root/prepared/native/"
    rsync -a "$durable/shards/$shard/" "$local_root/output/$shard/"
    backup_source="$local_root/output/$shard/"
    backup_destination="$durable/shards/$shard/"
    arguments=(render --shard-index "$index" --block-tiles "$block_tiles")
else
    mkdir -p "$local_root/shards"
    for ((index=0; index<shard_count; index++)); do
        shard=$(printf 'shard-%04d' "$index")
        test -s "$durable/shards/$shard/change.mbtiles"
        mkdir -p "$local_root/shards/$shard"
        rsync -a "$durable/shards/$shard/change.mbtiles" "$local_root/shards/$shard/"
    done
    if [[ -s "$durable/change.mbtiles" ]]; then
        rsync -a "$durable/change.mbtiles" "$local_root/output/"
    fi
    backup_source="$local_root/output/"
    backup_destination="$durable/"
    arguments=(finish --shards "$local_root/shards")
fi
# Recover committed SQLite batches on normal exit or scheduler TERM; do not delete shared outputs.
backup() {
    result=$?
    trap - EXIT
    rsync -a "$backup_source" "$backup_destination" || result=1
    exit "$result"
}
trap backup EXIT
trap 'exit 143' TERM
scratch_real=$(readlink -f "$HOME/scratch")
manifest="$HOME/containers/ssd-rs-latest.manifest.json"
image_name=$(python3 -c 'import json,sys; print(json.load(open(sys.argv[1]))["immutable_image"])' "$manifest")
image="$HOME/containers/$image_name"
cp "$manifest" "${backup_source}runtime-$job.json"
sha256sum "$local_root/code/scripts/"*.py > "${backup_source}source-$job.sha256"
export APPTAINERENV_PYTHONPATH="$local_root/code"
export APPTAINERENV_TMPDIR="$local_root/tmp"
export APPTAINERENV_SQLITE_TMPDIR="$local_root/tmp"
export APPTAINERENV_MPLCONFIGDIR="$local_root/tmp/matplotlib"
export APPTAINERENV_OMP_NUM_THREADS=1
export APPTAINERENV_OPENBLAS_NUM_THREADS=1
export APPTAINERENV_PYTHONUNBUFFERED=1
cd "$local_root/code"
apptainer exec --bind "$scratch_real" --bind /scratch "$image" \
    python -m scripts.change_shards "${arguments[@]}" --prepared "$local_root/prepared" \
    --output "$local_root/output" --shard-count "$shard_count" --workers "$workers"
