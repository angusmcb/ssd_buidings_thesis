#!/usr/bin/env bash
# Four workers on distinct nodes: disjoint tile ownership and separate reports.
# Per worker:4CPU16GiB; QA3,EE8,MPC16; paced22.5QPS each (90combined).
# Maximum EE pixel-call concurrency4*(8-1+3)=40; no quota changes.
# Historical experiment launcher; do not reuse unchanged for a new run.
# 2026-10-31:13986040 + worker0 replacement13988099 finished verified.
# Parent25h48m, CPU efficiency4.56%; replacement20h00m,4.21%.
# Slurm peak15.20GiB includes file cache; observed process RSS~4.6-4.9GB.
# MPC16 stalled one worker; single-reader replacement completed. Retain this
# recipe for provenance; test reader concurrency before a future materialization.
# 96h HARD CEILING, not ETA; no GPU. No blanket resource reduction from this run.
#SBATCH --job-name=cs060-parallel
#SBATCH --partition=public-cpu
#SBATCH --account=giulani
#SBATCH --nodes=4
#SBATCH --ntasks=4
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --time=4-00:00:00
#SBATCH --output=%x-%j.out
set -euo pipefail
scratch_real=$(readlink -f "$HOME/scratch")
image="$HOME/containers/ssd-rs-b85827432823.sif"
source_dir="${SLURM_SUBMIT_DIR:?}"
parallel_root="$HOME/runs/sentinel2-cloud-score-downloads/parallel-$SLURM_JOB_ID"
if [[ "${1:-}" == worker ]]; then
 rank="${SLURM_PROCID:?}"
 run_dir="$parallel_root/worker-$rank"
 local_root="/scratch/$USER/$SLURM_JOB_ID/cs060-worker-$rank"
 mkdir -p "$run_dir" "$local_root"
 cp "$source_dir/download.ipynb" "$run_dir/source.ipynb"
 cp "$HOME/containers/ssd-rs-latest.manifest.json" "$run_dir/runtime.json"
 export APPTAINERENV_SSD_RS_DOWNLOAD_REPORT="$run_dir"
 export APPTAINERENV_SSD_RS_DOWNLOAD_LOCAL="$local_root"
 export APPTAINERENV_SSD_RS_WORKER_RANK="$rank"
 export APPTAINERENV_SSD_RS_PARALLEL_ROOT="$parallel_root"
 export APPTAINERENV_GOOGLE_APPLICATION_CREDENTIALS="$HOME/google-auth.json"
 export APPTAINERENV_OMP_NUM_THREADS=1
 export APPTAINERENV_OPENBLAS_NUM_THREADS=1
 export APPTAINERENV_PYTHONUNBUFFERED=1
 export APPTAINERENV_MPLCONFIGDIR="$local_root/matplotlib"
 cd "$run_dir"
 apptainer exec --bind "$scratch_real" --bind /scratch "$image" \
  python -m nbconvert --to notebook --execute --ExecutePreprocessor.timeout=-1 \
  --output executed.ipynb --output-dir "$run_dir" "$run_dir/source.ipynb" 2>&1 | tee "$run_dir/build.log"
 test -s "$run_dir/summary.json"
 [[ "$local_root" == "/scratch/$USER/$SLURM_JOB_ID/cs060-worker-$rank" ]]
 du -sh "$local_root" "$run_dir"
 rm -rf -- "$local_root"
 exit 0
fi
mkdir -p "$parallel_root"
test -s "$parallel_root/handoff.json"
cp "$source_dir/assignments.json" "$parallel_root/assignments.json"
cp "$source_dir/download.sbatch" "$parallel_root/launcher.sbatch"
printf '42a2572015fcb560e83b4bf40e2d976e10af02b35c1124ba4602d1f4743fefda  %s\n' "$image" | sha256sum --check
sha256sum "$source_dir/download.ipynb" "$source_dir/download.sbatch" "$source_dir/assignments.json" "$source_dir/consolidate.py" > "$parallel_root/source.sha256"
printf 'job=%s nodes=%s report=%s\n' "$SLURM_JOB_ID" "$SLURM_JOB_NODELIST" "$parallel_root"
scontrol show hostnames "$SLURM_JOB_NODELIST" > "$parallel_root/nodes.txt"
# Verify the durable serial prefix while the four remaining-tile workers run.
apptainer exec --bind "$scratch_real" "$image" python "$source_dir/consolidate.py" --verify-primary "$parallel_root" "$source_dir" > "$parallel_root/primary-verification.log" 2>&1 &
verification_pid=$!
set +e
srun --wait=0 --kill-on-bad-exit=0 --ntasks=4 --ntasks-per-node=1 bash "$source_dir/download.sbatch" worker > "$parallel_root/workers.log" 2>&1
worker_status=$?
wait "$verification_pid"
verification_status=$?
set -e
if (( worker_status != 0 || verification_status != 0 )); then
 printf 'Workers status=%s primary verification=%s; retain all checkpoints.\n' "$worker_status" "$verification_status"
 exit 1
fi
apptainer exec --bind "$scratch_real" "$image" python "$source_dir/consolidate.py" --consolidate "$parallel_root" "$source_dir" 2>&1 | tee "$parallel_root/consolidation.log"
test -s "$parallel_root/summary.json"
printf 'COMPLETED %s\n' "$parallel_root/summary.json"
