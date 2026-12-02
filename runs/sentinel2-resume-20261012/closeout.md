# Job 13540079 closeout

Baobab TIMEOUT at 2026-10-13 12:10:18 Europe/Paris after12h00m12s,
the requested12h ceiling. Batch exit0:15 from scheduler termination; no training
exception. FourRTX4090 on gpu049,16CPU64GiB. Submitted once; user-authorized
GPU alternatives applied to the existing pending job. Queue wait39m27s.

Latest complete restart checkpoint step145000, saved12:01:16,161762363bytes:
`$HOME/runs/sentinel2-l2a-16-hrnet-w18-1m/20261012T150745739217Z/last_checkpoint.pt`.
100000 new saved updates since45000. Up to9min02s of subsequent unsaved work
lost on timeout. Checkpoint ZIP integrity checked; history is finite throughout.
Full optimizer/scaler state was restored at startup and saved at every boundary.
Scientific settings unchanged. Goal500000 remains incomplete.

Best fixed aligned validationIoU0.402868 at140000, versus0.384574 at resume.
Final145000 fixedIoU0.398494, trainloss0.553853, validationloss0.776194.
Latest throughput156.24records/s, approximately35m27s per5000 including
validation/write. Continuation to500000 requires roughly42h more at this pace,
subject to variability and future queue waits.

TotalCPU55h43m41s,16allocated CPUs, CPUefficiency29.0%; peakRSS63707552KiB
(60.76GiB). AllocatedGPU-hours48.0133; billingTRES-hours816.2267 calculated
from billing68 times elapsed (not an account-level sreport total).
Telemetry721samples/GPU spanning12h, meanSMutil97.69–97.89%,median/p95100%,
active>10%99.31–99.45%; peakmemory18200MiB/24564MiB each.
Full perGPU summary in gpu-summary.json; sampled utilization includes waits
inside collective CUDA kernels and does not alone measure useful throughput.

Final run2013754617bytes (~1.88GiB), initial817MiB rounded; growth~1.08GiB.
Homefilesystemfree4.4TiB vs4.6TiBinitial; scratch161TiB vs144TiBinitial,
shared-filesystem changes cannot be attributed to this job. Userquota unavailable.
No checkpoint/cache/source/log deletion. Node-local prepared Arrow cache is
disposable; post-job local-scratch cleanup/reclaimed bytes not verified.
Retained checkpoints, worker, telemetry, history, immutable runtime and logs.
Remote task-created one-run launcher archived to operational archive/resume.sbatch;
no reusable repository launcher changed. Defaults not tuned from timeout.

No replacement submitted. Exact restart command (requires user authorization):

```bash
ssh baobab 'state="$HOME/ssd_rs-state/sentinel2-resume-20261012"; sbatch --parsable --constraint="nvidia_a100-pcie-40gb|nvidia_rtx_pro_4500_blackwell|nvidia_geforce_rtx_4090" --output="$state/slurm-%j.out" "$state/archive/resume.sbatch"'
```

Rediscover idle capacity/policy before using it and create a new job-specific
monitor. Existing heartbeat paused after terminal closeout.
