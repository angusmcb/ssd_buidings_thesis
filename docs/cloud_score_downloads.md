# Native Cloud Score+ selections and extra imagery downloads

The user authorized native 10 m `cs >= 0.60` selections and missing imagery
additions on 29 October 2026, then explicitly requested replacing exhaustive
screening with the proposed non-exhaustive approach. Job13973252 failed during QA screening. The corrected implementation is now
user-approved and submitted as **13973604**, with standing recovery authorization.
No inference or public publication is part of this operation.

## Selection and screening

The frozen inventory contains 31,311 acquisitions across 106 MGRS tiles, for
365-day windows ending exclusively on 2016/2019/2026 June30. Retain the independent
MPC SCL3/8/9/10 gate and permit class7. Quantize Cloud Score+ to0..10000, compare
with6000, require all10,000 native10m pixels in a1km core to have QA, and require
rounded bad percentage<=1 independently for each gate. Do not union the masks.
Native thresholding precedes EE reduction with `bestEffort=False`; no80moverview
approximation. Match satellite/product sensing time/orbit/tile, then exact L1C
CS index; EE system timestamps are not a reliable sensing-time join.

Screen newest-first only for cells still needing four usable physical
acquisitions. Skip old-SCL failures and known coverage rejections; stop percell
after four accepted captures. Native QA is requested in20km blocks with eight
workers. Partial per-capture checkpoints include explicit `checked` masks;
unchecked cells are neither clear nor cloudy. QA metadata reports `not_needed`,
`partially_checked`, `fully_checked`, and `missing_qa` separately. The inventory
must remain complete, but exhaustive QA evaluation is deliberately unnecessary.

Coverage fallback primes older QA for the affected cell before selecting a
replacement. It can search the entire frozen365day pool; a short stack therefore
means genuine candidate exhaustion. Removing a rejected processing version
re-matches the available physical acquisition and checks its QA before selection.

Plan all three dates for one tile, then stage that tile's SQLite database once
and download only missing exact window/product keys. Commit16windows plus plans
and rejection history; validate native10/20/60m pixels, harmonized DN, fullcore
validity and bounded160mhalo, then quick-check and atomically publish. Existing
pixel rows remain intact. Preserve the52,545 rejection rows from13930543 and all
original retained rejection logs. The launcher removes node staging only after
successful final verification.

## Validation and timing evidence

The actual eight-site comparison produces identical newest-four selections in
all24site/date cases with127checks rather than756(83%fewer). Tests also cover
eight older-capture refills, the actual spectral coverage-error fallback entry
point, retained rejection selection, explicit shorts, cache resume, and immediate
QA-error logging before worker cleanup. Native readers are unchanged except the
older-QA priming call. These checks use saved real QA; they make no network reads.

Two live20km QA-only tests returned3200bytes each and took6.01s and2.55s. Their
known1km counts exactly match the stored native10m references: Gambella10,000bad/
10,000valid; Sudd2025-10-08:4,846bad/10,000valid. The known GambellaJune14cloud must
remain excluded. These are correctness and small-request timing tests, not a
national runtime prediction or a cloud-accuracy ground-truth dataset.

The former18–29h exhaustive-screening estimate no longer applies. Measure actual
replacement-job tile progress before offering a national finish estimate. EE
warns of restricted noncommercial mode, although the tests worked; no quota or
permission setting has been changed.

## Deployment and operation — job13973252

Standalone paired notebook: `notebooks/download_sentinel2_cloud_score_updates.py`
and `.ipynb`; launcher: `sbatch/download_sentinel2_cloud_score_updates.sbatch`.
No project imports. Source edits remain on the workstation, with an immutable
private HPC deployment outside the checkout and no GitHub push.

- Deployment `~/runs/sentinel2-cloud-score-downloads/source-c832aaf92274`.
- Notebook SHA256 `c832aaf92274199792da0806894b42d8bcb389c4d3b392c597e5efe8d8bc1608`.
- Launcher SHA256 `6986907ee09c709bef65f02dbd7a5d11b31ed7f271651fdf32815948d9f3a2a8`.
- Pinned runtime `ssd-rs-b85827432823.sif`, SHA256
  `42a2572015fcb560e83b4bf40e2d976e10af02b35c1124ba4602d1f4743fefda`.
- Public-cpu/giulani:4CPUs,16GiB,noGPU,96h **hard ceiling**;32spectralIO workers
  and shared90QPS pacing. Requests and timing remain nationally uncalibrated.
- Run `~/runs/sentinel2-cloud-score-downloads/13973252`, scheduler log
  `source-c832aaf92274/cs060-download-13973252.out`.
- New partial QA cache:
  `~/scratch/ssd_rs/cache/sentinel2-quality-masks/mpc-l2a-v4-cs060-demand-2016-2019-2026`.
  Reuse previous full QA checkpoints from `mpc-l2a-v3-cs060-2016-2019-2026`
  only when the saved physical QA asset identity matches. Preserve both caches.
- Canonical pixel cache `~/scratch/ssd_rs/cache/sentinel2-window-native-v1` starts
  at2,919,595,749,588bytes. Budgets:1TiBpixel additions,4GiBQA,80GiBnode and1GiB
  backed-up records. Home1.6TiB/scratch140TiBfree; user quotas unavailable.
- Failure closeout completed; the monitor is stopped pending resubmission approval.
  Unrelated Jupyter13753228/cpu203 remains untouched.

Outputs include318plans, selection comparisons, cumulative cross-date unique
candidate misses for completed tiles, per-capture checked/status records, pilot
records, download progress, coverage rejections/failures and executed notebook.
Final verification requires318readiness rows with zero pending complete windows,
four distinct exact cached keys and physical acquisitions for each complete
stack, all selected captures QA-tested under the unchanged gates, explicit
per-date ready/short totals, and complete inventory interpretation records.
Untested candidates must not be relabelled as missing QA or counted as cloud.
Then collect accounting/storage/backups, retain compact local evidence, tune
only from representative success, and remove the monitor. Future inference must
use the final coverage-validated plans after verification.

Local evidence: `reports/sentinel2-cloud-score-downloads/13973252`.

## Cancelled exhaustive predecessor13972934

Cancelled at the user's replacement request after20m47s. Preserved117completed
QA checkpoints(294,245bytes including cache directory metadata), the immutable
source and compact run/diagnostic records(~652kB); no spectral observations were
added and the canonical pixel cache stayed unchanged. Slurm recorded48.624CPU
seconds,682,264KiBpeakRSS and2.7711billingTRES-hours, noGPU. Actual inspected
kernel process RSS was453,532KiB. These are cancelled screening measurements,
not representative download-launcher tuning evidence.

A stack-only inspection found the main thread in executor shutdown/join while
queued workers continued. The underlying exception was not recovered before
cancellation. The replacement logs each QA error immediately and cancels queued
block work before cleanup. Process-local inspection was rejected by automatic
approval review because locals could contain credentials; it was not retried or
bypassed. Stack traces and ordinary logs were used instead. The temporary
profiler was removed. After cancellation, the node rejected access because no
job remained active; no deletion of inaccessible or ambiguous node files was
attempted. When access returned under the replacement allocation, the old staging
folder was no longer present. Durable QA checkpoints remain available and the
replacement confirmed reuse of all117. Its known-cloud pilot passed and QA
progress continued through newer-to-older2019 acquisitions without the former
stalled progress counter.

Local predecessor records: `reports/sentinel2-cloud-score-downloads/13972934`.


## QA allocation failure and tested recovery

Job13973252 failed1:0 after4m24s with `Earth Engine memory capacity exceeded.`
while screening5April2019 on36NWP. It had saved27new partial capture checkpoints
and reused117old full checkpoints. No spectral downloads or cache writes had
started. The canonical pixel cache remains2,919,595,749,588bytes. The new QA cache
is65,936bytes, run~681kB; all useful state retained. Accounting50.362CPU seconds,
689,960KiBpeakRSS,0.5867billingTRES-hours,noGPU. This is an EE API failure, with
Baobab memory well below16GiB; increasing Slurm memory is not the repair.

The workstation correction retries one EE allocation failure. A repeated failure
recursively bisects only that rectangle along its longer side, retaining the
same native10m threshold and exact1km cell boundaries. Results are concatenated
back into their original positions. It stops splitting at1km and raises an
explicit error if that smallest request cannot complete. Unrelated errors still
propagate; no failed request is called clear, cloudy, or missing QA. Error logs
now identify the block row/column as well as acquisition.

Deterministic tests forced failures above5km and proved exact rectangular
reassembly, one-off retry recovery, unrelated-error propagation and explicit
persistent1km failure. All24sample selections and older-coverage refill tests
still pass. A live20km probe on the same failed acquisition completed in2.13s;
a1km native reference took0.43s and matched exactly(0bad/10,000valid). This probe
did not reproduce the server error; subdivision is validated by forced-error
tests, not claimed as a live reproduction of the specific failed block.

Ready snapshot `source-f4b087779b4c`, notebook SHA256
`f4b087779b4c3fb484308397aa3cbf3bee4ab89d49917f4a333899c0f1fcba04`.
It will resume saved QA rather than repeat completed screening. No new job has
been submitted. Evidence: `failure-closeout.json`, `memory-recovery-pilot.json`,
`memory-recovery-verification.json`, and `recovery-ready.json` in the local run
report folder. HPC source snapshots remain immutable; fixes are workstation-only.

## Standing recovery authorization

The user explicitly approved resubmission and stated: "you have permission for
all this conversation." Treat this as standing approval for diagnosis, fixes,
recovery and resubmission within the current QA/selection/missing-download task.
Do not repeatedly ask for permission for those steps. Preserve the scientific
policy, native pixels, existing caches and checkpoints. This does not start
inference/publication or authorize changing EE quota/permissions. Continue making
source changes on the workstation and deploying immutable snapshots.


## Approved recovery — job13973604

The user approved resubmission with standing permission for this conversation.
Job13973604 uses snapshot `source-f4b087779b4c` and the tested retry/recursive-split
correction. It resumes existing v4partial and v3full QA checkpoints, preserving
the scientific rule and imagery cache. Same public-cpu/giulani4CPU16GiB request,
96h hard ceiling, noGPU; livepublic-cpu had14idle nodes and storage unchanged.
Notebook SHA256 `f4b087779b4c3fb484308397aa3cbf3bee4ab89d49917f4a333899c0f1fcba04`;
launcher SHA256 `806a6661e74740f48a4913877b69dabdd8f187dcb2b977091c9e70a067c424ef`.
The monitor `monitor-native-cloud-score-downloads` was recreated for13973604,
with standing recovery permission recorded; further routine recovery within
this task does not need repeated approval. Diagnose and test before resubmitting,
keep source edits workstation-only, preserve expensive state, and report material
risks rather than blindly retrying persistent external failures. No inference,
publication, quota/permission change, or public artifact modification is started.
Current run `~/runs/sentinel2-cloud-score-downloads/13973604`; scheduler log
`source-f4b087779b4c/cs060-download-13973604.out`. Local evidence in
`reports/sentinel2-cloud-score-downloads/13973604`.

Startup verified:13973604 is RUNNING oncpu197, reused144capture checkpoints,
completed the previously failing5April2019acquisition, and advanced to older
March2019candidates. This confirms progress past the failure, not national
completion or a calibrated finish estimate.

## Independent verification of the first published tiles

A separate read-only check of plans, QA arrays and SQLite covering keys passed
for36NWP and36PTQ, with zero pending complete windows and no imagery payload
reads/cache writes. Every selected capture passed fullnativeQAcoverage,CS060,
independentoldSCLgates, and distinctphysicalacquisition checks. The known
GambellaJune14cloud remains excluded from the new2019plan.

CentralSudd36PTQ: ready2016=10000/10000,2019=10000/10000,2026=9998/10000(two
shortstacks). Class7baseline readiness was7475,8686,6115 respectively. Thus
2026readiness rose61.15%to99.98% under the new policy and actual cache coverage.
This describes one verified tile, not all of the Sudd or national completion.
No inference/publication has run. JSON evidence and policy comparison CSV are
in the local13973604/cache-verification folder and backed HPCrun.


## Four-node handoff — job13978293 (29 October 2026)

The user requested faster execution with additional jobs. The tested parallel
notebook `notebooks/download_sentinel2_cloud_score_parallel.py/.ipynb` and
`sbatch/download_sentinel2_cloud_score_parallel.sbatch` split all106MGRStiles
into four disjoint partitions, excluding the serial run's published prefix at
handoff. Four distinct public-cpu nodes each receive4CPU/16GiB;96h is a hard
ceiling, not an ETA. Perworker QA3,EE8,MPC16 and22.5QPS keep the combined
paced budget90QPS and maximum EE pixel-call concurrency40 including fallback.
Date orders are staggered. Shared EE limits still constrain speedup; four
workers do not imply four times the throughput. No quota changes.

Job13978293 was submitted held from immutable
`~/runs/sentinel2-cloud-score-downloads/source-parallel-9850693735ae-r2` with
`sbatch --hold --parsable download.sbatch`. Release requires stopping13973604
at a published tile boundary, no cache writer locks, and a durable handoff
record in `parallel-13978293/handoff.json`. Existing QA checkpoints, repaired
plans and rejections are inherited. Each worker owns separate reports and one
node-local SQLite at a time. The coordinator verifies the completed serial
prefix and merges all318plans/readiness rows and31311inventory status rows.
Final metadata verification checks selected QA, exact cached keys, distinct
physical acquisitions, and zero pending complete windows without payload scans.

Local checks reproduce the same24sample selections with127/756QA checks,
8older-candidate refills, explicit shorts/resume and spectral-coverage fallback.
Native readers, exact CS reduction and tile publication helpers match the serial
source. Partition ownership and exclusion of the durable serial prefix were
checked. NotebookSHA256:
`9850693735ae844bc4a2b0f3d378b7f56bd297b02275ceec7676fdcf5e70a63d`;
launcherSHA256:
`48b4a70849b3ed6e41fe7ddf40746e1aa9e3ed9cda7fa5c9130a816356cc91ff`.
The existing heartbeat monitor follows the handoff and all four workers.
Scientific quality rules and the total1TiB series growth budget are unchanged.
No inference, publication or GitHub push is included.

Handoff completed:13973604 was cancelled at2h23m37s after publication of
36NWP,36PTQ and34PGQ. All66,678new observations were durable. The canonical
cache file total was2,933,198,974,976bytes,13,603,225,600bytes above the series
file baseline. No unpublished tile writer remained. The initial parallel
allocation13978044 exited at the missing-handoff preflight in0seconds without
starting workers. Pilot-list accounting was corrected and tested locally;
coordinatorSHA256 is
`b4a9df07d9997c19450540a521c9ebc5644c32cd489fb3362fa910a2ab8444c5`.
The replacement13978293 was released after its complete handoff was verified.

Serial13973604 terminal accounting: elapsed2h23m37s,CPU1h31m23s
(15.9% of allocatedCPU),billing19.149TRES-hours,
SlurmMaxRSS15.21GiB including file cache; no observed OOM. Backed run2.6MiB.
Homefree1.8TiB/sharedscratch140TiB; BeeGFS user quota unavailable (the quota
command reports unrelated NFS filesystems). Detailed accounting and handoff
are saved locally under reports/sentinel2-cloud-score-downloads/parallel-13978293.
Replacement13978293 started on cpu201,cpu237,cpu238,cpu239.


## 30 October — shared-scratch outage

Parallel13978293 failed after11h55m36s when BeeGFS scratch returned
`OSError [Errno70] Communication error on send` during a QA checkpoint save.
The same error occurred with `df` and `stat` from the login node; this is
shared-storage unavailability, not evidence of OOM or EE quota exhaustion.
Saved worker tile counts were9/9/8/7 plus3serial tiles:36/106published.
Retain all canonical caches/checkpoints/repaired plans/rejections and any
unpublished node-local staging on cpu201,237,238,239. Inspect valid recovery
copies and lock ownership after storage returns, before resubmission or cleanup.
The previous completion estimate is suspended during the outage.

Although `--kill-on-bad-exit=0` was set, the cluster's30s wait after one task
exited terminated the other workers. Local launcher now explicitly sets
`--wait=0`; `srun --help` confirms this option controls the wait after the first
task exits. This local correction is not deployed into the immutable failed
snapshot. No replacement is submitted while scratch remains inaccessible.


## 30 October — tested recovery13986040

Storage returned fully (1005TiB/138TiBfree), and a tiny QA-filesystem metadata
write/read/rename probe passed. Inspection13986011 ran on all four original
nodes with1CPU/2GiB each and confirmed that Slurm had erased node-local SQLite
staging. No unfinished local copy could be recovered. The36published tiles
retain736,418new observations; canonicalfilebytes3,071,186,165,760. Three stale
locks35PNK/35PMK/35NRJ were proven owned by terminated13978293, copied into
backed recovery records, then only their owner files and empty directories were
removed. No imagery, QA checkpoint or repaired plan was deleted.

Recovery13986040 uses immutable `source-parallel-7ca26de02e62`, four distinct
public-cpu/giulani nodes4CPU/16GiB each,96h hard ceiling/noGPU, same shared
90QPS/maximum40EEpixel-call limits. Submitted held with
`sbatch --hold --parsable download.sbatch`, then released only after its
`parallel-13986040/handoff.json` existed and stale writer locks were resolved.
The parent handoff counter736,418 includes all previously published work.
Workers inherit their corresponding13978293worker's repaired plans/rejections
and QA mappings, revisit their disjoint partitions, reuse exact canonical keys,
and repair missing requests. Only newly downloaded observations increment the
new run's counter. All scientific gates and native-pixel invariants remain.

The launcher sets `srun --wait=0 --kill-on-bad-exit=0`, so one worker failure
does not trigger the cluster's30s termination of the others. Atomic QA checkpoint
saves retry transient filesystem errors up to six times. EE spectral capacity
errors retry three times before recursively splitting capture batches to one,
without changing spatial resolution, source identity or quality criteria.
Persistent single-capture and non-memory errors remain explicit. `Please try
again` joins bounded transient retries. Worker final comparisons are recomputed
from post-fallback plans. Parent serial-prefix comparisons still warrant
recomputation during final closeout.

Tests cover exact capture splitting, retention of usable records alongside
coverage rejections, bounded persistent failure, immediate non-memory failure,
checkpoint save/rename after injectedErrno70, and unchanged scientific helpers.
All24sample selection cases still match, with127/756QA checks and8older refills.
NotebookSHA256:
`7ca26de02e628f2ce8673a61a939e919d55a4a8373c98227d1aeb659e9dcdbc8`;
launcherSHA256:
`a0d9444d0f57cb21f439a8193551ef9791fc147d32417f6dc877deafbea7a735`.
Monitor updated immediately to13986040. No inference/publication/GitHubpush.

Startup13986040 confirmed four distinct nodescpu196–199 and disjoint worker
assignments26/26/25/26tiles. Retained data and QA are reused; the three serial
tiles are independently verified by the coordinator. Inspection13986011
completed in under1s with0.374CPU-seconds,peak5.2MiB in its worker step.
Failed13978293 accounting:elapsed11h55m36s,actualCPU11h16m30s,
SlurmstepMaxRSS15.20GiB(file-cache-inclusive),noOOMstate,381.65billingTRES-hours.
Detailed job/step records are stored locally with recovery13986040.


## 30 October — isolated MPC reader stall

Worker0 oncpu196 stopped progressing in35PPK2016. A stack-only profiler
(no process locals) showed main waiting in`as_completed` and sixteen MPC
reader threads inside Rasterio/GDAL read/environment cleanup. Thread and
process I/O counters remained unchanged. Other workers and storage remained
healthy; this is evidence of a reader stall, with thread interaction suspected.
A separate one-missing-capture serial test passed in19.09s, returned a valid
12x160x160tensor and207345compressedbytes. Pixel/grid/quality rules unchanged.
The temporary profiler was removed immediately after stack-only diagnosis.

Targeted recovery stops only scheduler-confirmed kernel745922 and preserves
the active35PPKlocalSQLite while13986040stillowns cpu196. Recovery checks
SQLite integrity and preservation of canonical keys, merges the valid one-row
pilot, then atomically publishes committed work before releasing its proven
owned lock. Originalworker0reports are archived as`worker-0-stalled-745922`.
Held replacement13988099 uses one node4CPU/16GiB,96hceiling, noGPU, same
EE/QAsharedlimits, single-thread MPC reads and bounded45sHTTP/15sconnection
timeouts. It starts only after the recovery record and canonical publication
are complete. Its counter starts25375 (25374previousworker additions plus the
one-row pilot), with prior plans/rejections/checkpoints inherited.

Worker0source`source-worker0-7c110cfd828a`:
notebookSHA256`7c110cfd828a751570b1d61e33ac5ab7d590d41f4e8383bc9d00c2b75b4dbd8c`;
launcherSHA256`f8a72075e6e67ab3a45e09037744a5a8948a508a5b054373552f94cabc2d6a4a`.
Scientific helper AST parity passed; native reader differs only in timeout
keywords. Single-thread pilot is evidence of correctness/progress, not a
national performance calibration. The three original healthy workers continue.
Originalparent13986040will eventually reflect its oldworker0failure; after
all four actual workers succeed, run a metadata-only coordinator closeout for
the original parent root. Do not infer a new national failure from that expected
scheduler result or cancel the healthy workers.

Recovered35PPKpublication completed:SQLitequick_checktwice and canonical
key-superset check passed,16,588observations recovered including the one-row
pilot,31,575,625,728bytecanonicaldatabase,49.16spublication. Local recovery
copy retained as a validated duplicate until safe cleanup. The proven old lock
was removed only after publication. Worker0replacement13988099was released
afterrecovery.json/counter25375/archive/no-lock/no-new-report guards passed.
The three original workers continue; no national cancellation/resubmission.

## 31 October 2026 — Verified joint closeout

All four actual workers finished with verified summaries, zero pending complete
windows and zero recorded network failures. Parent13986040 ended FAILED1:0
after25:48:23 because its original worker0 was deliberately stopped; replacement
13988099 completed0:0 in20:00:20. This expected parent status does not invalidate
the three successful original workers or the replacement's verified outputs.

Metadata-only compute job14029616 completed0:0 in20s using the original immutable
consolidator. Job14029679 completed0:0 in23s and independently recomputed all318
selection comparisons against class7 from final plans, correcting stale serial
prefix comparison rows. Verifier source is retained under
`~/runs/sentinel2-cloud-score-downloads/closeout-13986040-20261031/verify-2665f2511047.py`
(SHA256`2665f25110476911b91984fac29b2e50913ff96bfeb7124643d0cc66a4cf9d4a`).

The authoritative unified root is
`~/runs/sentinel2-cloud-score-downloads/parallel-13986040`:106tiles,318plans,
31,311unique explicit quality-status records. All selected QA passed checked,
full10m coverage, CS060 and independent old SCL gates; every complete stack has
four distinct physical acquisitions and exact cached keys. Final database
size/mtime/inode matched worker verification, no writer locks remained, and
the known Gambella14June2019 acquisition remained excluded. Verification read
metadata and keys only, with zero imagery payload reads. Executed notebooks,
pilots, rejection histories, archived original worker0 and replacement source
hashes remain retained. No inference or publication was performed.

| Target date | Ready windows | Short selections | Recovered complete vs class7 | Lost complete vs class7 |
|---|---:|---:|---:|---:|
|2016-06-30|1,044,568|15,432|28,856|8,303|
|2019-06-30|1,059,967|33|10,409|17|
|2026-06-30|1,059,370|630|29,452|71|

Each date has1,060,000candidate tile-grid windows; these totals are not a count
of the smaller hand-reviewed settlement inventory. Quality statuses are1,401
fully checked,8,083partially checked,21,681not needed and146missing QA.
Unchecked cells retain their explicit status. Short selections are unavailable
for a complete four-frame stack. Final rejection union contains241,204records.

Actual series additions total1,967,306observations:736,418already durable in
the parent handoff plus worker counters289,928/300,595/296,551/343,814. Worker0's
counter includes its25,375recovered starting observations exactly once.
Canonical106SQLite files total3,324,387,643,392bytes; growth from the series
baseline is404,791,894,016bytes (376.99GiB), below1TiB. Demand QA occupies69MiB,
backed parent reports150MiB; home had1.6TiB and scratch136TiB free at closeout.
BeeGFS per-user quota remains unavailable; filesystem free space is shared.

Accounting including job steps is retained in`accounting-closeout.tsv`.
13986040 consumed18:49:58CPU (4.56% allocatedCPU),825.804billingTRES-hours;
13988099 consumed3:22:20CPU (4.21%),160.044billingTRES-hours. Peak step RSS was
15.20GiB for each, including file cache, with no OOM state. Consolidation and
final verification peaked472.4MiB/320.9MiB and consumed6.193s/16.905sCPU.
The earlier failed13978293 accounting is closed at11:55:36elapsed,
11:16:30CPU,381.65billingTRES-hours; inspection13986011 completed in less than
one recorded second,0.374sCPU. Its logs established no recoverable old staging.

Successful original workers removed their own staging directories after
verification; completed allocations release node-local temporary state.
No canonical imagery, QA, plans, rejections, original quality or public PMTiles
were deleted. Compact run artifacts are also copied to workstation
`reports/sentinel2-cloud-score-downloads/parallel-13986040`.
The four-node launcher is retained as a historical experiment recipe and marked
for review before reuse: MPC16 stalled one worker, while its serial-reader
replacement completed. Low CPU efficiency reflects this I/O-heavy run and does
not by itself justify reducing memory or promising a shorter runtime ceiling.
