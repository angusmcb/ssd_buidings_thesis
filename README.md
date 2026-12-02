# South Sudan building detection thesis

Methodology notebooks and scripts for the South Sudan teacher–student building detection and change mapping thesis. Paths follow the `ssd_rs` checkout at commit `45db661e1f0d6f91fb6d4b0928de6fadfa31d3eb`, including relevant worktree changes. The frozen teacher notebook came from the report folder and has a generated Jupytext companion.

## Environment

From the repository root, run `uv sync --locked --python 3.12`, then `uv run jupyter lab`. Use the paired `.py` files where existing batch launchers expect them. The local `ssd_rs` Python package, configuration, Apptainer recipe and selected Slurm launchers are included. Historical OSM extraction also requires the `osmium` executable.

Full runs require the original private Hugging Face datasets and bucket, an authenticated Earth Engine project, and local or HPC storage for imagery, quality inventories and checkpoints. The source files retain their original paths, account names and publish cells. Set paths for your environment and review publish cells before executing them. Large datasets, imagery archives, checkpoints and credentials are external inputs.

## Methodology in report order

| Report section | Source and workflow |
| --- | --- |
| Data sources | `analyze_south_sudan_esri_wayback_changes.ipynb` measures Wayback release coverage. `juba_sentinel2_mpc_annual_captures.ipynb` compares archive availability. `build_selected_mgrs_tiles.ipynb`, `sentinel2_quality_masks.ipynb` and `sentinel2_capture_requirement.ipynb` cover the MGRS grid, cloud inventory and capture lookback. |
| Teacher dataset | `analyze_highres_hot_projects.ipynb` builds the project areas, native Wayback imagery and dated OSM GeoPackages using `config/projects_to_include.csv` from the private bucket. `scripts/build_compact_osm_history.py` prepares the compact history extract. `build_highres_hot_project_dataset.ipynb` creates the aligned and reviewed z17 dataset, and `analyze_teacher_dataset.ipynb` computes report statistics. |
| Teacher model and evaluation | `train_highres_model_frozen.ipynb` contains the HOT z17 training workflow. `reports/teacher-f1-epoch45-20261027/evaluation.ipynb` evaluates epoch 45. Its saved per-area metrics are the reference for Table 3. Use the 0.35 validation-selected threshold for the report. |
| Student dataset | `download_student_open_buildings_temporal.ipynb` supplies stratification data to `select_student_dataset_areas.ipynb`. `download_student_esri_geopackages.ipynb` retrieves imagery and capture footprints, and `infer_student_esri_geopackage_presence.ipynb` generates teacher labels. `train_cloud_classification_model.ipynb` fits the Esri cloud classifier using hand-labelled images, and `classify_esri_geopackage_clouds.ipynb` applies it. `build_student_dataset.ipynb` assembles the Esri-labelled Sentinel-2 dataset. |
| Student model and evaluation | `train_sentinel2_l2a_16.ipynb` contains the HRNet-W18 training and evaluation cells. The thesis run used captures 0–3, BCE plus Dice, 16 examples per GPU on four GPUs and 5,000-step validation intervals. The saved worker for a continuation is under `runs/sentinel2-resume-20261012/`. The executed evaluation in `reports/sentinel2-teacher-test-step185000/` uses the frozen step-185,000 checkpoint and the original matched Aweil/Juba West dataset. Its 0.35, ±6 m rows reproduce Table 5. |
| National inference | `download_sentinel2_windows.ipynb` selects and downloads the 1 km window stacks, with Earth Engine for 2019 and 2026 and MPC for 2016 in the thesis. The SCL7 and Cloud Score+ notebooks preserve the quality-screening and replacement-capture workflow. `infer_sentinel2_windows.ipynb` writes per-MGRS COGs and STAC metadata. `scripts/build_presence_gti.py` builds a multi-date GTI from a local `stac-metadata/` directory containing the collection and item JSON files. `plot_temporal_stack_age.ipynb` generates Figure 27. |
| Change maps and case studies | `scripts/build_stac_change_visualisation.py` and `scripts/build_obt_change_visualisation.py` build the student and OBT PMTiles. The `change_*.py` helpers and `extend_change_zoom.py` handle national rendering, aggregation and zoom extension. `change_plot.ipynb` plots the colour ramp. `old_fangak_change_pmtiles.ipynb` preserves the local PMTiles pilot. The area download notebooks support Esri and OBT comparisons. |

Notebook names in the table are under `notebooks/` unless a directory is shown.

## Reproduction notes

The SCL7 and Cloud Score+ launchers are historical Baobab job snapshots. Their input paths and staging conventions are described in [the Cloud Score+ run notes](docs/cloud_score_downloads.md). The parallel worker assignment and consolidation script are in `sbatch/cloud-score-parallel/`.

- The frozen teacher notebook currently sets the learning rate to `3e-4`. The report specifies `1e-4` for the final training. Use the saved epoch-45 evaluation for the reported results and check the original run configuration before retraining.
- The copied student notebook defaults to one GPU for inspection. The archived student model is `angusmcb/student-sentinel2-l2a-4-hrnet-w18-1m` at revision `04a9e3e531cb9bdfbc64d2fc6f70bd72ee0543da`. The inference notebook resolves `main` by default. Use the archived revision for a historical rerun.
- The original matched test dataset is `angusmcb/sentinel2-teacher-test-by-date-600m` at revision `5908552413c3186a4ffbd26e206894099299a0ab`. The current `build_sentinel2_teacher_test.ipynb` builds a later HOT validation expansion and uses the original test split as an input. The executed evaluation expects that original dataset on disk.
- On-demand inference and the web map live in the separate `south-sudan-building-maps` project. The case-study interpretation and QGIS layouts also use external flood, displacement and conflict evidence. The thesis viewer and published STAC catalogue are listed in Appendix E, including the per-year GTI links. [Thesis viewer](https://angusmcb.com/buildings/) · [Published STAC collection](https://tiles.angusmcb.com/building_presence_stac/student-v1/collection.json)
