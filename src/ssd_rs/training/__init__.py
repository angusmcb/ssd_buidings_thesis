"""OBT-style student model training (arXiv:2310.11622) from the s2cp archive.

Extracted from ``obt_train_test.ipynb`` so the same code runs headless on a
GPU VM (``scripts/train.py``) and interactively (the notebook imports these
modules). Pipeline: :mod:`~ssd_rs.training.sampling` picks the (patch, year)
sample -> :mod:`~ssd_rs.training.data` caches files locally and serves stacks
-> :mod:`~ssd_rs.training.model` defines the network and losses ->
:mod:`~ssd_rs.training.loop` trains with checkpoint/resume.
"""
from __future__ import annotations

import os

# Must be set before torch is first imported: the stride-1 stem's activation
# pattern fragments the CUDA cache badly otherwise (docs/design_decisions.md §6).
os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
