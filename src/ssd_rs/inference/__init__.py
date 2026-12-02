"""National multi-year inference from raw public-GCS Sentinel-2 L1C
(docs/inference_methodology.md — read it first; this package implements it).

Pipeline: :mod:`~ssd_rs.inference.grid` fixes output blocks (cores partition
the frozen patch grid; windows add a halo) -> :mod:`~ssd_rs.inference.manifest`
screens frames with Earth Engine Cloud Score+ and freezes per-shard manifests
-> :mod:`~ssd_rs.inference.reader` + :mod:`~ssd_rs.inference.stacks` rebuild
the training input representation from raw JP2 objects (never resampled,
harmonized DN) -> :mod:`~ssd_rs.inference.engine` streams stacks through the
trained checkpoint -> :mod:`~ssd_rs.inference.outputs` writes per-block
Cloud-Optimized GeoTIFFs. :mod:`~ssd_rs.inference.verify` holds the §11 pilot
acceptance gates. Predictions and manifests are the durable products; raw and
decoded inputs live only in a bounded local cache.
"""
from __future__ import annotations

import os

# Must be set before torch is first imported (same reason as ssd_rs.training):
# the stride-1 stem's activation pattern fragments the CUDA cache otherwise.
os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
