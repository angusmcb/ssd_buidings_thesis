"""Build comparable grids, masks, imagery, and metrics from asset manifests."""

from .grids import (
    GridSpec,
    grids_from_patch_table,
    make_grid,
    make_grids,
)
from .imagery import align_imagery
from .locations import prepare_areas
from .masks import create_building_targets, threshold_temporal_presence
from .metrics import pairwise_mask_metrics
from .registration import register_rasters, register_vectors

__all__ = [
    "GridSpec",
    "align_imagery",
    "create_building_targets",
    "grids_from_patch_table",
    "make_grid",
    "make_grids",
    "pairwise_mask_metrics",
    "prepare_areas",
    "register_rasters",
    "register_vectors",
    "threshold_temporal_presence",
]
