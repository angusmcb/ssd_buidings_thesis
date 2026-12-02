"""Confusion counts and spatially paired uncertainty for presence comparisons."""
import numpy as np
import torch


def metrics_from_counts(counts):
    """Return micro metrics from TP, FP, FN, TN counts (arbitrary leading axes)."""
    values = np.asarray(counts, dtype=np.float64)
    tp, fp, fn, tn = np.moveaxis(values, -1, 0)
    return {
        'iou': tp / np.maximum(tp + fp + fn, 1),
        'precision': tp / np.maximum(tp + fp, 1),
        'recall': tp / np.maximum(tp + fn, 1),
        'f1': 2 * tp / np.maximum(2 * tp + fp + fn, 1),
        'accuracy': (tp + tn) / np.maximum(tp + fp + fn + tn, 1),
    }


def threshold_counts(probabilities, targets, thresholds):
    """Per-crop confusion counts for every cutoff, without a threshold×pixel cube."""
    boundaries = torch.as_tensor(thresholds, device=probabilities.device, dtype=torch.float32)
    bins = torch.bucketize(probabilities.float().flatten(1).contiguous(), boundaries, right=True)
    positive = targets.flatten(1).bool()
    width = len(thresholds) + 1
    offsets = torch.arange(len(probabilities), device=bins.device)[:, None] * width
    indices = bins + offsets
    positive_histogram = torch.bincount(indices[positive], minlength=len(bins) * width).reshape(len(bins), width)
    negative_histogram = torch.bincount(indices[~positive], minlength=len(bins) * width).reshape(len(bins), width)
    tp = positive_histogram.flip(1).cumsum(1).flip(1)[:, 1:]
    fp = negative_histogram.flip(1).cumsum(1).flip(1)[:, 1:]
    fn = positive.sum(1)[:, None] - tp
    tn = (~positive).sum(1)[:, None] - fp
    return torch.stack((tp, fp, fn, tn), dim=-1)


def paired_spatial_bootstrap(first, second, groups, repetitions=2000, seed=42):
    """Bootstrap the difference in micro IoU, resampling whole geographic groups."""
    groups = np.asarray(groups)
    unique, indices = np.unique(groups, return_inverse=True)
    if len(unique) < 2:
        return {'groups': len(unique), 'iou_difference': None, 'ci_low': None, 'ci_high': None}
    aggregated = []
    for values in (first, second):
        counts = np.zeros((len(unique), 4), dtype=np.int64)
        np.add.at(counts, indices, values)
        aggregated.append(counts)
    observed = metrics_from_counts(aggregated[0].sum(0))['iou'] - metrics_from_counts(aggregated[1].sum(0))['iou']
    random = np.random.default_rng(seed)
    differences = []
    for _ in range(repetitions):
        sample = random.integers(len(unique), size=len(unique))
        differences.append(metrics_from_counts(aggregated[0][sample].sum(0))['iou'] - metrics_from_counts(aggregated[1][sample].sum(0))['iou'])
    low, high = np.quantile(differences, [.025, .975])
    return {'groups': len(unique), 'iou_difference': float(observed), 'ci_low': float(low), 'ci_high': float(high)}


def positive_spatial_overlap(query_wkt, reference_wkt):
    """Flag positive-area overlap; shared polygon edges alone are not leakage."""
    import shapely
    from shapely import STRtree
    queries = shapely.from_wkt(np.asarray(query_wkt))
    references = shapely.from_wkt(np.asarray(reference_wkt))
    candidate, reference = STRtree(references).query(queries, predicate='intersects')
    positive = shapely.area(shapely.intersection(queries[candidate], references[reference])) > 1e-14
    overlap = np.zeros(len(queries), dtype=bool)
    overlap[candidate[positive]] = True
    return overlap
