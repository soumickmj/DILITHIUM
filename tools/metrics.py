"""Evaluation metrics used in the paper (binary masks): Dice (0-100), AUC = (TPR + TNR) / 2 as in EvaluateSegmentation,
sensitivity, precision, mutual information (bits), and recall by ground-truth vessel diameter
(d = 2 x Euclidean distance to the background, maximum-filtered over 5x5x5; small d <= 2, medium 2 < d <= 4, large d > 4)."""
import numpy as np
from scipy.ndimage import distance_transform_edt, maximum_filter


def metrics(pred, gt):
    pred = pred.astype(bool); gt = gt.astype(bool)
    tp = np.sum(pred & gt, dtype=np.float64); fp = np.sum(pred & ~gt, dtype=np.float64)
    fn = np.sum(~pred & gt, dtype=np.float64); tn = pred.size - tp - fp - fn; n = pred.size
    H = lambda ps: -np.sum([p * np.log2(p) for p in ps if p > 0])
    mi = H([(tp + fn) / n, (tn + fp) / n]) + H([(tp + fp) / n, (tn + fn) / n]) - H([tp / n, fp / n, fn / n, tn / n])
    tpr = tp / (tp + fn); tnr = tn / (tn + fp)
    return dict(Dice=100 * 2 * tp / (2 * tp + fp + fn), AUC=(tpr + tnr) / 2, Sens=tpr,
                Prec=tp / (tp + fp) if tp + fp else np.nan, MI_bits=mi)


def diameter_bins(gt):
    d = maximum_filter(2 * distance_transform_edt(gt), size=5)
    return {"small": gt & (d <= 2), "medium": gt & (d > 2) & (d <= 4), "large": gt & (d > 4)}


def recall_by_diameter(pred, gt, bins=None):
    bins = bins if bins is not None else diameter_bins(gt.astype(bool))
    return {f"rec_{k}": float((pred & b).sum() / max(b.sum(), 1)) for k, b in bins.items()}
