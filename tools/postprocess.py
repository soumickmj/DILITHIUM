"""Binarisation of DILITHIUM outputs as in the paper.

Network outputs per volume: `feat` (sigmoid single-channel map, shape X,Y,Z) and `soft` (K softmax channels, K,X,Y,Z).
A rule picks one channel ('feat' or 'c0'..'c4'), a polarity ('>' or '<') and a threshold. Every mask is then cleaned
by removing connected components smaller than 32 voxels and dilating with a ball of radius 1.

- 3D calibration  : per-volume quantile q from the rule (chosen on 3D-annotated validation volumes, tools/calibrate.py).
- 2D calibration  : channel/polarity chosen on 2D MIP annotations; threshold set so that the final mask contains
                    `vessel_fraction` x (number of voxels) voxels (expected vessel volume).
"""
import numpy as np
from skimage.morphology import remove_small_objects, dilation, ball

QUANTILE_SUBSAMPLE = (slice(None, None, 5), slice(None, None, 5), slice(None, None, 3))


def post(mask):
    return dilation(remove_small_objects(mask, min_size=32, connectivity=1), ball(1))


def channel(feat, soft, name):
    return feat.astype(np.float32) if name == "feat" else soft[int(name[1:])].astype(np.float32)


def quantile_mask(x, q):
    return x > np.quantile(x[QUANTILE_SUBSAMPLE], q)


def volume_matched_mask(x, target_voxels, lo=0.90, hi=0.9999, steps=18):
    """bisection on the per-volume quantile until the post-processed mask has target_voxels (+-1 %), else the closest"""
    best = None
    for _ in range(steps):
        mid = (lo + hi) / 2
        m = post(quantile_mask(x, mid)); n = int(m.sum())
        if best is None or abs(n - target_voxels) < abs(int(best.sum()) - target_voxels):
            best = m
        if abs(n - target_voxels) <= 0.01 * target_voxels:
            break
        lo, hi = (mid, hi) if n > target_voxels else (lo, mid)
    return best


def binarise(feat, soft, rule, variant="3d"):
    """rule: dict as in the released postprocessing.json (keys channel, polarity, quantile and, for variant '2d',
    alternative_2d_calibration with channel, polarity, vessel_fraction)"""
    if variant == "2d":
        r = rule["alternative_2d_calibration"]
        x = channel(feat, soft, r["channel"]); x = x if r["polarity"] == ">" else -x
        return volume_matched_mask(x, r["vessel_fraction"] * x.size)
    x = channel(feat, soft, rule["channel"]); x = x if rule["polarity"] == ">" else -x
    return post(quantile_mask(x, float(rule["quantile"])))
