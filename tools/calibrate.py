"""Choose the binarisation rule of one model on annotated validation volumes (paper, Section 'Binarisation').

Candidate rules: channel in {feat, c0..c4} x polarity in {>, <} x quantile in Q (96 rules), each followed by
tools.postprocess.post. Scores per rule and validation volume:
  3D calibration : 3D Dice with the annotation                       -> rule with the highest median ('3d')
  MIP-only       : 2D Dice between the axial MIPs of mask and annotation (last array axis) -> highest median
  2D calibration : channel/polarity of the MIP-only rule; threshold by an expected vessel fraction (--vessel_fraction,
                   e.g. the median annotated vessel fraction of comparable training scans)
Input: soft outputs of tools/infer.py for the validation volumes (--maps) and their annotations (--labels).
Output: a JSON with the same keys as the released postprocessing.json (+ alternative_2d_calibration if --vessel_fraction)."""
import argparse, json, os, sys
import numpy as np, nibabel as nib
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from tools.postprocess import post, channel, quantile_mask

Q = [0.95, 0.97, 0.98, 0.985, 0.99, 0.993, 0.995, 0.997]
p = argparse.ArgumentParser()
p.add_argument("--maps", required=True, help="folder with <name>_feat.npy and <name>_softmax.npy")
p.add_argument("--labels", nargs="+", required=True, help="annotation files of the validation volumes (<name>.nii[.gz])")
p.add_argument("--vessel_fraction", type=float, default=None); p.add_argument("--out", required=True)
a = p.parse_args()

def dice(x, y): s = x.sum() + y.sum(); return 200.0 * (x & y).sum() / s if s else np.nan

scores = {}   # (channel, polarity, q) -> list of (dice3d, mipdice)
for lab in a.labels:
    name = os.path.basename(lab).split(".")[0]; gt = nib.load(lab).get_fdata() > 0; gmip = gt.max(2)
    feat = np.load(f"{a.maps}/{name}_feat.npy"); soft = np.load(f"{a.maps}/{name}_softmax.npy")
    for ch in ["feat"] + [f"c{k}" for k in range(soft.shape[0])]:
        x = channel(feat, soft, ch)
        for pol, y in ((">", x), ("<", -x)):
            for q in Q:
                m = post(quantile_mask(y, q))
                scores.setdefault((ch, pol, q), []).append((dice(m, gt), dice(m.max(2), gmip)))
keys = list(scores)
best3d = max(keys, key=lambda k: (np.median([s[0] for s in scores[k]]), -keys.index(k)))
bestmip = max(keys, key=lambda k: (np.median([s[1] for s in scores[k]]), -keys.index(k)))
out = {"channel": best3d[0], "polarity": best3d[1], "quantile": best3d[2],
       "validation_median_dice": float(np.median([s[0] for s in scores[best3d]])),
       "mip_only": {"channel": bestmip[0], "polarity": bestmip[1], "quantile": bestmip[2]}}
if a.vessel_fraction is not None:
    out["alternative_2d_calibration"] = {"channel": bestmip[0], "polarity": bestmip[1], "vessel_fraction": a.vessel_fraction}
json.dump(out, open(a.out, "w"), indent=2); print(json.dumps(out, indent=2))
