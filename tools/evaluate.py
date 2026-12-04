"""Score binary masks against annotations: Dice, AUC, sensitivity, precision, MI (bits) and recall by vessel diameter.
Usage: python tools/evaluate.py --pred pred1.nii.gz ... --gt gt1.nii ... --csv results.csv"""
import argparse, os, sys
import nibabel as nib, pandas as pd
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from tools.metrics import metrics, recall_by_diameter

p = argparse.ArgumentParser(); p.add_argument("--pred", nargs="+", required=True); p.add_argument("--gt", nargs="+", required=True)
p.add_argument("--csv", required=True); a = p.parse_args()
assert len(a.pred) == len(a.gt), "give one annotation per prediction"
rows = []
for pr, g in zip(a.pred, a.gt):
    m = nib.load(pr).get_fdata() > 0; gt = nib.load(g).get_fdata() > 0
    rows.append(dict(pred=pr, gt=g, **metrics(m, gt), **recall_by_diameter(m, gt)))
pd.DataFrame(rows).to_csv(a.csv, index=False); print(pd.DataFrame(rows).drop(columns=["pred", "gt"]).round(4).to_string())
