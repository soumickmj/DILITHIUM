"""Create the cross-validation folder layout expected by main.py (fold<k>/{train,train_label,validate,validate_label})
with symbolic links into the SMILE-UHURA data. Usage:
  python tools/make_folds.py --data /path/to/uhuraDS --out /path/to/folds [--folds tools/folds_studyforrest.json]"""
import argparse, glob, json, os

p = argparse.ArgumentParser(); p.add_argument("--data", required=True); p.add_argument("--out", required=True)
p.add_argument("--folds", default=os.path.join(os.path.dirname(os.path.abspath(__file__)), "folds_studyforrest.json"))
a = p.parse_args(); F = json.load(open(a.folds))["folds"]; pool = sorted(s for f in F for s in f)

def find(sub, label):
    pats = ["TrainingSet/train_label", "ValidationSet/validate_label"] if label else ["TrainingSet/train", "ValidationSet/validate"]
    hits = [h for d in pats for h in glob.glob(f"{a.data}/{d}/{sub}.nii*")]
    assert len(hits) == 1, (sub, label, hits); return hits[0]

for k, val in enumerate(F):
    for part, subs in (("train", [s for s in pool if s not in val]), ("validate", val)):
        for lab in (False, True):
            d = f"{a.out}/fold{k}/{part}{'_label' if lab else ''}"; os.makedirs(d, exist_ok=True)
            for s in subs:
                src = find(s, lab); dst = f"{d}/{os.path.basename(src)}"
                if not os.path.exists(dst): os.symlink(src, dst)
    print(f"fold{k}: train {len(pool) - len(val)}, validate {val}")
