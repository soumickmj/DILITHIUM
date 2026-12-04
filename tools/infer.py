"""Run a DILITHIUM model on whole volumes and save its soft outputs (as used for the paper).

Pre-processing: histogram pre-threshold (default 3 %), then every 32^3 patch is divided by the maximum of the whole
pre-thresholded volume. Patches with a stride of 16 voxels; overlapping predictions are averaged (mixed precision).
Outputs per volume in --out: <name>_feat.npy (sigmoid single-channel map), <name>_softmax.npy (K x X x Y x Z),
inputs_thr/<name>.npy (pre-thresholded input). Optionally --rule postprocessing.json [--variant 3d|2d] writes <name>.nii.gz.

Model sources: --ckpt (checkpoint of main.py training, with --arch MSS|Att), or --hf (a released fold folder or a
Hugging Face repo id with --subfolder foldK)."""
import argparse, json, os, sys
import numpy as np, torch, torchio as tio, nibabel as nib
from torch.amp import autocast
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from models.w_net_3d import WNet3dAttUNet, WNet3dUNetMSS
from tools.postprocess import binarise

p = argparse.ArgumentParser()
p.add_argument("--ckpt", default=""); p.add_argument("--arch", default="", choices=["", "MSS", "Att"])
p.add_argument("--hf", default=""); p.add_argument("--subfolder", default="")
p.add_argument("--imgs", nargs="+", required=True); p.add_argument("--out", required=True)
p.add_argument("--stride", type=int, default=16); p.add_argument("--bs", type=int, default=16); p.add_argument("--workers", type=int, default=4)
p.add_argument("--init_threshold", type=float, default=3); p.add_argument("--amp", type=int, default=1)
p.add_argument("--rule", default=""); p.add_argument("--variant", default="3d", choices=["3d", "2d"])
a = p.parse_args()

if a.ckpt:
    model = {"MSS": WNet3dUNetMSS, "Att": WNet3dAttUNet}[a.arch](in_ch=1, out_ch=5, init_features=64)
    ck = torch.load(a.ckpt, map_location="cpu", weights_only=False)
    model.load_state_dict({k[7:] if k.startswith("module.") else k: v for k, v in ck["state_dict"].items()}, strict=True)
else:
    from transformers import AutoModel
    model = AutoModel.from_pretrained(a.hf, subfolder=a.subfolder or "", trust_remote_code=True).model
model = model.cuda().eval(); os.makedirs(a.out, exist_ok=True)
rule = json.load(open(a.rule)) if a.rule else None

for v in a.imgs:
    name = os.path.basename(v).split(".")[0]
    img = tio.ScalarImage(v); img.data = img.data.type(torch.float64)
    t = img.data.numpy(); bins = torch.arange(t.min(), t.max() + 2, dtype=torch.float64)
    _, edges = np.histogram(t, int(t.max() + 2))
    thr = edges[int(len(bins) - (1 - (a.init_threshold * 0.01)) * len(bins))]
    img.data = torch.where(img.data <= thr, 0.0, img.data); vmax = float(img.data.max())
    gs = tio.inference.GridSampler(tio.Subject(img=img), (32, 32, 32), np.subtract((32, 32, 32), (a.stride,) * 3))
    ag_f = tio.inference.GridAggregator(gs, overlap_mode="average"); ag_s = tio.inference.GridAggregator(gs, overlap_mode="average")
    with torch.no_grad():
        for pb in torch.utils.data.DataLoader(gs, batch_size=a.bs, shuffle=False, num_workers=a.workers):
            x = pb["img"][tio.DATA].float().cuda() / vmax
            with autocast(device_type="cuda", enabled=bool(a.amp)):
                cp, fr = model(x, ops="enc")
            ag_f.add_batch(torch.sigmoid(fr).float(), pb[tio.LOCATION]); ag_s.add_batch(cp.float(), pb[tio.LOCATION])
    feat = ag_f.get_output_tensor().squeeze().numpy(); soft = ag_s.get_output_tensor().numpy()
    np.save(f"{a.out}/{name}_feat.npy", feat.astype(np.float16)); np.save(f"{a.out}/{name}_softmax.npy", soft.astype(np.float16))
    os.makedirs(f"{a.out}/inputs_thr", exist_ok=True); np.save(f"{a.out}/inputs_thr/{name}.npy", img.data.squeeze().numpy().astype(np.float32))
    if rule is not None:
        nib.save(nib.Nifti1Image(binarise(feat, soft, rule, a.variant).astype(np.uint8), img.affine), f"{a.out}/{name}.nii.gz")
    print("done", name, flush=True)
