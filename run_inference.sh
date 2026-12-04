#!/usr/bin/env bash
# run_inference.sh — segment volumes with the released DILITHIUM models, as in the paper.
#
# For each model and fold: 3 % histogram pre-threshold, volume-maximum normalisation, 32^3 patches with stride 16,
# averaged soft outputs, then binarisation with the fold's calibrated rule (postprocessing.json in the HF folder):
#   VARIANT=3d : rule chosen on 3D annotations of the fold's validation volumes (main results)
#   VARIANT=2d : channel chosen on 2D MIP annotations, threshold from the expected vessel volume fraction
# Usage: edit IMAGES and OUTPUT_PATH, then  bash run_inference.sh   (or: uv run bash run_inference.sh)
set -euo pipefail
IMAGES="/path/to/volumes/*.nii.gz"
OUTPUT_PATH="/path/to/output"
VARIANT=${VARIANT:-3d}
FOLDS=${FOLDS:-"fold0 fold1 fold2 fold3 fold4"}
MODELS="DILITHIUM_UnSup_WNetMSS3D DILITHIUM_UnSup_AttWNet3D DILITHIUM_WeaklySup_WNetMSS3D_MIP DILITHIUM_WeaklySup_WNetMSS3D_mMIP DILITHIUM_WeaklySup_AttWNet3D_MIP DILITHIUM_WeaklySup_AttWNet3D_mMIP"
for m in $MODELS; do
  for f in $FOLDS; do
    RULE=$(python -c "from huggingface_hub import hf_hub_download as d; print(d('soumickmj/$m', 'postprocessing.json', subfolder='$f'))")
    python tools/infer.py --hf soumickmj/$m --subfolder $f --imgs $IMAGES --out $OUTPUT_PATH/$m/$f --rule $RULE --variant $VARIANT
  done
done
