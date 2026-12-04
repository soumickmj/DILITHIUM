#!/bin/bash
# Train one configuration on one cross-validation fold exactly as in the paper.
# usage: bash tools/train_cv.sh CONFIG FOLD FOLDS_DIR OUT_DIR [INIT_THRESHOLD]
#   CONFIG in MSS_Unsup Att_Unsup MSS_MIP MSS_mMIP Att_MIP Att_mMIP; FOLDS_DIR from tools/make_folds.py
# Training: 50 epochs, lr 1e-4, batch 15, 32^3 patches (8000 per epoch, strides 16/28/28), per-patch normalisation,
# K = 5, mixed precision with a loss-scale floor; the checkpoint with the lowest validation loss is kept
# (OUT_DIR/CONFIG/checkpoint/checkpointbest.pth). -resume True continues from checkpointlast.pth after a time-out.
set -euo pipefail
CFG=$1; K=$2; FOLDS=$3; OUT=$4; THR=${5:-3}
case $CFG in MSS_*) M=2;; Att_*) M=3;; *) echo "unknown config $CFG"; exit 1;; esac
case $CFG in
  *_Unsup) MODE="-training_mode unsupervised -s_ncut_loss_coeff 0.1 -reconstr_loss_coeff 1.0";;
  *_mMIP)  MODE="-training_mode weakly-supervised -with_mip True -mip_axis multi -s_ncut_loss_coeff 0.0 -reconstr_loss_coeff 1.0 -mip_loss_coeff 0.1";;
  *_MIP)   MODE="-training_mode weakly-supervised -with_mip True -mip_axis z -s_ncut_loss_coeff 0.0 -reconstr_loss_coeff 1.0 -mip_loss_coeff 0.1";;
esac
cd "$(dirname "$0")/.."
python -u main.py -model $M -model_name $CFG -dataset_path $FOLDS/fold$K -output_path $OUT/$CFG/fold$K $MODE \
  -train True -test False -num_epochs 50 -samples_per_epoch 8000 -learning_rate 0.0001 -batch_size 15 \
  -patch_size 32 -num_classes 5 -num_worker 8 -stride_depth 16 -stride_width 28 -stride_length 28 \
  -radius 4 -init_threshold $THR -vol_norm False -resume True
