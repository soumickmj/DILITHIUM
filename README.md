# DILITHIUM
DILITHIUM: Deep learning with limited supervision for the segmentation of vessels in high-resolution 7T MRAs using unsupervised and weakly-supervised learning

In this study the Attention WNet proposed in the study ["Upgraded w-net with attention gates and its application in unsupervised 3d liver segmentation"](https://arxiv.org/abs/2011.10654) is adapted for performing 3D patch-based unsupervised vessel segmentation. Additionally, a [UNet MSS](https://link.springer.com/chapter/10.1007/978-3-319-67389-9_32) alternate for the encoder and decoder of the aforementioned WNet is proposed. The MIP-based weak supervision approach is also proposed in this study and the implementation of the proposed methods is presented in this source code.


**Trained models:** [Hugging Face collection "DILITHIUM"](https://huggingface.co/collections/soumickmj/dilithium-3d-vessel-segmentation-in-7t-tof-mra-6b12f13ec7734f29334e6c21) (six models, five cross-validation folds each).
**Code:** this repository. **Data used in the paper:** StudyForrest 7T TOF-MRA with SMILE-UHURA annotations ([Synapse](https://www.synapse.org/uhura)).

## Setup Instructions

### Prerequisites

- [uv](https://docs.astral.sh/uv/getting-started/installation/) (Python package manager)
- A CUDA-capable GPU (experiments were performed on Tesla V100-SXM2 with 32 GB VRAM)

### Environment Setup

1. **Install uv** (if not already installed):
   ```bash
   curl -LsSf https://astral.sh/uv/install.sh | sh
   ```

2. **Create the virtual environment and install all dependencies:**
   ```bash
   uv sync
   ```
   This reads `pyproject.toml`, resolves dependencies, creates a `.venv`, and installs everything.

3. **Activate the environment** (optional — `uv run` activates it automatically):
   ```bash
   source .venv/bin/activate
   ```

4. **Run any command inside the environment:**
   ```bash
   uv run python main.py --help
   ```

> **Note:** If you need a specific CUDA version of PyTorch, you can override the index URL:
> ```bash
> uv sync --extra-index-url https://download.pytorch.org/whl/cu124
> ```
> Adjust `cu124` to match your CUDA version (e.g., `cu118`, `cu121`).

### Hardware & Environment Reference

All experiments were performed using Tesla V100-SXM2
GPU via NVLink provided by OVGU GPU18 HPC8. The GPU
node is equipped with a GPU memory of 32GB and a maximum
of 10 CPU threads with a memory of 6GB per CPU. The cluster
runs Ubuntu 20.04.3 LTS with CUDA 11.4.

### Dependencies

Dependencies are managed via `pyproject.toml`. Key packages:

 - python ^3.8
 - pytorch ^1.11.0
 - torchio ^0.18
 - nibabel ^3.2.2
 - numpy ^1.22.3
 - pandas ^1.4.1
 - scipy ^1.8.0
 - scikit-image ^0.19.2
 - pytorch-msssim
 - torchvision
 - matplotlib
 - Pillow
 - tensorboard
 - wandb

## What changed for the paper version

The results in the paper were produced with this branch. Compared with the first public release:

- **Training stability.** Anomaly detection (`torch.autograd.set_detect_anomaly`) is off by default (`-detect_anomaly True` to enable); the debug forward hook in `models/unet3d.py` that saved tensors to a hard-coded path and raised on any NaN is removed. Mixed-precision training keeps the loss scale at or above 1, stops if NaN losses exceed 1 % of the training batches, and never overwrites `checkpointlast.pth` with non-finite weights. `-resume True` continues a run from `checkpointlast.pth` (wall-time-limited clusters).
- **Normalisation.** Training divides each patch by its own maximum (`-vol_norm False`, default). Inference divides every patch by the maximum of the whole pre-thresholded volume (`pipeline.test`, `tools/infer.py`).
- **Binarisation.** The Otsu-based post-processing is replaced by a calibrated rule: one output channel (`feat` = sigmoid single-channel map, or softmax channel `c0`..`c4`), a polarity and a per-volume quantile, followed by removal of components smaller than 32 voxels and dilation with a radius-1 ball. The rule of each released model is stored in its `postprocessing.json` (`tools/postprocess.py`, `tools/calibrate.py`).
- **Evaluation.** `tools/metrics.py` / `tools/evaluate.py`: Dice, AUC, sensitivity, precision, mutual information and recall by vessel diameter.
- **Model numbers.** `-model 2` = MSS WNet (UNet-MSS encoder and decoder), `-model 3` = Attention WNet.

## Pretrained Models on Hugging Face

All models are in the [DILITHIUM collection](https://huggingface.co/collections/soumickmj/dilithium-3d-vessel-segmentation-in-7t-tof-mra-6b12f13ec7734f29334e6c21). Each repository holds five models, one per cross-validation fold (`fold0` ... `fold4`; validation volumes of each fold in `tools/folds_studyforrest.json`). Every fold folder contains `config.json`, `model.safetensors`, the modelling code and `postprocessing.json` with the binarisation rule of that fold.

| Model | Encoder / decoder | Training | Repository | `--arch` / `-model` |
|---|---|---|---|---|
| MSS WNet Unsup | UNet-MSS | unsupervised (Soft NCut + perceptual reconstruction) | [soumickmj/DILITHIUM_UnSup_WNetMSS3D](https://huggingface.co/soumickmj/DILITHIUM_UnSup_WNetMSS3D) | MSS / 2 |
| Att. WNet Unsup | Attention U-Net | unsupervised | [soumickmj/DILITHIUM_UnSup_AttWNet3D](https://huggingface.co/soumickmj/DILITHIUM_UnSup_AttWNet3D) | Att / 3 |
| MSS WNet MIP | UNet-MSS | weakly supervised, axial MIP loss | [soumickmj/DILITHIUM_WeaklySup_WNetMSS3D_MIP](https://huggingface.co/soumickmj/DILITHIUM_WeaklySup_WNetMSS3D_MIP) | MSS / 2 |
| MSS WNet mMIP | UNet-MSS | weakly supervised, MIP loss on x, y, z | [soumickmj/DILITHIUM_WeaklySup_WNetMSS3D_mMIP](https://huggingface.co/soumickmj/DILITHIUM_WeaklySup_WNetMSS3D_mMIP) | MSS / 2 |
| Att. WNet MIP | Attention U-Net | weakly supervised, axial MIP loss | [soumickmj/DILITHIUM_WeaklySup_AttWNet3D_MIP](https://huggingface.co/soumickmj/DILITHIUM_WeaklySup_AttWNet3D_MIP) | Att / 3 |
| Att. WNet mMIP | Attention U-Net | weakly supervised, MIP loss on x, y, z | [soumickmj/DILITHIUM_WeaklySup_AttWNet3D_mMIP](https://huggingface.co/soumickmj/DILITHIUM_WeaklySup_AttWNet3D_mMIP) | Att / 3 |

Loading any of them in Python (replace the repository and the fold):
```python
from transformers import AutoModel
from huggingface_hub import hf_hub_download
import json

repo, fold = "soumickmj/DILITHIUM_WeaklySup_WNetMSS3D_mMIP", "fold0"
model = AutoModel.from_pretrained(repo, subfolder=fold, trust_remote_code=True).model.eval()
rule = json.load(open(hf_hub_download(repo, "postprocessing.json", subfolder=fold)))
# model(x, ops="enc") -> (softmax over K = 5 classes, single-channel map before sigmoid)
# x: (B, 1, 32, 32, 32) patches of the pre-thresholded volume divided by the volume maximum
```
`tools/infer.py` does the whole volume (pre-threshold, normalisation, patching, averaging and binarisation) for you, see below.

## Step-by-step: segmenting your own data with the trained models

1. **Install** the environment (see *Setup Instructions*): `uv sync`, then use `uv run python ...` or activate `.venv`.
2. **Prepare the data.** One 3D TOF-MRA volume per NIfTI file (`.nii` or `.nii.gz`). The models were trained on 7T TOF-MRA at 0.3 mm isotropic resolution; for other resolutions, consider resampling to about 0.3 mm. No skull stripping or bias correction is needed (the pipeline applies a 3 % histogram pre-threshold and divides by the volume maximum).
3. **Pick a model and a fold.** The weakly supervised models scored best in the paper (MSS WNet mMIP: median Dice 64.8 on the artefact-free test volumes). Any fold can be used; running all five folds and comparing (or voting) is optional.
4. **Run inference with the fold's rule:**
   ```bash
   uv run python tools/infer.py --hf soumickmj/DILITHIUM_WeaklySup_WNetMSS3D_mMIP --subfolder fold0 \
       --imgs /data/my_scans/*.nii.gz --out /data/out/mss_mmip_fold0 \
       --rule "$(uv run python -c "from huggingface_hub import hf_hub_download as d; print(d('soumickmj/DILITHIUM_WeaklySup_WNetMSS3D_mMIP','postprocessing.json',subfolder='fold0'))")" \
       --variant 3d
   ```
   Outputs per scan: `<name>.nii.gz` (binary vessel mask), `<name>_feat.npy` and `<name>_softmax.npy` (soft outputs), `inputs_thr/<name>.npy` (pre-thresholded input). `bash run_inference.sh` runs all six models and five folds.
5. **Choose the binarisation variant.** `--variant 3d` uses the rule chosen on 3D annotations of the fold's validation volumes (main results of the paper). `--variant 2d` uses the output channel chosen on 2D MIP annotations and sets the threshold so that the mask covers the expected vessel volume (about 1.1 % of the voxels of a StudyForrest volume).
6. **Recalibrate for a different scanner or protocol (recommended).** The stored rules were chosen on StudyForrest scans. If you have two or three annotated volumes of your own data, run inference on them (step 4, without `--rule`) and choose the rule on them:
   ```bash
   uv run python tools/calibrate.py --maps /data/out/calib_maps --labels /data/labels/scanA.nii.gz /data/labels/scanB.nii.gz \
       --vessel_fraction 0.011 --out my_postprocessing.json
   ```
   Then pass `--rule my_postprocessing.json` (and `--variant 3d` or `--variant 2d`) to `tools/infer.py`. With only 2D MIP annotations, use the `mip_only` channel of the output together with a vessel fraction suited to your field of view (`--variant 2d`). Without any annotation, binarisation did not work in the paper.
7. **Evaluate** against annotations, if available:
   ```bash
   uv run python tools/evaluate.py --pred /data/out/mss_mmip_fold0/*.nii.gz --gt /data/labels/*.nii.gz --csv results.csv
   ```
   (Dice, AUC, sensitivity, precision, mutual information and recall by vessel diameter.)

## Step-by-step: training the models

1. **Data layout.** `main.py` expects a dataset folder with `train/`, `validate/` (and `test/`) sub-folders of NIfTI volumes; for weak supervision also `train_label/` and `validate_label/` (3D annotations, from which the MIP labels are computed). For the paper's 5-fold cross-validation on SMILE-UHURA:
   ```bash
   uv run python tools/make_folds.py --data /path/to/uhuraDS --out /path/to/folds   # fold0 ... fold4 (symbolic links)
   ```
   For your own data, create the same layout (one folder per fold, or a single `train/validate` split).
2. **Train one configuration** (50 epochs, as in the paper):
   ```bash
   bash tools/train_cv.sh MSS_mMIP 0 /path/to/folds /path/to/runs     # configs: MSS_Unsup Att_Unsup MSS_MIP MSS_mMIP Att_MIP Att_mMIP
   ```
   This calls `main.py` with the paper's settings: batch 15, 32³ patches (8,000 per epoch), learning rate 1e-4, K = 5, per-patch normalisation, mixed precision with a loss-scale floor; unsupervised: Soft NCut 0.1 + reconstruction 1.0; weakly supervised: MIP loss 0.1 + reconstruction 1.0 (NCut 0). The checkpoint with the lowest validation loss is saved as `<out>/<config>/fold<k>/<config>/checkpoint/checkpointbest.pth`; after a time-out, rerunning the same command resumes from `checkpointlast.pth`. One run needs about 8 GB of GPU memory.
3. **Calibrate and segment** with the trained checkpoint:
   ```bash
   uv run python tools/infer.py --ckpt <checkpointbest.pth> --arch MSS --imgs /path/to/folds/fold0/validate/*.nii.gz --out maps_val
   uv run python tools/calibrate.py --maps maps_val --labels /path/to/folds/fold0/validate_label/* --vessel_fraction 0.011 --out pp.json
   uv run python tools/infer.py --ckpt <checkpointbest.pth> --arch MSS --imgs /path/to/test/*.nii.gz --out seg --rule pp.json
   ```
4. **Fine-tuning** a released model on new data: see the next section (`-hf_model ... -hf_subfolder foldK -train True`, lower learning rate).

### Generic Hyper-parameters (paper)
```code
-batch_size 15 -patch_size 32 -learning_rate 0.0001 -num_epochs 50 -samples_per_epoch 8000 -stride_depth 16 -stride_width 28 -stride_length 28 -init_threshold 3 -num_classes 5 -radius 4
```
Inference uses a stride of 16 voxels in every direction.

### Fine-tuning from Pretrained Weights (HuggingFace)

You can fine-tune any of the pretrained models on a new dataset by combining `-hf_model` (to load HuggingFace weights) with `-train True`. The `-hf_model` argument loads the weights before training begins, so standard training then continues from that initialisation.

Two ready-to-use scripts are provided:

| Script | Starts from |
|---|---|
| [`finetune_unsup.sh`](finetune_unsup.sh) | Unsupervised pretrained weights (WNetMSS3D and AttWNet3D) |
| [`finetune_weaklysup.sh`](finetune_weaklysup.sh) | Weakly-supervised pretrained weights (all 4 variants) |

Edit the `DATASET_PATH` and `OUTPUT_PATH` variables at the top of the relevant script and run:

```bash
# Unsupervised fine-tuning (train/ and validate/ folders only, no labels needed):
bash finetune_unsup.sh

# Weakly-supervised fine-tuning (requires train_label/ and validate_label/ too):
bash finetune_weaklysup.sh
```

To fine-tune a single model manually, add `-hf_model` alongside the standard training arguments, for example:

```bash
uv run python main.py \
    -model 3 \
    -model_name "Finetune_UnSup_AttWNet3D" \
    -training_mode "unsupervised" \
    -hf_model "soumickmj/DILITHIUM_UnSup_AttWNet3D" \
    -dataset_path <path_to_dataset> \
    -output_path <path_to_output> \
    -train True \
    -batch_size 16 -patch_size 32 -num_classes 5 -num_worker 8 \
    -learning_rate 0.00005 -num_epochs 20 \
    -stride_depth 16 -stride_width 28 -stride_length 28 \
    -s_ncut_loss_coeff 0.1 -reconstr_loss_coeff 1.0 -radius 4
```

> **Tip:** Use a lower learning rate (e.g. `0.00005`) when fine-tuning from pretrained weights to avoid overwriting learned features.

After fine-tuning, the best checkpoint is saved under `<output_path>/<model_name>/checkpoint/`. To run inference with your fine-tuned model, use `-pre_train True -load_path <path_to_checkpoint>` instead of `-hf_model`.

### Train Unsupervised WNet
```code
python main.py -model 2 -model_name <name_of_the_current_run> -dataset_path <path_to_dataset_folder> -output_path <path_to_output_folder> -training_mode "unsupervised" -train True -s_ncut_loss_coeff 0.1 -reconstr_loss_coeff 1.0 -radius 4 -num_classes 5 ...<generic_hyper_parameters>
```

Select the model with -model 1 (UNet), 2 (UNet MSS) or 3 (Attention UNet) for the encoder and decoder of the WNet.
Dataset folder can be organized as illustrated below:<br/>
If cross validation is to be performed, please create the dataset folder consisting of
train and train_label folders along with test and test_label folders
(include label folder for weakly-supervised / MIP methods)
e.g.,<br/>
/sample_dataset<br/>
/train<br/>
/train_label<br/>
/test<br/>
/test_label<br/>
Otherwise prepare the dataset folder consisting of
train, train_label, validate, validate_label, test and test_label folders
(include label folder for weakly-supervised / MIP methods)
e.g.,<br/>
/sample_dataset<br/>
/train<br/>
/train_label<br/>
/validate<br/>
/validate_label<br/>
/test<br/>
/test_label<br/>
Each folder must contain at least one 3D MRA volume in nifti .nii or nii.gz formats

### Train Weakly-supervised WNet
```code
python main.py -model 2 -model_name <name_of_the_current_run> -dataset_path <path_to_dataset_folder> -output_path <path_to_output_folder> -training_mode "weakly-supervised" -train True -s_ncut_loss_coeff 0.0 -reconstr_loss_coeff 1.0 -mip_loss_coeff 0.1 -num_classes 5 -with_mip True -mip_axis "z" ...<generic_hyper_parameters>
```

Select the MIP axis by selecting -mip_axis as "x" (for x-axis), "y" (for y-axis), "z" (for z-axis) or "multi" (for multi-axial MIP loss).

### Generate inference on 3D nifti volume (main.py)
`main.py -test True` (folder) and `-predict True` (single volume) use the same inference as `tools/infer.py` (pre-threshold, volume normalisation, averaged patches) and save the soft outputs; add `-postprocessing_json <postprocessing.json> -postprocessing_variant 3d|2d` to also write the binary mask.
```code
python main.py -model 2 -pre_train True -load_path <path_to_checkpoint.pth> -dataset_path <folder_with_test/> -output_path <out> -test True -stride_depth 16 -stride_width 16 -stride_length 16 -postprocessing_json <postprocessing.json>
```

### Creating Vessel Diameter Mask
The implementation includes a novel evaluation method where the quality of the segmented vasculature of different size can be compared between the predicted segmentation and the ground truth.
This is achieved by computing a vessel diameter mask. This can be computed using:
```code
python main.py -create_vessel_diameter_mask True -seg_path <path_to_predicted_segmentation_nii.gz> -gt_path <path_to_gt_segmentation_nii.gz> -output_path <path_to_output_folder> -dim <2 for 2D or 3 for 3D> 
```
The method returns 2D mask for -dim 2 and 3D mask for -dim 3. It also returns a DF.csv containing the dice scores evaluated against different vessel sizes (diameters).

### Cross Validation
The trainings can be performed with k-fold cross validation by specifying additional parameters to the aforementioned training cmd.
```code
-cross_validate True -k_folds 5
```
Set the number of folds using -k_folds. Please organize the dataset folder as mentioned above.

### Using WandB for logging
The implementation is integrated with the wandb api. Use the following parameters to configure the wandb api.
```code
-wandb True -wandb_project <wandb_project_name> -wandb_entity <wandb_entity_name> -wandb_api_key <wandb_api_key>
```
The wandb config properties can be found at https://wandb.ai/authorize after creating the project.

### **args

| arg | description | default |
| :----- | :------------- | :---------: |
| -model | 1{U-Net}; 2{U-Net_Deepsup}; 3{Attention-U-Net} | 2 |
| -model_name | Name of the run | "Model_v1" |
| -dataset_path | Path to folder containing dataset | "" |
| -output_path | Folder path to store output | "" |
| -training_mode | Training Mode: 'unsupervised' or 'weakly-supervised' | "unsupervised" |
| -train | To train the model | False |
| -test | To test the model | False |
| -predict | To predict a segmentation output of the model and to get a diff between label and output | False |
| -eval | Set this to true for running in production and just for evaluation | False |
| -pre_train | Set this to true to load pre-trained model | False |
| -create_vessel_diameter_mask | To create a vessel diameter mask for input predicted segmentation against GT | False |
| -predictor_path | Path to the input image to predict an output, ex:/home/test/ww25.nii | "" |
| -predictor_label_path | Path to the label image to find the diff between label an output | "" |
| -seg_path | Path to the predicted segmentation, ex:/home/test/ww25.nii | "" |
| -gt_path | Path to the ground truth segmentation, ex:/home/test/ww25.nii | "" |
| -dim | number of dimensions for creating diameter mask. Use 2 for 2D mask and 3 for 3D mask. | 2 |
| -save_img | Set this to true to save images in the /results folder | True |
| -recr_loss_model_path | Path to weights '.pth' file for unet3D model used to compute reconstruction loss | "" |
| -load_path | Path to checkpoint of existing model to load, ex:/home/model/checkpoint | "" |
| -checkpoint_filename | Provide filename of the checkpoint if different from 'checkpoint' | "" |
| -load_best | Specifiy whether to load the best checkpoiont or the last. Also to be used if Train and Test both are true. | True |
| -clip_grads | To use deformation for training | True |
| -apex | To use half precision on model weights | True |
| -cross_validate | To train with k-fold cross validation | False |
| -num_conv | Number of convolutional layers in each convolutional block of the encoder and decoder | 2 |
| -num_classes | Number of classes K, estimated and optimized by the WNet | 5 |
| -batch_size | Batch size for training | 15 |
| -num_epochs | Number of epochs for training | 50 |
| -learning_rate | Learning rate | 0.0001 |
| -patch_size | Patch size of the input volume | 32 |
| -stride_depth, stride_width, stride_length | Strides for dividing the input volume into patches in depth dimension (To be used during validation and inference) | 16, 28, 28 |
| -num_worker | Number of worker threads | 8 |
| -s_ncut_loss_coeff | loss coefficient for soft ncut loss | 0.1 |
| -reconstr_loss_coeff | loss coefficient for reconstruction loss | 1.0 |
| -mip_loss_coeff | loss coefficient for maximum intensity projection loss | 0.1 |
| -mip_axis | Set projection axis. Default is z-axis. use axis in \[x, y, z\] or 'multi' | z |
| -reg_alpha | loss coefficient for regularisation loss | 0.0 |
| -predictor_subject_name | subject name of the predictor image | "" |
| -radius | radius of the voxel | 4 |
| -sigmaX | weight for spation correlation in soft_ncut_loss calculation | 4 |
| -sigmaI | weight for pixel intensity correlation in soft_ncut_loss calculation | 10 |
| -init_threshold | Initial histogram threshold (in %) | 3 |
| -otsu_thresh_param | not used any more (Otsu post-processing replaced by calibrated binarisation, see above) | 0.1 |
| -vol_norm | training normalisation: False = per-patch maximum (paper), True = volume maximum | False |
| -resume | resume training from checkpointlast.pth | False |
| -detect_anomaly | enable torch.autograd anomaly detection (debugging) | False |
| -hf_subfolder | fold of a released HuggingFace model (fold0 ... fold4) | fold0 |
| -postprocessing_json | binarisation rule for -test / -predict | (none) |
| -postprocessing_variant | 3d (rule from 3D annotations) or 2d (MIP channel + vessel-volume prior) | 3d |
| -area_opening_threshold | parameter for morphological area-opening. Use 32 for unsupervised and 8 for weakly-supervised. | 32 |
| -footprint_radius | radius of structural footprint for morphological dilation | 1 |
| -fold_index | Fold Index for loading the model trained with cross validation | "" |
| -k_folds | Number of folds for K-fold cross validation | 5 |
| -wandb | Set this to true to include wandb logging | False |
| -wandb_project | Set this to wandb project name e.g., 'DS6_VesselSeg2' | "" |
| -wandb_entity | Set this to wandb project name e.g., 'ds6_vessel_seg2' | "" |
| -wandb_api_key | API Key to login that can be found at https://wandb.ai/authorize | "" |
| -train_encoder_only | Set this to True to train only the encoder | False |
| -with_mip | Set this to true to train with mip loss | False |
| -use_madam | Set this to true to use madam optimizer | False |
| -use_FTL | Set this to true to use FocalTverskyLoss for similarity loss | False |
| -use_mtadam | Set this to true to use mTadam optimizer | False |