# Anny, FLEX and FLAME readiness audit

Audited 15 November 2026. This records observed local state and preparation options; it is not a claim that GPU inference or training has run.

Dataset names, intended pipelines, partition meanings and local-versus-external status are explicitly labeled in [DATASETS.md](DATASETS.md) and [DATASET_REGISTRY.csv](DATASET_REGISTRY.csv).

## Decision

No pipeline is ready for network training today. The closest runnable experiment is pretrained Anny/Multi-HMR inference, followed by Anny-Fit refinement once GPU dependencies and assets are installed. Anny and FLAME are parametric body/head representations; training an image predictor that uses them is different from fitting their parameters to one image. No network training is needed for the planned first pilot.

The prior Mac-port proposal was not implemented. The existing project still uses the CUDA Anny-Fit integration.

## What is already available

- Existing project: `PROJECT_ROOT`.
- GMDCSA-24: 160 clips (81 daily activity, 79 fall), four actors, 1,365 RGB PNG samples at 1 Hz.
- Four actor-disjoint folds, per-fold development/validation/test actors: `(3,4)/2/1`, `(1,4)/3/2`, `(1,2)/4/3`, `(2,3)/1/4`.
- Fresh validation completed successfully: manifest/frame hashes, coverage and exact duplicate checks; 867 heuristic near-duplicate candidates still need review. These are candidates, not confirmed duplicates.
- All 11 local preparation tests passed again. These do not validate the neural models or CUDA runtime.
- Eight development images and Anny-Fit configuration are prepared; no fitted meshes or trained checkpoints exist in the inspected project.
- MCFD is already downloaded: 24 recording folders, each with eight camera AVI files (192 videos). Only video files were found in that folder. It is a candidate for FLEX inference, not a prepared training set. A metadata check on the first recording found differing frame counts across cameras; synchronization cannot be assumed from matching filenames/frame indices.
- Other local datasets include CAUCAFall, EDF, OCCU and WU-SAHZU-EMU, plus a UBFC archive. Their local annotation files have now been inspected; see [ANNOTATION_AUDIT.md](ANNOTATION_AUDIT.md) for coverage and limitations. None is directly ready for the three proposed model-training pipelines.

## Anny / Multi-HMR / Anny-Fit

**Present:** pinned Anny-Fit source `b03ec1920e3ad16828a40940338b401387e9d631`, preprocessing environment, split manifests and evaluation scripts.

**Missing:** PyTorch and the fitting dependencies in the project interpreter; all five upstream submodules; 13 files required by the local model preflight; additional on-demand depth/VLM/body assets. The Anny-Fit GPU adapter remains unvalidated end to end. The Mac has Apple graphics, not NVIDIA CUDA.

**Acquire now:** use the [official Anny-Fit installation instructions](https://github.com/naver/anny-fit/blob/b03ec1920e3ad16828a40940338b401387e9d631/INSTALL.md) and [public checkpoint script](https://github.com/naver/anny-fit/blob/b03ec1920e3ad16828a40940338b401387e9d631/scripts/download_checkpoints.sh).

Public checkpoint filenames:

- `multiHMR_672_L_anny.pt`
- `sam2.1_hiera_large.pt`
- `hrnet_w48_coco_wholebody_384x288_dark-f5726563_20200918.pth`
- `hrnetv2_w18_coco_wholebody_hand_256x256_dark-a9228c9c_20210908.pth`

Manual acquisition/preparation:

- CameraHMR registration/download: `cam_model_cleaned.ckpt`, `densekp.ckpt`, `model_final_f05665.pkl`, `vitpose_backbone.pth`, and joint-regressor/conversion files `J_regressor_coco_hip_smpl.npy`, `smplx2smpl.pkl`, `downsample_mat.pkl`.
- SMPL registration/download: `SMPL_NEUTRAL.pkl`.
- ViTPose source checkpoint, then its model-splitting step to produce `vitpose_huge_wholebody.pth`.
- UniDepthV2, Qwen2.5-VL-7B and the compatible Anny assets are additional dependencies. Cache versions selected by the pinned pipeline; the 13-file check alone is insufficient.

These support inference/fitting. GMDCSA's clip-level Fall/ADL labels do not supervise body shape or 3D pose. Training/fine-tuning Multi-HMR would additionally require a defined loss, compatible labels or carefully reviewed pseudo-labels, a training loader and independent validation. Generating pseudo-labels is a separate experiment; it does not establish 3D accuracy. The model representation Anny itself is not a network to train on these videos.

## FLEX

**Downloaded this audit:** official source at `source/FLEX`, commit `79d6d0a91941b76075d504043fc80646ac1f1878`. Demonstration videos are Git LFS pointer files, not downloaded video payloads; they are unnecessary for source preparation. No FLEX weights or training data were downloaded.

**Acquire now:** the pretrained checkpoint from the [official README](https://github.com/BrianG13/FLEX#data): [checkpoint download](https://drive.google.com/file/d/1rJMh6SzzsjU4pAMq9bg4ssnUgyx1bF_Q/view). Upstream names its example `4_views_mha64_gt.pth`. It uses ground-truth 2D inputs; performance on estimated detections must be treated separately. The link is referenced by upstream, but the binary download was not verified in this audit.

**Prepare your existing data:** use MCFD only after verifying camera synchronization, matching person identities across views, selecting the view count required by the checkpoint, extracting temporal 2D keypoints/confidences, and implementing the expected joint mapping/normalization. Do not reuse Anny's 1-Hz independent-image sampling as a FLEX motion sequence without a separately justified protocol. FLEX outputs skeleton motion, not a surface mesh.

**Training blocker:** the [paper](https://arxiv.org/html/2105.01937v4#A5) trains on Human3.6M using 3D joint and rotation supervision. Its training subjects are S1/S5/S6/S7/S8; S9/S11 are testing subjects. Those annotations are not available in the inspected MCFD folder. The official loader expects `cameras.h5`, `new_data_h36m.npz` and `new_data_h36m_angles.npz` for the documented 20-joint configuration, plus variant-specific 2D files. The authors link a data archive, but it is an additional dataset and was not downloaded under your existing-data-only constraint. Without equivalent supervision, original FLEX training is not ready.

**Environment blocker:** the released environment pins Python 3.6.11, PyTorch 1.4 and CUDA 10.0, and includes an author-specific prefix. Select a compatible GPU/container or validate an environment update; do not assume this file will install unchanged on a modern GPU server. The README describes CPU evaluation, but that path was not run here.

## FLAME via DECA

**Downloaded this audit:** official DECA source at `source/DECA`, commit `a11554ae2a2b0f3998cf1fa94dd4db03babb34a2`, including head template, landmark embedding, masks and displacement support files. The FLAME model and DECA weights are not included.

**Acquire now:**

1. Register at [FLAME](https://flame.is.tue.mpg.de/) and obtain **FLAME2020.zip**, as requested by DECA's [fetch script](https://github.com/yfeng95/DECA/blob/master/fetch_data.sh). Extract `generic_model.pkl` to `DECA/data/`. Do not substitute FLAME 2023/Open without validating parameter-basis compatibility with this checkpoint.
2. Obtain the official [DECA pretrained weights](https://drive.google.com/file/d/1rp8kdyLPvErw2dTmqtjISRVvQLj6Yzje/view) and place as `DECA/data/deca_model.tar`. The upstream script identifies this file; binary accessibility was not verified here.
3. Face-detector weights may be fetched on first use; include them when preparing an offline GPU host. Albedo assets are optional for a geometry-only demo with texture disabled, but needed for the relevant textured/photometric training configuration.

**Prepare your existing data:** inspect development frames for visible, sufficiently resolved faces; create face crops with source actor/clip IDs and preserve actor-held-out splits. No face crops or face-quality audit were prepared in this turn. Distant, blurred or occluded faces may not support a meaningful face-shape experiment.

**Training blocker:** DECA training is separate from FLAME model training. The [DECA training instructions](https://github.com/yfeng95/DECA#training) use face datasets (VGGFace2, BUPT-Balancedface and VoxCeleb2), landmark/skin-mask preprocessing and face-recognition weights. The downloaded loaders/configs contain the authors' `/ps/scratch/...` paths. Training on your videos needs a custom loader, identity-grouped face samples, preprocessing, a loss configuration and validation; four actors are a very small basis for generalizable learning. Paired 3D scans are not required for DECA's image-based training, but the present raw clips are not training-ready. Learning the FLAME representation itself would require a different scan-based project.

## First session on an NVIDIA machine

Use separate environments for Anny-Fit, FLEX and DECA. Record the GPU model, VRAM, driver and installed package versions. Resolve dependencies and model assets, run one development sample end to end, confirm real numeric/mesh outputs and measure memory/runtime, then expand to a small development batch. Freeze protocols before evaluating test actors. A GPU alone does not resolve missing training targets or dataset adapters.

Continue using only downloaded research datasets unless you decide to broaden scope. No new benchmark dataset, large model checkpoint, account registration, training job or CUDA installation was performed in this audit.

## Audit artifacts

- `audit/data-validation/`: fresh validation results and duplicate candidates.
- `audit/anny-doctor.json`: current dependency/checkpoint preflight.
- `audit/source-versions.json`: downloaded source commits and acquisition status.
- Existing project `reports/STATUS.md` and `docs/GPU_SETUP.md`: original prepared pipeline and GPU handoff.
