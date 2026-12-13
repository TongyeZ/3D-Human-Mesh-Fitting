# MEGA and SMPL-H setup

All paths below are relative to the project root. Run MEGA commands from `external/mega/MEGA/`.

## Downloaded and installed

- MEGA source: `external/mega/MEGA/`
- Mesh-VQ-VAE source: `external/mega/Mesh-VQ-VAE/`; its `mesh_vq_vae/` package is copied into the MEGA checkout where MEGA imports it.
- MEGA mesh decoder: `external/mega/MEGA/checkpoint/MESH_VQVAE/mesh_vqvae_54` (downloaded from the authors' Zenodo record and MD5-verified).
- HRNet W48 pose weights: `external/mega/MEGA/body_models/pose_hrnet_w48.pth` (from HRNet's official model folder).
- Mesh template and connection matrices: `external/mega/MEGA/body_models/template.ply` and `external/mega/MEGA/body_models/ConnectionMatrices/`.
- Human3.6M joint regressor: `external/mega/MEGA/body_models/J_regressor_h36m.npy`.
- Conda environment `mega`: Python 3.9, PyTorch/torchvision/torchaudio 2.4.0, MEGA's pinned `requirements.txt`, and PyTorch3D 0.7.8 built from the official source for macOS arm64.
- Default MEGA HRNet checkpoint: `external/mega/MEGA/checkpoint/CVQMAE/mega_hrnet` (downloaded from the authors’ Zenodo record; MD5 verified: `6a6bf3939d6dbeef15bee75cee095a03`).

Activate the environment with:

```bash
conda activate mega
```

## SMPL-H model needs your MANO account

MEGA uses the **Extended SMPL+H model (used in AMASS)**, not a plain SMPL-only file. MANO requires you to register and agree to its model license, so I could not download that gated model for you. After you obtain it from the MANO site, place `smplh.tar.xz` here:

```text
external/mega/MEGA/body_models/smplh.tar.xz
```

Then extract it inside `external/mega/MEGA/body_models/` so MEGA can find `smplh/neutral/model.npz`. Keep the neutral directory; the MEGA README also says to rename the male and female folders to `m` and `f`. The archive supplies the 24-joint regressor used by the project; extract `J_regressor.npy` from `smplh/m/model.npz` and save it as `external/mega/MEGA/body_models/J_regressor_24.npy`.

## Platform note

This machine is Apple Silicon macOS. PyTorch3D was installed from source without CUDA. The prebuilt PyTorch3D archive in MEGA's README is Linux-only. MEGA's `demo.py` also passes `device='cuda'` directly to YOLO, so the demo is not ready to run on this Mac as-is; use a Linux/NVIDIA machine for the authors' intended CUDA setup or adapt the inference code for a non-CUDA device.

Only the default HRNet model weights are included. The ResNet, ViT, and standalone VQ-MAE variants and MEGA's training/evaluation datasets are not needed for the default demo and were not downloaded.
