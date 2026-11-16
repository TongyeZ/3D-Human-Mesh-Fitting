# Anny: body model, Multi-HMR and Anny-Fit

## What each name means

- **Anny** is the parametric human body representation used for the fitted body shape and pose.
- **Multi-HMR** is the pretrained image model that predicts body parameters from a picture.
- **Anny-Fit** is the fitting/refinement pipeline that initializes from Multi-HMR and optimizes against an image.

## Code and setup

- Project adapter and preprocessing: `pilot/` and `scripts/run_official_fit.py`.
- Third-party fitting code: `external/anny-fit/` (ignored by Git; clone and checkout using [GPU_SETUP.md](../../GPU_SETUP.md)).
- Full install, model assets, preflight and one-image run: [GPU_SETUP.md](../../GPU_SETUP.md).
- Licensing: [LICENSING.md](../../LICENSING.md).

## Inputs and outputs

Input images and actor-separated folds: `data/GMDCSA24/frames/` and `data/GMDCSA24/splits/`. Local videos/frames and fit runs are Git-ignored. The fitting output includes fitted parameters, mesh vertices/faces, OBJ meshes and rendered overlays when a successful GPU fit runs.

## Status

Preprocessing and inference preparation exist. The required GPU dependencies, upstream submodules and body/model checkpoints are not installed in this repository checkout. No mesh fitting or network training has run. The GMDCSA24 labels are activity labels, not 3D body targets; the immediate experiment is pretrained inference and per-image fitting, not predictor training.
