# FLAME head model and DECA fitting code

## What each name means

- **FLAME** is the parametric 3D head model (shape, expression and pose).
- **DECA** is image-to-head reconstruction code that estimates FLAME parameters from a face image.

## Code and setup

- **FLAME:** `external/flame/` contains the official-site-linked PyTorch implementation. See [`external/flame/PROJECT_SETUP.md`](../../../external/flame/PROJECT_SETUP.md) for model access and setup.
- **FLAME texture fitting:** `external/FLAME_texture_fitting/` contains the photometric fitting repository. See [`PROJECT_SETUP.md`](../../../external/FLAME_texture_fitting/PROJECT_SETUP.md) for inputs and required assets.
- Third-party DECA source: `external/DECA/` (ignored by Git). Install the pinned revision:

```bash
git clone https://github.com/yfeng95/DECA.git external/DECA
git -C external/DECA checkout a11554ae2a2b0f3998cf1fa94dd4db03babb34a2
```

- FLAME assets: obtain the compatible **FLAME2020** model through the [official FLAME site](https://flame.is.tue.mpg.de/); DECA expects `generic_model.pkl` under `external/DECA/data/`.
- DECA weights and training requirements: [upstream DECA instructions](https://github.com/yfeng95/DECA#training) and [readiness audit](../../preparation/READINESS_AUDIT.md#flame-via-deca).
- Licensing requirements: [LICENSING.md](../../LICENSING.md).

## Inputs and outputs

DECA needs usable face images/crops. GMDCSA24 is only a candidate source in `data/GMDCSA24/`; face visibility and resolution have not been checked. DECA outputs FLAME face parameters and a reconstructed head mesh. The downloaded fall/seizure labels do not supervise head shape or facial expression.

## Status

The FLAME PyTorch source and FLAME texture fitting source are downloaded under their labeled folders in `external/`. Licensed FLAME geometry and texture assets remain gated by registration/license acceptance. DECA source and some support files are staged separately under the local GPU preparation folder, and DECA pretrained weights are not installed. No DECA fitting or FLAME training has run. Training DECA is distinct from training the FLAME model and requires prepared face images, landmarks, masks, identity grouping and a training configuration.
