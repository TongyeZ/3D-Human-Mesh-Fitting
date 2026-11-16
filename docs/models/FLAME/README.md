# FLAME head model and DECA fitting code

## What each name means

- **FLAME** is the parametric 3D head model (shape, expression and pose).
- **DECA** is image-to-head reconstruction code that estimates FLAME parameters from a face image.

## Code and setup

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

DECA source and some support files were staged outside this GitHub project under the local GPU preparation folder; neither the compatible FLAME model nor DECA pretrained weights are installed here. No DECA fitting or FLAME training has run. Training DECA is distinct from training the FLAME model and requires prepared face images, landmarks, masks, identity grouping and a training configuration.
