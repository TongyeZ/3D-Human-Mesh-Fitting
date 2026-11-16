# FLEX: multi-view 3D pose model

## Code and setup

- Project integration: not implemented yet.
- Third-party source: `external/FLEX/` (ignored by Git). Install the pinned revision:

```bash
git clone https://github.com/BrianG13/FLEX.git external/FLEX
git -C external/FLEX checkout 79d6d0a91941b76075d504043fc80646ac1f1878
```

- Paper and training details: [FLEX paper](https://arxiv.org/html/2105.01937v4).
- Environment, pretrained weight reference and data requirements: [readiness audit](../../preparation/READINESS_AUDIT.md#flex).

## Inputs and outputs

FLEX expects a temporal sequence of 2D joint coordinates and confidences from multiple views and returns 3D skeleton motion. MCFD is under `data/MCFD/` in the dataset registry; it contains 192 camera videos, but view synchronization, person matching, 2D pose extraction and a loader are not prepared. FLEX output is a 3D skeleton, not a surface mesh.

## Status

Source is documented but not checked into this project. No compatible FLEX inputs, checkpoint or FLEX environment is installed here. The supervised training targets used by the paper are not present in the downloaded MCFD videos, so training is not ready. FLEX inference on compatible existing videos is a separate future setup task.
