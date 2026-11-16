# 3D Human Mesh Fitting

Research preparation for Anny, FLEX and FLAME. The implemented pilot prepares GMDCSA-24 images for Anny-Fit with pretrained Multi-HMR initialization. FLEX and DECA are at source/download preparation stage. No neural-model training or mesh-fitting results are claimed.

- [Data folders by source dataset](data/README.md)
- [Dataset labels and roles](preparation/DATASETS.md)
- [Dataset registry](preparation/DATASET_REGISTRY.csv)
- [Readiness audit and download checklist](preparation/READINESS_AUDIT.md)
- [GPU setup](docs/GPU_SETUP.md)
- [Model setup guides](docs/models/README.md) — separate setup and code locations for Anny, FLEX and FLAME/DECA
- [Current pilot status](reports/STATUS.md)

Videos, extracted images, model weights and third-party repositories must be obtained separately. Paths such as `DATASET_ROOT`, `PROJECT_ROOT` and `PREPARATION_ROOT` in archived audit records are portable placeholders, not configured filesystem locations. Set your own paths before executing commands. Downloaded external code remains governed by its upstream license; see [licensing notes](docs/LICENSING.md).

## Model folders and setup

Use [`docs/models/`](docs/models/README.md) to find the setup, code location, data inputs, and current readiness for each model. The actual third-party source checkouts are installed under `external/` and are excluded from Git; model setup instructions and pins are tracked here.

The audit's `source/FLEX` and `source/DECA` references describe local-only source checkouts. To acquire the same revisions separately:

```bash
git clone https://github.com/BrianG13/FLEX.git external/FLEX
git -C external/FLEX checkout 79d6d0a91941b76075d504043fc80646ac1f1878
git clone https://github.com/yfeng95/DECA.git external/DECA
git -C external/DECA checkout a11554ae2a2b0f3998cf1fa94dd4db03babb34a2
```

FLEX demonstration-video payloads use Git LFS. They are optional for source preparation.

## GMDCSA-24 single-image pilot

This workspace implements dataset inspection, actor-disjoint splits, RGB frame
preprocessing, content audits, an official Anny-Fit integration and evaluation.
See `reports/STATUS.md` for what actually ran. Prepared inference inputs are not
mesh results. No model training or fine-tuning has occurred.

## Open in VS Code

Open `3D Human Mesh Fitting.code-workspace` in this folder. The workspace selects
`.venv/bin/python`; use Terminal → Run Task → Test pilot for automated checks.
The observed source dataset is outside the project and remains unchanged:

```text
DATASET_ROOT/GMDCSA24 - Human Fall Detection in Videos
```

## Local environment

Python 3.10.5 was observed on this Mac. The preprocessing dependencies are pinned
in `requirements.txt`; PyAV supplies video decoding without a separate ffmpeg CLI.
For a fresh environment:

```bash
cd "$HOME/Desktop/Sentient Lab/3D Human Mesh Fitting"
python3 -m venv .venv
.venv/bin/python -m pip install -r requirements.txt
.venv/bin/python -m unittest discover -s tests -v
.venv/bin/python -m pilot.cli doctor
```

The module commands work directly from the project directory; no editable install
is required. The preprocessing environment intentionally excludes the much larger
GPU stack. Do not mix its NumPy 2 environment with Anny-Fit's NumPy 1 environment.

## Reproduce dataset preparation

Output directories are immutable: commands refuse to overwrite them. The delivered
`v1` artifacts are already generated. These exact commands use `v2` to reproduce
them without replacing `v1`; choose another new suffix for subsequent runs:

```bash
export GMDCSA_ROOT="$HOME/Desktop/Sentient Lab/monitoring_dataset/GMDCSA24 - Human Fall Detection in Videos"
.venv/bin/python -m pilot.cli inspect --root "$GMDCSA_ROOT" --out data/GMDCSA24/manifests/v2
.venv/bin/python -m pilot.cli split --clips data/GMDCSA24/manifests/v2/clips.jsonl --out data/GMDCSA24/splits/v2
.venv/bin/python -m pilot.cli extract --root "$GMDCSA_ROOT" \
  --clips data/GMDCSA24/manifests/v2/clips.jsonl --splits data/GMDCSA24/splits/v2/splits.jsonl \
  --out data/GMDCSA24/frames/v2 --hz 1
.venv/bin/python -m pilot.cli validate --clips data/GMDCSA24/manifests/v2/clips.jsonl \
  --splits data/GMDCSA24/splits/v2/splits.jsonl --frames data/GMDCSA24/frames/v2/frames.jsonl \
  --out reports/validation-v2
```

Inspection hashes every clip and decodes its first frame. Extraction sequentially
decodes the complete clip, checks timestamps/frame counts, and samples at 1 Hz using
presentation timestamps (first frame at/after each threshold). It preserves the
original RGB resolution, no crop, no resize, lossless PNG. A frame manifest records
source clip hash, frame index, timestamp, PTS/time base, image/pixel hashes and image
coordinates. Failures stop the command; an incomplete directory is never silently
reused. `decode_validation.jsonl` is written only after all clips finish.

`splits.jsonl` contains four folds, two training actors, one validation actor and
one test actor per fold. `frame_splits.jsonl` inherits those clip assignments.
`counts.csv` gives split diagnostics. `validate` checks ownership, coverage, hashes
and cross-actor duplicate pixels and emits near-duplicate candidates for review.
Do not balance or randomly split frames across actors. Exact checks do not guarantee
absence of every re-encoded duplicate; see `docs/RESEARCH.md` for limitations.

## Prepare inference and run fitting

The official source is under `external/anny-fit` if installed with this workspace.
Its submodules and checkpoints are intentionally not bundled. `doctor` identifies
missing components without loading body assets. To prepare eight training examples:

```bash
.venv/bin/python -m pilot.cli doctor --repo external/anny-fit
.venv/bin/python -m pilot.cli prepare --frames data/GMDCSA24/frames/v1/frames.jsonl \
  --splits data/GMDCSA24/splits/v1/splits.jsonl --repo external/anny-fit \
  --out data/GMDCSA24/runs/train-preview-2 --fold 1 --partition train --limit 8
.venv/bin/python -m pilot.cli contact-sheet --run data/GMDCSA24/runs/train-preview-2 \
  --out reports/train-inputs-2.png
```

Selection alternates actor/class groups and prioritizes distinct clips. Use `--limit
0` for all images. Each fit still receives one RGB image, with experts operating on
that image only. Follow **`docs/GPU_SETUP.md`** for exact Linux setup, registered
assets, preflight, fit and evaluation commands. Review **`docs/LICENSING.md`** first.
The integration is source-checked and its preparation is locally tested; full GPU
inference remains unvalidated until those requirements are met.

For final tests, first freeze fitting hyperparameters using only training/validation
data. Pass that saved YAML with `prepare --partition test --protocol PATH_TO_YAML`.
This must be an actual chosen file; the command records its hash and substitutes
only run-specific paths/logger settings. Predeclare sample coverage and keep all
failures in the denominator. Freeze all folds before inspecting outer-test metrics.

## Evaluate honestly

Prepared but unrun inputs can be summarized explicitly:

```bash
.venv/bin/python -m pilot.cli evaluate --selected data/GMDCSA24/runs/train-preview/selected.jsonl \
  --out reports/not-run-summary-2
```

After GPU inference, add `--results RUN/results.jsonl`. Successful entries must have
real mesh and overlay files. Missing entries are `not_run`; failures do not disappear
from summary denominators. `fit_render_seconds` excludes expert preprocessing.
The result includes per-actor, per-clip and ADL/Fall breakdowns.

Independent 2D labels can be supplied with `--annotations annotations.jsonl
--predictions predictions.jsonl`. Each row joins on `sample_id`. Annotation rows
require `source: "independent_manual"`, `coordinate_space: "original_image_pixels"`,
`joint_names` and `keypoints: [[x,y,visible], ...]`. Prediction rows require the same
coordinate space/joint names, `keypoints: [[x,y], ...]`. Optional `mask_path` values
are relative to each respective JSONL directory and must be full-resolution masks.
The evaluator reports visible-joint mean pixel error and silhouette IoU only when
these are available. The Anny→evaluation joint mapping and manual annotation effort
remain to be supplied; we do not invent them. Pseudo-label agreement is not accuracy.

No 3D ground truth was found, so MPJPE/PA-MPJPE/PVE are intentionally absent. Fall/ADL
is a clip label, not a frame posture label. Textures, facial expression fitting,
hospital-dataset evaluation and Gaussian avatars are subsequent experiments.

## Workspace map

| Location | Purpose |
|---|---|
| `pilot/` | Inspection, splits, frames, validation, inference bridge, evaluation CLI |
| `tests/` | Failure checks and synthetic-video end-to-end test |
| `scripts/` | GPU installer preparation and mesh-export integration |
| `data/GMDCSA24/manifests`, `data/GMDCSA24/splits` | Versioned source metadata and fold assignments |
| `data/GMDCSA24/frames` | Images, decode validation and frame manifests (large; Git ignored) |
| `data/GMDCSA24/runs` | Isolated inference input/output folders (Git ignored) |
| `reports/` | Observed status, test output, audits and input contact sheet |
| `docs/` | Research, protocol, sources, setup and licenses |
| `docs/models/Anny/` | Anny body model, Multi-HMR predictor, Anny-Fit source and setup |
| `docs/models/FLEX/` | FLEX source, environment, input data and setup |
| `docs/models/FLAME/` | FLAME model assets and DECA code, setup and face data |

The source dataset is never edited. Existing target files are checked before
installation and preserved. No restricted model checkpoints are included. To move
hosts, recreate run folders so upstream absolute paths are rebuilt correctly.
