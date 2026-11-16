# Research and experiment decisions


## Anny versus Anny-Fit

[Human Mesh Modeling for Anny Body](https://arxiv.org/html/2511.03589v1)
introduces a differentiable MakeHuman-derived body representation. Shape uses
interpretable blendshape controls; articulation uses skinning. A body model alone
does not estimate pose from a photograph. The paper's scan fitting and HMR benchmark
results are not measurements on this dataset. Its semantic controls should not be
treated as verified identity attributes. The original topology/rig and current API
defaults differ, so pose conventions must be explicit.

[Anny-Fit](https://arxiv.org/html/2605.04728v1) refines image-derived initialization
with keypoint, shape and scene cues. This pilot uses independent single images and
the released Multi-HMR initialization path. Per-image parameter optimization is
permitted at test time; it is not network fine-tuning. No other frame of the same
actor is used as an inference input or for temporal smoothing. The paper's gains
and timing are not assumed here. Heavy occlusion, horizontal poses and inaccurate
initialization are important failure cases. The released demo has 100/100/200
optimization epochs, whereas the paper describes 50/100/200 iterations for its
Multi-HMR setup. We preserve the released demo configuration and record its hash;
we do not label this exact paper reproduction.

## Sources and compatibility

- [Anny source](https://github.com/naver/anny): inspected current main
  `8f35dc2` and historical revision `ff262ebfb5c947f39c5f363282120c29aa4f7eed`
  (package version 0.3.1, 2026-04-09). Historical factory supports
  `default_pose_parameterization='root_relative_world'`, required by Anny-Fit.
  This is a source-checked compatibility candidate, not a GPU-validated lock.
- [Anny-Fit source](https://github.com/naver/anny-fit/tree/b03ec1920e3ad16828a40940338b401387e9d631):
  pinned at `b03ec1920e3ad16828a40940338b401387e9d631`.
- [Official installation](https://github.com/naver/anny-fit/blob/b03ec1920e3ad16828a40940338b401387e9d631/INSTALL.md)
  and [installer](https://github.com/naver/anny-fit/blob/b03ec1920e3ad16828a40940338b401387e9d631/scripts/install.sh):
  Python 3.10, torch 2.5.1/cu121, NumPy below 2, compiled vision packages.
- [GMDCSA-24 paper](https://pmc.ncbi.nlm.nih.gov/articles/PMC11416611/)
  and [dataset release](https://doi.org/10.5281/zenodo.11489420).
  The local files, not inconsistent summary counts in secondary descriptions,
  determine this pilot's inventory: 81 ADL and 79 Fall clips, 160 total.

## Scope

The prepared pilot uses the existing GMDCSA-24 download, actor-held-out evaluation and pretrained inference before any fine-tuning. Other downloaded datasets remain separate until their suitability is reviewed.

## Fixed protocol

| Fold | Train actors | Validation actor | Test actor |
|---|---|---|---|
| 1 | 3, 4 | 2 | 1 |
| 2 | 1, 4 | 3 | 2 |
| 3 | 1, 2 | 4 | 3 |
| 4 | 2, 3 | 1 | 4 |

Every actor's clips, frames, future crops, augmentations and pseudo-labels inherit
the same assignment within a fold. Different folds are independent experiments;
never reuse a fine-tuned checkpoint trained on that fold's test actor. Keep the
baseline frozen. If tuning per fold, use only its training/validation actors;
freeze all four configurations before revealing test results. A single cyclic
validation actor is intentionally simple and high-variance; nested validation
across all remaining actors can be a later predeclared extension.

This is actor-disjoint, not environment-disjoint (actors 2 and 3 share a room).
Unknown session IDs remain null; actor grouping encloses all local recordings.
File hashes reject byte-identical cross-actor clips. Decoded pixel hashes reject
identical sampled frames across actors; dHash screening flags possible re-encoded
duplicates for review. This cannot prove identity labels are correct or rule out
all visually altered duplicates. Resolve flagged candidates before final testing.

Use deterministic 1 Hz sampling, full frame, no learned preprocessing, no resizing
or crop at this stage. Keep exact PTS, frame index and identity coordinate transform.
Clip Fall/ADL labels describe the recording and are not frame-level posture truth.
Duration text is retained as source metadata; decoder timestamps control sampling.

## Evaluation and next experiments

Report all selected images, including missing detections and failed fits. Summarize
per actor, clip and clip label; report actor/clip macro failure rates to reduce
long-video dominance. Review horizontal posture, occlusion and bed/chair contact
manually without assigning unverified frame labels from descriptions. Collect
independent 2D annotations for reprojection/IoU, with original image coordinates,
joint mapping and visible-joint masks recorded. Fitting cues are pseudo-labels,
not independent accuracy ground truth. Record fit/render runtime separately from
upstream preprocessing. With four actors, report fold scores and spread; do not
treat thousands of correlated frames as thousands of independent subjects.

No ground-truth 3D joints, meshes, calibrated cameras or masks were found. MPJPE,
PA-MPJPE, PVE and novel-view scores are therefore not reported. Texture, facial
expression and Gaussian reconstruction remain later work; the inspected demo
excludes face/finger/toe optimization. Fine-tuning requires a specified training
objective and suitable annotations, train-only pseudo-label generation, independent
validation, and a new experiment version. No training command is disguised as an
implemented learning method.
