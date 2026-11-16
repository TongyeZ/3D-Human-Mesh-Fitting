# Dataset labels and intended use

Updated 15 November 2026. This registry labels datasets, not model weights. Source folders and matching archives now have descriptive names; video filenames and split assignments are unchanged. Dataset labels below are planning metadata, not new ground-truth annotations.

## Local datasets

| Dataset ID | Intended pipeline | Role and preparation | Split status |
|---|---|---|---|
| GMDCSA24 | Anny-Fit / Multi-HMR + Anny; DECA face-crop candidate only | Primary pretrained inference and fitting pilot; no network training. 160 clips / 1365 sampled frames prepared; four actors. | Four actor-disjoint folds; 2 development / 1 validation / 1 test actor |
| MCFD | FLEX candidate | Proposed pretrained motion inference; not a supervised training set. 24 recordings / 8 camera videos each; inputs not prepared. | Not created; group all views and frames of each recording; verify actor IDs before actor splits |
| CAUCAFall | Unassigned pending suitability audit | Downloaded reserve dataset; no training/validation/test role assigned. Annotation files audited; model inputs not prepared. | Not created / not verified |
| EDF | Unassigned pending suitability audit | Downloaded reserve dataset; no training/validation/test role assigned. Annotation files audited; model inputs not prepared. | Not created / not verified |
| OCCU | Unassigned pending suitability audit | Downloaded reserve dataset; no training/validation/test role assigned. Annotation files audited; model inputs not prepared. | Not created / not verified |
| WU-SAHZU-EMU | Unassigned pending suitability audit | Downloaded reserve dataset; no training/validation/test role assigned. Annotation files audited; model inputs not prepared. | Not created / not verified |
| UBFC_FallDataset | Unassigned pending suitability audit | Downloaded reserve dataset; no training/validation/test role assigned. Archive annotations audited; not extracted. | Not created / not verified |

## GMDCSA24 split labels

The existing manifest calls the development partition `train`. In the current frozen-network pilot this means setup/debugging, not network training. Existing filenames/labels remain unchanged for compatibility.

| Fold ID | Development (`train`) actors | Validation actor | Test actor |
|---|---|---|---|
| fold01 | s3, s4 | s2 | s1 |
| fold02 | s1, s4 | s3 | s2 |
| fold03 | s1, s2 | s4 | s3 |
| fold04 | s2, s3 | s1 | s4 |

Every frame/crop inherits its source actor's partition within each fold. Preserve dataset ID, actor ID, clip ID, timestamp/frame index, fold and partition in future outputs. Fold-specific configurations must be frozen before examining outer-test results. The 867 duplicate candidates still require review.

## FLAME / DECA dataset status

No separate FLAME training dataset has been prepared. GMDCSA24 is only a candidate source of face crops: face visibility/resolution must be assessed on development data first. Any accepted crop must retain `dataset_id=GMDCSA24`, its actor/clip/frame provenance and its fold assignment. Do not label generated crops as independent people or as 3D ground truth.

## External datasets mentioned in planning — not part of our local training

| Name | Why mentioned | Current role |
|---|---|---|
| BEDLAM, Anny-One, ITW | Reported training sources of the released Multi-HMR–Anny checkpoint; ITW is a source category, not one local dataset | Pretraining provenance only; not downloaded into this preparation package and not required for frozen inference |
| Human3.6M | FLEX paper's supervised training/evaluation dataset | Not found in the inspected dataset directory; outside current downloaded-data-only scope |
| VGGFace2, BUPT-Balancedface, VoxCeleb2 | DECA's documented face training sources | Not found in the inspected dataset directory; outside current downloaded-data-only scope |
| 3DPW, NoW | Benchmarks suggested earlier | Not part of the current local-only pilot; no download or evaluation planned here |

Sources: [Multi-HMR pretrained models](https://github.com/naver/multi-hmr#pre-trained-models), [FLEX paper](https://arxiv.org/html/2105.01937v4), [DECA training](https://github.com/yfeng95/DECA#training).

## Output naming convention

For future runs, use `<dataset_id>/<pipeline>/<fold>/<partition>/<run_id>/`. Record source clip/frame identifiers in each result. For example: `GMDCSA24/anny-fit/fold01/test/run001/`. This is a convention, not a claim that these runs exist. No datasets should be pooled until their compatibility and split rules have been reviewed.

See `DATASET_REGISTRY.csv` for exact source locations, annotation status and next steps. See `READINESS_AUDIT.md` for missing software/model assets.

## Repository data locations

See [data/README.md](../data/README.md). Each local dataset has a named `data/<dataset_id>/` folder. GMDCSA metadata and splits are under `data/GMDCSA24/`; extracted images should be stored under `data/GMDCSA24/frames/<version>/images/`. Other dataset folders contain preparation notes only. Raw images, videos and crops are not uploaded.

## Annotation audit and Finder names

See [ANNOTATION_AUDIT.md](ANNOTATION_AUDIT.md) for local label coverage, missing training targets, and the old-to-new folder map. Stable dataset IDs above are retained for code and splits.
