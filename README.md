# 3D Human Mesh Fitting

Use MEGA or SMPL-X to turn a video into 3D meshes, then classify each person's movement. The [classification head](pipeline/classification_head/README.md) supports standing, sitting and lying down from a single pose. Transitions such as getting up and falling down require video.

| Starting point | Command to run |
|---|---|
| Video or photo, want predictions directly | [Run the full pipeline](#run-the-full-pipeline) |
| Video, want OBJ files first | [Generate 3D meshes](#1-generate-3d-meshes) |
| Already have meshes | [Classify an existing run](#2-classify-an-existing-run) |
| Want a mesh-only MP4 | [Render a preview](#3-render-a-preview-optional) |

## Terminal setup

Run from the repository root after the [first-time setup](#first-time-setup). The examples use the configured `mega` Conda environment and the separate SMPLify-X interpreter. Keep the same terminal open so the later commands can reuse the variables. Set only the input paths you need. Each `--out` must be a new directory. Run the `OUT=...` line again before repeating a command.

```bash
conda activate mega
python -m pipeline.classification_head.download
VIDEO="/path/to/clip.mp4"
IMAGE="/path/to/photo.jpg"
OUT="results/demo-$(date +%Y%m%d-%H%M%S)"
```

## Run the full pipeline

Choose one command. Each runs fitting and classification together, so you can skip stages 1 and 2.

**Video with MEGA**

```bash
python -m pipeline.classification_head "$VIDEO" --backend mega --out "$OUT/mega-full"
```

**Video with SMPL-X**

```bash
python -m pipeline.classification_head "$VIDEO" --backend smplx --out "$OUT/smplx-full"
```

**Still image with MEGA**

```bash
python -m pipeline.classification_head "$IMAGE" --backend mega --out "$OUT/photo"
```

For a still image with SMPL-X, change `--backend mega` to `--backend smplx`. Each output contains `fit/meshes/`, `fit/run.json`, `fit.log` and the prediction files. For example, inspect the first few MEGA results with `head -n 6 "$OUT/mega-full/predictions.csv"`.

## 1. Generate 3D meshes

Choose **one** fitter. Both commands set `RUN` for the next stage. They write one OBJ per detected person per sampled frame into `$RUN/meshes/` and record the run metadata in `$RUN/run.json`.

### MEGA

```bash
RUN="$OUT/mega"
python pipeline/mega_video.py --video "$VIDEO" --device cpu --out "$RUN"
```

MEGA processes every frame and also writes `frames.jsonl`. On macOS use the mesh-only command above. The optional `--overlay` requires Linux with EGL.

### SMPL-X with OpenPose

```bash
RUN="$OUT/smplx"
external/smpl/smplifyx-env/bin/python pipeline/smplx_openpose_video.py \
  --video "$VIDEO" --device cpu --frame-stride 1 --skip-video --out "$RUN"
```

`--skip-video` skips Blender and still exports meshes. Dense CPU fitting can take hours. Add `--max-frames 1` for a quick posture check. Keep `--frame-stride 1` for action recognition.

## 2. Classify an existing run

If you just ran stage 1, keep `RUN` as set above. To reuse a previous run instead, set `RUN` to its **directory containing `run.json`**. The classifier detects the fitter and reads the existing meshes without fitting them again.

For example, to use an earlier run, set `RUN="results/mega/example-run"`.

```bash
ACTIONS="$OUT/actions"
python -m pipeline.classification_head "$RUN" --out "$ACTIONS"
head -n 6 "$ACTIONS/predictions.csv"
cat "$ACTIONS/summary.json"
```

Choose a fresh `ACTIONS` directory for each run. If the neutral model is outside the default location, add `--body-model /path/to/neutral-model.npz` to the classification command. Use the matching SMPL-H model for MEGA or SMPL-X model for SMPLify-X.

For one exported OBJ, specify the backend explicitly.

```bash
python -m pipeline.classification_head /path/to/person.obj \
  --backend mega --out "$OUT/one-pose"
```

| Output | What to inspect |
|---|---|
| `predictions.csv` | Frame, timestamp, person index, mobility, activity, selected action and scores |
| `predictions.jsonl` | OBJ filename and per-class scores for programmatic use |
| `summary.json` | Frame coverage, action counts and time segments |

The mobility model needs 30 consecutive single-person frames. The daily activity model needs 100. Sparse samples and multiple detections yield posture-only results. See the [label list and limitations](pipeline/classification_head/README.md#hospital-activity-vocabulary). False fall predictions are possible. This research prototype is unsuitable for patient alarms.

## 3. Render a preview (optional)

Blender and OpenCV are required only for this preview when working from existing meshes. Use the `RUN` from stage 1 or 2. For the combined MEGA command, first set `RUN="$OUT/mega-full/fit"`. The command reads the playback rate from the run metadata and accounts for the SMPL-X frame stride.

```bash
FPS=$(python - "$RUN/run.json" <<'PY'
import json, sys
with open(sys.argv[1]) as stream:
    run = json.load(stream)
print(run["fps"] if "fps" in run else run["source_fps"] / run["frame_stride"])
PY
)
pipeline/frames-to-video --input "$RUN/meshes" --output "$RUN/preview.mp4" --fps "$FPS"
```

## Verify the installation

```bash
python -m unittest pipeline.classification_head.test_action -v
python pipeline/mega_video.py --help
external/smpl/smplifyx-env/bin/python pipeline/smplx_openpose_video.py --help
python -m pipeline.classification_head --help
```

## Optional dataset preparation

Skip this step for a single video or image. To group an existing clip manifest by activity, supply a JSONL file with `clip_id` and either `activity` or `label` on each row.

```bash
python data/data_setup.py --manifest "GMDCSA24=/path/to/clips.jsonl" --out "$OUT/manifests"
```

See the [pipeline guide](pipeline/README.md) for split checks and frame extraction.

## First-time setup

For raw media, initialize the third-party code in a fresh Git checkout.

```bash
git submodule update --init
```

Follow the [MEGA setup](external/mega/MEGA_SETUP.md) or [SMPL-X setup](external/smpl/SETUP.md) for the fitter environment, licensed body models and other assets. Apply the relevant source patches below before building the fitter. For existing meshes you can skip the fitters, use Python 3.9 or newer in a separate environment, and omit `conda activate mega` above.

```bash
python -m pip install -r pipeline/classification_head/requirements.txt
python -m pipeline.classification_head.download
```

The download command fetches only the two action classifiers. It verifies existing copies. Keep source media, fitted meshes and person-level results local.

To reproduce the local MEGA CPU changes on a fresh checkout, run these commands from the project root.

```bash
git -C external/mega/MEGA apply "$PWD/external/patches/mega.patch"
cp -R external/mega/Mesh-VQ-VAE/mesh_vq_vae external/mega/MEGA/
git -C external/mega/MEGA apply "$PWD/external/patches/mesh-vq-vae.patch"
```

For the local Apple Silicon OpenPose build, initialize its dependencies and apply the macOS build changes before configuring CMake.

```bash
git -C external/smpl/openpose submodule update --init
git -C external/smpl/openpose/3rdparty/caffe checkout 1807aadafc934a2a1341021620981cb1ec526b83
git -C external/smpl/openpose apply "$PWD/external/patches/openpose.patch"
git -C external/smpl/openpose/3rdparty/caffe apply "$PWD/external/patches/caffe.patch"
```
