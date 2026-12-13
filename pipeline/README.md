# Split-based human mesh pipeline

## Hospital activity recognition from MEGA and SMPL-X

The [classification head](classification_head/README.md) classifies an image, video, exported OBJ or completed mesh run. It supports seven mobility labels, twelve daily activities and three experimental movement rules. Single images support standing, sitting and lying down. Motion needs a continuous single-person sequence.

From the project root, try an existing export without rerunning the fitter.

```bash
conda activate mega
python -m pipeline.classification_head results/mega/example-run --out results/actions/fall-example
```

The output directory must be new. Each run writes predictions.csv, predictions.jsonl and summary.json. These experimental predictions are unsuitable for patient alarms.

## Current implementation status

This design connects existing data_split assignments to model experiments. `pipeline.py` implements split import/auditing, frame staging, ADHMR inference configuration and coverage reporting. `export_adhmr.py` converts trusted ADHMR inference output into portable mesh files and frame-level prediction records. These stages can be used once the actual split path and model assets are supplied.

The requested `data_split` script/output has not yet been located in this project. `data/data_setup.py` groups activities; it does not create train/test assignments. No existing split was replaced, and no real dataset preparation or training is claimed. `config.example.json` records this unresolved connection. These scripts take explicit CLI paths; the JSON is a design specification, not an automatically loaded runtime configuration.

Custom ADHMR DPO training remains an integration stage, not an implemented fall-dataset trainer. Its upstream dataset class assumes benchmark-specific annotations. Training on ordinary fall/ADL images cannot be enabled by simply pointing its YAML at a folder. The procedure and required tensor contract are defined below.

## Experiment flow

1. Import data_split output and preserve train/validation/test assignments.
2. Check that clip, recording, subject and known content hashes do not cross splits. Stop on overlap. Missing subject IDs are explicitly reported. Use --hash-media for byte-identical content detection; this does not detect near-duplicates or identities across differently named datasets.
3. Sample frames deterministically inside each split. Use the same stride for model comparisons. Keep clip-level activity separate from frame-level event truth.
4. Run the pretrained model on train frames to generate candidate meshes. Rank train candidates with the scorer and create preference pairs. A scorer score is a relative quality estimate, not a probability of correctness.
5. Train/fine-tune ADHMR only on train pairs. Use validation for checkpoint selection, thresholds and hyperparameters. Freeze the selected checkpoint and configuration before testing. If no validation set exists, decide a group-based subdivision of train explicitly before experimentation; the script does not silently resplit data.
6. Run the frozen checkpoint on held-out test frames. Select hypotheses by the fixed scorer rule. Never use test ground truth to select a candidate.
7. Report results by dataset, clip activity and reviewed occlusion labels, retaining unknown labels. Count failed and missing predictions in denominators. Compare MEGA with exactly the same test frames in a separate model adapter/run.

## Input contract

Supply one JSONL/CSV with a `split` field, or a directory containing train.jsonl, val.jsonl and test.jsonl (CSV also accepted). Required fields:

```json
{"dataset_id":"example","clip_id":"clip-a","subject_id":"example-person","split":"test","video_path":"example/clip.mp4","activity":"unknown","occlusion":"unknown"}
```

Images use `image_path` instead of `video_path`. Relative paths resolve under --data-root. Optional fields include sample_id, recording_id, actor_id, video_sha256, frame_index and reviewed annotation references. Dataset-local subject IDs are namespaced by dataset. Use recording_id to group synchronized views. If the split table contains only IDs, join it to the reviewed media manifest by (dataset_id, clip_id) before import. No labels are inferred from filenames or free-text descriptions.

## Commands

Run from the project root on your local machine for preparation, or on the server after adjusting paths. Replace SPLIT_OUTPUT and MEDIA_ROOT with the actual locations.

```bash
python pipeline/pipeline.py prepare --splits SPLIT_OUTPUT --data-root MEDIA_ROOT --out data/experiments/v1/splits --hash-media
python pipeline/pipeline.py frames --manifest data/experiments/v1/splits/train.jsonl --data-root MEDIA_ROOT --out data/experiments/v1/train --stride 30
python pipeline/pipeline.py frames --manifest data/experiments/v1/splits/test.jsonl --data-root MEDIA_ROOT --out data/experiments/v1/test --stride 30
```

Prepare validation separately when provided. Outputs must be new paths to prevent mixing runs. Image staging copies source images; video sampling needs OpenCV. A partial failed frame run must be inspected and retried into a new directory. The audit records split-source SHA256 values. Transfer source media and prepared frames with the project, then regenerate server inference configurations so absolute paths are correct.

Once the licensed models and actual ADHMR checkpoint are installed:

```bash
python pipeline/pipeline.py adhmr-config --project . --frames data/experiments/v1/test --checkpoint CHECKPOINT --config data/experiments/v1/test-infer.yaml --output results/adhmr/v1/test
```

Use the printed working-directory instruction. From external/ADHMR/ADHMR run:

```bash
torchrun --standalone --nproc_per_node=1 main/main.py --config ABSOLUTE_CONFIG_PATH --exp experiment/split-inference --doc test --inference --multihypo_n 10 --batch_size 1
```

The checkpoint/config should be frozen before test. Inference requires CUDA, the downloaded supporting weights, and the missing generator/body-model assets described in external/ADHMR/SETUP_LOCAL.md.

From the project root after inference:

```bash
python pipeline/export_adhmr.py --frames data/experiments/v1/test/frames.jsonl --output-pkl TRUSTED_MODEL_OUTPUT_PKL --out results/adhmr/v1/test-export
python pipeline/pipeline.py report --manifest data/experiments/v1/test/frames.jsonl --predictions results/adhmr/v1/test-export/predictions.jsonl --out results/adhmr/v1/test-report.json
```

The adapter retains all detected people. Coverage means at least one valid predicted mesh in the frame; it does not prove that the intended subject was reconstructed. Annotated target-person matching is required before person-level accuracy. Original hypotheses are indices 1..M in ADHMR output; index 0 is a pooled prediction with an artificial score and the last entry is a mean. The adapter excludes both from max-score selection. Saved mesh coordinates retain the upstream convention and are not claimed to be calibrated world coordinates.

## Training design and required adapter

For each train frame, preserve image/crop transforms, bounding box, camera intrinsics or estimated camera, SMPL shape, candidate 3D joints and twist, and scorer outputs. Use HMR-Scorer to rank train candidates and retain winner/loser pairs with a documented margin/filtering policy. Keep preprocessing, ranking and normalization trained or calibrated only on train data.

Implement a custom dataset class conforming to the dictionaries/tensors consumed by ADHMR/lib/runners/hyponet.py and lib/models/loss.py. Use the existing DPO dataset and SimpleTransform3DSMPL_DPO as references. Preserve the coordinate convention, joint ordering, masks and camera/crop transforms. The ordinary inference output does not export every shape/twist/target tensor needed for that loader, so it is insufficient by itself as a DPO training file. Add a candidate export hook and review a small batch before launching training.

Once that adapter is implemented, register it in get_dataloader instead of instantiating the benchmark mixture, point its dataset root at the train manifest, and configure a separate validation loader. Unit-check shapes, finite values, winner/loser ordering and zero test IDs. Run a one-batch GPU smoke test and a tiny overfit test before a full job. The current setup/run.sh train launches the original benchmark recipe; it MUST NOT be presented as the custom fall-data training command.

For comparison, first run frozen pretrained MEGA and ADHMR on the same held-out samples after selecting settings on validation. Label fine-tuned ADHMR as a separate experiment with its training data and checkpoint hash.

## Evaluation contract

- Always: expected frames, successful frames, failures and missing output counts. Implemented by report.
- With reviewed 2D keypoints: visible-joint reprojection error normalized by bounding-box size and PCK, with explicit joint matching and target-person matching. Planned, not implemented here.
- With independent 3D joints/meshes: MPJPE, PA-MPJPE and PVE, with stated root alignment, units and body model. Planned, not implemented here.
- Without 3D truth: report coverage and reviewed overlay quality; do not call pseudo-label agreement or activity classification labels 3D accuracy.
- For multiple hypotheses: selected-prediction performance is primary. Best-of-M using test ground truth, if ever reported, is separately labeled oracle analysis.
- Aggregate by clip/subject as well as frame for accuracy studies. Adjacent video frames are correlated.

## Dependencies and status

Preprocessing/auditing/report: Python standard library. Video frames: OpenCV. Config generation: PyYAML. ADHMR output export: NumPy. GPU model runtime: external/ADHMR/setup/install_gpu.sh. Public model assets are prepared; ADHMR/HMR-Scorer checkpoints, licensed body assets, and custom training supervision remain blockers.

## Pretrained MEGA video inference

`pipeline/mega_video.py` runs the downloaded MEGA HRNet checkpoint independently on
each decoded frame. It does not train, fine-tune, smooth motion, or track identities
between frames. Its default mode exports one OBJ mesh per detected person/frame,
a frame-level JSONL record (including empty detections), and run metadata. Person
indices are detector order within a frame, not persistent IDs. On macOS, use this
mesh-only mode because Pyrender does not support the pyglet offscreen backend.
Add `--overlay` only on a Linux host with EGL support to render an MP4 overlay.

Run one development clip after obtaining and installing the licensed SMPL-H model.
The runner downloads public YOLOv8x detector weights into MEGA's body_models folder
on first use if they are missing:

```bash
conda activate mega
python pipeline/mega_video.py \
  --video "/path/to/clip.mp4" \
  --out "results/mega/example-run"
```

Use `--device cpu` to force CPU inference or `--device cuda` on a CUDA host. The
default `auto` selects CUDA when available and CPU otherwise. In
mesh-only mode, `run.json` records `"overlay_video": null`.
Each run requires a fresh output folder. The runner checks these files before
loading MEGA:

- `external/mega/MEGA/body_models/smplh/neutral/model.npz`
- the downloaded HRNet, MEGA, and Mesh-VQ-VAE weights

The neutral SMPL-H model is gated by MANO/SMPL-H registration and licensing. No
inference result is produced until it is installed. The YOLO weight download requires
an internet connection on the first run. This first pilot should use a
development actor/clip; do not choose settings by inspecting held-out test clips.
MEGA's framewise estimates may jump between frames, especially around occlusion
or a fall. A rendered overlay is a visualization, not evidence of 3D accuracy.

The local Mesh-VQ-VAE checkout has a small device compatibility patch so its graph
decoder can initialize on CPU when CUDA is unavailable. The upstream demo itself
still targets CUDA; this experiment uses the project adapter above.

## Render an OBJ mesh sequence to MP4 with Blender

`pipeline/frames-to-video` uses Blender's OBJ importer and renderer to make a
standalone 3D video from a folder of per-frame OBJ files. It groups MEGA files
such as `frame_00000000_person_00.obj` by frame, uses one fixed front camera for
the whole sequence, and encodes the rendered frames as H.264 MP4. It does not
train or alter the OBJ files. Install Blender and make sure `blender` is on
`PATH`; alternatively set `BLENDER_BIN` to the Blender executable.

From the project root:

```bash
pipeline/frames-to-video \
  --input "results/mega/example-run/meshes" \
  --output "results/mega/example-run/mega_mesh_3d.mp4" \
  --fps 29.817
```

The default is a 1280x720 video rendered with the Eevee engine available in
your Blender version. Use `--width`, `--height`, `--color`, or `--engine CYCLES`
to adjust the render. The Cycles option renders on CPU and accepts `--samples`. For Blender installations where
the executable is not on `PATH`, for example:

```bash
BLENDER_BIN="/Applications/Blender.app/Contents/MacOS/Blender" pipeline/frames-to-video \
  --input "results/mega/example-run/meshes" \
  --output "results/mega/example-run/mega_mesh_3d.mp4"
```

Blender renders a temporary PNG sequence, then the wrapper uses OpenCV (`cv2`)
to encode the MP4. Activate the `mega` Conda environment before running, or set
`PYTHON_BIN` to a Python executable with OpenCV installed.

## SMPL-X + OpenPose zero-shot baseline

`smplx_openpose_video.py` stages video frames, runs OpenPose BODY_25/face/hand detection, fits SMPL-X with official SMPLify-X, exports per-person OBJ meshes, and calls `frames-to-video` for a mesh-only MP4. It performs framewise inference/optimization without training or temporal smoothing. See `external/smpl/SETUP.md` for installed assets and compatibility notes.

Run a CPU example at one frame per second:

```bash
conda run --prefix "external/smpl/smplifyx-env" python pipeline/smplx_openpose_video.py \
  --video "/path/to/clip.mp4" \
  --out "results/smplx/example-run" \
  --python "external/smpl/smplifyx-env/bin/python" \
  --device cpu \
  --frame-stride 30
```

Use a stride of 1 for dense fitting. A larger stride reduces CPU runtime and yields sparse poses.
