# Classification head for MEGA and SMPL-X meshes

Run from the **3D_human_mesh_fitting** directory. The command accepts an image, a video, one person OBJ, or a completed run directory. For raw inputs it invokes your local fitter, keeps the new meshes, and then classifies them. Existing runs skip fitting entirely.

## Quick start on this Mac

The existing `mega` environment has the classifier dependencies. Download both checkpoints on a new checkout. These commands use the same paths as the working setup.

```bash
cd 3D-Human-Mesh-Fitting
conda activate mega
python -m pipeline.classification_head.download

# Reuse a full MEGA run
python -m pipeline.classification_head "results/mega/example-run" \
  --out results/actions/fall-mega

# Reuse a sparse SMPL-X run
python -m pipeline.classification_head "results/smplx/example-run" \
  --out results/actions/fall-smplx

# Run the same image through either fitter
IMAGE="/path/to/image.jpg"
python -m pipeline.classification_head "$IMAGE" --backend mega --out results/actions/photo-mega
python -m pipeline.classification_head "$IMAGE" --backend smplx --out results/actions/photo-smplx
```

Choose a fresh `--out` for every invocation. For other inputs, replace the example paths.

```bash
python -m pipeline.classification_head /path/to/video.mp4 --backend mega --out results/actions/video-mega
python -m pipeline.classification_head /path/to/video.mp4 --backend smplx --out results/actions/video-smplx
python -m pipeline.classification_head /path/to/person.obj --backend smplx --out results/actions/one-mesh
python -m unittest pipeline.classification_head.test_action -v
```

MEGA is the default for individual files. Run folders select the backend from `run.json`. Both fitters default to CPU and the classifier runs on CPU. Dense SMPL-X fitting can take hours. Use `--stride 30` on new SMPL-X video fits for a cheaper posture-only pass. Leave the default stride of 1 for motion recognition.

## Hospital activity vocabulary

The default pipeline has **22 possible action labels**. It keeps mobility and daily activity separate so you can see that someone is drinking while seated. The selection is based on observable movement. It cannot establish bed location, sleep, assistance, intent, symptoms or the presence of objects.

| Class group | Output labels | Evidence |
|---|---|---|
| Posture | standing, sitting, lying down | TSSTG, including a still-image approximation |
| Mobility | getting up, sitting down, walking, falling down | TSSTG on 30 consecutive frames |
| Position changes | sitting up, reclining, rolling over | Experimental 3D rules on 30 or 60 frames |
| Meals and personal care | drinking, eating, brushing teeth, brushing hair, rubbing hands, wiping face | ST-GCN on 100 frames |
| Communication and other activities | waving, talking on the phone, using a phone or tablet, reading, writing, picking something up | ST-GCN on 100 frames |

**Getting up** means rising to stand, corresponding to the pretrained `Stand up` class. **Sitting up** means moving from lying to seated. **Reclining** is the reverse movement. **Lying down** describes the resulting posture. A single lying pose cannot establish a fall. A person getting out of a bed can go through multiple states, but the body mesh alone does not identify the bed.

### How to read predictions

- **predictions.csv** gives a row per mesh. **predictions.jsonl** includes the OBJ name and nested score maps. Frames with no detection have status `no_mesh`. The index of a person is local to that frame.
- **action** is the selected label. **action_source** identifies TSSTG, ST-GCN or a 3D rule. The **score** field is empty for rules. Keep the **mobility** and **mobility_score** columns for the original TSSTG prediction, including when an activity or transition is selected.
- **activity** and **activity_score** are filled only when the leading class among all 60 NTU outputs is in the 12-class list above, its softmax score is at least 0.50, and mobility is standing or sitting. Other cases abstain. This provisional threshold has not been calibrated. Selected class scores remain available in `activity_scores` whenever the longer window was evaluated. Use `--mobility-only` to skip this second model.
- **summary.json** includes the vocabulary, model hashes, counts and contiguous single-person segments. Times indicate the first and last prediction in each segment. Windows are labeled at the final frame and can lag the motion. The two models use different score scales. Neither score is a calibrated probability of a real-world event.
- **fit/** and **fit.log** hold the fitter output for new media. Existing runs are read-only.

### Timing and limitations

The first 29 frames, isolated images, sparse samples and multiple people use `posture_only`. A single pose repeated 30 times simulates zero motion. Only the three posture scores are ranked. This is an experimental adaptation of a video model. TSSTG always selects its highest eligible sigmoid score, even if all scores are low.

A missing frame, multiple meshes, a frame interval outside 15–60 FPS, or MEGA box IoU at or below 0.2 resets history. SMPL-X has no box check. The method assumes one continuous person and a roughly upright camera. Identity switches remain possible. No resampling is performed. At 30 FPS the daily activity model sees about 3.3 seconds, while at 15 FPS it sees about 6.7 seconds.

The 3D rules in `mobility.py` compare median torso and leg directions over the first and last six frames of each window. A horizontal, extended body moving into an upright, hip-flexed pose suggests sitting up. The reverse suggests reclining. A smooth shoulder roll of at least 60 degrees while horizontal suggests rolling over. These are geometric hypotheses, sensitive to camera tilt and fitting errors. A current falling-down prediction takes priority, and reclining is suppressed while that fall remains in the 60-frame history. Other 3D transitions take priority over daily activities.

This is a research prototype. Do not rely on it for patient alarms.

## Architecture and setup elsewhere

1. The existing `pipeline/mega_video.py` or `pipeline/smplx_openpose_video.py` creates an ordered OBJ per detected person. The classifier reads MEGA's `frames.jsonl` or reconstructs SMPL-X frame indices from `run.json` and `meshes/frame_*_person_*.obj`.
2. The neutral body model's joint regressor gives 12 body joints. A topology-specific nose vertex completes the reduced COCO skeleton. MEGA uses 6,890 SMPL-H vertices and a perspective projection after reversing the export rotation. SMPLify-X uses 10,475 SMPL-X vertices and an orthographic projection because its OBJ lacks camera translation. Keep the original vertex order and orientation.
3. Each projected pose is scaled independently to [−1, 1] per axis. The shoulder midpoint supplies the neck. Missing AlphaPose confidence channels use the checkpoint's per-joint training means. The [public TSSTG model](https://github.com/GajuuzZ/Human-Falling-Detect-Tracks) processes positions and frame differences. Its training inputs were AlphaPose keypoints from Le2i. Mesh-derived projections introduce a domain shift. No training, calibration or target-dataset accuracy assessment was performed.

4. The [OpenMMLab ST-GCN joint-2D checkpoint](https://github.com/open-mmlab/mmaction2/tree/main/configs/skeleton/stgcn) uses the [NTU60 class order](https://github.com/open-mmlab/mmaction2/blob/main/tools/data/skeleton/label_map_ntu60.txt). The second input adds eye and ear vertices for 17 COCO joints. A virtual 16:9 orthographic view centers each skeleton at its hips, scales it by 3D torso length and assumes 0.85 visibility. The unused person slot is zero-padded. These approximations differ from a real pose detector. A high score can reflect similar hand movements around different objects.

For existing meshes, install `python -m pip install -r pipeline/classification_head/requirements.txt` in a separate environment and run `python -m pipeline.classification_head.download`. This retrieves the [public checkpoint mirror](https://huggingface.co/Luanneee/TSSTG/tree/main) into `external/classification_head/tsstg-model.pth`. The downloader and loader check SHA-256 `1cac9a6da99d5d67da8ab58ee7633c5e923d85fba668673f028792819750a149`. The checksum identifies this mirror's file. The original Drive copy was unavailable for comparison. Review the upstream terms before redistributing any weights.

The same command downloads the second model from [OpenMMLab](https://download.openmmlab.com/mmaction/v1.0/skeleton/stgcn/stgcn_8xb16-joint-u100-80e_ntu60-xsub-keypoint-2d/stgcn_8xb16-joint-u100-80e_ntu60-xsub-keypoint-2d_20221129-484a394a.pth) to `external/classification_head/stgcn-ntu60.pth`. Both downloads are verified against the SHA-256 values in `download.py`.

The default project root is inferred from this package. To use a different project, set `--project` or `MESH_PROJECT`. For existing exports you can instead supply `--body-model` pointing directly to the matching licensed neutral NPZ with a numeric `J_regressor`. The expected paths under the project are:

- MEGA uses `external/mega/MEGA/body_models/smplh/neutral/model.npz`.
- SMPL-X uses `external/smpl/models/smplx/SMPLX_NEUTRAL.npz`.

Raw image and video inputs require the existing model code, licensed assets, and installed dependencies. MEGA uses the current Python environment, while SMPL-X uses `external/smpl/smplifyx-env/bin/python` in the mesh project. The lightweight classifier requirements alone cover already-fitted meshes. No body models, videos or weights are committed.
