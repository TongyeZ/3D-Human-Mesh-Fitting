# SMPL-X + OpenPose zero-shot baseline

This baseline runs SMPLify-X fitting independently on selected video frames using OpenPose BODY_25, face, and hand keypoints. It performs inference-time optimization only; it does not train on GMDCSA24. SMPL-X/SMPLify-X and CMU OpenPose assets are restricted to non-commercial research use under their respective licenses.

## Installed assets

- SMPL-X v1.1 model: `external/smpl/models/smplx/` (NPZ and PKL variants).
- VPoser v1.0: `external/smpl/vposer/`.
- Official fitting code: `external/smpl/smplify-x/`.
- OpenPose source and weights: `external/smpl/openpose/`.
- Isolated CPU OpenPose build environment: `external/smpl/openpose-build-env/`.
- Isolated SMPLify-X Python environment: `external/smpl/smplifyx-env/` (Python 3.9, PyTorch 2.4 CPU).

OpenPose weights were retrieved from a pinned Hugging Face mirror because the upstream model host was unreachable. SHA-256 values match the pinned mirror files:

- BODY_25: `44e3d7ebd8c8b62d4366d67127f1b562611a9e8fd0f4f3cdeeb4bb4a6ed12be6`
- Face: `a60d12d5216fae25fbe605db317a75e6f9dc797a2eed0d23577b21cda8aa3510`
- Hand: `f313aa5ef031ac91606e1a0383daa14be241a6e1a91c1155283dd28503c79c2d`

## Compatibility notes

The upstream SMPLify-X stack predates the installed PyTorch. The SMPLify-X environment uses `human-body-prior==0.8.5.0`, `configargparse`, and `torchgeometry`; `torchgeometry/core/conversions.py` has a local compatibility change using boolean inversion for boolean masks instead of `1 - mask` under PyTorch 2.4. OpenPose's bundled Caffe source also required local macOS SDK/Apple Clang compatibility changes in its vendored `CMakeLists.txt` and vecLib finder. The wrapper sets the OpenPose Conda library path for the OpenPose subprocess automatically.

CPU mode disables the CUDA-only interpenetration term, so the SMPL-X part-segmentation file is not required. CPU inference is slow. Dense fitting can take several hours on CPU.

## Rebuild OpenPose

The CPU build environment pins Python 3.9, OpenCV 4.5.2, protobuf 3.17.2, and glog 0.5.0. From the project root:

```bash
conda run --prefix "external/smpl/openpose-build-env" cmake \
  -S external/smpl/openpose \
  -B external/smpl/openpose/build \
  -DGPU_MODE=CPU_ONLY \
  -DDOWNLOAD_BODY_25_MODEL=OFF \
  -DDOWNLOAD_FACE_MODEL=OFF \
  -DDOWNLOAD_HAND_MODEL=OFF \
  -DBUILD_PYTHON=OFF \
  -DUSE_CUDNN=OFF

conda run --prefix "external/smpl/openpose-build-env" cmake \
  --build external/smpl/openpose/build --parallel 4
```

The executable is `external/smpl/openpose/build/examples/openpose/openpose.bin`.

## Run a sample

Use a stride of 1 for dense fitting. A larger stride reduces CPU runtime and yields sparse poses.

```bash
conda run --prefix "external/smpl/smplifyx-env" python pipeline/smplx_openpose_video.py \
  --video "/path/to/clip.mp4" \
  --out "results/smplx/example-run" \
  --python "external/smpl/smplifyx-env/bin/python" \
  --device cpu \
  --frame-stride 30
```

`--frame-stride N` fits one frame in every N. `--max-frames N` caps the number of extracted frames for a pilot. `--skip-video` writes meshes without rendering the MP4. Outputs include sampled images, OpenPose JSON, SMPLify-X parameters, per-person OBJ meshes, `run.json`, and `smplx_mesh_3d.mp4`.

This is a mesh-fitting baseline, not a gait-recognition score. The selected ADL clip is seated for much of its duration and is suitable for a pipeline demo only. A gait-recognition metric needs walking sequences, identity labels, and a defined evaluation protocol.
