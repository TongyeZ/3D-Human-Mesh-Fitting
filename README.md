# 3D Human Mesh Fitting

Fit people in images or videos with MEGA or SMPL-X and classify their movements from the resulting meshes. The [classification head](pipeline/classification_head/README.md) uses two pretrained skeleton models and three experimental rules. Still images support standing, sitting and lying down. Video sequences add transitions and daily activities.

[Pipeline guide](pipeline/README.md) · [Classification guide](pipeline/classification_head/README.md)

## Classify an existing mesh sequence

From the repository root, use an environment with Python 3.9 or newer and a compatible PyTorch build.

```bash
python -m pip install -r pipeline/classification_head/requirements.txt
python -m pipeline.classification_head.download
python -m unittest pipeline.classification_head.test_action -v
python -m pipeline.classification_head /path/to/completed-run \
  --body-model /path/to/neutral-model.npz --out results/actions/example
```

Use an original MEGA or SMPLify-X run with its metadata and OBJ files, plus the matching licensed neutral SMPL-H or SMPL-X model. Choose a new output directory. Source media, fitted meshes and person-level predictions stay local.

## Fit new images and videos

Initialize the upstream repositories with `git submodule update --init`. The [MEGA setup](external/mega/MEGA_SETUP.md) and [SMPL-X setup](external/smpl/SETUP.md) describe the local assets and environments used for the examples. Obtain model files from their providers under their respective terms. The classifier download command fetches the two action checkpoints only.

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

After installing the fitter dependencies and assets, run one of the following commands.

```bash
python -m pipeline.classification_head /path/to/clip.mp4 --backend mega --out results/actions/mega-demo
python -m pipeline.classification_head /path/to/image.jpg --backend smplx --out results/actions/smplx-demo
```

The [data preparation script](data/data_setup.py) organizes labeled clip manifests. Dataset labels describe clips and do not validate frame-level predictions. False fall predictions are possible. This research prototype is unsuitable for patient alarms.
