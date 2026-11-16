# GPU environment — prepared, not locally validated

The development host is Apple silicon macOS. Full official preprocessing calls
CUDA-specific functions and the installer uses CUDA wheels and Linux tooling.
Use a Linux NVIDIA GPU machine with Conda, a matching CUDA toolchain/compiler,
Git, wget and working EGL rendering. Required VRAM has not been measured here;
Qwen2.5-VL-7B plus the other experts is substantial. Test one image first.

Transfer the source workspace and required sampled images/manifests to the lab
machine. Run from the project folder. Set the project variable from the actual
working directory, so no server path is assumed:

```bash
export PILOT_ROOT="$PWD"
git clone https://github.com/naver/anny-fit.git external/anny-fit
git -C external/anny-fit checkout b03ec1920e3ad16828a40940338b401387e9d631
git -C external/anny-fit submodule update --init --recursive
python3 scripts/prepare_gpu_setup.py --repo external/anny-fit --out work/gpu-install-pinned.sh
cd external/anny-fit
bash "$PILOT_ROOT/work/gpu-install-pinned.sh"
eval "$(conda shell.bash hook)"
conda activate annyfit
```

The generated installer preserves the official file and substitutes the inspected
legacy Anny revision, NumPy 1.26.4 and the pinned UniDepth submodule. It adds explicit
Hydra/OmegaConf versions required by fitting. It retains upstream build patches.
Several upstream transitive dependencies remain unconstrained; this GPU environment
is not a fully resolved lock and is not certified to build. After successful setup,
save `pip freeze`, `conda env export`, compiler/driver versions, submodule revisions
and checkpoint hashes for the actual lab run. The execution wrapper saves pip freeze
and local asset hashes automatically. Do not install the local NumPy-2 preprocessing
requirements into this environment. The `pilot` package can be run from its project
folder without installing it.

After reviewing `docs/LICENSING.md`, use the official downloader and obtain the
manual registered assets listed in `external/anny-fit/INSTALL.md`:

```bash
bash scripts/download_checkpoints.sh
cd "$PILOT_ROOT"
python -m pilot.cli doctor --repo external/anny-fit --out reports/gpu-preflight.json
```

The preflight lists exact missing filenames. Place licensed assets at those paths;
no dummy assets or fabricated checkpoints are accepted. ViTPose's source checkpoint
must be split with its upstream `tools/model_split.py` and the whole-body output
placed at `checkpoints/vitpose_huge_wholebody.pth`. CameraHMR supplies camera/dense
keypoint assets even for the Multi-HMR initialization path. Include the COCO hip
regressor, which the automatic downloader does not copy.

Recreate the inference run on the GPU host rather than copying `fit.yaml` unchanged:
upstream embeds absolute paths in preprocessing NPZs. Keep portable source manifests
and images; regenerate all upstream-derived NPZs after moving the run.

```bash
python -m pilot.cli prepare --frames data/GMDCSA24/frames/v1/frames.jsonl \
  --splits data/GMDCSA24/splits/v1/splits.jsonl --repo external/anny-fit \
  --out data/GMDCSA24/runs/gpu-smoke --fold 1 --partition train --limit 1
python -m pilot.cli fit --run data/GMDCSA24/runs/gpu-smoke \
  --repo external/anny-fit --accept-noncommercial
python -m pilot.cli evaluate --selected data/GMDCSA24/runs/gpu-smoke/selected.jsonl \
  --results data/GMDCSA24/runs/gpu-smoke/results.jsonl --out reports/gpu-smoke
```

`fit` runs official preprocessing, then the official fitter via a subclass that
exports the exact mesh arrays passed to its final renderer. It does not modify
upstream source or reconstruct geometry using guessed pose conventions. Outputs:
`results.jsonl`, per-image `params.npz`, `mesh/mesh.npz` (vertices, triangular faces,
camera K), per-person OBJ, and `vis/*_final_allpeople.jpg` original/overlay/side-view
panels. Upstream image skips are counted as failures. An interrupted stage is not
a successful run. Use a new run directory after a failure; preserve its logs.

Before a full evaluation, confirm API compatibility, image coordinates, topology,
rendering orientation, estimated camera intrinsics, numerical finiteness and
checkpoint provenance using the training smoke image. The seed is fixed at 42;
CUDA kernels may still be nondeterministic. Upstream default expert settings and
model downloads must be recorded before claiming reproducible numerical results.
