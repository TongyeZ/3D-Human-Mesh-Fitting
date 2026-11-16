# Workspace status — 2026-11-14

Installed at `PROJECT_ROOT`.
Open `3D Human Mesh Fitting.code-workspace` in VS Code. The source dataset is
unchanged; the destination was empty at both inspection and installation.

## Completed and verified

- Read the Anny and Anny-Fit papers and inspected official source/setup/license files.
- Consulted the prior PI proposal summary and the uploaded Numbers inventory preview.
  The original Word proposal artifact was not retrievable.
- Inventoried and SHA-256 hashed 160 clips: 81 ADL, 79 Fall; four actors.
- Produced four actor-disjoint folds (2 train actors / 1 validation / 1 test).
- Fully decoded 34,172 video frames; generated 1,365 timestamped RGB PNG samples at 1 Hz.
- Verified complete clip coverage, actor ownership, split coverage, file/pixel hashes,
  sampled-frame ordering and exact cross-actor duplicate exclusion.
- Preserved and documented six malformed CSV rows with traceable normalization.
- Prepared eight fold-1 training images, a contact sheet, official fitting configuration,
  source/version pins, model preflight, mesh/OBJ export bridge and evaluation scripts.
- 11 tests passed, including real codec roundtrip, leakage rejection, changed-file
  detection, metadata repair guards, mesh export and evaluation missing-data handling.
  Installed packages passed `pip check`; Python files compiled.
- Verified that inference exits with a clear blocker report rather than inventing outputs.

## Outstanding blockers and limits

1. **No mesh fitting or training ran.** This Mac lacks the NVIDIA CUDA environment,
   PyTorch/Anny fitting stack, initialized upstream submodules and required model assets.
   The GPU adapter is source-checked but not validated end-to-end on a GPU.
2. **867 near-duplicate candidates require review** before final benchmark evaluation:
   864 are between actors 2 and 3; three are between actors 3 and 4. Exact byte/pixel
   checks passed. dHash is a coarse background-sensitive screen, not evidence that
   all flagged pairs are duplicates. See `reports/validation-v1/` and the audit preview.
3. The historical Anny revision matches the required API by source inspection; full
   GPU dependency resolution/build remains untested. Some upstream transitive packages
   are not pinned. Save an environment lock after successful GPU setup.
4. CameraHMR/SMPL assets require registration and manual acquisition. Anny-Fit and
   its SMPL-X topology have non-commercial restrictions. No gated assets were obtained.
5. No independent 2D/3D ground-truth annotations were found. No accuracy numbers,
   fitted overlays, novel views or model-performance results are claimed. The eight
   prepared samples are explicitly `not_run` in the evaluation summary; its 100%
   non-success fraction is coverage status, not model performance.
6. Actor separation does not imply room separation; actors 2 and 3 share a room.
   Textures, facial expressions and Gaussian avatars remain subsequent experiments.

## Next run

The README contains exact local commands. `docs/GPU_SETUP.md` contains the Linux GPU
setup and one-image fitting commands; `docs/LICENSING.md` lists acquisition requirements.
Resolve duplicate candidates and freeze validation-selected configurations before
outer-test fitting. Do not transfer upstream NPZs between hosts without rebuilding
their absolute paths.

Sources: [Anny paper](https://arxiv.org/html/2511.03589v1),
[Anny-Fit paper](https://arxiv.org/html/2605.04728v1),
[official fitting repository](https://github.com/naver/anny-fit),
[dataset paper](https://pmc.ncbi.nlm.nih.gov/articles/PMC11416611/).
