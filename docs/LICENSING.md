# Assets and licenses

No restricted checkpoint, body model or dataset video is redistributed in this
workspace's source package. Do not apply a blanket software license to all assets.

| Component | Observed terms / acquisition |
|---|---|
| Local GMDCSA24 | Local `LICENSE` says MIT, copyright Ekram Alam 2024; retain it and the dataset citation. Verify publication/redistribution scope with the source before releasing frames. |
| Anny code | Apache 2.0; MakeHuman/MPFB2 base assets CC0. |
| Anny SMPL-X topology | Non-commercial assets. The inspected Anny-Fit wrapper explicitly requests this topology, even though Anny itself has a free native topology. |
| Anny-Fit | NAVER non-commercial terms; retain LICENSE.txt and NOTICE.txt. |
| Multi-HMR | Separate upstream license; inspect the pinned submodule and checkpoint terms. |
| CameraHMR / SMPL | Registration and manual download. Do not substitute unofficial mirrors or another person's credentials. |
| ViTPose | Code Apache 2.0; obtain the named whole-body checkpoint as directed upstream, preserving its terms. |
| UniDepthV2 | Upstream notice lists CC BY-NC 4.0. |
| SAM2 / Detectron2 / Qwen | Separate code/model terms; public availability does not unify their licenses. |

Primary sources: [Anny license notes](https://github.com/naver/anny#license),
[Anny-Fit license](https://github.com/naver/anny-fit/blob/b03ec1920e3ad16828a40940338b401387e9d631/LICENSE.txt),
[third-party notices](https://github.com/naver/anny-fit/blob/b03ec1920e3ad16828a40940338b401387e9d631/NOTICE.txt),
[manual assets](https://github.com/naver/anny-fit/blob/b03ec1920e3ad16828a40940338b401387e9d631/INSTALL.md).

The `fit --accept-noncommercial` flag records the operator's decision to use the
pipeline within the applicable terms. It neither grants rights nor performs
registration. Read the notices before downloading/running. Checkpoints containing
pickled Python objects must come from trusted official sources. The wrapper records
SHA-256 of local checkpoint files at execution; those are provenance hashes, not
publisher-authenticated checksums.

Required files for the implemented detector/Multi-HMR path are enumerated by
`pilot.inference.CHECKPOINTS` and `doctor --repo`. Official INSTALL.md also lists
`camerahmr_checkpoint_cleaned.ckpt`, required for a CameraHMR initialization path;
this pilot uses Multi-HMR and does not claim that alternate path is implemented.
Hugging Face depth/VLM assets and Anny retopology may download on first use; these
are additional dependencies beyond the file preflight. No model download was run
as part of local preparation.
