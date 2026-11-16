# Model setup index

Each folder here documents one model family, where its code lives, what inputs and assets it needs, and the current project status. Third-party code and weights are installed separately under the ignored `external/` and `checkpoints/` folders. These folders contain setup documentation; they do not imply that a model has been installed or run.

| Model folder | What it covers | Current local status |
|---|---|---|
| [Anny](Anny/README.md) | Anny body representation, Multi-HMR predictor and Anny-Fit fitting code | Pilot preprocessing is prepared; GPU fit is not run |
| [FLEX](FLEX/README.md) | FLEX multi-view 3D pose model | Source can be installed; inputs/weights not prepared |
| [FLAME](FLAME/README.md) | FLAME head model and DECA image-fitting code | DECA source can be installed; FLAME assets/weights absent |

For the project environment and audit findings, see [GPU setup](../GPU_SETUP.md), [readiness audit](../../preparation/READINESS_AUDIT.md), and [dataset annotation audit](../../preparation/ANNOTATION_AUDIT.md).
