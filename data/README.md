# Data organized by source dataset

Each dataset has its own named folder. Keep images, crops, manifests, splits and runs inside that dataset folder so their source is explicit. Dataset images and model outputs remain local and are ignored by Git.

| Folder | Source dataset | Intended use |
|---|---|---|
| [GMDCSA24/](GMDCSA24/) | GMDCSA-24 | Anny-Fit / Multi-HMR + Anny; DECA face-crop candidate only |
| [MCFD/](MCFD/) | MCFD (local folder name) | FLEX candidate |
| [CAUCAFall/](CAUCAFall/) | CAUCAFall (local name) | Unassigned pending suitability audit |
| [EDF/](EDF/) | EDF (local name) | Unassigned pending suitability audit |
| [OCCU/](OCCU/) | OCCU (local name) | Unassigned pending suitability audit |
| [WU-SAHZU-EMU/](WU-SAHZU-EMU/) | WU-SAHZU-EMU (local name) | Unassigned pending suitability audit |
| [UBFC_FallDataset/](UBFC_FallDataset/) | UBFC_FallDataset (local name) | Unassigned pending suitability audit |

For example, `data/GMDCSA24/frames/v1/images/s3_adl_01/` identifies GMDCSA-24 as the source. Future MCFD frames should use `data/MCFD/frames/<version>/images/<recording>/<camera>/`, preserving camera identity.

Only GMDCSA24 currently has prepared metadata and splits. Other folders describe downloaded datasets awaiting preparation. External pretraining datasets are listed separately in [the dataset guide](../preparation/DATASETS.md).
