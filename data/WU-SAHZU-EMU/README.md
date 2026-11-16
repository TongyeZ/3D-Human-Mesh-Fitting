# WU-SAHZU-EMU (local name)

**Dataset ID:** `WU-SAHZU-EMU`

**Source location:** `DATASET_ROOT/WU-SAHZU-EMU` (`DATASET_ROOT` is your configured download directory).

**Pipeline:** Unassigned pending suitability audit.

**Role:** Downloaded reserve dataset; no training/validation/test role assigned.

**Preparation:** Local directory present; contents not fully audited.

```text
WU-SAHZU-EMU/
  raw/                       # local source videos or archive contents
  frames/<version>/images/   # future extracted frames
  crops/<version>/           # future crops, if applicable
  manifests/<version>/       # future source inventory
  splits/<version>/          # future approved split assignments
  runs/<run-id>/              # future pipeline outputs
```

These are folder conventions, not generated data. Only this README has been added here. Original downloaded source files have not been moved. This dataset does not yet have prepared image folders or approved train/validation/test splits in this project.

## Provenance and labels

Label.xlsx present; contents and label meaning not audited.

Not created / not verified.

Every frame, face crop and model result must retain `dataset_id=WU-SAHZU-EMU`, source clip, source frame/timestamp and, when available, actor and camera IDs. Derived crops inherit the source split. Folder naming is provenance labeling, not additional pose annotations.

**Next step:** Audit modalities, actors, annotations and suitability before assigning a pipeline.
