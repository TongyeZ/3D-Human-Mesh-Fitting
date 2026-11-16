# MCFD (local folder name)

**Dataset ID:** `MCFD`

**Source location:** `DATASET_ROOT/MCFD` (`DATASET_ROOT` is your configured download directory).

**Pipeline:** FLEX candidate.

**Role:** Proposed pretrained motion inference; not a supervised training set.

**Preparation:** 24 recordings / 8 camera videos each; inputs not prepared.

```text
MCFD/
  raw/                       # local source videos or archive contents
  frames/<version>/images/   # future extracted frames
  crops/<version>/           # future crops, if applicable
  manifests/<version>/       # future source inventory
  splits/<version>/          # future approved split assignments
  runs/<run-id>/              # future pipeline outputs
```

These are folder conventions, not generated data. Only this README has been added here. Original downloaded source files have not been moved. This dataset does not yet have prepared image folders or approved train/validation/test splits in this project.

## Provenance and labels

Only video files found in local folder; no 3D joint/rotation labels found.

Not created; group all views and frames of each recording; verify actor IDs before actor splits.

Every frame, face crop and model result must retain `dataset_id=MCFD`, source clip, source frame/timestamp and, when available, actor and camera IDs. Derived crops inherit the source split. Folder naming is provenance labeling, not additional pose annotations.

**Next step:** Verify synchronization, extract 2D poses/confidences and implement input mapping.
