# WU-SAHZU-EMU - Epilepsy Monitoring Unit Video Dataset

**Dataset ID:** `WU-SAHZU-EMU`

**Source location:** `DATASET_ROOT/WU-SAHZU-EMU - Epilepsy Monitoring Unit Video Dataset` (`DATASET_ROOT` is your configured download directory).

**Pipeline:** Unassigned pending suitability audit.

**Role:** Downloaded reserve dataset; no training/validation/test role assigned.

**Preparation:** Annotation audit completed; model inputs and splits not prepared.

```text
WU-SAHZU-EMU/
  raw/                       # local source videos or archive contents
  frames/<version>/images/   # future extracted frames
  crops/<version>/           # future crops, if applicable
  manifests/<version>/       # future source inventory
  splits/<version>/          # future approved split assignments
  runs/<run-id>/              # future pipeline outputs
```

These are folder conventions, not generated data. Only this README has been added here. The source folder now has a descriptive Finder name; its internal filenames are unchanged. This dataset does not yet have prepared image folders or approved train/validation/test splits in this project.

## Provenance and labels

Label.xlsx contains 33 seizure records with EEG/clinical onset times and seizure type. All 33 match video IDs; 4 of 37 videos have no matching onset row. No local pose annotation files found.

Not created / not verified.

Every frame, face crop and model result must retain `dataset_id=WU-SAHZU-EMU`, source clip, source frame/timestamp and, when available, actor and camera IDs. Derived crops inherit the source split. Folder naming is provenance labeling, not additional pose annotations.

**Next step:** Confirm how the 4 videos without onset rows should be labeled; create pose inputs separately; use patient-separated splits; masked faces are unsuitable for DECA face reconstruction.

See [the annotation audit](../../preparation/ANNOTATION_AUDIT.md) for evidence and limitations.
