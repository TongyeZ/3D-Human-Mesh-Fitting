# OCCU - Occluded Fall Detection Dataset

**Dataset ID:** `OCCU`

**Source location:** `DATASET_ROOT/OCCU - Occluded Fall Detection Dataset` (`DATASET_ROOT` is your configured download directory).

**Pipeline:** Unassigned pending suitability audit.

**Role:** Downloaded reserve dataset; no training/validation/test role assigned.

**Preparation:** Annotation audit completed; model inputs and splits not prepared.

```text
OCCU/
  raw/                       # local source videos or archive contents
  frames/<version>/images/   # future extracted frames
  crops/<version>/           # future crops, if applicable
  manifests/<version>/       # future source inventory
  splits/<version>/          # future approved split assignments
  runs/<run-id>/              # future pipeline outputs
```

These are folder conventions, not generated data. Only this README has been added here. The source folder now has a descriptive Finder name; its internal filenames are unchanged. This dataset does not yet have prepared image folders or approved train/validation/test splits in this project.

## Provenance and labels

60 fall start/end intervals; floor-plane coefficients; RGB/depth binary frames; 10 totalFrames.mat files contain scalar frame counts, not joints.

Not created / not verified.

Every frame, face crop and model result must retain `dataset_id=OCCU`, source clip, source frame/timestamp and, when available, actor and camera IDs. Derived crops inherit the source split. Folder naming is provenance labeling, not additional pose annotations.

**Next step:** Implement RGB/depth reader and label-code mapping; do not treat its views as simultaneous; create pose/mesh supervision separately.

See [the annotation audit](../../preparation/ANNOTATION_AUDIT.md) for evidence and limitations.
