# UBFC - Le2i Fall Detection Dataset

**Dataset ID:** `UBFC_FallDataset`

**Source location:** `DATASET_ROOT/UBFC - Le2i Fall Detection Dataset.zip` (`DATASET_ROOT` is your configured download directory).

**Pipeline:** Unassigned pending suitability audit.

**Role:** Downloaded reserve dataset; no training/validation/test role assigned.

**Preparation:** Archive only; not extracted.

```text
UBFC_FallDataset/
  raw/                       # local source videos or archive contents
  frames/<version>/images/   # future extracted frames
  crops/<version>/           # future crops, if applicable
  manifests/<version>/       # future source inventory
  splits/<version>/          # future approved split assignments
  runs/<run-id>/              # future pipeline outputs
```

These are folder conventions, not generated data. Only this README has been added here. The source ZIP now has a descriptive Finder name; its archived filenames are unchanged. This dataset does not yet have prepared image folders or approved train/validation/test splits in this project.

## Provenance and labels

190 videos in 6 nested archives; 130 matching annotation files in Coffee_room_01/02 and Home_01/02, with fall intervals and per-frame box records. Lecture_room (27 videos) and Office (33) have no annotations in this download.

Not created / not verified.

Every frame, face crop and model result must retain `dataset_id=UBFC_FallDataset`, source clip, source frame/timestamp and, when available, actor and camera IDs. Derived crops inherit the source split. Folder naming is provenance labeling, not additional pose annotations.

**Next step:** Extract selected subsets; validate annotation headers and box coordinate conventions; obtain or create missing labels for 60 videos; establish subject/scene splits.

See [the annotation audit](../../preparation/ANNOTATION_AUDIT.md) for evidence and limitations.
