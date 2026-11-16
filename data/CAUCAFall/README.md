# CAUCAFall - Human Fall Recognition in an Uncontrolled Environment

**Dataset ID:** `CAUCAFall`

**Source location:** `DATASET_ROOT/CAUCAFall - Human Fall Recognition in an Uncontrolled Environment` (`DATASET_ROOT` is your configured download directory).

**Pipeline:** Unassigned pending suitability audit.

**Role:** Downloaded reserve dataset; no training/validation/test role assigned.

**Preparation:** Annotation audit completed; model inputs and splits not prepared.

```text
CAUCAFall/
  raw/                       # local source videos or archive contents
  frames/<version>/images/   # future extracted frames
  crops/<version>/           # future crops, if applicable
  manifests/<version>/       # future source inventory
  splits/<version>/          # future approved split assignments
  runs/<run-id>/              # future pipeline outputs
```

These are folder conventions, not generated data. Only this README has been added here. The source folder now has a descriptive Finder name; its internal filenames are unchanged. This dataset does not yet have prepared image folders or approved train/validation/test splits in this project.

## Provenance and labels

19,999 YOLO-style box labels (class, normalized center x/y, width/height); 19,995 exact image-label pairs; 6 images lack a same-stem label and 4 labels lack a same-stem image. Dataset details workbook provides recording metadata, not pose targets.

Not created / not verified.

Every frame, face crop and model result must retain `dataset_id=CAUCAFall`, source clip, source frame/timestamp and, when available, actor and camera IDs. Derived crops inherit the source split. Folder naming is provenance labeling, not additional pose annotations.

**Next step:** Resolve 6 missing image-label matches and 4 orphan labels; split by subject before detector training; create pose/mesh supervision separately.

See [the annotation audit](../../preparation/ANNOTATION_AUDIT.md) for evidence and limitations.
