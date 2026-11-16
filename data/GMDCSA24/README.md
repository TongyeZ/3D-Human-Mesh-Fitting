# GMDCSA24 - Human Fall Detection in Videos

**Dataset ID:** `GMDCSA24`

**Source location:** `DATASET_ROOT/GMDCSA24 - Human Fall Detection in Videos` (`DATASET_ROOT` is your configured download directory).

**Pipeline:** Anny-Fit / Multi-HMR + Anny; DECA face-crop candidate only.

**Role:** Primary pretrained inference and fitting pilot; no network training.

**Preparation:** 160 clips / 1365 sampled frames prepared; four actors.

```text
GMDCSA24/
  manifests/v1/               # tracked source inventory
  splits/v1/                  # tracked actor-separated folds
  frames/<version>/images/    # local extracted RGB images, grouped by source clip
  crops/<version>/           # optional local crops; not prepared yet
  runs/<run-id>/              # local fitting inputs and outputs
```

The tracked inventory and splits are prepared. The 1,365 extracted frames remain in the original local workspace; they have not been uploaded or moved by this repository organization change. Copy the complete frame-version directory (including its manifests) into this dataset namespace when preparing a new machine, or regenerate it using the root README. Frame image paths are relative to that version directory. Recreate run configurations after relocating because upstream files can embed absolute paths.

## Provenance and labels

8 CSV files with clip-level ADL/Fall descriptions and metadata; no supplied 2D joints, 3D joints or mesh targets found.

Four actor-disjoint folds; 2 development / 1 validation / 1 test actor.

Every frame, face crop and model result must retain `dataset_id=GMDCSA24`, source clip, source frame/timestamp and, when available, actor and camera IDs. Derived crops inherit the source split. Folder naming is provenance labeling, not additional pose annotations.

**Next step:** Review duplicate candidates; install assets and run a development sample

See [the annotation audit](../../preparation/ANNOTATION_AUDIT.md) for evidence and limitations.
