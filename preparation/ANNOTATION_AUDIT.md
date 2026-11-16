# Local dataset annotation audit

Audited 15 November 2026. This audit inspects the downloaded files, including all text annotations, workbook schemas and nested archive listings. It does not claim that video/frame alignment, bounding-box accuracy, calibration or neural training have been validated. Only aggregate findings are published; patient-level labels and raw data stay local.

## Downloaded folder names

The six extracted top-level folders and five matching ZIP archives were renamed in Finder. Internal filenames, archive contents, dataset IDs and split assignments were preserved. Descriptions below identify the datasets; they are not asserted to be formal expansions of every acronym. UBFC remains archive-only.

| Previous name | New folder/archive basename |
|---|---|
| `GMDCSA24` | `GMDCSA24 - Human Fall Detection in Videos` |
| `MCFD` | `MCFD - Multiple Cameras Fall Dataset` |
| `CAUCAFall` | `CAUCAFall - Human Fall Recognition in an Uncontrolled Environment` |
| `EDF` | `EDF - Non-Occluded Fall Detection Dataset` |
| `OCCU` | `OCCU - Occluded Fall Detection Dataset` |
| `WU-SAHZU-EMU` | `WU-SAHZU-EMU - Epilepsy Monitoring Unit Video Dataset` |
| `UBFC_FallDataset` | `UBFC - Le2i Fall Detection Dataset` |

## Annotation coverage

| Dataset | What is present locally | Training implication |
|---|---|---|
| GMDCSA24 | 8 CSV files with clip-level ADL/Fall descriptions and metadata; no supplied 2D joints, 3D joints or mesh targets found. | Activity classification labels only; not body pose/shape supervision. |
| MCFD | 192 AVI videos only; no local annotation or camera-calibration files found. | Candidate FLEX inference inputs after synchronization and 2D pose extraction; original supervised FLEX training targets absent. |
| CAUCAFall | 19,999 YOLO-style box labels (class, normalized center x/y, width/height); 19,995 exact image-label pairs; 6 images lack a same-stem label and 4 labels lack a same-stem image. Dataset details workbook provides recording metadata, not pose targets. | Can support fall/person-box detection after match repairs and subject split; boxes are not body joints or mesh targets. |
| EDF | 80 fall start/end intervals; floor-plane coefficients; RGB/depth binary frames; 15 totalFrames.mat files contain scalar frame counts, not joints. | Activity interval labels and depth observations; depth needs decoding/alignment/calibration before fitting losses can use it. |
| OCCU | 60 fall start/end intervals; floor-plane coefficients; RGB/depth binary frames; 10 totalFrames.mat files contain scalar frame counts, not joints. | Activity interval labels and depth observations; views were recorded separately and cannot form synchronized FLEX inputs. |
| WU-SAHZU-EMU | Label.xlsx contains 33 seizure records with EEG/clinical onset times and seizure type. All 33 match video IDs; 4 of 37 videos have no matching onset row. No local pose annotation files found. | Seizure timing/classification labels, not skeleton or face-shape supervision; absent onset rows do not establish negative labels. |
| UBFC_FallDataset | 190 videos in 6 nested archives; 130 matching annotation files in Coffee_room_01/02 and Home_01/02, with fall intervals and per-frame box records. Lecture_room (27 videos) and Office (33) have no annotations in this download. | Partial interval/box supervision for fall detection; no 3D joint/mesh supervision found. |

## Issues to resolve before training

- **CAUCAFall:** 20,001 local PNGs and 19,999 box-label TXT files yield 19,995 exact pairs. All 19,999 label rows have five numeric fields, class 0/1, normalized coordinates and positive width/height. These checks do not verify box accuracy or image decoding. There are 13,610 class-0 and 6,389 class-1 boxes. The 100 classes.txt files contain either `nofall` (50 files) or `nofall` then `fall` (50). Use a consistent class map. The six unmatched image stems and four orphan label stems are listed in `audit/annotation-audit.json`; do not silently pair filenames by similarity. The local counts differ from the published 20,002-frame count. `Dataset details.xlsx`, sheet `Hoja1`, C10:G10 and I10:M10, supplies activity, frame count, camera-fall distance, fall angle and occlusion metadata, plus lighting descriptions. These are not joint coordinates.
- **EDF / OCCU:** all interval rows have four fields and ordered start/end indices (80 EDF, 60 OCCU). EDF's final field is 1; OCCU has values 1/2/3 (20 each). The meaning of these codes and exact correspondence to decoded video frames still need confirmation. No skeleton coordinates were found in the text/MAT files: all 25 MAT files store a 1-by-1 `NUM_OF_FILE` integer. Binary files reside in RGB/depth folders; individual binary frames were not fully decoded. Floor-plane coefficients are scene geometry, not body pose or full camera calibration. EDF contains three depth-view folders per participant despite the published two-view protocol, so choose the intended views explicitly.
- **WU-SAHZU-EMU:** `Label.xlsx`, `Sheet1!A1:E34`, has headers PatID, Seizure Type, #Seizure, EEG onset and Clinical Onset. Forward-filling merged participant cells and matching participant/seizure IDs gives 33 matched video records, with no blank onset cells in these records. Four of 37 videos have no matching row; their status needs clarification. This download has no pose-keypoint annotation files, even though the VSViG paper describes manually annotating 580 frames for its pose model. Do not assume those annotations were included with the videos. Public videos have masked faces, limiting face reconstruction.
- **UBFC / Le2i:** annotations were read directly inside the six nested ZIPs without extracting videos. Coffee_room_01/02 contain 48/22 labeled videos; Home_01/02 contain 30/30. Lecture_room and Office contain 27/33 videos with no TXT labels. Annotated files generally start with fall boundaries and then six-field per-frame records. Six additional single-field lines were found after the initial two lines in Coffee subsets; parse and investigate these before conversion. Some boxes have zero values. Coordinate conventions and bounds must be validated rather than inferred from the archive README alone. Full frame coverage against decoded video length was not checked.

## What this means for the three pipelines

**Anny / Multi-HMR:** pretrained inference and Anny-Fit per-image optimization can start once the missing environment/model assets are installed; they do not require ground-truth mesh labels. Training or fine-tuning an image-to-body predictor needs a defined loss and compatible pose/shape targets or a separately designed weak/pseudo-supervised protocol. None of the downloaded activity labels alone supplies those targets. Generated pseudo-labels cannot serve as independent 3D evaluation ground truth.

**FLEX:** the original supervised training setup needs synchronized multiview 2D inputs and compatible 3D joint/rotation targets. No such target set was found here. MCFD is an inference candidate after alignment, person matching and 2D pose extraction. Camera views must stay in the same data partition for each event.

**FLAME via DECA:** self-supervised DECA training does not inherently require paired 3D scans. It does require usable face images, landmarks, skin masks, identity grouping and the appropriate model assets/losses. These inputs have not been prepared from the local videos. A face-visibility audit comes first; masked WU faces are unsuitable for recovering the underlying face. Learning the FLAME representation itself is a different scan-based task.

No network training is ready merely because a GPU becomes available. The practical next step remains pretrained fitting/inference on the prepared GMDCSA development frames. Existing actor-disjoint splits remain unchanged. For other datasets, establish subject/patient/event grouping before extracting training samples; adjacent frames and different views of the same event must not leak between splits.

## Evidence

Local aggregate results: [annotation-audit.json](audit/annotation-audit.json). Findings concern these downloads, not everything that may be available from the authors.

- GMDCSA24: [author source](https://doi.org/10.1016/j.dib.2024.110892).
- MCFD: [author source](https://www-labs.iro.umontreal.ca/~labimage/Dataset/technicalReport.pdf).
- CAUCAFall: [author source](https://pmc.ncbi.nlm.nih.gov/articles/PMC9508401/).
- EDF: [author source](https://zenodo.org/records/15494102).
- OCCU: [author source](https://zenodo.org/records/15494102).
- WU-SAHZU-EMU: [author source](https://huggingface.co/datasets/xuyankun/WU-SAHZU-EMU-Video/blob/main/README.md).
- UBFC_FallDataset: local archive README.txt (LE2I Dijon; Charfi et al., Journal of Electronic Imaging, 2013).

Model requirements: [FLEX paper](https://arxiv.org/html/2105.01937v4), [DECA training](https://github.com/yfeng95/DECA#training), [VSViG pose annotation method](https://arxiv.org/html/2311.14775v2).
