#!/usr/bin/env python3
"""Run framewise OpenPose + official SMPLify-X fitting on a video (no training)."""
from __future__ import annotations

import argparse
import json
import os
import shutil
import subprocess
import sys
from pathlib import Path


def run(command: list[str], *, cwd: Path | None = None, env: dict[str, str] | None = None) -> None:
    print("+", " ".join(str(part) for part in command), flush=True)
    subprocess.run(command, cwd=cwd, check=True, env=env)


def main() -> int:
    project = Path(__file__).resolve().parents[1]
    ext = project / "external" / "smpl"
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--video", required=True, type=Path)
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--openpose-bin", type=Path,
                        default=Path(os.environ.get("OPENPOSE_BIN", ext / "openpose/build/examples/openpose/openpose.bin")))
    parser.add_argument("--smplify-root", type=Path, default=ext / "smplify-x")
    parser.add_argument("--python", type=Path, default=Path(sys.executable),
                        help="Python in an environment with SMPLify-X dependencies installed")
    parser.add_argument("--model-folder", type=Path, default=ext / "models")
    parser.add_argument("--vposer-ckpt", type=Path, default=ext / "vposer")
    parser.add_argument("--part-segm-fn", type=Path, default=ext / "smplx_parts_segm.pkl")
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    parser.add_argument("--frame-stride", type=int, default=1,
                        help="Fit every Nth input frame; use 1 for the full sequence")
    parser.add_argument("--max-frames", type=int, default=0,
                        help="Optional cap for a smoke run; 0 processes the whole video")
    parser.add_argument("--skip-video", action="store_true",
                        help="Export OBJ meshes but do not call the Blender frames-to-video renderer")
    parser.add_argument("--blender-fps", type=float, default=0,
                        help="Override source FPS for the mesh-only MP4; 0 uses the effective sampled FPS")
    args = parser.parse_args()

    video = args.video.expanduser().resolve(strict=True)
    out = args.out.expanduser().resolve()
    openpose_bin = args.openpose_bin.expanduser().resolve()
    smplify_root = args.smplify_root.expanduser().resolve()
    python = args.python.expanduser().resolve()
    model_folder = args.model_folder.expanduser().resolve()
    vposer_ckpt = args.vposer_ckpt.expanduser().resolve()
    part_segm = args.part_segm_fn.expanduser().resolve()
    if out.exists():
        parser.error(f"Output already exists; choose a fresh directory: {out}")
    if args.frame_stride < 1 or args.max_frames < 0:
        parser.error("--frame-stride must be >= 1 and --max-frames must be >= 0")

    missing = []
    for label, path in (("OpenPose executable", openpose_bin),
                        ("SMPLify-X entry point", smplify_root / "smplifyx/main.py"),
                        ("SMPL-X model folder", model_folder),
                        ("VPoser checkpoint folder", vposer_ckpt),
                        ("project mesh video wrapper", project / "pipeline/frames-to-video")):
        if not path.exists():
            missing.append(f"{label}: {path}")
    if args.device == "cuda" and not part_segm.is_file():
        missing.append(f"SMPL-X part segmentation: {part_segm}")
    if missing:
        parser.error("Missing baseline files:\n  " + "\n  ".join(missing))

    try:
        import cv2
    except ImportError as exc:
        parser.error(f"OpenCV is required to sample video frames: {exc}")

    out.mkdir(parents=True)
    data = out / "input"
    images = data / "images"
    keypoints = data / "keypoints"
    meshes = out / "meshes"
    images.mkdir(parents=True)
    keypoints.mkdir(parents=True)
    meshes.mkdir()

    cap = cv2.VideoCapture(str(video))
    if not cap.isOpened():
        parser.error(f"Cannot open video: {video}")
    source_fps = cap.get(cv2.CAP_PROP_FPS)
    source_fps = source_fps if source_fps > 0 else 30.0
    source_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    frame_index = 0
    saved = 0
    try:
        while True:
            ok, frame = cap.read()
            if not ok or (args.max_frames and saved >= args.max_frames):
                break
            if frame_index % args.frame_stride == 0:
                frame_path = images / f"frame_{frame_index:08d}.jpg"
                if not cv2.imwrite(str(frame_path), frame):
                    parser.error(f"Could not write sampled frame: {frame_path}")
                saved += 1
            frame_index += 1
    finally:
        cap.release()
    if not saved:
        parser.error("No frames were extracted from the input video")
    print(f"Extracted {saved} frames from {video.name} (source FPS {source_fps:.6g})", flush=True)

    openpose_args = [str(openpose_bin), "--image_dir", str(images),
                     "--write_json", str(keypoints), "--display", "0",
                     "--render_pose", "0", "--model_pose", "BODY_25",
                     "--model_folder", str(ext / "openpose/models"),
                     "--face", "--hand"]
    openpose_env = os.environ.copy()
    if sys.platform == "darwin":
        dylib_dir = str(ext / "openpose-build-env" / "lib")
        existing_dylib_path = openpose_env.get("DYLD_LIBRARY_PATH")
        openpose_env["DYLD_LIBRARY_PATH"] = dylib_dir + (
            os.pathsep + existing_dylib_path if existing_dylib_path else "")
    run(openpose_args, env=openpose_env)
    json_files = list(keypoints.glob("*.json"))
    if not json_files:
        parser.error("OpenPose completed without writing keypoint JSON files")

    smplify_args = [str(python), str(smplify_root / "smplifyx/main.py"),
                    "--config", "cfg_files/fit_smplx.yaml",
                    "--data_folder", str(data),
                    "--output_folder", str(out / "fitting"),
                    "--model_folder", str(model_folder),
                    "--vposer_ckpt", str(vposer_ckpt),
                    "--use_vposer", "True",
                    "--use_cuda", "True" if args.device == "cuda" else "False",
                    "--visualize", "False", "--interactive", "False",
                    "--save_meshes", "True"]
    if args.device == "cuda":
        smplify_args.extend(["--part_segm_fn", str(part_segm),
                             "--interpenetration", "True"])
    else:
        # The upstream collision module requires CUDA. Keep CPU fitting usable.
        smplify_args.extend(["--interpenetration", "False"])
    run(smplify_args, cwd=smplify_root)

    # Upstream writes meshes/{frame_stem}/{person_id}.obj. Flatten this into the
    # sequence naming convention consumed by pipeline/frames-to-video.
    person_count = 0
    mesh_root = out / "fitting" / "meshes"
    for frame_dir in sorted(p for p in mesh_root.iterdir() if p.is_dir()):
        try:
            frame_id = int(frame_dir.name.rsplit("_", 1)[-1])
        except ValueError:
            continue
        for person_mesh in sorted(frame_dir.glob("*.obj")):
            person_id = int(person_mesh.stem) if person_mesh.stem.isdigit() else person_count
            destination = meshes / f"frame_{frame_id:08d}_person_{person_id:02d}.obj"
            shutil.copy2(person_mesh, destination)
            person_count += 1
    if not person_count:
        parser.error(f"SMPLify-X produced no OBJ meshes under {mesh_root}")

    effective_fps = args.blender_fps or source_fps / args.frame_stride
    video_path = None
    if not args.skip_video:
        video_path = out / "smplx_mesh_3d.mp4"
        run([str(project / "pipeline/frames-to-video"),
             "--input", str(meshes), "--output", str(video_path),
             "--fps", f"{effective_fps:.8g}"])

    metadata = {
        "method": "OpenPose BODY_25 + SMPLify-X with SMPL-X",
        "training": False,
        "video": str(video),
        "source_fps": source_fps,
        "frame_stride": args.frame_stride,
        "frames_sampled": saved,
        "openpose_json_files": len(json_files),
        "meshes_exported": person_count,
        "device": args.device,
        "mesh_video": str(video_path) if video_path else None,
    }
    (out / "run.json").write_text(json.dumps(metadata, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(metadata, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
