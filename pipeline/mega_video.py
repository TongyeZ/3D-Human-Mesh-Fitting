#!/usr/bin/env python3
"""Run pretrained MEGA on every frame of one video; no training or finetuning."""
from __future__ import annotations

import argparse
import json
import os
import platform
import sys
from pathlib import Path


def write_json(path: Path, value: dict) -> None:
    path.write_text(json.dumps(value, indent=2) + "\n", encoding="utf-8")


def cam_crop_to_full(cam_bbox, box_center, box_size, img_size, focal_length):
    """Map MEGA's crop-camera estimate into full-image camera coordinates."""
    import torch

    img_w, img_h = img_size[:, 0], img_size[:, 1]
    cx, cy, box = box_center[:, 0], box_center[:, 1], box_size
    half_w, half_h = img_w / 2.0, img_h / 2.0
    scaled_box = box * cam_bbox[:, 0] + 1e-9
    tz = 2 * focal_length / scaled_box
    tx = (2 * (cx - half_w) / scaled_box) + cam_bbox[:, 1]
    ty = (2 * (cy - half_h) / scaled_box) + cam_bbox[:, 2]
    return torch.stack([tx, ty, tz], dim=-1)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--video", required=True, type=Path)
    parser.add_argument("--out", required=True, type=Path,
                        help="New output directory for meshes and records")
    parser.add_argument("--mega-root", type=Path,
                        default=Path(__file__).resolve().parents[1] / "external/mega/MEGA")
    parser.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto")
    parser.add_argument("--confidence", type=float, default=0.5)
    parser.add_argument("--overlay", action="store_true",
                        help="Also render an overlay MP4 (requires Linux/EGL; unsupported on macOS)")
    args = parser.parse_args()

    video = args.video.expanduser().resolve(strict=True)
    mega_root = args.mega_root.expanduser().resolve(strict=True)
    out = args.out.expanduser().resolve()
    if out.exists():
        parser.error(f"Output already exists; choose a fresh directory: {out}")
    if not 0.0 <= args.confidence <= 1.0:
        parser.error("--confidence must be between 0 and 1")
    if args.overlay and platform.system() == "Darwin":
        parser.error("--overlay is unsupported on macOS; the run will export OBJ meshes instead")

    required = [
        mega_root / "body_models/smplh/neutral/model.npz",
        mega_root / "body_models/pose_hrnet_w48.pth",
        mega_root / "checkpoint/CVQMAE/mega_hrnet",
        mega_root / "checkpoint/MESH_VQVAE/mesh_vqvae_54",
    ]
    missing = [str(p) for p in required if not p.is_file()]
    if missing:
        parser.error("Missing MEGA inference assets:\n  " + "\n  ".join(missing))

    import cv2
    import numpy as np
    import torch
    from hydra import compose, initialize_config_dir
    from omegaconf import OmegaConf
    from ultralytics import YOLO

    if args.device == "auto":
        device = "cuda" if torch.cuda.is_available() else "cpu"
    else:
        device = args.device
    if device == "cuda" and not torch.cuda.is_available():
        parser.error("CUDA was requested but is unavailable.")

    # PyRender's OffscreenRenderer needs EGL. In mesh-only mode, use pyglet so
    # importing MEGA's training package does not force EGL on a Mac.
    os.environ["PYOPENGL_PLATFORM"] = "egl" if args.overlay else "pyglet"

    sys.path.insert(0, str(mega_root))
    os.chdir(mega_root)
    from mega import CVQMAE, hrnet_w48
    from mega.data.dataset_demo import DemoDataset
    from pytorch3d.transforms import rotation_6d_to_matrix
    import mesh_vq_vae

    renderer = None
    if args.overlay:
        from mega.utils.demo_renderer import Renderer
        renderer = Renderer(1000, 224, faces=np.load(
            mega_root / "body_models/smplh/neutral/model.npz"
        )["f"].astype(np.int32))

    with initialize_config_dir(version_base=None, config_dir=str(mega_root / "configs/config_cvqmae")):
        cfg = compose(config_name="config_demo")

    body = np.load(mega_root / "body_models/smplh/neutral/model.npz")
    faces = body["f"].astype(np.int32)
    detector_path = mega_root / "body_models/yolov8x.pt"
    if not detector_path.is_file():
        from ultralytics.utils.downloads import download
        download(
            "https://github.com/ultralytics/assets/releases/download/v0.0.0/yolov8x.pt",
            str(detector_path.parent),
        )
    detector = YOLO(str(detector_path))

    backbone = hrnet_w48(
        pretrained_ckpt_path=str(mega_root / "body_models/pose_hrnet_w48.pth"),
        downsample=True,
        use_conv=True,
    )
    mega = CVQMAE(backbone=backbone, **OmegaConf.to_container(cfg.model, resolve=True))
    mega.load(str(mega_root / "checkpoint/CVQMAE/mega_hrnet"))
    mega.to(device).eval()

    OmegaConf.update(cfg, "modelconv.device", device, force_add=True)
    conv = mesh_vq_vae.FullyConvAE(cfg.modelconv, test_mode=True)
    decoder = mesh_vq_vae.MeshVQVAE(
        conv, **OmegaConf.to_container(cfg.vqvaemesh, resolve=True)
    )
    decoder.load(path_model=str(mega_root / "checkpoint/MESH_VQVAE/mesh_vqvae_54"))
    decoder.to(device)
    conv.init_test_mode()

    cap = cv2.VideoCapture(str(video))
    if not cap.isOpened():
        parser.error(f"Cannot open video: {video}")
    fps = cap.get(cv2.CAP_PROP_FPS)
    fps = fps if np.isfinite(fps) and fps > 0 else 30.0
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    if width <= 0 or height <= 0:
        cap.release()
        parser.error(f"Video has invalid dimensions: {width}x{height}")

    out.mkdir(parents=True)
    meshes = out / "meshes"
    meshes.mkdir()
    overlay_path = out / "overlay.mp4" if args.overlay else None
    writer = None
    if args.overlay:
        writer = cv2.VideoWriter(
            str(overlay_path), cv2.VideoWriter_fourcc(*"mp4v"), fps, (width, height)
        )
        if not writer.isOpened():
            cap.release()
            parser.error(f"Could not create output video: {overlay_path}")

    records_path = out / "frames.jsonl"
    frame_index = 0
    try:
        with records_path.open("x", encoding="utf-8") as records:
            while True:
                ok, frame = cap.read()
                if not ok:
                    break

                prediction = detector.predict(
                    frame, device=device, classes=[0], conf=args.confidence,
                    save=False, verbose=False
                )[0]
                boxes = (
                    prediction.boxes.xyxy.detach().cpu().numpy()
                    if prediction.boxes is not None
                    else np.empty((0, 4), dtype=np.float32)
                )
                vertices, camera_translations, mesh_paths = [], [], []
                if len(boxes):
                    dataset = DemoDataset(frame, boxes)
                    loader = torch.utils.data.DataLoader(
                        dataset, batch_size=1, shuffle=False, num_workers=0
                    )
                    with torch.inference_mode():
                        for person_index, batch in enumerate(loader):
                            image = batch["img"].to(device)
                            indices = torch.zeros(
                                (image.shape[0], 54), dtype=torch.int32, device=device
                            )
                            logits, pred_rot, pred_cam, mask = mega(
                                indices, image, fixed_ratio=1
                            )
                            predicted = logits.argmax(dim=-1)
                            mesh_indices = (
                                predicted * mask + indices * (~mask.to(torch.bool))
                            ).long()
                            canonical = decoder.decode(mesh_indices)[:image.shape[0]]
                            rot = rotation_6d_to_matrix(pred_rot)
                            verts = (
                                rot @ canonical.transpose(2, 1)
                            ).transpose(2, 1)[0].cpu().numpy()

                            center = batch["box_center"].float()
                            box_size = batch["box_size"].float()
                            image_size = batch["img_size"].float()
                            focal = 1000 / 224 * image_size.max()
                            cam_t = cam_crop_to_full(
                                pred_cam, center, box_size, image_size, focal
                            ).squeeze(0).cpu().numpy()

                            # Export with the same camera translation and 180-degree
                            # X rotation used by MEGA's renderer, without requiring GL.
                            import trimesh
                            mesh = trimesh.Trimesh(
                                vertices=verts.copy() + cam_t.copy(),
                                faces=faces.copy(),
                                process=False,
                            )
                            flip_yz = np.eye(4, dtype=np.float32)
                            flip_yz[1, 1] = -1.0
                            flip_yz[2, 2] = -1.0
                            mesh.apply_transform(flip_yz)
                            mesh_path = meshes / (
                                f"frame_{frame_index:08d}_person_{person_index:02d}.obj"
                            )
                            mesh.export(mesh_path)
                            mesh_paths.append(str(mesh_path.relative_to(out)))
                            if args.overlay:
                                vertices.append(verts)
                                camera_translations.append(cam_t)

                if writer is not None:
                    if vertices:
                        rgba = renderer.render_rgba_multiple(
                            vertices, cam_t=camera_translations,
                            render_res=[width, height], focal_length=focal,
                            mesh_base_color=(0.651, 0.741, 0.859),
                            scene_bg_color=(1, 1, 1),
                        )
                        rgb = frame[:, :, ::-1].astype(np.float32) / 255.0
                        alpha = rgba[:, :, 3:4]
                        composed = rgb * (1 - alpha) + rgba[:, :, :3] * alpha
                        output_frame = np.clip(
                            composed[:, :, ::-1] * 255, 0, 255
                        ).astype(np.uint8)
                    else:
                        output_frame = frame
                    writer.write(output_frame)

                records.write(json.dumps({
                    "frame_index": frame_index,
                    "timestamp_s": frame_index / fps,
                    "person_count": len(boxes),
                    "boxes_xyxy": boxes.tolist(),
                    "mesh_paths": mesh_paths,
                    "status": "ok" if len(boxes) else "no_person_detected",
                }) + "\n")
                records.flush()
                frame_index += 1
    except Exception as exc:
        write_json(out / "failure.json", {
            "frame_index": frame_index,
            "error_type": type(exc).__name__,
            "error": str(exc),
        })
        raise
    finally:
        cap.release()
        if writer is not None:
            writer.release()

    write_json(out / "run.json", {
        "model": "MEGA-CVQMAE-HRNet",
        "training": False,
        "source_video": str(video),
        "fps": fps,
        "frame_count": frame_index,
        "device": device,
        "confidence": args.confidence,
        "overlay_video": str(overlay_path) if overlay_path else None,
        "mesh_folder": str(meshes),
        "records": str(records_path),
        "render_mode": "pyrender_overlay" if args.overlay else "mesh_only",
        "temporal_tracking": False,
    })
    result = {
        "frames": frame_index,
        "overlay": str(overlay_path) if overlay_path else None,
        "meshes": str(meshes),
        "device": device,
    }
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
