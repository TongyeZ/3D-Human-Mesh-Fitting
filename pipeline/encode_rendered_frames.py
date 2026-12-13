"""Encode Blender-rendered PNG frames as an MP4 using OpenCV."""

import argparse
import re
from pathlib import Path

import cv2


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--frames", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--fps", required=True, type=float)
    args, _ = parser.parse_known_args()
    frames = list(args.frames.glob("frame_*.png"))
    frames.sort(key=lambda p: int(re.search(r"(\d+)$", p.stem).group(1)))
    if not frames:
        raise SystemExit("No rendered PNG frames found in {}".format(args.frames))
    if args.fps <= 0:
        raise SystemExit("FPS must be positive")
    first = cv2.imread(str(frames[0]), cv2.IMREAD_COLOR)
    if first is None:
        raise SystemExit("Could not read rendered frame: {}".format(frames[0]))
    height, width = first.shape[:2]
    args.output.parent.mkdir(parents=True, exist_ok=True)
    writer = cv2.VideoWriter(str(args.output), cv2.VideoWriter_fourcc(*"mp4v"), args.fps, (width, height))
    if not writer.isOpened():
        raise SystemExit("OpenCV could not initialize the MP4 writer")
    try:
        for path in frames:
            frame = cv2.imread(str(path), cv2.IMREAD_COLOR)
            if frame is None or frame.shape[:2] != (height, width):
                raise SystemExit("Invalid or mismatched rendered frame: {}".format(path))
            writer.write(frame)
    finally:
        writer.release()
    print("Encoded {} frames at {} fps: {}".format(len(frames), args.fps, args.output))


if __name__ == "__main__":
    main()
