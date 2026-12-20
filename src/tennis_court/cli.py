"""tennis-court detect <image-or-video> [--out court.json] [--viz court.jpg]"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import cv2

from .detector import CourtDetector, sample_frames

VIDEO_EXT = {".mp4", ".mov", ".m4v", ".avi", ".mkv", ".webm"}


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="tennis-court", description="Detect a tennis court in an image or a fixed-camera video.")
    sub = ap.add_subparsers(dest="cmd", required=True)
    d = sub.add_parser("detect", help="detect the court and print/save JSON")
    d.add_argument("input", type=Path, help="image or video file")
    d.add_argument("--out", type=Path, help="write the result JSON here (default: print it)")
    d.add_argument("--viz", type=Path, help="write an image with the court drawn on it")
    d.add_argument("--frames", type=int, default=8, help="video frames to average (default 8)")
    d.add_argument("--model", type=Path, help="local ONNX model (default: download from Hugging Face)")
    d.add_argument("--labels", action="store_true", help="label keypoints in --viz")
    args = ap.parse_args(argv)

    det = CourtDetector(args.model)
    if args.input.suffix.lower() in VIDEO_EXT:
        frames = sample_frames(args.input, args.frames)
        court = det.detect_frames(frames)
        preview = frames[len(frames) // 2]
    else:
        preview = cv2.imread(str(args.input), cv2.IMREAD_COLOR)
        if preview is None:
            print(f"cannot read {args.input}", file=sys.stderr)
            return 2
        court = det.detect(preview)
    text = court.to_json(args.out)
    if args.out is None:
        print(text)
    if args.viz:
        cv2.imwrite(str(args.viz), court.draw(preview, labels=args.labels))
    if not court.ok:
        print("warning: court not found with confidence (ok=false)", file=sys.stderr)
    return 0 if court.ok else 1


if __name__ == "__main__":
    sys.exit(main())
