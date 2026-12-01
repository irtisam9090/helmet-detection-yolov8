"""Extract well-spaced frames from a video (avoids too many consecutive frames).

Usage:
    python scripts/extract_frames.py --video clip.mp4 --out raw_images --every-sec 2
"""
import argparse
from pathlib import Path

import cv2


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--video", required=True)
    ap.add_argument("--out", default="raw_images")
    ap.add_argument("--every-sec", type=float, default=2.0)
    args = ap.parse_args()

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    cap = cv2.VideoCapture(args.video)
    fps = cap.get(cv2.CAP_PROP_FPS) or 25
    step = max(1, int(fps * args.every_sec))
    stem = Path(args.video).stem
    i = saved = 0
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        if i % step == 0:
            cv2.imwrite(str(out / f"{stem}_{saved:04d}.jpg"), frame)
            saved += 1
        i += 1
    cap.release()
    print(f"Saved {saved} frames to {out}")


if __name__ == "__main__":
    main()
