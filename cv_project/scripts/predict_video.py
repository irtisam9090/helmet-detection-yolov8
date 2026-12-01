"""Run the trained model on a video and save the annotated result.

Usage:
    python scripts/predict_video.py --model models/best.pt --video input.mp4
"""
import argparse

from ultralytics import YOLO


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="models/best.pt")
    ap.add_argument("--video", required=True)
    ap.add_argument("--conf", type=float, default=0.35)
    ap.add_argument("--out", default="outputs/demo_results")
    args = ap.parse_args()

    YOLO(args.model).predict(source=args.video, conf=args.conf, save=True,
                             project=args.out, name="video_demo", exist_ok=True)
    print(f"Annotated video saved in {args.out}/video_demo")


if __name__ == "__main__":
    main()
