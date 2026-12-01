"""Run best.pt on the test images (boxes + labels + confidence saved on each image).

Usage:
    python scripts/predict.py                       # whole test folder
    python scripts/predict.py --source some/folder  # any folder or image
"""
import argparse
from pathlib import Path

from ultralytics import YOLO

ROOT = Path(__file__).resolve().parents[1]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--weights", default=str(ROOT / "models" / "best.pt"))
    ap.add_argument("--source", default=str(ROOT / "dataset" / "images" / "test"))
    ap.add_argument("--conf", type=float, default=0.35)
    ap.add_argument("--name", default="test_predictions")
    args = ap.parse_args()

    res = YOLO(args.weights).predict(source=args.source, conf=args.conf, save=True,
                                     project=str(ROOT / "outputs" / "predictions"),
                                     name=args.name, exist_ok=True)
    print(f"{len(res)} images processed -> outputs/predictions/{args.name}")
    if len(res) < 15:
        print("NOTE: the task needs at least 15 prediction images - add more test images or use --source with extra unseen images.")


if __name__ == "__main__":
    main()
