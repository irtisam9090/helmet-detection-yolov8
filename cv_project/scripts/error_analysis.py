"""Auto-find weak predictions on a split and write an error-analysis table.

Compares model predictions to ground-truth YOLO labels with IoU matching and
classifies each problem as: False negative, False positive, Wrong class.
You then add the 'Possible Reason' column by LOOKING at the saved images.

Usage:
    python scripts/error_analysis.py --model models/best.pt --dataset dataset --split test
"""
import argparse
from pathlib import Path

import cv2
import pandas as pd
from ultralytics import YOLO

IMG_EXT = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}


def iou(a, b):
    ax1, ay1, ax2, ay2 = a
    bx1, by1, bx2, by2 = b
    iw, ih = max(0, min(ax2, bx2) - max(ax1, bx1)), max(0, min(ay2, by2) - max(ay1, by1))
    inter = iw * ih
    union = (ax2 - ax1) * (ay2 - ay1) + (bx2 - bx1) * (by2 - by1) - inter
    return inter / union if union else 0


def load_gt(lbl, w, h):
    boxes = []
    if lbl.exists():
        for line in lbl.read_text().splitlines():
            if not line.strip():
                continue
            c, x, y, bw, bh = line.split()
            x, y, bw, bh = float(x) * w, float(y) * h, float(bw) * w, float(bh) * h
            boxes.append((int(c), (x - bw / 2, y - bh / 2, x + bw / 2, y + bh / 2)))
    return boxes


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--dataset", default="dataset")
    ap.add_argument("--split", default="test")
    ap.add_argument("--conf", type=float, default=0.35)
    ap.add_argument("--iou-thr", type=float, default=0.5)
    ap.add_argument("--out", default="outputs/error_analysis")
    args = ap.parse_args()

    model = YOLO(args.model)
    names = model.names
    root = Path(args.dataset)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    rows = []
    for img_path in sorted(p for p in (root / "images" / args.split).glob("*") if p.suffix.lower() in IMG_EXT):
        img = cv2.imread(str(img_path))
        h, w = img.shape[:2]
        gt = load_gt(root / "labels" / args.split / f"{img_path.stem}.txt", w, h)
        res = model.predict(img, conf=args.conf, verbose=False)[0]
        preds = [(int(b.cls), b.xyxy[0].tolist(), float(b.conf)) for b in res.boxes]

        used = set()
        img_errors = []
        for gc, gbox in gt:
            best, best_iou = None, 0
            for j, (pc, pbox, _) in enumerate(preds):
                if j in used:
                    continue
                v = iou(gbox, pbox)
                if v > best_iou:
                    best, best_iou = j, v
            if best is None or best_iou < args.iou_thr:
                img_errors.append((names[gc], "not detected", "False negative",
                                   "small object" if (gbox[2] - gbox[0]) * (gbox[3] - gbox[1]) < 0.01 * w * h else ""))
            else:
                used.add(best)
                pc = preds[best][0]
                if pc != gc:
                    img_errors.append((names[gc], names[pc], "Wrong class", ""))
        for j, (pc, _, conf) in enumerate(preds):
            if j not in used and not any(iou(pb, g[1]) >= args.iou_thr for g in gt for pb in [preds[j][1]]):
                img_errors.append(("none", f"{names[pc]} ({conf:.2f})", "False positive", ""))

        if img_errors:
            for actual, pred, etype, reason in img_errors:
                rows.append({"Image": img_path.name, "Actual Object": actual,
                             "Model Prediction": pred, "Error Type": etype,
                             "Possible Reason": reason or "TODO: fill in after viewing image"})
            cv2.imwrite(str(out / img_path.name), res.plot())

    df = pd.DataFrame(rows)
    csv = out / "error_analysis_table.csv"
    df.to_csv(csv, index=False)
    print(df.to_string(index=False) if len(df) else "No errors found at this threshold.")
    print(f"\n{len(df)} errors saved to {csv}; annotated images in {out}")


if __name__ == "__main__":
    main()
