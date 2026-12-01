"""Evaluate best.pt on val and test: overall + per-class metrics -> CSV.

Usage:
    python scripts/evaluate.py --weights models/best.pt
"""
import argparse
from pathlib import Path

import pandas as pd
import torch
import yaml
from ultralytics import YOLO

ROOT = Path(__file__).resolve().parents[1]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--weights", default=str(ROOT / "models" / "best.pt"))
    ap.add_argument("--imgsz", type=int, default=640)
    args = ap.parse_args()

    cfg = yaml.safe_load((ROOT / "dataset" / "data.yaml").read_text())
    cfg["path"] = str((ROOT / "dataset").resolve())
    data = ROOT / "dataset" / "data_local.yaml"
    data.write_text(yaml.safe_dump(cfg, sort_keys=False))

    model = YOLO(args.weights)
    out = ROOT / "outputs" / "training_results"
    out.mkdir(parents=True, exist_ok=True)
    summary = []
    for split in ("val", "test"):
        m = model.val(data=str(data), split=split, imgsz=args.imgsz,
                      device=0 if torch.cuda.is_available() else "cpu", verbose=False,
                      project=str(out), name=f"eval_{split}", exist_ok=True)
        print(f"\n===== {split.upper()} =====")
        print(f"Precision    : {m.box.mp:.3f}\nRecall       : {m.box.mr:.3f}")
        print(f"mAP@0.5      : {m.box.map50:.3f}\nmAP@0.5:0.95 : {m.box.map:.3f}")
        rows = [{"split": split, "class": model.names[int(c)], "precision": m.box.p[i],
                 "recall": m.box.r[i], "mAP@0.5": m.box.ap50[i], "mAP@0.5:0.95": m.box.ap[i]}
                for i, c in enumerate(m.box.ap_class_index)]
        df = pd.DataFrame(rows).round(3)
        print(df.drop(columns="split").to_string(index=False))
        if len(df):
            print("Best class :", df.loc[df["mAP@0.5"].idxmax(), "class"])
            print("Worst class:", df.loc[df["mAP@0.5"].idxmin(), "class"])
        summary.append(df)
        pd.DataFrame([{"split": split, "precision": m.box.mp, "recall": m.box.mr,
                       "mAP@0.5": m.box.map50, "mAP@0.5:0.95": m.box.map}]).round(3) \
            .to_csv(out / f"overall_{split}.csv", index=False)
    pd.concat(summary).to_csv(out / "per_class_metrics.csv", index=False)
    print("\nSaved CSVs + confusion matrices in", out)


if __name__ == "__main__":
    main()
