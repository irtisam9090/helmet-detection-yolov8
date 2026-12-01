"""Train YOLOv8 locally (VS Code) - same settings as the Colab notebook.

Usage (from the cv_project folder):
    python scripts/train.py                       # YOLOv8n, 30 epochs, 640, batch 8
    python scripts/train.py --model yolov8s.pt --name yolov8s_exp2 --epochs 50

It will: build a local data yaml with absolute paths, train, copy best.pt to
models/, evaluate on val+test, and write outputs/training_results/<name>/training_info.txt
(GPU, time, configuration) for your report.
"""
import argparse
import time
from pathlib import Path

import torch
import yaml
from ultralytics import YOLO

ROOT = Path(__file__).resolve().parents[1]


def local_yaml() -> Path:
    cfg = yaml.safe_load((ROOT / "dataset" / "data.yaml").read_text())
    cfg["path"] = str((ROOT / "dataset").resolve())
    out = ROOT / "dataset" / "data_local.yaml"
    out.write_text(yaml.safe_dump(cfg, sort_keys=False))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="yolov8n.pt")
    ap.add_argument("--name", default="yolov8n_baseline")
    ap.add_argument("--epochs", type=int, default=30)
    ap.add_argument("--imgsz", type=int, default=640)
    ap.add_argument("--batch", type=int, default=8)
    ap.add_argument("--workers", type=int, default=2)
    args = ap.parse_args()

    cuda = torch.cuda.is_available()
    gpu = torch.cuda.get_device_name(0) if cuda else "CPU only"
    print("GPU Available:", cuda)
    print("Device       :", gpu)
    if not cuda:
        print("WARNING: no GPU found. Training on CPU is very slow (hours). "
              "Use the Colab notebook for training, then copy best.pt here.")

    data = local_yaml()
    model = YOLO(args.model)
    start = time.time()
    model.train(
        data=str(data), epochs=args.epochs, imgsz=args.imgsz, batch=args.batch,
        pretrained=True, device=0 if cuda else "cpu", workers=args.workers,
        project=str(ROOT / "outputs" / "training_results"), name=args.name, exist_ok=True,
    )
    minutes = (time.time() - start) / 60

    run = ROOT / "outputs" / "training_results" / args.name
    best_src = run / "weights" / "best.pt"
    (ROOT / "models").mkdir(exist_ok=True)
    target = ROOT / "models" / ("best.pt" if args.name == "yolov8n_baseline" else f"best_{args.name}.pt")
    target.write_bytes(best_src.read_bytes())

    info = (f"Model: {args.model}\nEpochs: {args.epochs}\nImage size: {args.imgsz}\n"
            f"Batch: {args.batch}\nPlatform: local machine\nGPU: {gpu}\n"
            f"Training time: {minutes:.1f} min\nBest weights: {target}\n")
    (run / "training_info.txt").write_text(info)
    print("\n" + info)
    print("Next: python scripts/evaluate.py --weights", target)


if __name__ == "__main__":
    main()
