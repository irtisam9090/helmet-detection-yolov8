"""Create DRAFT YOLO labels for your OWN images so annotating is faster.

You must still open every image in LabelImg / CVAT / Roboflow, then fix wrong boxes,
add missing ones and assign helmet / no_helmet. The task requires 100+ images that are
manually annotated by YOU - drafts are only a starting point, never the final answer.

Default: COCO yolov8n finds 'person' (COCO id 0) and writes it as our class 2.
If you already trained a helmet model, pass --weights models/best.pt --map "0:0,1:1,2:2".

Usage:
    python scripts/prelabel.py --images my_images --out my_images_draft
Then open 'my_images_draft' in LabelImg (YOLO mode, it reads classes.txt) or import into CVAT.
"""
import argparse
import shutil
from pathlib import Path

from ultralytics import YOLO

IMG_EXT = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
CLASSES = ["helmet", "no_helmet", "person"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--images", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--weights", default="yolov8n.pt")
    ap.add_argument("--map", default="0:2", help='"model_class:our_class,..." (default COCO person -> 2)')
    ap.add_argument("--conf", type=float, default=0.3)
    args = ap.parse_args()

    cmap = {int(a): int(b) for a, b in (p.split(":") for p in args.map.split(","))}
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    (out / "classes.txt").write_text("\n".join(CLASSES) + "\n")

    model = YOLO(args.weights)
    n = 0
    for img in sorted(p for p in Path(args.images).iterdir() if p.suffix.lower() in IMG_EXT):
        r = model.predict(str(img), conf=args.conf, verbose=False)[0]
        lines = []
        for b in r.boxes:
            c = int(b.cls)
            if c in cmap:
                x, y, w, h = b.xywhn[0].tolist()
                lines.append(f"{cmap[c]} {x:.6f} {y:.6f} {w:.6f} {h:.6f}")
        shutil.copy2(img, out / img.name)
        (out / f"{img.stem}.txt").write_text("\n".join(lines) + ("\n" if lines else ""))
        n += 1
    print(f"Drafted {n} images in {out}. Now REVIEW and correct them manually.")


if __name__ == "__main__":
    main()
