"""Validate a YOLO-format dataset (structure, label format, class balance).

Usage:
    python scripts/validate_dataset.py --dataset dataset
"""
import argparse
from collections import Counter
from pathlib import Path

import yaml

IMG_EXT = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", default="dataset")
    args = ap.parse_args()
    root = Path(args.dataset)

    cfg = yaml.safe_load((root / "data.yaml").read_text())
    names = cfg["names"]
    n_cls = len(names)
    print(f"Classes ({n_cls}): {names}")

    problems = 0
    totals = {}
    for split in ("train", "val", "test"):
        img_dir, lbl_dir = root / "images" / split, root / "labels" / split
        imgs = sorted(p for p in img_dir.glob("*") if p.suffix.lower() in IMG_EXT)
        counts = Counter()
        empty = 0
        for img in imgs:
            lbl = lbl_dir / f"{img.stem}.txt"
            if not lbl.exists():
                print(f"[MISSING LABEL] {split}/{img.name}")
                problems += 1
                continue
            lines = [l.split() for l in lbl.read_text().splitlines() if l.strip()]
            if not lines:
                empty += 1
            for i, parts in enumerate(lines, 1):
                if len(parts) != 5:
                    print(f"[BAD FORMAT] {lbl.name} line {i}: {parts}")
                    problems += 1
                    continue
                try:
                    c = int(parts[0])
                    x, y, w, h = map(float, parts[1:])
                except ValueError:
                    print(f"[NOT NUMERIC] {lbl.name} line {i}: {parts}")
                    problems += 1
                    continue
                if not 0 <= c < n_cls:
                    print(f"[BAD CLASS ID] {lbl.name} line {i}: {c}")
                    problems += 1
                if not all(0 <= v <= 1 for v in (x, y, w, h)) or w <= 0 or h <= 0:
                    print(f"[NOT NORMALIZED] {lbl.name} line {i}: {parts}")
                    problems += 1
                counts[c] += 1
        # labels without images
        img_stems = {p.stem for p in imgs}
        for lbl in lbl_dir.glob("*.txt"):
            if lbl.stem not in img_stems:
                print(f"[ORPHAN LABEL] {split}/{lbl.name}")
                problems += 1
        totals[split] = len(imgs)
        print(f"\n{split}: {len(imgs)} images, {empty} without objects")
        for c in range(n_cls):
            print(f"   {names[c]:<12} {counts[c]} boxes")

    total = sum(totals.values())
    if total:
        print("\nSplit ratio: " + ", ".join(f"{k} {v / total:.0%}" for k, v in totals.items()))
    print(f"Total images: {total}")
    print("\nRESULT:", "OK - no problems found" if problems == 0 else f"{problems} problem(s) found")


if __name__ == "__main__":
    main()
