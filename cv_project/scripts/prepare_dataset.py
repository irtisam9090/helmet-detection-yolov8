"""Remove duplicate images and split an annotated YOLO export into train/val/test.

Put ALL your images and their .txt label files together in one folder
(e.g. the Roboflow/CVAT export 'raw_export/'), then run:

    python scripts/prepare_dataset.py --src raw_export --dst dataset

Splits 70/20/10 with a fixed seed. Exact duplicates (same file hash) are skipped.
Near-duplicates are also flagged using a tiny average-hash.
"""
import argparse
import hashlib
import random
import shutil
from pathlib import Path

import cv2

IMG_EXT = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}


def file_hash(p: Path) -> str:
    return hashlib.md5(p.read_bytes()).hexdigest()


def ahash(p: Path, size=8) -> int:
    img = cv2.imread(str(p), cv2.IMREAD_GRAYSCALE)
    if img is None:
        return 0
    img = cv2.resize(img, (size, size), interpolation=cv2.INTER_AREA)
    bits = (img > img.mean()).flatten()
    return int("".join("1" if b else "0" for b in bits), 2)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", required=True, help="folder with images + .txt labels")
    ap.add_argument("--dst", default="dataset")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--near-dup-bits", type=int, default=3,
                    help="max differing bits (of 64) to call two images near-duplicates")
    args = ap.parse_args()

    src, dst = Path(args.src), Path(args.dst)
    imgs = sorted(p for p in src.rglob("*") if p.suffix.lower() in IMG_EXT)
    print(f"Found {len(imgs)} images")

    seen, hashes, keep, dups, near = set(), [], [], 0, []
    for p in imgs:
        lbl = p.with_suffix(".txt")
        if not lbl.exists():
            print(f"skip (no label): {p.name}")
            continue
        h = file_hash(p)
        if h in seen:
            dups += 1
            continue
        seen.add(h)
        ah = ahash(p)
        for q, qh in hashes:
            if bin(ah ^ qh).count("1") <= args.near_dup_bits:
                near.append((p.name, q.name))
                break
        hashes.append((p, ah))
        keep.append(p)

    print(f"Exact duplicates removed: {dups}")
    if near:
        print("Possible near-duplicates (review manually, NOT removed):")
        for a, b in near:
            print(f"   {a}  ~  {b}")

    random.seed(args.seed)
    random.shuffle(keep)
    n = len(keep)
    n_train, n_val = round(n * 0.7), round(n * 0.2)
    splits = {
        "train": keep[:n_train],
        "val": keep[n_train:n_train + n_val],
        "test": keep[n_train + n_val:],
    }

    for split, files in splits.items():
        (dst / "images" / split).mkdir(parents=True, exist_ok=True)
        (dst / "labels" / split).mkdir(parents=True, exist_ok=True)
        for p in files:
            shutil.copy2(p, dst / "images" / split / p.name)
            shutil.copy2(p.with_suffix(".txt"), dst / "labels" / split / (p.stem + ".txt"))
        print(f"{split}: {len(files)} images")
    print("Done. Now run: python scripts/validate_dataset.py --dataset", dst)


if __name__ == "__main__":
    main()
