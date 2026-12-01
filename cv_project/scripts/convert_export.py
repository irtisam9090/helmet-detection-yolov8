"""Flatten one or more YOLO exports (Roboflow/CVAT/any) into ONE folder with OUR class ids.

Different datasets use different class names/ids. This script maps them by NAME to
our class ids (see --map) and drops every class that is not mapped.

Usage:
    python scripts/convert_export.py --src downloads/ds1 --out raw_export \
        --map "with_helmet:0,without_helmet:1" --max-images 150

Options:
    --max-images N   keep only N images (random, reproducible). Images that contain
                     class 1 (no_helmet) are preferred, up to half of N, so the
                     rare class is not lost.

Run it once per dataset with the same --out (files are prefixed so names never clash).
Check the printed class names of each export and extend --map if needed.
Then:  python scripts/prepare_dataset.py --src raw_export --dst dataset
"""
import argparse
import random
import shutil
from pathlib import Path

import yaml

IMG_EXT = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", required=True)
    ap.add_argument("--out", default="raw_export")
    ap.add_argument("--map", required=True, help='"name:id,name:id" (names lowercase; - and _ are the same)')
    ap.add_argument("--prefix", default=None, help="file prefix (default: source folder name)")
    ap.add_argument("--max-images", type=int, default=None, help="keep at most this many images")
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    norm = lambda s: s.lower().replace("-", "_").replace(" ", "_")
    name_map = {}
    for pair in args.map.split(","):
        n, i = pair.rsplit(":", 1)
        name_map[norm(n.strip())] = int(i)

    src, out = Path(args.src), Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    prefix = args.prefix or src.name

    ycfg = next(iter(src.rglob("data.yaml")), None)
    if ycfg is None:
        raise SystemExit("No data.yaml found inside the export - cannot read its class names.")
    names = yaml.safe_load(ycfg.read_text())["names"]
    if isinstance(names, dict):
        names = [names[k] for k in sorted(names)]
    print("Export classes:", dict(enumerate(names)))
    id_map = {i: name_map[norm(n)] for i, n in enumerate(names) if norm(n) in name_map}
    print("Mapped:", {names[i]: v for i, v in id_map.items()})
    print("Dropped classes:", [n for i, n in enumerate(names) if i not in id_map])

    items, skipped = [], 0
    for img in sorted(p for p in src.rglob("*") if p.suffix.lower() in IMG_EXT):
        lbl = img.with_suffix(".txt")
        if not lbl.exists():
            lbl = img.parent.parent / "labels" / f"{img.stem}.txt"
        if not lbl.exists():
            skipped += 1
            continue
        lines = []
        for line in lbl.read_text().splitlines():
            parts = line.split()
            if len(parts) >= 5 and int(parts[0]) in id_map:
                lines.append(" ".join([str(id_map[int(parts[0])])] + parts[1:5]))
        if not lines:
            skipped += 1
            continue
        items.append((img, lines))

    if args.max_images and len(items) > args.max_images:
        random.seed(args.seed)
        rare = [it for it in items if any(l.split()[0] == "1" for l in it[1])]
        rest = [it for it in items if it not in rare]
        random.shuffle(rare)
        random.shuffle(rest)
        take_rare = rare[: args.max_images // 2]
        take_rest = (rest + rare[args.max_images // 2:])[: args.max_images - len(take_rare)]
        print(f"Sampling {args.max_images} of {len(items)} usable images "
              f"({len(take_rare)} with no_helmet preferred)")
        items = take_rare + take_rest

    for img, lines in items:
        stem = f"{prefix}_{img.stem}"
        shutil.copy2(img, out / f"{stem}{img.suffix.lower()}")
        (out / f"{stem}.txt").write_text("\n".join(lines) + "\n")
    print(f"Kept {len(items)} images, skipped {skipped} (no label / no mapped objects) -> {out}")


if __name__ == "__main__":
    main()
