"""Download a public Roboflow Universe dataset (free account + API key needed).

Steps:
  1. Open a dataset on https://universe.roboflow.com (search "helmet detection").
  2. Click "Download Dataset" -> format "YOLOv8" -> "show download code".
     It shows workspace, project name, version number and your API key.
  3. Run:
       pip install roboflow
       python scripts/download_roboflow.py --api-key KEY --workspace WS --project PROJ --version 1 --out downloads/ds1

Repeat for 2-3 datasets, then use scripts/convert_export.py to merge them.
WRITE DOWN every dataset's name, link and licence for the report (credit is mandatory).
"""
import argparse
import json
from pathlib import Path


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--api-key", required=True)
    ap.add_argument("--workspace", required=True)
    ap.add_argument("--project", required=True)
    ap.add_argument("--version", type=int, default=1)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    from roboflow import Roboflow  # pip install roboflow

    rf = Roboflow(api_key=args.api_key)
    ds = rf.workspace(args.workspace).project(args.project).version(args.version) \
           .download("yolov8", location=args.out)
    src = {"workspace": args.workspace, "project": args.project, "version": args.version,
           "url": f"https://universe.roboflow.com/{args.workspace}/{args.project}"}
    Path(args.out, "SOURCE.json").write_text(json.dumps(src, indent=2))
    print("Downloaded to", ds.location, "| source saved in SOURCE.json (put in report credits)")


if __name__ == "__main__":
    main()
