#!/usr/bin/env python3
"""Export OBB model predictions as editable YOLO-OBB label files.

Run from the repo root:
    python scripts/predict_to_obb_labels.py \\
        --model path/to/best.pt \\
        --images path/to/images \\
        --out path/to/labels \\
        --conf 0.25
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from core.tools.obb_label_export import predict_to_obb_labels


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Run an OBB model on a folder of images and write YOLO-OBB labels.",
    )
    parser.add_argument(
        "--model",
        required=True,
        help="Weights .pt path, manifest record id, or preset (name|id).",
    )
    parser.add_argument(
        "--images",
        required=True,
        help="Folder of unlabeled images.",
    )
    parser.add_argument(
        "--out",
        required=True,
        help="Output folder for .txt labels, classes.txt, and data.yaml.",
    )
    parser.add_argument(
        "--conf",
        type=float,
        default=0.25,
        help="Confidence threshold for exported boxes (default: 0.25).",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    args = _build_parser().parse_args(argv)
    predict_to_obb_labels(
        args.model,
        args.images,
        args.out,
        conf=args.conf,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
