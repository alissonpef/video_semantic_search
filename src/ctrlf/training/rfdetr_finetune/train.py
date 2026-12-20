"""Fine-tune RF-DETR Nano for non-COCO classes — optional P2, runs on DGX (PRD 6.6).

    uv run ctrlf train rfdetr --dataset data/ft/rfdetr_ds \
        --epochs 50 --batch-size 16 --out runs/rfdetr_nano_v1
    uv run ctrlf train rfdetr --dataset data/ft/rfdetr_ds --check

Dataset: COCO format (``train/``, ``valid/`` with ``_annotations.coco.json``) or YOLO
(``data.yaml``); ``rfdetr`` auto-detects the format. N/S/M/L weights are Apache-2.0; do NOT use
the ``rfdetr[plus]`` extra (PML license). Exports ONNX at the end (``model.export(format="onnx")``).
``--check`` only validates the dataset layout (no GPU, no download).
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from ctrlf.cli_output import write_message

COCO_SPLITS = ("train", "valid")


def dataset_format(root: Path) -> str:
    """``"coco"`` or ``"yolo"``; raises ``ValueError`` explaining what is missing."""
    if (root / "data.yaml").exists():
        return "yolo"
    missing = [s for s in COCO_SPLITS if not (root / s / "_annotations.coco.json").exists()]
    if missing:
        raise ValueError(
            f"{root}: missing data.yaml (YOLO) and {', '.join(missing)}/_annotations.coco.json "
            "(COCO)"
        )
    for split in COCO_SPLITS:
        data = json.loads((root / split / "_annotations.coco.json").read_text(encoding="utf-8"))
        if not data.get("images") or not data.get("annotations") or not data.get("categories"):
            raise ValueError(
                f"{split}/_annotations.coco.json missing images/annotations/categories"
            )
    return "coco"


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    ap.add_argument("--dataset", type=Path, required=True)
    ap.add_argument("--epochs", type=int, default=50)
    ap.add_argument("--batch-size", type=int, default=16)
    ap.add_argument("--grad-accum-steps", type=int, default=1)
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--out", type=Path, default=Path("runs/rfdetr_nano"))
    ap.add_argument("--check", action="store_true", help="only validate the dataset")
    args = ap.parse_args(argv)
    try:
        fmt = dataset_format(args.dataset)
    except ValueError as exc:
        write_message(f"invalid dataset: {exc}")
        return 2
    write_message(f"dataset {fmt}: {args.dataset}")
    if args.check:
        return 0
    from rfdetr import RFDETRNano  # noqa: PLC0415

    model = RFDETRNano()
    model.train(
        dataset_dir=str(args.dataset),
        epochs=args.epochs,
        batch_size=args.batch_size,
        grad_accum_steps=args.grad_accum_steps,
        lr=args.lr,
        output_dir=str(args.out),
    )
    # signature verified on rfdetr 1.13.2 (opset 17 is the default)
    model.export(format="onnx", output_dir=str(args.out / "onnx"), dynamic_batch=True)
    write_message(f"weights and ONNX written to {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
