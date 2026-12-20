"""Fine-tune do RF-DETR Nano para classes fora do COCO — P2 opcional, roda na DGX (PRD 6.6).

    uv run ctrlf train rfdetr --dataset data/ft/rfdetr_ds \
        --epochs 50 --batch-size 16 --out runs/rfdetr_nano_v1
    uv run ctrlf train rfdetr --dataset data/ft/rfdetr_ds --check

Dataset: formato COCO (``train/``, ``valid/`` com ``_annotations.coco.json``) ou YOLO
(``data.yaml``); o ``rfdetr`` detecta o formato sozinho. Pesos N/S/M/L são Apache-2.0; NÃO usar
o extra ``rfdetr[plus]`` (licença PML). Ao fim exporta ONNX (``model.export(format="onnx")``).
``--check`` só valida a estrutura do dataset (sem GPU, sem download).
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from ctrlf.cli_output import write_message

COCO_SPLITS = ("train", "valid")


def dataset_format(root: Path) -> str:
    """``"coco"`` ou ``"yolo"``; levanta ``ValueError`` explicando o que falta."""
    if (root / "data.yaml").exists():
        return "yolo"
    missing = [s for s in COCO_SPLITS if not (root / s / "_annotations.coco.json").exists()]
    if missing:
        raise ValueError(
            f"{root}: sem data.yaml (YOLO) e sem {', '.join(missing)}/_annotations.coco.json (COCO)"
        )
    for split in COCO_SPLITS:
        data = json.loads((root / split / "_annotations.coco.json").read_text(encoding="utf-8"))
        if not data.get("images") or not data.get("annotations") or not data.get("categories"):
            raise ValueError(f"{split}/_annotations.coco.json sem images/annotations/categories")
    return "coco"


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    ap.add_argument("--dataset", type=Path, required=True)
    ap.add_argument("--epochs", type=int, default=50)
    ap.add_argument("--batch-size", type=int, default=16)
    ap.add_argument("--grad-accum-steps", type=int, default=1)
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--out", type=Path, default=Path("runs/rfdetr_nano"))
    ap.add_argument("--check", action="store_true", help="só valida o dataset")
    args = ap.parse_args(argv)
    try:
        fmt = dataset_format(args.dataset)
    except ValueError as exc:
        write_message(f"dataset inválido: {exc}")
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
    # assinatura conferida no rfdetr 1.13.2 (opset 17 é o padrão)
    model.export(format="onnx", output_dir=str(args.out / "onnx"), dynamic_batch=True)
    write_message(f"pesos e ONNX em {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
