"""Export models to ONNX (PRD D-12, Phase 2 item 2.7).

    uv run ctrlf models export --model siglip2 --out models/onnx/
    uv run ctrlf models export --model rfdetr-nano --out models/onnx/

- ``siglip2``: SigLIP 2 image and text towers (``configs/models.yaml``, ``cpu`` profile),
  opset 17, FP32, dynamic batch axis, written to ``{out}/{slug}/vision.onnx`` and ``text.onnx``
  (+ ``meta.json`` with model and revision). Enable ONNX runtime with ``EMBED_RUNTIME=onnx``.
- ``rfdetr-nano``: ``RFDETRNano().export(format="onnx")`` (opset 17, dynamic batch) written as
  ``{out}/rfdetr_nano.onnx`` (matching ``detector.weights`` in ``models.yaml``).
"""

from __future__ import annotations

import argparse
import logging
import shutil
import sys
import tempfile
from pathlib import Path

from ctrlf.cli_output import write_message
from ctrlf.config import models_for_profile
from ctrlf.embed import _slug
from ctrlf.embed.siglip_onnx import OPSET, export_dir, export_siglip

log = logging.getLogger("export_onnx")
RFDETR_FILE = "rfdetr_nano.onnx"


def export_siglip2(out: Path, profile: str, opset: int) -> Path:
    spec = models_for_profile(profile)["visual"]
    target = export_dir(out, _slug(spec["hf_id"]))
    export_siglip(spec["hf_id"], spec["revision"], target, opset=opset)
    return target


def export_rfdetr_nano(out: Path, opset: int) -> Path:
    try:
        from rfdetr import RFDETRNano  # noqa: PLC0415
    except ImportError as exc:  # pragma: no cover - depends on environment
        raise SystemExit("missing `rfdetr` package: uv add rfdetr") from exc
    out.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix="rfdetr_export_") as tmp:
        produced = Path(
            RFDETRNano().export(
                output_dir=tmp,
                format="onnx",
                opset_version=opset,
                dynamic_batch=True,
                verbose=False,
            )
        )
        if produced.is_dir():
            candidates = sorted(produced.glob("*.onnx"))
            if not candidates:
                raise SystemExit(f"RF-DETR export did not produce .onnx in {produced}")
            produced = candidates[0]
        target = out / RFDETR_FILE
        shutil.move(str(produced), target)
    return target


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    ap.add_argument("--model", choices=["siglip2", "rfdetr-nano"], required=True)
    ap.add_argument("--out", type=Path, default=Path("models/onnx"))
    ap.add_argument("--profile", choices=["cpu", "gpu", "gpu-small"], default="cpu")
    ap.add_argument("--opset", type=int, default=OPSET)
    args = ap.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(name)s: %(message)s")
    if args.model == "siglip2":
        target = export_siglip2(args.out, args.profile, args.opset)
        files = sorted(p.name for p in target.iterdir())
        write_message(f"SigLIP 2 exported to {target}: {', '.join(files)}")
    else:
        target = export_rfdetr_nano(args.out, args.opset)
        write_message(f"RF-DETR-N exported to {target} ({target.stat().st_size / 2**20:.1f} MB)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
