"""Merge LoRA into SigLIP 2 and export towers to ONNX (PRD 6.6). Run after ``train.py``.

    uv run ctrlf train export-siglip --run runs/siglip_lora_v1 \
        --hf-out models/siglip2-ft/hf --onnx-out models/onnx/siglip2-ft-v1

1. load the base model, inject LoRA with training rank/targets, and load ``lora.pt``;
2. merge into plain ``nn.Linear`` layers and save in Hugging Face format (``--hf-out``);
3. export vision/text towers to ONNX with the service exporter
   (``ctrlf.embed.siglip_onnx.export_siglip``: opset 17, dynamic batch).

Afterwards (manual, user action): register the model in ``configs/models.yaml`` under a new
collection (``visual_frames__siglip2-ft-v1``), reindex, and run golden eval — acceptance:
R@5 >= baseline + 0.05 on the test split, with no regression > 0.02 on EN queries.
"""

from __future__ import annotations

import argparse
import json
import sys
from collections.abc import Callable
from pathlib import Path
from typing import Any, cast

import torch

from ctrlf.cli_output import write_message

sys.path.insert(0, str(Path(__file__).resolve().parent))
from ctrlf.training.siglip_lora.train import inject_lora, merge_lora


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    ap.add_argument("--run", type=Path, required=True, help="output directory from train.py")
    ap.add_argument("--hf-out", type=Path, default=Path("models/siglip2-ft/hf"))
    ap.add_argument("--onnx-out", type=Path, default=Path("models/onnx/siglip2-ft-v1"))
    args = ap.parse_args(argv)
    cfg_path, lora_path = args.run / "config.json", args.run / "lora.pt"
    if not lora_path.exists():
        write_message(f"{lora_path} missing (run uv run ctrlf train siglip first)")
        return 2
    cfg = json.loads(cfg_path.read_text(encoding="utf-8"))
    from transformers import AutoModel, AutoProcessor  # noqa: PLC0415

    model = AutoModel.from_pretrained(cfg["model"], revision=cfg["revision"])
    inject_lora(model, tuple(cfg["targets"].split(",")), int(cfg["rank"]), float(cfg["alpha"]))
    # weights_only: tensors only (avoids deserializing arbitrary Python pickle objects)
    state = torch.load(lora_path, map_location="cpu", weights_only=True)
    missing = model.load_state_dict(state, strict=False)
    if missing.unexpected_keys:
        raise SystemExit(f"unexpected LoRA keys: {missing.unexpected_keys[:5]}")
    merge_lora(model)
    args.hf_out.mkdir(parents=True, exist_ok=True)
    model.save_pretrained(args.hf_out)
    load_processor = cast("Callable[..., Any]", AutoProcessor.from_pretrained)
    load_processor(cfg["model"], revision=cfg["revision"]).save_pretrained(args.hf_out)
    from ctrlf.embed.siglip_onnx import export_siglip  # noqa: PLC0415

    export_siglip(str(args.hf_out), "local", args.onnx_out)
    write_message(f"HF: {args.hf_out}\nONNX: {args.onnx_out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
