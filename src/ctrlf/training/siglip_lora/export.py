"""Merge do LoRA no SigLIP 2 + export ONNX das torres (PRD 6.6). Roda depois do ``train.py``.

    uv run ctrlf train export-siglip --run runs/siglip_lora_v1 \
        --hf-out models/siglip2-ft/hf --onnx-out models/onnx/siglip2-ft-v1

1. carrega o modelo base, injeta o LoRA com o mesmo rank/alvos do treino e carrega ``lora.pt``;
2. faz o merge (``nn.Linear`` comum) e salva em formato Hugging Face (``--hf-out``);
3. exporta vision/text para ONNX com o mesmo exportador do serviço
   (``ctrlf.embed.siglip_onnx.export_siglip``: opset 17, batch dinâmico).

Depois (manual, PENDENTE usuário): registrar o modelo em ``configs/models.yaml`` com uma coleção
nova (``visual_frames__siglip2-ft-v1``), reindexar e rodar o golden — aceite: R@5 ≥ baseline +
0,05 no split de teste, sem regressão > 0,02 nas queries EN.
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
    ap.add_argument("--run", type=Path, required=True, help="diretório do train.py")
    ap.add_argument("--hf-out", type=Path, default=Path("models/siglip2-ft/hf"))
    ap.add_argument("--onnx-out", type=Path, default=Path("models/onnx/siglip2-ft-v1"))
    args = ap.parse_args(argv)
    cfg_path, lora_path = args.run / "config.json", args.run / "lora.pt"
    if not lora_path.exists():
        write_message(f"{lora_path} ausente (rode uv run ctrlf train siglip antes)")
        return 2
    cfg = json.loads(cfg_path.read_text(encoding="utf-8"))
    from transformers import AutoModel, AutoProcessor  # noqa: PLC0415

    model = AutoModel.from_pretrained(cfg["model"], revision=cfg["revision"])
    inject_lora(model, tuple(cfg["targets"].split(",")), int(cfg["rank"]), float(cfg["alpha"]))
    # weights_only: só tensores (sem desserializar objetos Python arbitrários do pickle)
    state = torch.load(lora_path, map_location="cpu", weights_only=True)
    missing = model.load_state_dict(state, strict=False)
    if missing.unexpected_keys:
        raise SystemExit(f"chaves inesperadas no LoRA: {missing.unexpected_keys[:5]}")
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
