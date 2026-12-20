"""LoRA no SigLIP 2 com pares (frame, legenda PT) — P2 opcional, roda na DGX (PRD 6.6).

Só treinar se o gatilho da seção 6.6 disparar (gap PT vs EN > 0,10 no E3 ou golden visual
R@5 < 0,60 após E5/E8). Formato de ``--pairs`` (JSONL, um par por linha)::

    {"image": "data/ft/frames/000001.jpg", "caption_pt": "um cachorro correndo na praia",
     "split": "train"}

``split`` ∈ {train, val}. Mínimo de 2.000 pares de vídeos próprios/Pexels (legendados com VLM
local + revisão amostral de 10%). Saída: ``{out}/lora.pt`` (só os pesos LoRA) + ``config.json``.

Uso (DGX):
    uv run ctrlf train siglip --pairs data/ft/pairs.jsonl \
        --out runs/siglip_lora_v1 --epochs 3 --batch-size 128 --device cuda
Smoke (CPU, modelo minúsculo aleatório, 1 passo, sem download):
    uv run ctrlf train siglip --smoke
"""

from __future__ import annotations

import argparse
import json
import logging
import math
import random
from collections.abc import Callable
from pathlib import Path
from typing import Any, cast

import torch
from torch import nn

from ctrlf.cli_output import write_message

log = logging.getLogger("siglip_lora")
DEFAULT_MODEL = "google/siglip2-base-patch16-224"
TEXT_MAX_LENGTH = 64  # mesmo pré-processamento do serviço (D-03: minúsculas, max_length 64)
DEFAULT_TARGETS = ("q_proj", "v_proj")


class LoRALinear(nn.Module):
    """``y = W x + (B A x) · alpha/r`` com ``W`` congelado; ``B`` começa em zero."""

    def __init__(self, base: nn.Linear, rank: int, alpha: float) -> None:
        super().__init__()
        self.base = base
        for p in self.base.parameters():
            p.requires_grad_(False)
        self.rank, self.scale = rank, alpha / rank
        self.lora_a = nn.Parameter(torch.empty(rank, base.in_features))
        self.lora_b = nn.Parameter(torch.zeros(base.out_features, rank))
        nn.init.kaiming_uniform_(self.lora_a, a=math.sqrt(5))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.base.forward(x) + (x @ self.lora_a.T @ self.lora_b.T) * self.scale

    def merged(self) -> nn.Linear:
        out = nn.Linear(self.base.in_features, self.base.out_features, self.base.bias is not None)
        with torch.no_grad():
            out.weight.copy_(self.base.weight + (self.lora_b @ self.lora_a) * self.scale)
            if self.base.bias is not None:
                out.bias.copy_(self.base.bias)
        return out.to(self.base.weight.device, self.base.weight.dtype)


def inject_lora(model: nn.Module, targets: tuple[str, ...], rank: int, alpha: float) -> int:
    """Congela o modelo e troca cada ``nn.Linear`` cujo nome termina em ``targets``."""
    for p in model.parameters():
        p.requires_grad_(False)
    swapped = 0
    for module in list(model.modules()):
        for child_name, child in list(module.named_children()):
            if isinstance(child, nn.Linear) and child_name in targets:
                setattr(module, child_name, LoRALinear(child, rank, alpha))
                swapped += 1
    if not swapped:
        raise ValueError(f"nenhuma camada {targets} encontrada")
    return swapped


def merge_lora(model: nn.Module) -> int:
    """Substitui cada ``LoRALinear`` pelo ``nn.Linear`` equivalente (para export ONNX)."""
    merged = 0
    for module in list(model.modules()):
        for child_name, child in list(module.named_children()):
            if isinstance(child, LoRALinear):
                setattr(module, child_name, child.merged())
                merged += 1
    return merged


def lora_state_dict(model: nn.Module) -> dict[str, torch.Tensor]:
    return {k: v.detach().cpu() for k, v in model.state_dict().items() if ".lora_" in k}


def sigmoid_loss(logits_per_text: torch.Tensor) -> torch.Tensor:
    """Perda sigmoide do SigLIP: positivos na diagonal, todos os outros pares negativos."""
    n = logits_per_text.shape[0]
    labels = 2 * torch.eye(n, device=logits_per_text.device) - 1
    return -nn.functional.logsigmoid(labels * logits_per_text).sum() / n


def read_pairs(path: Path, split: str) -> list[dict[str, Any]]:
    rows = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line]
    return [r for r in rows if r.get("split", "train") == split]


def batches(rows: list[dict[str, Any]], size: int, seed: int) -> list[list[dict[str, Any]]]:
    order = list(rows)
    random.Random(seed).shuffle(order)  # noqa: S311
    return [order[i : i + size] for i in range(0, len(order), size)]


def encode(processor: Any, rows: list[dict[str, Any]], device: str) -> dict[str, torch.Tensor]:
    from PIL import Image  # noqa: PLC0415

    images = [Image.open(r["image"]).convert("RGB") for r in rows]
    inputs = processor(
        text=[r["caption_pt"].lower() for r in rows],
        images=images,
        padding="max_length",
        max_length=TEXT_MAX_LENGTH,
        truncation=True,
        return_tensors="pt",
    )
    return {k: v.to(device) for k, v in inputs.items()}


def train(args: argparse.Namespace) -> Path:
    from transformers import AutoModel, AutoProcessor  # noqa: PLC0415

    torch.manual_seed(args.seed)
    model = AutoModel.from_pretrained(args.model, revision=args.revision).to(args.device)
    load_processor = cast("Callable[..., Any]", AutoProcessor.from_pretrained)
    processor = load_processor(args.model, revision=args.revision)
    n = inject_lora(model, tuple(args.targets.split(",")), args.rank, args.alpha)
    log.info("LoRA em %d camadas", n)
    params = [p for p in model.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(params, lr=args.lr, weight_decay=0.0)
    rows = read_pairs(args.pairs, "train")
    if len(rows) < args.min_pairs:
        raise SystemExit(f"{len(rows)} pares de treino (< {args.min_pairs}); veja PRD 6.6")
    model.train()
    step = 0
    for epoch in range(args.epochs):
        for batch in batches(rows, args.batch_size, args.seed + epoch):
            out = model(**encode(processor, batch, args.device))
            loss = sigmoid_loss(out.logits_per_text)
            opt.zero_grad()
            torch.autograd.backward(loss)
            opt.step()
            step += 1
            if step % 20 == 0:
                log.info("epoch %d step %d loss %.4f", epoch, step, loss.item())
    args.out.mkdir(parents=True, exist_ok=True)
    torch.save(lora_state_dict(model), args.out / "lora.pt")
    config = {k: str(v) for k, v in vars(args).items()} | {"steps": step, "n_pairs": len(rows)}
    (args.out / "config.json").write_text(json.dumps(config, indent=2), encoding="utf-8")
    return Path(args.out)


def smoke() -> None:
    """1 passo em CPU num SigLIP minúsculo aleatório: injeta, treina, faz merge e confere."""
    from transformers import SiglipConfig, SiglipModel  # noqa: PLC0415

    torch.manual_seed(0)
    cfg = SiglipConfig(
        text_config={
            "hidden_size": 32,
            "intermediate_size": 37,
            "num_hidden_layers": 1,
            "num_attention_heads": 2,
            "vocab_size": 100,
            "max_position_embeddings": TEXT_MAX_LENGTH,
        },
        vision_config={
            "hidden_size": 32,
            "intermediate_size": 37,
            "num_hidden_layers": 1,
            "num_attention_heads": 2,
            "image_size": 32,
            "patch_size": 8,
        },
    )
    model = SiglipModel(cfg)
    n = inject_lora(model, DEFAULT_TARGETS, rank=4, alpha=8)
    inputs = {
        "input_ids": torch.randint(0, 100, (4, TEXT_MAX_LENGTH)),
        "pixel_values": torch.randn(4, 3, 32, 32),
    }
    opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=1e-2)
    loss = sigmoid_loss(model(**inputs).logits_per_text)
    torch.autograd.backward(loss)
    opt.step()
    model.train(False)
    with torch.no_grad():
        before = model(**inputs).logits_per_text
        merged = merge_lora(model)
        after = model(**inputs).logits_per_text
    if not (merged == n and torch.isfinite(loss)):
        raise ValueError("LoRA smoke test did not merge all layers or produced an invalid loss")
    if not (torch.allclose(before, after, atol=0.0001)):
        raise ValueError("Merging LoRA changed model output")
    write_message(f"Smoke test passed: {n} LoRA layers, loss={loss.item():.4f}")


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    ap.add_argument("--pairs", type=Path)
    ap.add_argument("--model", default=DEFAULT_MODEL)
    ap.add_argument("--revision", help="Immutable revision from configs/models.yaml")
    ap.add_argument("--out", type=Path, default=Path("runs/siglip_lora"))
    ap.add_argument("--targets", default=",".join(DEFAULT_TARGETS))
    ap.add_argument("--rank", type=int, default=16)
    ap.add_argument("--alpha", type=float, default=32.0)
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--epochs", type=int, default=3)
    ap.add_argument("--batch-size", type=int, default=128)
    ap.add_argument("--min-pairs", type=int, default=2000)
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--smoke", action="store_true")
    args = ap.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    if args.smoke:
        smoke()
        return 0
    if not args.revision or args.revision in {"main", "latest"}:
        ap.error("--revision must specify an immutable model revision")
    if args.pairs is None or not args.pairs.exists():
        write_message("--pairs ausente (PENDENTE usuário: gerar pares frame/legenda PT)")
        return 2
    write_message(f"LoRA salvo em {train(args)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
