"""SigLIP 2 via ONNX Runtime (D-12): mesmas assinaturas e pré-processamento do ``siglip_torch``.

As torres de imagem e de texto são exportadas separadamente (``ctrlf.tools.export_onnx``) para
``{onnx_dir}/{slug}/vision.onnx`` e ``text.onnx``, com eixo de batch dinâmico. O pré-processamento
reusa o ``AutoProcessor`` do ``transformers`` (mesma revisão fixada), então o único ponto que muda
em relação ao PyTorch é o motor de inferência. O ``meta.json`` gravado no export guarda modelo e
revisão; carregar um export de outra revisão é recusado (outro espaço vetorial).
"""

from __future__ import annotations

import gc
import json
import logging
from collections.abc import Sequence
from importlib import import_module
from pathlib import Path
from typing import Any

import numpy as np

from ctrlf.embed.base import VISUAL_DIM, l2_normalize
from ctrlf.embed.hub import prefer_local
from ctrlf.embed.siglip_torch import TEXT_MAX_LENGTH, _as_tensor, _batches
from ctrlf.errors import AppError
from ctrlf.schemas.primitives import ErrorCode

log = logging.getLogger(__name__)

OPSET = 17
VISION_FILE = "vision.onnx"
TEXT_FILE = "text.onnx"
META_FILE = "meta.json"
EXPORT_HINT = "Gere com: uv run ctrlf models export --model siglip2 --out {out}"


def export_dir(onnx_dir: Path, slug: str) -> Path:
    return Path(onnx_dir) / slug


def _physical_cores() -> int:
    import psutil  # noqa: PLC0415

    return int(psutil.cpu_count(logical=False) or 0)  # 0 = padrão do ONNX Runtime


def providers_for(device: str) -> list[str]:
    """CUDA EP só se pedido e disponível (perfil gpu com ``onnxruntime-gpu``); senão CPU EP."""
    ort = import_module("onnxruntime")

    available = ort.get_available_providers()
    if device.startswith("cuda") and "CUDAExecutionProvider" in available:
        return ["CUDAExecutionProvider", "CPUExecutionProvider"]
    return ["CPUExecutionProvider"]


class SiglipOnnxEmbedder:
    """Implementa ``ImageEmbedder`` e ``VisualTextEmbedder`` com sessões ONNX preguiçosas.

    A API só usa a torre de texto e o worker só a de imagem: cada sessão é criada no primeiro uso.
    """

    dim = VISUAL_DIM

    def __init__(  # noqa: PLR0913, PLR0917
        self,
        hf_id: str,
        revision: str,
        slug: str,
        onnx_dir: Path | str,
        device: str = "cpu",
        batch_size: int | None = None,
    ) -> None:
        self.hf_id, self.revision, self.slug = hf_id, revision, slug
        self.onnx_dir = Path(onnx_dir)
        self.device = device
        self.batch_size = batch_size or (32 if device.startswith("cuda") else 8)
        self._sessions: dict[str, Any] = {}
        self._processor: Any = None
        self._logit_scale: float | None = None

    @property
    def directory(self) -> Path:
        return export_dir(self.onnx_dir, self.slug)

    def logit_scale(self) -> float:
        """``exp(logit_scale)`` do SigLIP, usado no softmax do zero-shot do ``/identify``.

        As torres ONNX não carregam esse escalar: ele vem do ``meta.json`` (exports feitos por
        ``export_siglip``) ou, em exports antigos sem o campo, do checkpoint fixado (uma vez).
        Sem isso o zero-shot usaria a escala padrão dos fakes e as probabilidades sairiam
        achatadas (confiança sempre "baixa").
        """
        if self._logit_scale is None:
            meta_path = self.directory / META_FILE
            meta = json.loads(meta_path.read_text(encoding="utf-8")) if meta_path.exists() else {}
            same_model = (meta.get("hf_id"), meta.get("revision")) == (self.hf_id, self.revision)
            value = meta.get("logit_scale") if same_model else None
            if value is None:
                log.warning("meta.json sem logit_scale; lendo do checkpoint %s", self.hf_id)
                value = checkpoint_logit_scale(self.hf_id, self.revision)
            self._logit_scale = float(value)
        return self._logit_scale

    def _missing(self, what: str) -> AppError:
        return AppError(
            ErrorCode.STAGE_FAILED,
            f"Modelo ONNX do SigLIP ausente ou incompatível ({what}).",
            hint=EXPORT_HINT.format(out=self.onnx_dir),
        )

    def _check_meta(self) -> None:
        meta_path = self.directory / META_FILE
        if not meta_path.exists():
            raise self._missing(f"{meta_path} não existe")
        meta = json.loads(meta_path.read_text(encoding="utf-8"))
        if (meta.get("hf_id"), meta.get("revision")) != (self.hf_id, self.revision):
            raise self._missing(
                f"exportado de {meta.get('hf_id')}@{str(meta.get('revision'))[:8]},"
                f" esperado {self.hf_id}@{self.revision[:8]}"
            )

    def _session(self, name: str) -> Any:
        if name not in self._sessions:
            ort = import_module("onnxruntime")

            path = self.directory / name
            if not path.exists():
                raise self._missing(f"{path} não existe")
            self._check_meta()
            opts = ort.SessionOptions()
            opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
            # Núcleos físicos, como o torch: o padrão do ORT (lógicos) mediu ~10% mais lento.
            opts.intra_op_num_threads = _physical_cores()
            log.info("carregando %s (%s)", path, ",".join(providers_for(self.device)))
            self._sessions[name] = ort.InferenceSession(
                str(path), sess_options=opts, providers=providers_for(self.device)
            )
        return self._sessions[name]

    def _proc(self) -> Any:
        if self._processor is None:
            from transformers import AutoProcessor  # noqa: PLC0415

            self._processor = prefer_local(
                AutoProcessor.from_pretrained, self.hf_id, revision=self.revision
            )
        return self._processor

    def embed_images(self, frames_rgb: Sequence[np.ndarray]) -> np.ndarray:
        from PIL import Image  # noqa: PLC0415

        session = self._session(VISION_FILE)
        chunks = []
        for batch in _batches(list(frames_rgb), self.batch_size):
            images = [Image.fromarray(np.asarray(f, dtype=np.uint8)) for f in batch]
            pixels = self._proc()(images=images, return_tensors="np")["pixel_values"]
            (out,) = session.run(None, {"pixel_values": pixels.astype(np.float32)})
            chunks.append(l2_normalize(out))
        return np.concatenate(chunks) if chunks else np.zeros((0, self.dim), dtype=np.float32)

    def embed_text(self, texts: Sequence[str]) -> np.ndarray:
        session = self._session(TEXT_FILE)
        chunks = []
        for batch in _batches([t.lower() for t in texts], self.batch_size * 4):
            ids = self._proc()(
                text=list(batch),
                padding="max_length",
                max_length=TEXT_MAX_LENGTH,
                truncation=True,
                return_tensors="np",
            )["input_ids"]
            (out,) = session.run(None, {"input_ids": ids.astype(np.int64)})
            chunks.append(l2_normalize(out))
        return np.concatenate(chunks) if chunks else np.zeros((0, self.dim), dtype=np.float32)

    def unload(self) -> None:
        self._sessions.clear()
        self._processor = None
        gc.collect()


# ------------------------------------------------------------------ export
def _exp_logit_scale(model: Any) -> float:
    return float(model.logit_scale.detach().float().exp().item())


def checkpoint_logit_scale(hf_id: str, revision: str) -> float:
    """``exp(logit_scale)`` lido do checkpoint do Hugging Face (o modelo é descartado depois)."""
    from transformers import AutoModel  # noqa: PLC0415

    model = prefer_local(AutoModel.from_pretrained, hf_id, revision=revision)
    try:
        return _exp_logit_scale(model)
    finally:
        del model
        gc.collect()


def _tower_modules(model: Any) -> tuple[Any, Any]:
    import torch  # noqa: PLC0415

    class Vision(torch.nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.model = model

        def forward(self, pixel_values: Any) -> Any:
            return _as_tensor(self.model.get_image_features(pixel_values=pixel_values))

    class Text(torch.nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.model = model

        def forward(self, input_ids: Any) -> Any:
            return _as_tensor(self.model.get_text_features(input_ids=input_ids))

    return Vision().eval(), Text().eval()


def export_siglip(hf_id: str, revision: str, out_dir: Path, opset: int = OPSET) -> Path:
    """Exporta as torres (FP32, batch dinâmico) para ``out_dir``; devolve o diretório.

    Usa o exportador TorchScript (``dynamo=False``): o dinâmico do torch 2.x exige ``onnxscript``
    e não acrescenta nada aqui. Atenção ``eager`` evita depender do símbolo de SDPA no opset 17.
    """
    import torch  # noqa: PLC0415
    from transformers import AutoModel, AutoProcessor  # noqa: PLC0415

    out_dir.mkdir(parents=True, exist_ok=True)
    model = prefer_local(
        AutoModel.from_pretrained, hf_id, revision=revision, attn_implementation="eager"
    ).eval()
    processor = prefer_local(AutoProcessor.from_pretrained, hf_id, revision=revision)
    vision, text = _tower_modules(model)
    size = processor.image_processor.size
    pixels = torch.zeros(2, 3, int(size["height"]), int(size["width"]))
    ids = processor(
        text=["a photo", "uma foto"],
        padding="max_length",
        max_length=TEXT_MAX_LENGTH,
        truncation=True,
        return_tensors="pt",
    )["input_ids"]
    with torch.no_grad():
        for module, arg, name, file in (
            (vision, pixels, "pixel_values", VISION_FILE),
            (text, ids, "input_ids", TEXT_FILE),
        ):
            log.info("exportando %s (opset %d)", file, opset)
            torch.onnx.export(
                module,
                (arg,),
                str(out_dir / file),
                dynamo=False,
                opset_version=opset,
                input_names=[name],
                output_names=["embeds"],
                dynamic_axes={name: {0: "batch"}, "embeds": {0: "batch"}},
                do_constant_folding=True,
            )
    meta = {
        "hf_id": hf_id,
        "revision": revision,
        "opset": opset,
        "dtype": "float32",
        "text_max_length": TEXT_MAX_LENGTH,
        "logit_scale": _exp_logit_scale(model),  # zero-shot do /identify (fora das torres)
        "torch": torch.__version__,
    }
    (out_dir / META_FILE).write_text(json.dumps(meta, indent=2), encoding="utf-8")
    return out_dir
