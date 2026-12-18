# Models and training

The runtime profile catalog is `configs/models.yaml`. The two Hugging Face
embedding model revisions are recorded there. Check the upstream model card and
weight terms before redistribution.

| Component | Source |
| --- | --- |
| Image and text embeddings | [SigLIP 2](https://huggingface.co/google/siglip2-base-patch16-224) |
| Speech embeddings | [Multilingual E5 Small](https://huggingface.co/intfloat/multilingual-e5-small) |
| Speech recognition | [faster-whisper](https://github.com/SYSTRAN/faster-whisper) and the upstream Whisper weight cards |
| Object detection | [RF-DETR](https://github.com/roboflow/rf-detr), for the configured Nano checkpoint |
| Local language and vision model | [Qwen3-VL tags in Ollama](https://ollama.com/library/qwen3-vl/tags) |

The default runtime may download configured pretrained weights on first use.
Place ONNX graphs under `models/onnx/`, or set `ONNX_DIR` to their location.
To export SigLIP, run `uv run ctrlf models export --model siglip2 --out models/onnx`.
For air-gapped execution, prepopulate model caches under the licenses of the
individual artifacts, then disable external providers.

Training is optional and independent of the local service. On a training host,
run `uv run poe train siglip --help`, `uv run poe train export-siglip --help`
or `uv run poe train rfdetr --help`. Use authorized training data, an explicit
model revision, a reproducible seed and a run directory under `runs/`.
Only export the required artifact to `models/` on the runtime host. Give a new
model revision a separate vector collection and reindex before evaluating it.
