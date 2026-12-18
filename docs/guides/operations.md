# Local operation

Use `docker compose -f docker/compose.yaml config --quiet` to validate the base
stack before starting it. Add the same overrides when checking, starting or
reading logs. Use `uv run ctrlf dev --help` for the equivalent development CLI.

The base stack persists the application and Chroma data under `data/`. Local
weights are mounted from `models/`. The worker uses a named Hugging Face cache
when downloading weights. Back up the SQLite database and its WAL as a
consistent snapshot before editing or relocating data. The Redis, Chroma,
API and MLflow port bindings are intended for a trusted local development machine.

For GPU execution, append `-f docker/compose.gpu.yaml`. The host driver must
support the PyTorch runtime bundled in the locked wheel. The worker also needs
CUDA 12 and cuDNN 9 for CTranslate2. Validate device visibility and ASR on the
target host before relying on the profile.

Inspect `/health`, `/metrics` and the worker logs to diagnose jobs. The public job
endpoint reports progress and terminal errors. For automation, use
`uv run ctrlf jobs wait JOB_ID --timeout 120`.

Set `VLM_PROVIDER_CHAIN=none` for a fully local run without LLM suggestions.
The default local Ollama integration reaches the host from Docker. Configure
Gemini only for video content you are authorized to send to that provider.
