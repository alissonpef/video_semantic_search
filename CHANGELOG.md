# Changelog

This project follows [Keep a Changelog](https://keepachangelog.com/en/1.1.0/)
and [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [Unreleased]

### Added

- A unified `ctrlf` CLI for development, evaluation, benchmarking and model tooling.
- Shared Poe tasks, contributor configuration and an architecture flow diagram.
- A small CC0 video of city pedestrians for visual-search demonstrations.
- `SECURITY.md` vulnerability reporting policy and ADR 0019 documenting the `frontend/` directory name.

### Changed

- Adopt Python 3.12 and move the frontend, container manifests and model configuration to dedicated directories.
- Package evaluation and training commands with the Python project, and keep generated data outside Git.
- Rename `src/ctrlf/schemas/common.py` to `primitives.py` and `src/ctrlf/eval/experiments/common.py` to `harness.py`.
- Route `CTRLF_FAIL_AT_STAGE` through `Settings` in `src/ctrlf/config.py`.
- Translate source comments, docstrings, logs, configs, and error messages outside intentional PT-BR domain data and `README.md` to English, updating matching tests and OpenAPI snapshot.
- Enforce Ruff `PLC0415` (annotating deferred ML/CLI imports explicitly) and include `third_party/` in linting; document unpatched upstream `pip-audit` ignores for `chromadb 1.5.9` and `orjson 3.13.0`.
- Remove obsolete `/frontend/.next/` ignore entry, `.audit` dockerignore entry, and stale `DESIGN.md` CSS comment.

### Fixed

- Install `ffmpeg` in the CI `check` job so media tests run instead of skipping.
- Avoid Docker build disk exhaustion in `containers.yml` by passing `--no-cache` and removing temp requirements in `docker/install_deps.sh`, freeing unused runner toolchains, and building `api` and `worker` sequentially; mark `docker/install_deps.sh` executable (`100755`) and translate the smoke query to `"red"`.
- Add `concurrency` blocks to `licenses.yml` and `nightly-models.yml`.
- Fix extra trailing blank line in `docs/guides/evaluation.md` and encoding corruption in `docs/benchmarks/siglip-onnx-cpu.md`.
- Normalize line endings to LF across tracked Python files.

## [0.1.0]

### Added

- Local video ingestion, background indexing and time-based search across visual frames and speech.
- A browser UI with playback, chapters, object tracks and click-to-identify.
- CPU, GPU and deterministic model configurations with optional cloud VLM access.
