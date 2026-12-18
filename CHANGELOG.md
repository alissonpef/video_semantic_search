# Changelog

This project follows [Keep a Changelog](https://keepachangelog.com/en/1.1.0/)
and [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [Unreleased]

### Added

- A unified `ctrlf` CLI for development, evaluation, benchmarking and model tooling.
- Shared Poe tasks, contributor configuration and an architecture flow diagram.
- A small CC0 video of city pedestrians for visual-search demonstrations.

### Changed

- Adopt Python 3.12 and move the frontend, container manifests and model configuration to dedicated directories.
- Package evaluation and training commands with the Python project, and keep generated data outside Git.

## [0.1.0]

### Added

- Local video ingestion, background indexing and time-based search across visual frames and speech.
- A browser UI with playback, chapters, object tracks and click-to-identify.
- CPU, GPU and deterministic model configurations with optional cloud VLM access.
