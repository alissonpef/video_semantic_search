# Architecture

## Component and data flow

```mermaid
flowchart LR
    UI["Browser UI"] -->|"Upload, query, or identify"| API["FastAPI"]
    API -->|"Playback and job events"| UI
    API -->|"Enqueue indexing and chapter jobs"| Queue["Redis and RQ"]
    Queue -->|"Dispatch job"| Worker["Indexing worker"]
    Worker -->|"Publish progress"| Queue
    Queue -->|"Stream job updates"| API

    API -->|"Read and write metadata"| SQLite["SQLite and FTS5"]
    Worker -->|"Persist stages, transcripts, and chapters"| SQLite
    Worker -->|"Write visual and speech embeddings"| Chroma["Chroma"]
    API -->|"Retrieve matching embeddings"| Chroma
    API -->|"Store uploads and serve media"| Files["Local media and thumbnails"]
    Worker -->|"Decode media and write derived files"| Files

    API -->|"Load query and identification models"| Models["Local model cache"]
    Worker -->|"Load indexing models"| Models
    API -->|"Optional identification"| VLM["Ollama or opted-in Gemini"]
    Worker -->|"Optional chapter labels"| VLM
```

## Indexing and storage

FastAPI validates requests and writes uploaded media to the incoming directory.
The API stores job metadata in SQLite and enqueues work in Redis/RQ. The worker
probes media, detects scenes, samples frames, embeds visuals, transcribes audio,
indexes speech, tracks objects and generates chapters. SQLite records completed
stages, allowing retries to resume with deterministic row and vector IDs.

SQLite stores media metadata, chapter boundaries, job state and the FTS5 speech index.
Chroma stores visual, scene and speech embeddings in collections tied to their model
configuration. Media files, thumbnails and crops stay in filesystem storage.
The API exposes progress through server-sent events, with SQLite polling as a fallback.

## Query paths

The search service runs visual, semantic speech and lexical speech retrieval. It
combines ranked results in temporal buckets and applies temporal non-maximum
suppression. Similar-scene search uses a scene embedding. Click-to-identify
combines the detector, a vocabulary-based zero-shot score and optional VLM providers.
During inference, confidence calibration comes from a validated JSON file.

The Vite client uses a shared API client and a server-sent-event stream for jobs.
The studio integrates the HTML5 player with the selected result, chapter, track
and click coordinates. The web UI uses Brazilian Portuguese product vocabulary
and localizes the interaction around the video timeline.

## Package boundaries

- `frontend/` contains the React and Vite application. Vite writes to `frontend/dist/`, and the API image bundles that build as static assets.
- `api/` and `queue/` are application entry points. Validate input there.
- `pipeline/`, `search/` and `chapters/` orchestrate the work using data,
  inference and storage interfaces.
- `db/` and `index/` manage persistence. `schemas/` describes API and job
  contracts.
- `asr/`, `embed/`, `detect/` and `vlm/` provide real and deterministic
  implementations for model-dependent operations.
- `eval/`, `bench/` and `training/` may import application code. Runtime code
  should stay independent of these tools.
- `config.py` is the settings boundary and reads versioned model profiles from
  `configs/models.yaml`. Generated vectors, databases and weights are external
  to the package.

The OpenAPI snapshot at `tests/fixtures/openapi.snapshot.json` is an integration
contract. Review changes to the payload before updating it with
`uv run ctrlf contract snapshot`. Preserve JSON queue payloads and existing
SQLite data when reorganizing modules.
