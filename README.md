<a id="readme-top"></a>

<p align="right">
  <strong>English</strong> &middot; <a href="README.pt-BR.md">Português (BR)</a>
</p>

<!-- PROJECT SHIELDS -->
<div align="center">

[![Contributors][contributors-shield]][contributors-url]
[![Forks][forks-shield]][forks-url]
[![Stargazers][stars-shield]][stars-url]
[![Issues][issues-shield]][issues-url]
[![License: Apache-2.0][license-shield]][license-url]
[![LinkedIn][linkedin-shield]][linkedin-url]

</div>

<!-- PROJECT HEADER -->
<br />
<div align="center">
  <h1>Ctrl+F for Video (Video Semantic Search)</h1>

  <p>
    <strong>Search moments in local videos using natural language (Portuguese or English), combining computer vision, speech transcription, automatic chapters, and object tracking — all running locally.</strong>
  </p>

  <p>
    <a href="#about-the-project">About</a>
    &middot;
    <a href="#gallery">Gallery</a>
    &middot;
    <a href="#built-with">Built With</a>
    &middot;
    <a href="#getting-started">Getting Started</a>
    &middot;
    <a href="#usage">Usage</a>
    &middot;
    <a href="#project-structure">Structure</a>
  </p>

  <br />

  <!-- DEMO SLIDESHOW -->
  <p>
    <img src="docs/assets/demo.gif" alt="Slideshow demonstrating Ctrl+F for Video in action" width="100%" />
  </p>
  <p>
    <sub><em>Walkthrough of the main screens: local library, upload and indexing, hybrid semantic search, studio with chapters, and object tracking.</em></sub>
  </p>
</div>

<!-- TABLE OF CONTENTS -->
<details>
  <summary><strong>Table of Contents</strong></summary>
  <ol>
    <li>
      <a href="#about-the-project">About the Project</a>
      <ul>
        <li><a href="#key-features">Key Features</a></li>
        <li><a href="#gallery">Gallery</a></li>
        <li><a href="#built-with">Built With</a></li>
      </ul>
    </li>
    <li>
      <a href="#getting-started">Getting Started</a>
      <ul>
        <li><a href="#prerequisites">Prerequisites</a></li>
        <li><a href="#installation">Installation</a></li>
        <li><a href="#environment-variables">Environment Variables</a></li>
      </ul>
    </li>
    <li><a href="#usage">Usage</a></li>
    <li><a href="#project-structure">Project Structure</a></li>
    <li><a href="#contributing">Contributing</a></li>
    <li><a href="#license">License</a></li>
    <li><a href="#contact">Contact</a></li>
  </ol>
</details>

---

## About the Project

**Ctrl+F for Video** is a local multimodal semantic search application for videos. When you upload a file, a background worker runs a resumable, stage-by-stage pipeline: it detects scenes, samples and deduplicates frames, generates visual embeddings (`google/siglip2-base-patch16-224`), transcribes audio (`faster-whisper`), indexes speech with semantic embeddings (`intfloat/multilingual-e5-small`) and lexical search (SQLite FTS5), tracks objects (`RF-DETR Nano` + `ByteTrack`), and generates automatic chapters.

At query time, the service combines visual, semantic speech, and lexical (BM25/FTS5) signals across temporal windows using *Reciprocal Rank Fusion* (RRF) and temporal non-maximum suppression (NMS), jumping the player directly to the matched moment. By default, audio, transcripts, vectors, and media files stay 100% local (SQLite, ChromaDB, and disk). YouTube ingestion is disabled by default, and cloud VLM usage (Gemini) requires both a configured API key and explicit per-video *opt-in*.

```mermaid
flowchart LR
    UI["Web UI (React/Vite)"] -->|"Upload, search, or identify"| API["FastAPI"]
    API -->|"Playback and SSE events"| UI
    API -->|"Enqueues jobs"| Queue["Redis + RQ"]
    Queue -->|"Runs pipeline"| Worker["Indexing Worker"]
    Worker -->|"Metadata, FTS5, and chapters"| SQLite["SQLite"]
    Worker -->|"Visual and speech embeddings"| Chroma["ChromaDB"]
    API -->|"Queries metadata"| SQLite
    API -->|"Vector search"| Chroma
    API -.->|"Optional (local or opt-in)"| VLM["Ollama / Gemini"]
```

### Key Features

- **Multimodal semantic search (Portuguese and English):** hybrid, visual, or speech modes combining `SigLIP 2`, `multilingual-e5-small`, and SQLite FTS5.
- **Async, resumable indexing pipeline:** real-time progress tracking via Server-Sent Events (SSE) with polling *fallback*.
- **Studio with built-in player:** direct jump to matched moments, scene navigation, synced transcript, and automatic chapters (local LLM or heuristic).
- **Object tracking and identification:** timeline of detected objects (`RF-DETR Nano` + `ByteTrack`), class filtering, similar-scene search, and click-to-identify (*zero-shot* + optional VLM).
- **Flexible profiles:** runs on CPU, NVIDIA GPU (CUDA), or deterministic CI mode without downloading model weights.

### Gallery

<details>
  <summary><strong>View individual high-resolution screenshots (1440×810)</strong></summary>
  <br />
  <table>
    <tr>
      <td align="center" width="50%">
        <img src="docs/assets/01-biblioteca.png" alt="Video library" />
        <br /><sub><strong>1. Video Library</strong> — status filters and local thumbnails</sub>
      </td>
      <td align="center" width="50%">
        <img src="docs/assets/02-adicionar-video.png" alt="Add video to library" />
        <br /><sub><strong>2. Local Upload and Indexing</strong> — explicit privacy option</sub>
      </td>
    </tr>
    <tr>
      <td align="center" width="50%">
        <img src="docs/assets/03-busca-semantica.png" alt="Semantic search results" />
        <br /><sub><strong>3. Hybrid Semantic Search</strong> — direct jump to the moment</sub>
      </td>
      <td align="center" width="50%">
        <img src="docs/assets/04-estudio-capitulos.png" alt="Studio with player and chapters" />
        <br /><sub><strong>4. Studio and Chapters</strong> — built-in player and side tabs</sub>
      </td>
    </tr>
    <tr>
      <td align="center" colspan="2">
        <img src="docs/assets/05-objetos-rastreados.png" alt="Tracked objects and scenes" width="60%" />
        <br /><sub><strong>5. Tracked Objects and Scenes</strong> — per-class timeline and keyboard shortcuts</sub>
      </td>
    </tr>
  </table>
</details>

### Built With

- [![Python][python-shield]][python-url]
- [![FastAPI][fastapi-shield]][fastapi-url]
- [![React][react-shield]][react-url]
- [![TypeScript][typescript-shield]][typescript-url]
- [![Vite][vite-shield]][vite-url]
- [![Docker][docker-shield]][docker-url]
- [![Redis][redis-shield]][redis-url]
- [![ChromaDB][chroma-shield]][chroma-url]
- [![Ruff][ruff-shield]][ruff-url]
- [![Prettier][prettier-shield]][prettier-url]

<p align="right">(<a href="#readme-top">back to top</a>)</p>

---

## Getting Started

### Prerequisites

- **Docker** with **Docker Compose** (recommended for running the full stack).
- For local development outside containers: **Python 3.12**, **`uv`**, **Node.js 24.24.0**, and **FFmpeg** (with `ffprobe` on `PATH`).

### Installation

```bash
git clone https://github.com/alissonpef/video_semantic_search.git
cd video_semantic_search

# Copy the environment variables file
cp .env.example .env

# Start the default CPU stack
docker compose -f docker/compose.yaml up -d --build
```

Open the [web UI](http://localhost:8000/ui) or the [OpenAPI docs](http://localhost:8000/docs). On the first run with real models, weights are downloaded to local storage and the Hugging Face cache.

- **CI profile (deterministic fake models, no weight downloads):**

```bash
docker compose -f docker/compose.yaml -f docker/compose.ci.yaml up -d --build
```

- **GPU profile (NVIDIA CUDA worker; the API stays on CPU):**

```bash
docker compose -f docker/compose.yaml -f docker/compose.gpu.yaml up -d --build
```

Pass `--profile mlops` to start the optional experiment tracking server (MLflow). See [Operations](docs/guides/operations.md) for more details.

### Environment Variables

| Variable | Description | Required |
| :--- | :--- | :--- |
| `CTRLF_PROFILE` | Model profile (`cpu`, `gpu`, `gpu-small`). Default: `cpu`. | No |
| `CTRLF_FAKE_MODELS` | Use deterministic fake models when set to `1` (CI/tests). Default: `0`. | No |
| `DATA_DIR` | Persistence directory for videos, SQLite, thumbnails, and caches. | No |
| `ENABLE_YOUTUBE_INGEST` | Enable authorized single-video ingestion from YouTube. Default: `false`. | No |
| `MAX_VIDEO_MINUTES` | Maximum allowed duration per video (minutes). Default: `60`. | No |
| `MAX_UPLOAD_MB` | Maximum upload size (MB). Default: `2048`. | No |
| `VLM_PROVIDER_CHAIN` | VLM provider chain (`ollama,none` by default; use `none` to disable). | No |
| `OLLAMA_BASE_URL` | Host Ollama endpoint for local LLM/VLM execution. | No |
| `GEMINI_API_KEY` | Optional Gemini API key (requires per-video *opt-in*). | No |

See all options in [`.env.example`](.env.example).

<p align="right">(<a href="#readme-top">back to top</a>)</p>

---

## Usage

### Index and search via API / CLI

To quickly try visual search, use the sample video [`tests/fixtures/city-pedestrians.mp4`](tests/fixtures/city-pedestrians.mp4):

```bash
# Upload a video for indexing
curl -F "file=@tests/fixtures/city-pedestrians.mp4" \
  -F 'options={"title":"City Pedestrians"}' \
  http://localhost:8000/videos/upload

# Wait for the job to finish (replace JOB_ID with the upload response value)
uv run ctrlf jobs wait JOB_ID

# Run a hybrid search in Portuguese or English
curl -H 'Content-Type: application/json' \
  -d '{"query":"people walking on the street","mode":"hybrid","top_k":5}' \
  http://localhost:8000/search
```

### Development and verification

```bash
# Install Python dependencies (locked by uv.lock)
uv sync --locked

# Run the full suite (lint, typecheck, tests, and audit)
uv run poe check

# Individual commands
uv run poe lint
uv run poe typecheck
uv run poe test
uv run poe audit
uv run poe format
```

For frontend *hot reload* while the backend is running:

```bash
cd frontend
npm ci
npm run dev
```

Set `CTRLF_API_URL` if the backend is running at a different address. The `dev`, `bench`, `eval`, and `train` Poe tasks print help for development, benchmark, evaluation, and training utilities.

<p align="right">(<a href="#readme-top">back to top</a>)</p>

---

## Project Structure

```text
├── configs/                # Model profiles (models.yaml) and vocabulary
├── docker/                 # Dockerfiles and Docker Compose manifests (CPU/GPU/CI)
├── docs/                   # Architecture, ADRs, benchmarks, guides, and assets
│   └── assets/             # Screenshots and demo.gif slideshow
├── frontend/               # Web application (React + TypeScript + Vite)
├── src/ctrlf/              # Python source code (API, worker, pipeline, search, CLI)
├── tests/                  # Automated tests and video fixtures
├── .env.example            # Environment variables template
├── CHANGELOG.md            # Version history
├── LICENSE                 # Apache-2.0 license
├── THIRD_PARTY_LICENSES.md # Third-party and dataset licenses
├── pyproject.toml          # Python dependencies, Poe tasks, and linters
├── README.md               # Project documentation (English)
└── README.pt-BR.md         # Project documentation (Portuguese BR)
```

Additional documentation: [Architecture](docs/architecture.md), [Operations](docs/guides/operations.md), [Evaluation](docs/guides/evaluation.md), [Models and Training](docs/guides/models.md), and [Changelog](CHANGELOG.md).

<p align="right">(<a href="#readme-top">back to top</a>)</p>

---

## Contributing

Contributions are welcome. Follow the workflow below:

1. Fork the project
2. Create your feature branch (`git checkout -b feature/my-feature`)
3. Run `uv run poe check` to ensure lint, type checks, tests, and audits pass
4. Commit your changes (`git commit -m 'feat: add xyz'`)
5. Push to the branch (`git push origin feature/my-feature`)
6. Open a **Pull Request**

### Contributors

<a href="https://github.com/alissonpef/video_semantic_search/graphs/contributors">
  <img src="https://contrib.rocks/image?repo=alissonpef/video_semantic_search" alt="Project Contributors" />
</a>

<p align="right">(<a href="#readme-top">back to top</a>)</p>

---

## License

Distributed under the **Apache-2.0** license. See [`LICENSE`](LICENSE) for more information and [`THIRD_PARTY_LICENSES.md`](THIRD_PARTY_LICENSES.md) for third-party tool and dataset terms.

<p align="right">(<a href="#readme-top">back to top</a>)</p>

---

## Contact

**Álisson Pereira Ferreira**

- Email: [alissonpef@gmail.com](mailto:alissonpef@gmail.com)
- LinkedIn: [linkedin.com/in/alisson-pereira-ferreira](https://www.linkedin.com/in/alisson-pereira-ferreira/)
- GitHub: [@alissonpef](https://github.com/alissonpef)

Repository: [https://github.com/alissonpef/video_semantic_search](https://github.com/alissonpef/video_semantic_search)

<p align="right">(<a href="#readme-top">back to top</a>)</p>

---

Made with ❤️ by **Álisson Pereira**.

<!-- MARKDOWN SHIELDS & URL REFERENCES -->

[contributors-shield]: https://img.shields.io/github/contributors/alissonpef/video_semantic_search.svg?style=for-the-badge
[contributors-url]: https://github.com/alissonpef/video_semantic_search/graphs/contributors
[forks-shield]: https://img.shields.io/github/forks/alissonpef/video_semantic_search.svg?style=for-the-badge
[forks-url]: https://github.com/alissonpef/video_semantic_search/network/members
[stars-shield]: https://img.shields.io/github/stars/alissonpef/video_semantic_search.svg?style=for-the-badge
[stars-url]: https://github.com/alissonpef/video_semantic_search/stargazers
[issues-shield]: https://img.shields.io/github/issues/alissonpef/video_semantic_search.svg?style=for-the-badge
[issues-url]: https://github.com/alissonpef/video_semantic_search/issues
[license-shield]: https://img.shields.io/badge/License-Apache--2.0-blue.svg?style=for-the-badge
[license-url]: LICENSE
[linkedin-shield]: https://img.shields.io/badge/-LinkedIn-black.svg?style=for-the-badge&logo=linkedin&colorB=555
[linkedin-url]: https://www.linkedin.com/in/alisson-pereira-ferreira/
[python-shield]: https://img.shields.io/badge/Python-3.12-3776AB?style=for-the-badge&logo=python&logoColor=white
[python-url]: https://www.python.org/
[fastapi-shield]: https://img.shields.io/badge/FastAPI-009688?style=for-the-badge&logo=fastapi&logoColor=white
[fastapi-url]: https://fastapi.tiangolo.com/
[react-shield]: https://img.shields.io/badge/React-19-61DAFB?style=for-the-badge&logo=react&logoColor=black
[react-url]: https://react.dev/
[typescript-shield]: https://img.shields.io/badge/TypeScript-6-3178C6?style=for-the-badge&logo=typescript&logoColor=white
[typescript-url]: https://www.typescriptlang.org/
[vite-shield]: https://img.shields.io/badge/Vite-8-646CFF?style=for-the-badge&logo=vite&logoColor=white
[vite-url]: https://vite.dev/
[docker-shield]: https://img.shields.io/badge/Docker-Compose-2496ED?style=for-the-badge&logo=docker&logoColor=white
[docker-url]: https://www.docker.com/
[redis-shield]: https://img.shields.io/badge/Redis-RQ-DC382D?style=for-the-badge&logo=redis&logoColor=white
[redis-url]: https://redis.io/
[chroma-shield]: https://img.shields.io/badge/ChromaDB-Vector_Store-FF6B35?style=for-the-badge
[chroma-url]: https://www.trychroma.com/
[ruff-shield]: https://img.shields.io/badge/Linter-Ruff-D7FF64?style=for-the-badge&logo=ruff&logoColor=black
[ruff-url]: https://docs.astral.sh/ruff/
[prettier-shield]: https://img.shields.io/badge/Formatter-Prettier-F7B93E?style=for-the-badge&logo=prettier&logoColor=black
[prettier-url]: https://prettier.io/
