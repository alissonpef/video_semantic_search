<a id="readme-top"></a>

<p align="right">
  <a href="README.md">English</a> &middot; <strong>Português (BR)</strong>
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
  <h1>Ctrl+F para Vídeos (Video Semantic Search)</h1>

  <p>
    <strong>Busque momentos em vídeos locais usando linguagem natural (pt-BR ou inglês), combinando visão computacional, transcrição de fala, capítulos automáticos e rastreamento de objetos — tudo rodando localmente.</strong>
  </p>

  <p>
    <a href="#sobre-o-projeto">Sobre</a>
    &middot;
    <a href="#galeria">Galeria</a>
    &middot;
    <a href="#tecnologias-utilizadas">Tecnologias</a>
    &middot;
    <a href="#primeiros-passos">Primeiros Passos</a>
    &middot;
    <a href="#como-usar">Como Usar</a>
    &middot;
    <a href="#estrutura-do-projeto">Estrutura</a>
  </p>

  <br />

  <!-- DEMO SLIDESHOW -->
  <p>
    <img src="docs/assets/demo.gif" alt="Slideshow demonstrando o Ctrl+F para Vídeos em funcionamento" width="100%" />
  </p>
  <p>
    <sub><em>Demonstração das principais telas: biblioteca local, upload e indexação, busca semântica híbrida, estúdio com capítulos e rastreamento de objetos.</em></sub>
  </p>
</div>

<!-- TABLE OF CONTENTS -->
<details>
  <summary><strong>Sumário</strong></summary>
  <ol>
    <li>
      <a href="#sobre-o-projeto">Sobre o Projeto</a>
      <ul>
        <li><a href="#principais-funcionalidades">Principais Funcionalidades</a></li>
        <li><a href="#galeria">Galeria</a></li>
        <li><a href="#tecnologias-utilizadas">Tecnologias Utilizadas</a></li>
      </ul>
    </li>
    <li>
      <a href="#primeiros-passos">Primeiros Passos</a>
      <ul>
        <li><a href="#pré-requisitos">Pré-requisitos</a></li>
        <li><a href="#instalação">Instalação</a></li>
        <li><a href="#variáveis-de-ambiente">Variáveis de Ambiente</a></li>
      </ul>
    </li>
    <li><a href="#como-usar">Como Usar</a></li>
    <li><a href="#estrutura-do-projeto">Estrutura do Projeto</a></li>
    <li><a href="#contribuindo">Contribuindo</a></li>
    <li><a href="#licença">Licença</a></li>
    <li><a href="#contato">Contato</a></li>
  </ol>
</details>

---

## Sobre o Projeto

O **Ctrl+F para Vídeos** é uma aplicação local de busca semântica multimodal para vídeos. Ao enviar um arquivo, o worker em segundo plano executa um pipeline retomável por estágios: detecta cenas, amostra e deduplica frames, gera embeddings visuais (`google/siglip2-base-patch16-224`), transcreve o áudio (`faster-whisper`), indexa a fala com embeddings semânticos (`intfloat/multilingual-e5-small`) e busca lexical (SQLite FTS5), rastreia objetos (`RF-DETR Nano` + `ByteTrack`) e gera capítulos automáticos.

Na hora da busca, o serviço combina os sinais visuais, semânticos de fala e lexicais (BM25/FTS5) em janelas temporais usando *Reciprocal Rank Fusion* (RRF) e supressão não máxima temporal (NMS), abrindo o player exatamente no instante encontrado. Por padrão, áudios, transcrições, vetores e arquivos de mídia permanecem 100% locais (SQLite, ChromaDB e disco). A ingestão via YouTube vem desligada por padrão e o uso de VLM em nuvem (Gemini) exige chave configurada e *opt-in* explícito por vídeo.

```mermaid
flowchart LR
    UI["Interface Web (React/Vite)"] -->|"Upload, busca ou identificação"| API["FastAPI"]
    API -->|"Playback e eventos SSE"| UI
    API -->|"Enfileira jobs"| Queue["Redis + RQ"]
    Queue -->|"Executa pipeline"| Worker["Worker de Indexação"]
    Worker -->|"Metadados, FTS5 e capítulos"| SQLite["SQLite"]
    Worker -->|"Embeddings visuais e de fala"| Chroma["ChromaDB"]
    API -->|"Consulta metadados"| SQLite
    API -->|"Busca vetorial"| Chroma
    API -.->|"Opcional (local ou opt-in)"| VLM["Ollama / Gemini"]
```

### Principais Funcionalidades

- **Busca semântica multimodal (pt-BR e inglês):** modos híbrido, visual ou fala, combinando `SigLIP 2`, `multilingual-e5-small` e SQLite FTS5.
- **Pipeline de indexação assíncrono e retomável:** acompanhamento de progresso em tempo real via Server-Sent Events (SSE) com *fallback* em polling.
- **Estúdio com player integrado:** salto direto para o trecho encontrado, navegação por cenas, transcrição sincronizada e capítulos automáticos (LLM local ou heurística).
- **Rastreamento e identificação de objetos:** linha do tempo de objetos detectados (`RF-DETR Nano` + `ByteTrack`), filtro por classe, busca por cenas semelhantes e identificação por clique (*zero-shot* + VLM opcional).
- **Perfis flexíveis:** execução em CPU, GPU NVIDIA (CUDA) ou modo determinístico para CI sem download de pesos.

### Galeria

<details>
  <summary><strong>Ver capturas individuais em alta resolução (1440×810)</strong></summary>
  <br />
  <table>
    <tr>
      <td align="center" width="50%">
        <img src="docs/assets/01-biblioteca.png" alt="Biblioteca de vídeos" />
        <br /><sub><strong>1. Biblioteca de Vídeos</strong> — filtros por status e miniaturas locais</sub>
      </td>
      <td align="center" width="50%">
        <img src="docs/assets/02-adicionar-video.png" alt="Adicionar vídeo à biblioteca" />
        <br /><sub><strong>2. Upload e Indexação Local</strong> — opção de privacidade explícita</sub>
      </td>
    </tr>
    <tr>
      <td align="center" width="50%">
        <img src="docs/assets/03-busca-semantica.png" alt="Resultados de busca semântica" />
        <br /><sub><strong>3. Busca Semântica Híbrida</strong> — salto direto para o instante</sub>
      </td>
      <td align="center" width="50%">
        <img src="docs/assets/04-estudio-capitulos.png" alt="Estúdio com player e capítulos" />
        <br /><sub><strong>4. Estúdio e Capítulos</strong> — player integrado e abas laterais</sub>
      </td>
    </tr>
    <tr>
      <td align="center" colspan="2">
        <img src="docs/assets/05-objetos-rastreados.png" alt="Objetos rastreados e cenas" width="60%" />
        <br /><sub><strong>5. Objetos Rastreados e Cenas</strong> — linha do tempo por classe e atalhos de teclado</sub>
      </td>
    </tr>
  </table>
</details>

### Tecnologias Utilizadas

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

<p align="right">(<a href="#readme-top">voltar ao topo</a>)</p>

---

## Primeiros Passos

### Pré-requisitos

- **Docker** com **Docker Compose** (recomendado para rodar a stack completa).
- Para desenvolvimento local fora dos containers: **Python 3.12**, **`uv`**, **Node.js 24.24.0** e **FFmpeg** (com `ffprobe` no `PATH`).

### Instalação

```bash
git clone https://github.com/alissonpef/video_semantic_search.git
cd video_semantic_search

# Copie o arquivo de variáveis de ambiente
cp .env.example .env

# Suba a stack padrão em CPU
docker compose -f docker/compose.yaml up -d --build
```

Acesse a [interface web](http://localhost:8000/ui) ou o [console OpenAPI](http://localhost:8000/docs). Na primeira execução com modelos reais, os pesos são baixados para o armazenamento local e o cache do Hugging Face.

- **Perfil CI (modelos determinísticos, sem download de pesos):**

```bash
docker compose -f docker/compose.yaml -f docker/compose.ci.yaml up -d --build
```

- **Perfil GPU (worker NVIDIA com CUDA; a API permanece em CPU):**

```bash
docker compose -f docker/compose.yaml -f docker/compose.gpu.yaml up -d --build
```

Use `--profile mlops` para subir o servidor opcional de experimentos (MLflow). Veja mais detalhes em [Operações](docs/guides/operations.md).

### Variáveis de Ambiente

| Variável | Descrição | Obrigatória |
| :--- | :--- | :--- |
| `CTRLF_PROFILE` | Perfil de modelos (`cpu`, `gpu`, `gpu-small`). Padrão: `cpu`. | Não |
| `CTRLF_FAKE_MODELS` | Usa modelos fake determinísticos quando `1` (CI/testes). Padrão: `0`. | Não |
| `DATA_DIR` | Diretório de persistência de vídeos, SQLite, miniaturas e caches. | Não |
| `ENABLE_YOUTUBE_INGEST` | Habilita ingestão individual autorizada via YouTube. Padrão: `false`. | Não |
| `MAX_VIDEO_MINUTES` | Duração máxima permitida por vídeo (minutos). Padrão: `60`. | Não |
| `MAX_UPLOAD_MB` | Tamanho máximo de upload (MB). Padrão: `2048`. | Não |
| `VLM_PROVIDER_CHAIN` | Cadeia de provedores VLM (`ollama,none` por padrão; use `none` para desabilitar). | Não |
| `OLLAMA_BASE_URL` | Endpoint do Ollama no host para execução local de LLM/VLM. | Não |
| `GEMINI_API_KEY` | Chave opcional para Gemini (requer *opt-in* por vídeo). | Não |

Consulte todas as opções em [`.env.example`](.env.example).

<p align="right">(<a href="#readme-top">voltar ao topo</a>)</p>

---

## Como Usar

### Indexar e buscar via API / CLI

Para testar a busca visual rapidamente, use o vídeo de exemplo [`tests/fixtures/city-pedestrians.mp4`](tests/fixtures/city-pedestrians.mp4):

```bash
# Enviar um vídeo para indexação
curl -F "file=@tests/fixtures/city-pedestrians.mp4" \
  -F 'options={"title":"Pedestres na Cidade"}' \
  http://localhost:8000/videos/upload

# Aguardar o término do job (substitua JOB_ID pelo retorno do upload)
uv run ctrlf jobs wait JOB_ID

# Realizar busca híbrida em pt-BR ou inglês
curl -H 'Content-Type: application/json' \
  -d '{"query":"pessoas caminhando na rua","mode":"hybrid","top_k":5}' \
  http://localhost:8000/search
```

### Desenvolvimento e verificação

```bash
# Instalar dependências Python (travadas pelo uv.lock)
uv sync --locked

# Executar bateria completa (lint, typecheck, testes e auditoria)
uv run poe check

# Comandos individuais
uv run poe lint
uv run poe typecheck
uv run poe test
uv run poe audit
uv run poe format
```

Para *hot reload* do frontend com o backend em execução:

```bash
cd frontend
npm ci
npm run dev
```

Defina `CTRLF_API_URL` se o backend estiver em outro endereço. As tarefas `dev`, `bench`, `eval` e `train` do Poe exibem ajuda para utilitários de desenvolvimento, benchmark, avaliação e treino.

<p align="right">(<a href="#readme-top">voltar ao topo</a>)</p>

---

## Estrutura do Projeto

```text
├── configs/                # Perfis de modelos (models.yaml) e vocabulário
├── docker/                 # Dockerfiles e manifests Docker Compose (CPU/GPU/CI)
├── docs/                   # Arquitetura, ADRs, benchmarks, guias e assets
│   └── assets/             # Capturas de tela e slideshow demo.gif
├── frontend/               # Aplicação web (React + TypeScript + Vite)
├── src/ctrlf/              # Código-fonte Python (API, worker, pipeline, busca, CLI)
├── tests/                  # Testes automatizados e fixtures de vídeo
├── .env.example            # Modelo de variáveis de ambiente
├── CHANGELOG.md            # Histórico de versões
├── LICENSE                 # Licença Apache-2.0
├── THIRD_PARTY_LICENSES.md # Licenças de terceiros e datasets
├── pyproject.toml          # Dependências Python, tarefas Poe e linters
├── README.md               # Documentação do projeto (English)
└── README.pt-BR.md         # Documentação do projeto (Português BR)
```

Documentação complementar: [Arquitetura](docs/architecture.md), [Operações](docs/guides/operations.md), [Avaliação](docs/guides/evaluation.md), [Modelos e Treinamento](docs/guides/models.md) e [Changelog](CHANGELOG.md).

<p align="right">(<a href="#readme-top">voltar ao topo</a>)</p>

---

## Contribuindo

Contribuições são bem-vindas. Siga o fluxo abaixo:

1. Faça um fork do projeto
2. Crie sua branch (`git checkout -b feature/minha-funcionalidade`)
3. Rode `uv run poe check` para garantir que lint, tipagem, testes e auditoria passam
4. Faça commit das suas alterações (`git commit -m 'feat: add xyz'`)
5. Faça push para a branch (`git push origin feature/minha-funcionalidade`)
6. Abra um **Pull Request**

### Contribuidores

<a href="https://github.com/alissonpef/video_semantic_search/graphs/contributors">
  <img src="https://contrib.rocks/image?repo=alissonpef/video_semantic_search" alt="Contribuidores do Projeto" />
</a>

<p align="right">(<a href="#readme-top">voltar ao topo</a>)</p>

---

## Licença

Distribuído sob a licença **Apache-2.0**. Veja [`LICENSE`](LICENSE) para mais informações e [`THIRD_PARTY_LICENSES.md`](THIRD_PARTY_LICENSES.md) para termos de ferramentas e datasets de terceiros.

<p align="right">(<a href="#readme-top">voltar ao topo</a>)</p>

---

## Contato

**Álisson Pereira Ferreira**

- Email: [alissonpef@gmail.com](mailto:alissonpef@gmail.com)
- LinkedIn: [linkedin.com/in/alisson-pereira-ferreira](https://www.linkedin.com/in/alisson-pereira-ferreira/)
- GitHub: [@alissonpef](https://github.com/alissonpef)

Repositório: [https://github.com/alissonpef/video_semantic_search](https://github.com/alissonpef/video_semantic_search)

<p align="right">(<a href="#readme-top">voltar ao topo</a>)</p>

---

Feito com ❤️ por **Álisson Pereira**.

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
