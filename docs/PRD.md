# PRD + Technical Spec — "Ctrl+F para Vídeos"
### Plataforma de Busca Multimodal em Vídeos (upload .mp4 e YouTube)

| Campo | Valor |
|---|---|
| Versão do documento | 1.0 |
| Data | 2026-12-13 |
| Nome do repositório | `alissonpef/video_semantic_search` (pacote Python `ctrlf`) |
| Pacote Python | `ctrlf` (em `src/ctrlf/`) |
| Licença do repositório | **Apache-2.0** (decisão D-06: detector RF-DETR Apache-2.0; Ultralytics YOLO só como baseline isolado de benchmark, fora de `src/`, mesma política do PRD_01) |
| Público deste documento | Agentes de código (Spec-Driven Development) + o autor do projeto |
| Idioma do produto | PT-BR (UI, títulos de capítulos); consultas PT-BR e EN |

> **Convenções deste documento**
> - "DEVE / NÃO DEVE" = obrigatório. "PODE" = opcional.
> - **[V]** = fato verificado via web em 2026-12-13 (fonte na seção Referências). **[NV]** = não verificado; o agente deve confirmar antes de depender disso. **[META]** = meta própria do projeto (não é número publicado).
> - Prioridades: **P0 = MVP**, **P1 = v1**, **P2 = v2**.
> - Todos os comandos assumem shell POSIX (Git Bash/WSL no Windows) a partir da raiz do repositório.

---

## Sumário

1. Visão de Produto & Escopo
2. Benchmark de Mercado & Projetos Open-Source
3. Datasets Públicos & Fontes de Dados (Verificados)
4. Requisitos Funcionais (RF) e Não-Funcionais (RNF)
5. Arquitetura Técnica & Contratos
6. Plano de Treino, Benchmarks e Avaliação (Evals)
7. Riscos Técnicos, Armadilhas & Mitigações
8. Roadmap por Fases & Critérios de Aceite
9. Referências

---

## 1. Visão de Produto & Escopo

### 1.1 Problema

Vídeo é o formato menos "pesquisável" que existe. Para achar "o momento em que o professor fala de gradiente descendente" ou "a cena com o carro vermelho na chuva", a pessoa tem de arrastar a barra de progresso. As legendas do YouTube cobrem só a fala. A busca do próprio YouTube acha vídeos, não momentos. E nenhuma das duas cobre o conteúdo visual de arquivos locais.

### 1.2 Usuário-alvo

| Persona | Dor | Uso típico |
|---|---|---|
| Estudante/pesquisador | Aulas e palestras longas (30–90 min) | "onde ele explica backpropagation?" → pula para 23:41 |
| Criador de conteúdo / editor | Biblioteca de b-roll própria (dezenas de .mp4) | "pôr do sol na praia" → lista de cenas reutilizáveis + cenas semelhantes |
| Analista de vídeo (portfólio de CV) | Vídeos de câmera/trânsito (MOT17-like) | "pessoa de mochila atravessando" + clicar no objeto para identificar |

**Usuário único, local, single-tenant.** O próprio autor roda o sistema na sua máquina.

### 1.3 Proposta de valor

"Ctrl+F para vídeo", 100% local e de custo zero. Você envia um .mp4 (ou cola uma URL do YouTube, em modo best-effort) e acompanha a indexação numa barra de progresso. Depois busca em linguagem natural (PT-BR ou EN) por **o que aparece** (visual, SigLIP 2) e **o que é dito** (transcrição) e clica no resultado para pular ao timestamp exato. Na v1 entram: timeline de capítulos gerada automaticamente, "cenas semelhantes" na biblioteca e "clicar no objeto" para identificá-lo com um nível de confiança explícito.

### 1.4 Escopo priorizado (sem dó)

| Capacidade | MVP (P0) | v1 (P1) | v2 (P2) |
|---|---|---|---|
| Upload .mp4 + job assíncrono com progresso (SSE + polling) | ✅ | | |
| Ingestão por URL do YouTube (yt-dlp, best-effort, **desligada por padrão**) | ✅ (flag) | | |
| Detecção de cenas (PySceneDetect) + amostragem de frames | ✅ | | |
| Índice visual (SigLIP 2) + busca texto→frame | ✅ | | |
| Transcrição (faster-whisper) + BM25 (SQLite FTS5) + busca semântica de fala (e5) | ✅ | | |
| Busca híbrida com fusão RRF + salto ao timestamp | ✅ | | |
| UI web mínima (player + busca + progresso) | ✅ | | |
| Golden set + script de avaliação (Recall@K, MRR) | ✅ | | |
| Legendas do YouTube como fonte de fala (pular ASR) | | ✅ | |
| Timeline/capítulos (segmentação heurística + resumo por LLM/VLM) | | ✅ | |
| Cenas semelhantes (imagem→imagem na biblioteca) | | ✅ | |
| Clicar no objeto → identificar (RF-DETR-N sob demanda + zero-shot SigLIP + validação VLM Top-K + links de busca) | | ✅ | |
| Perfil GPU + SigLIP/RF-DETR via ONNX Runtime + benchmarks no MLflow | | ✅ | |
| Tracking (ByteTrack via `trackers`, Apache-2.0) + "linha do tempo de objetos" + filtro por classe | | ✅ | |
| Avaliação de moment retrieval em subset do QVHighlights | | ✅ | |
| Benchmark comparativo RF-DETR-N vs Ultralytics YOLO26n (baseline AGPL isolado, nunca servido) | | | ✅ |
| Fine-tuning opcional (SigLIP 2 LoRA / RF-DETR) na DGX + export ONNX | | | ✅ |
| Re-ranking dos Top-K da busca por VLM | | | ✅ |
| Modelo visual grande (`siglip2-so400m-*`) no perfil GPU ≥ 10 GB | | | ✅ |

### 1.5 Out-of-Scope / Anti-Goals (NÃO fazer)

1. **Sem multiusuário, autenticação, billing ou deploy em nuvem.** Só roda em localhost.
2. **Sem rodar serviços na DGX.** A DGX serve apenas para treino/fine-tuning/export (seção 5.1).
3. **Sem crawling do YouTube**: nada de playlists, canais ou download em lote. Aceita-se **uma URL de vídeo por vez**, com duração ≤ `MAX_VIDEO_MINUTES` (padrão 60). Sem contornar DRM, sem login automatizado.
4. **Sem reconhecimento facial nem identificação de pessoas.** Quando a classe detectada é `person`, o "identificar" retorna apenas "pessoa", sem identidade e sem chamar o VLM.
5. **Sem treinar modelos do zero.** Fine-tuning só na v2, só se o eval mostrar lacuna (seção 6.6).
6. **Sem vídeo ao vivo/streaming em tempo real**, sem app mobile, sem Kubernetes.
7. **Sem scraping de busca reversa de imagem** (Google Lens etc.). "Buscar na internet" = **links** de busca montados com o rótulo (abre no navegador do usuário).
8. **Sem OCR dedicado, sem eventos sonoros (música/aplausos) e sem diarização de falantes** nesta versão.
9. **Sem frontend com build step** (React/Vite). A UI é HTML+JS estático servido pelo FastAPI.
10. **Sem otimização prematura** (TensorRT, quantização INT8 de SigLIP). Só ONNX Runtime FP32/FP16 na v1.

---

## 2. Benchmark de Mercado & Projetos Open-Source Existentes

| # | Produto / Repo | O que faz | Pontos fortes | Lacunas técnicas (para este caso de uso) | Nossa diferenciação |
|---|---|---|---|---|---|
| 1 | **Twelve Labs** ([pricing](https://www.twelvelabs.io/pricing)) | Plataforma comercial de "video understanding": Search, Analyze, Embed, Segment. Modelo **Marengo 3.0** citado na página de preços **[V]** | Estado da arte comercial, busca multimodal nativa, API madura | SaaS pago acima do plano Free (3 GB de storage, "Basic workload allowance" **[V]**); os vídeos saem da máquina; caixa-preta, sem métricas reproduzíveis | 100% local e R$ 0; pipeline auditável; evals reproduzíveis com golden set próprio |
| 2 | **Google Cloud Video Intelligence API** ([features](https://docs.cloud.google.com/video-intelligence/docs/features)) | Shot change, label detection, object tracking, speech transcription, text detection, logo recognition **[V]** | Cobertura ampla de anotações | Pago por minuto (free tier **[NV]**); rótulos fechados, sem busca semântica livre por texto; nuvem | Busca em linguagem natural de vocabulário aberto (SigLIP 2) + fala, local |
| 3 | **Frigate NVR — Semantic Search** ([docs](https://docs.frigate.video/configuration/semantic_search/)) | NVR open-source que embeda thumbnails de objetos rastreados com **Jina CLIP v1/v2** e permite busca por texto e "Find Similar" **[V]** | Produção real, roda local, "find similar" | Focado em câmeras de segurança (eventos/objetos), não em vídeos longos com fala; sem transcrição/fusão híbrida; Jina CLIP v2 é **CC BY-NC 4.0** **[V]** | Vídeos arbitrários + fala + capítulos; modelo visual Apache-2.0 (SigLIP 2) |
| 4 | **clifs** — [johanmodin/clifs](https://github.com/johanmodin/clifs) | PoC de busca por texto em frames usando CLIP, com UI Django e docker-compose; Apache-2.0, ~484★ **[V]** | Simples, demonstra a ideia | PoC: sem fala, sem fila/progresso, sem avaliação, amostragem não documentada **[V]** | Pipeline completo com fila, avaliação, híbrido e PT-BR |
| 5 | **natural-language-youtube-search** — [haltakov/...](https://github.com/haltakov/natural-language-youtube-search) | Baixa vídeo do YouTube, extrai cada N-ésimo frame e faz busca CLIP (Colab); MIT, ~932★ **[V]** | Referência didática clássica | Notebook, um vídeo por vez, sem fala, sem índice persistente, sem evals | Biblioteca persistente (ChromaDB), multi-vídeo, híbrido, PT-BR |
| 6 | **Busca do YouTube / capítulos automáticos** | Busca de vídeos e capítulos | Escala | Não busca por momento visual dentro do vídeo; não funciona para arquivos locais | Busca por momento visual + fala em qualquer arquivo |

**Resumo da diferenciação (o que o portfólio prova):** (1) fusão híbrida visual+fala com ganho medido sobre baselines; (2) consultas PT-BR com um encoder multilíngue (SigLIP 2), com o gap PT vs EN medido; (3) engenharia de MLOps: fila, progresso, PyTorch vs ONNX, MLflow, CI sem GPU; (4) identificação de objetos com **confiança explícita e honesta** (zero-shot + concordância com o VLM), em vez de um VLM "confiante" sem calibração.

---

## 3. Datasets Públicos & Fontes de Dados (Verificados)

### 3.1 Tabela de fontes

| Fonte | ID/URL exato | Tamanho aprox. | Licença | Formato / anotações | Limitações | Uso |
|---|---|---|---|---|---|---|
| **Pexels Videos (API)** | `GET https://api.pexels.com/v1/videos/search` ([docs](https://www.pexels.com/api/documentation/)) | Sob demanda (escolher 12–15 clipes de 10–60 s) | [Pexels License](https://www.pexels.com/license/): atribuição não obrigatória; proibido revender cópias inalteradas ou redistribuir em plataformas de stock **[V]** | MP4 em `small` (HD) / `medium` (Full HD) / `large` (4K); sem anotações | Rate limit padrão de **200 req/h e 20.000 req/mês** **[V]**; não há fala; o repositório **não** redistribui os arquivos (só o manifesto com IDs) | **MVP**: demonstração + parte visual do golden set |
| **Vídeos próprios do usuário** | Gravados pelo autor (aula/screencast em PT-BR) | 3–5 vídeos de 3–10 min | Do próprio autor | MP4 | Trabalho manual | **MVP**: parte de fala (PT-BR) do golden set + WER |
| **Fixture sintética** | Gerada por `scripts/make_fixture_video.py` (OpenCV) | 12 s, 320×240, ~200 KB | Do projeto | MP4 com 3 cenas de cor sólida + formas | Não testa semântica real | **MVP/CI**: testes de pipeline, de cenas e e2e com modelos fake |
| **QVHighlights** | Repo [jayleicn/moment_detr](https://github.com/jayleicn/moment_detr); paper [arXiv:2107.09609](https://arxiv.org/abs/2107.09609) | "over 10,000 YouTube videos" **[V]**; features pré-extraídas de 8 GB **[V]**; tar.gz de vídeos brutos em nlp.cs.unc.edu (tamanho **[NV]**) | Anotações **CC BY-NC-SA 4.0**; código MIT **[V]** | JSONL com `qid, query, duration, vid, relevant_windows, relevant_clip_ids, saliency_scores`; clipes de 2 s; `vid = {youtube_id}_{start}_{end}` **[V]**; o split `test` não traz GT **[V]** | Não comercial (ok para eval pessoal); queries em EN; os vídeos brutos são grandes | **v1**: eval de moment retrieval com **subset de 100 queries do `val`** |
| **Charades-STA** | Vídeos: Charades (AI2, [allenai.org/data/charades](https://allenai.org/data/charades)); espelho [lmms-lab/charades_sta](https://huggingface.co/datasets/lmms-lab/charades_sta) | 12.408/3.720 pares segmento–sentença; 5.338/1.334 vídeos (train/test) **[V via TIB]**; o zip `Charades_v1_480` vem em 4 partes de ~5,29 GB no espelho **[V]** | Charades: uso **não comercial**, só pesquisa acadêmica **[V]**; o rótulo MIT do espelho é **suspeito** | Pares (vídeo, início, fim, sentença) | Cenas internas, encenadas; ~21 GB de download | **v2 (opcional)**: eval secundário se sobrar tempo |
| **DiDeMo** | [LisaAnne/LocalizingMoments](https://github.com/LisaAnne/LocalizingMoments) | Totais **[NV]**; vídeos do Flickr/YFCC100M | Código BSD-2; vídeos com licenças CC individuais (`video_licenses.txt`) **[V]** | Segmentos de 5 s; vídeos truncados em 30 s **[V]** | Muitos vídeos do Flickr foram apagados **[V]** | Não usar (granularidade grossa e link rot) |
| **ActivityNet Captions** | [cs.stanford.edu/people/ranjaykrishna/densevid](https://cs.stanford.edu/people/ranjaykrishna/densevid/) | 20k vídeos, 100k sentenças, 849 h **[V]** | Não informada na página **[NV]** | Dense captions com timestamps | Vídeos do YouTube (link rot); grande demais | Não usar (fora de escala) |
| **YouCook2** | [youcook2.eecs.umich.edu](https://youcook2.eecs.umich.edu/) | 2.000 vídeos, 89 receitas, 176 h **[V via busca]** | Conflitante: "non-commercial use" (UMich) vs CC BY 4.0 (cópia NVIDIA) **[NV]** | Segmentos de procedimento com início/fim | >25% dos vídeos já removidos do YouTube em 2018 **[V via busca]** | Não usar no MVP; candidato v2 para "fala + visual" se a licença for confirmada |
| **MSR-VTT** | Espelho [friedrichor/MSR-VTT](https://huggingface.co/datasets/friedrichor/MSR-VTT) | Estatísticas oficiais **[NV]** | Licença oficial **[NV]** (página da MSR não localizada) | Clipe→captions (retrieval em nível de clipe, sem timestamps) | Não é moment retrieval | Não usar |
| **MOT17** | [motchallenge.net/data/MOT17](https://motchallenge.net/data/MOT17/) | 21 seqs train + 21 test; `MOT17.zip` de 5,5 GB, `MOT17Labels.zip` de 9,7 MB **[V]** | **CC BY-NC-SA 3.0** (+ condições das fontes originais) **[V]** | Sequências de imagens + GT de caixas/IDs | Não comercial; vem como imagens (converter para MP4 com ffmpeg) | **v1**: demo e sanity check de tracking (2–3 sequências de train) |
| **VIRAT Video Dataset** | [viratdata.org](https://viratdata.org/) | Release 2.0 ground ≈ 8,5 h HD **[V]** | Ground: **VIRAT Video Dataset Protection Agreement** (requer aceite); Aerial: "Distribution A" **[V]** | Tracks de todos os objetos móveis; 12 tipos de evento (R2.0) **[V]** | Acordo de proteção: **não** redistribuir nem versionar no repo | **v2 (opcional)**: demo de vigilância, se o usuário aceitar o acordo |

### 3.2 Decisão de dados

- **MVP:** Pexels (visual) + vídeos próprios em PT-BR (fala) + fixture sintética (CI). Biblioteca de demonstração de ~60–90 min de vídeo.
- **v1:** + 100 queries do `val` do QVHighlights (moment retrieval, EN) + 2–3 sequências do MOT17 (tracking). Nada disso vai para o repositório: só scripts de download e manifestos com IDs.
- **Nunca** commitar vídeos de terceiros. `data/` fica no `.gitignore`.

### 3.3 Golden set próprio (construído pelo usuário, versionado)

**Arquivos:**
- `eval/golden/videos.csv`: manifesto (colunas: `video_key,source,ref,license,sha256,duration_s`). `ref` = ID Pexels ou caminho local relativo a `data/raw/`.
- `eval/golden/golden_v1.jsonl`: uma query por linha.

**Formato de cada linha (contrato):**
```json
{"qid": "g001", "query": "carro vermelho parado na chuva", "lang": "pt", "type": "visual",
 "relevant": [{"video_key": "pexels_1234567", "start": 12.0, "end": 18.5}]}
```
- `type ∈ {"visual","speech","mixed"}`; `lang ∈ {"pt","en"}`; `relevant` tem ≥ 1 intervalo, com `0 ≤ start < end ≤ duration_s`.

**Composição mínima (60 queries):**

| Tipo | Qtde | Exemplo |
|---|---|---|
| visual PT | 25 | "cachorro correndo na praia" |
| visual EN (paralelas a 10 das PT, mesmo GT) | 10 | "dog running on the beach" |
| speech PT | 15 | "quando fala de taxa de aprendizado" |
| mixed PT (precisa de visual + fala) | 10 | "slide com gráfico enquanto explica overfitting" |

**Protocolo de anotação:** assistir com o player do próprio app (v0) ou VLC; anotar `start/end` com precisão de ±1 s; tolerância de acerto no eval = ±2 s (seção 6.2). O validador `python -m ctrlf.eval.validate` checa o schema, a existência de `video_key` e os limites de tempo.

---

## 4. Requisitos Funcionais (RF) e Não-Funcionais (RNF)

### 4.1 Requisitos Funcionais

| ID | Prioridade | Requisito | Critério de verificação (resumo) |
|---|---|---|---|
| RF-01 | P0 | Upload de .mp4/.mov/.mkv via `POST /videos/upload` (multipart), até `MAX_UPLOAD_MB` (padrão 2048). Responde **202** com `video_id` e `job_id` | Teste de integração com a fixture |
| RF-02 | P0 | Deduplicação por SHA-256: um upload de arquivo idêntico retorna o `video_id` existente com **200** e `deduplicated=true` | Teste: duas chamadas → mesmo id |
| RF-03 | P0 (flag) | Ingestão por URL do YouTube (`POST /videos/youtube`) via yt-dlp, só com `ENABLE_YOUTUBE_INGEST=true`. Uma URL de vídeo; playlists rejeitadas (`422`); duração > `MAX_VIDEO_MINUTES` → falha `DURATION_EXCEEDED` | Teste com `yt_dlp` mockado; teste manual best-effort |
| RF-04 | P0 | Validação de mídia com `ffprobe`: rejeita arquivos sem stream de vídeo (`UNSUPPORTED_MEDIA`) | Teste com arquivo .txt renomeado |
| RF-05 | P0 | Indexação assíncrona por fila (RQ/Redis), com estágios idempotentes e progresso de 0–1 por estágio e global | Teste do pipeline com modelos fake |
| RF-06 | P0 | Progresso consultável por polling (`GET /jobs/{id}`) e em streaming via SSE (`GET /jobs/{id}/events`) | Teste: SSE emite ≥ 3 eventos `progress` e 1 `done` |
| RF-07 | P0 | Detecção de cenas com PySceneDetect (`AdaptiveDetector`), persistida em `scenes` | Fixture: 3 cenas detectadas (±0,5 s nos cortes) |
| RF-08 | P0 | Amostragem de frames híbrida: 1 keyframe por cena (frame do meio) + uniforme a `VISUAL_FPS`; deduplicação de frames consecutivos com cosseno > `FRAME_DEDUP_COS` (0,95) | Teste unitário da função de amostragem |
| RF-09 | P0 | Embedding visual SigLIP 2 dos frames, gravado na coleção ChromaDB `visual_frames__{model_slug}`; thumbnails JPEG de 320 px de largura em `data/thumbs/` | Contagem de embeddings = frames amostrados |
| RF-10 | P0 | Transcrição com faster-whisper (VAD ligado), com segmentos `t_start/t_end/text/lang` em SQLite + FTS5 | Teste com ASR mock; teste `slow` com o modelo `tiny` |
| RF-11 | P0 | Índice semântico da fala: janelas de ~30 s (segmentos agrupados) embedadas com `intfloat/multilingual-e5-small` e prefixo `passage: ` | Teste unitário do chunking |
| RF-12 | P0 | `POST /search` nos modos `visual`, `speech` e `hybrid` (padrão), retornando hits com `video_id, t_start, t_end, t_best, score, modalities, thumbnail_url, transcript_snippet` | Teste e2e com fake + eval real |
| RF-13 | P0 | Fusão híbrida por RRF ponderado sobre buckets temporais (fórmula na seção 5.9), com NMS temporal de 15 s | Teste unitário com rankings sintéticos |
| RF-14 | P0 | Filtro de busca por `video_ids` | Teste |
| RF-15 | P0 | Streaming do vídeo com suporte a HTTP Range (206) em `GET /videos/{id}/stream` | `curl -H "Range: bytes=0-99"` → 206 |
| RF-16 | P0 | UI web: biblioteca, upload/URL com barra de progresso (SSE), player HTML5, caixa de busca, lista de resultados com thumbnail e timestamp; clicar no resultado faz seek no player | Checklist manual + smoke test HTTP do `/ui` |
| RF-17 | P0 | `GET /health` com o status das dependências (sqlite, redis, chroma) e o perfil ativo | `curl` |
| RF-18 | P0 | `DELETE /videos/{id}` remove arquivos, linhas SQL e embeddings do Chroma | Teste: busca não retorna mais o vídeo |
| RF-19 | P1 | Legendas do YouTube: quando `use_youtube_captions=true` e há legenda **manual** em pt/en, usá-la como transcrição (`source=yt_manual`) e pular o ASR; legenda automática só se `ASR_ENGINE=none` | Teste com VTT fixture |
| RF-20 | P1 | Capítulos: segmentação heurística (seção 5.10) + título/resumo PT-BR por LLM/VLM (Gemini opt-in ou Ollama), com fallback heurístico (TF-IDF) sem LLM | Teste com LLM mock; F1 de fronteiras no eval |
| RF-21 | P1 | `GET /videos/{id}/chapters` e `POST /videos/{id}/chapters:regenerate` (gera job) | Teste |
| RF-22 | P1 | Cenas semelhantes: `POST /similar` a partir de `(video_id, t)` → top-K cenas da biblioteca (coleção `scenes__{model_slug}`), opcionalmente excluindo o próprio vídeo | Teste: a cena consultada aparece em 1º quando não é excluída |
| RF-23 | P1 | Identificar objeto: `POST /identify` com `(video_id, t, x, y)` normalizados → detecção RF-DETR-N no frame exato, crop, zero-shot SigLIP sobre o vocabulário, validação Top-K por VLM (opcional), confiança final + nível (alta/média/baixa) + links de busca | Teste com detector/VLM fakes; eval com 100 crops |
| RF-24 | P1 | Classe `person` → resposta "pessoa" sem chamar o VLM e sem identidade (anti-goal 4) | Teste unitário |
| RF-25 | P1 | Tracking ByteTrack (`trackers.ByteTrackTracker`, `tracker.update(detections)` → `detections.tracker_id`; `tracker.reset()` entre vídeos) sobre RF-DETR-N a `DETECT_FPS`; tabela `tracks`; filtro `object_classes` na busca e "timeline de objetos" na UI | Teste em sequência MOT17 (demo) |
| RF-26 | P1 | Retentativa de job (`POST /jobs/{id}:retry`) retoma do último estágio não concluído | Teste: falha injetada no estágio 4 → retry não refaz 1–3 |
| RF-27 | P1 | Cancelamento (`POST /jobs/{id}:cancel`) | Teste |
| RF-28 | P2 | Re-ranking dos top-10 da busca por VLM (apenas se `cloud_vlm_allowed` ou Ollama disponível) | Eval: ΔMRR |
| RF-29 | P2 | Baseline Ultralytics YOLO26n **isolado** em `third_party_baselines/ultralytics/` (AGPL-3.0, não importado por `src/`, não instalado no ambiente do serviço), usado só no experimento E12 | `tests/unit/test_no_agpl_in_src.py`: nenhum `import ultralytics` em `src/` e `ultralytics` ausente do `uv.lock` principal |

### 4.2 Requisitos Não-Funcionais

Perfis de hardware de referência:
- **`cpu`**: 8 threads x86-64 com AVX2, 16 GB de RAM, sem GPU.
- **`gpu`**: NVIDIA consumer com 8–12 GB de VRAM, CUDA 12 e cuDNN 9 (exigência do CTranslate2/faster-whisper **[V]**).
- **`gpu-small`**: 6 GB de VRAM.

| ID | Prioridade | Requisito | Meta (todas **[META]** exceto onde indicado) | Como medir |
|---|---|---|---|---|
| RNF-01 | P0 | Tempo de indexação por minuto de vídeo, perfil `cpu` (sem contar download) | ≤ **60 s/min** (fator de tempo real ≤ 1,0) com `VISUAL_FPS=0.5`, whisper `small` int8 | `scripts/bench_index.py` → MLflow `index_rt_factor` |
| RNF-02 | P1 | Idem, perfil `gpu` | ≤ **15 s/min** (fator ≤ 0,25) com `VISUAL_FPS=1`, whisper `turbo` | idem |
| RNF-03 | P0 | Latência de busca (warm, top_k=10, biblioteca ≤ 20 h de vídeo) | p95 ≤ **1000 ms** (`cpu`), ≤ **500 ms** (`gpu`) | `scripts/bench_search.py --n 200` |
| RNF-04 | P1 | VRAM de pico do worker durante a indexação | ≤ **6 GB** (`gpu`), ≤ **4,5 GB** (`gpu-small`) | `torch.cuda.max_memory_allocated` + `nvidia-smi` amostrado a 1 Hz |
| RNF-05 | P0 | RAM de pico do worker (`cpu`) | ≤ **8 GB** | `psutil` amostrado |
| RNF-06 | P0 | Armazenamento derivado (sem o MP4 original) | ≤ **150 MB por hora de vídeo** a 1 fps (estimativa: 3.600 frames × 3 KB de embedding 768-d float32 ≈ 11 MB + HNSW + thumbnails ~20 KB × 3.600 ≈ 72 MB) | `scripts/bench_index.py` grava `storage_mb_per_hour` |
| RNF-07 | P0 | Disponibilidade da API durante a indexação | `GET /health` p95 < **100 ms** com o worker a 100% | teste de carga leve (`bench_search.py --health`) |
| RNF-08 | P1 | Gemini Free: nunca exceder os limites configurados (`GEMINI_RPM`, `GEMINI_RPD`); token bucket no Redis; em 429 → backoff 2 s/4 s/8 s (máx. 3) e depois fallback Ollama | 0 erros 429 propagados ao usuário | contador `vlm_usage` + teste com cliente mock |
| RNF-09 | P0 | Privacidade: por padrão **nenhum dado sai da máquina**. Gemini só com `GEMINI_API_KEY` **e** `cloud_vlm_allowed=true` no vídeo. No free tier do Gemini, "Used to improve our products: **Yes**" **[V]**, o que a UI DEVE avisar | Teste: com a flag falsa, o cliente Gemini nunca é chamado |
| RNF-10 | P0 | Idempotência/retomada: cada estágio grava `stages_done`; reexecutar um estágio não duplica linhas nem embeddings (IDs determinísticos + `upsert`) | Teste de retry |
| RNF-11 | P0 | Reprodutibilidade: `uv.lock` versionado; modelos do HF fixados por `revision` (commit hash) em `config/models.yaml`; `docker compose up` sobe tudo | CI + fase 0 |
| RNF-12 | P0 | Qualidade de código: `ruff check` e `ruff format --check` sem erros; cobertura ≥ **70%** em `src/ctrlf` (excluindo `ui/`) | CI |
| RNF-13 | P0 | Limites de entrada: duração ≤ `MAX_VIDEO_MINUTES` (60), arquivo ≤ `MAX_UPLOAD_MB` (2048), resolução de download do YouTube ≤ 720p | Testes |
| RNF-14 | P0 | Logs estruturados JSON (stdout) com `job_id`, `video_id`, `stage`, `elapsed_ms` | inspeção + teste do formatter |
| RNF-15 | P1 | Latência de `/identify`: p95 ≤ **1,5 s** sem VLM; ≤ **20 s** com Ollama em GPU; ≤ **60 s** com Ollama em CPU (timeout rígido de 60 s → retorna só o zero-shot com `warnings`) | `scripts/bench_identify.py` |
| RNF-16 | P1 | Licenças: CI roda `pip-licenses` e falha se surgir dependência com licença fora da allowlist (MIT, BSD, Apache-2.0, ISC, PSF, MPL-2.0, LGPL, CC0; **AGPL/GPL proibidas** no ambiente do serviço) | job `licenses` no CI |
| RNF-17 | P0 | CI sem GPU e sem internet de vídeo: a suíte padrão roda com `CTRLF_FAKE_MODELS=1` em < **5 min** | GitHub Actions |

---

## 5. Arquitetura Técnica & Contratos

### 5.1 Restrição de hardware (explícita)

- **Toda inferência, indexação, busca, API, UI, fila e MLflow rodam na máquina local do usuário** (Docker Compose). O Gemini, opcional, é o único serviço externo (free tier).
- **A NVIDIA DGX é usada somente para treino/fine-tuning e exportação** (v2, opcional). O fluxo é: treino na DGX → export `.onnx`/`.safetensors` → copiar para `models/` local → registrar no MLflow local. **Nenhum container, API ou worker roda na DGX.** O CI e o runtime nunca dependem da DGX.
- A API roda **sempre em CPU** (modelos de consulta: texto do SigLIP 2, e5-small, RF-DETR-N sob demanda). **Somente o worker** (e o Ollama, se presente) usa GPU. Isso evita contenção de VRAM entre API e worker.

### 5.2 Diagrama ponta a ponta

```mermaid
flowchart LR
  subgraph Client["Navegador (localhost:8000/ui)"]
    UI["UI estática<br/>player HTML5 + busca + timeline"]
  end

  subgraph API["Container api (FastAPI, CPU)"]
    R1["POST /videos/upload<br/>POST /videos/youtube"]
    R2["GET /jobs/{id}<br/>GET /jobs/{id}/events (SSE)"]
    R3["POST /search"]
    R4["POST /similar"]
    R5["POST /identify"]
    QM["Modelos de consulta (CPU):<br/>SigLIP2 texto/visão, e5-small, RF-DETR-N"]
    FUS["Fusão RRF + NMS temporal"]
  end

  subgraph Queue["Container redis"]
    Q1[("fila RQ: index")]
    Q2[("fila RQ: chapters")]
    PS[("pub/sub job:{id}<br/>rate-limit Gemini")]
  end

  subgraph Worker["Container worker (CPU ou GPU)"]
    S0["download (yt-dlp + deno)<br/>ou validação do upload"]
    S1["probe (ffprobe)"]
    S2["cenas (PySceneDetect)"]
    S3["amostragem de frames (OpenCV)<br/>+ thumbnails"]
    S4["embed visual (SigLIP 2<br/>PyTorch ou ONNX Runtime)"]
    S5["ASR (faster-whisper)<br/>ou legendas YouTube"]
    S6["índice de fala (FTS5 + e5)"]
    S7["detecção RF-DETR-N + ByteTrack [v1]"]
    S8["capítulos + resumo LLM [v1]"]
  end

  subgraph Stores["Armazenamento local (volume ./data)"]
    FS[("data/videos, data/thumbs")]
    SQL[("SQLite WAL<br/>metadados + FTS5")]
    CH[("ChromaDB server<br/>visual_frames / scenes / speech_segments")]
    ML[("MLflow<br/>benchmarks/evals")]
  end

  subgraph VLM["VLM / LLM"]
    OL["Ollama local<br/>qwen3-vl:2b/4b"]
    GE["Gemini API Free<br/>(opt-in por vídeo)"]
  end

  UI -->|upload/URL| R1 --> SQL
  R1 -->|enqueue| Q1
  Q1 --> S0 --> S1 --> S2 --> S3 --> S4 --> S5 --> S6 --> S7 --> S8
  S0 & S3 --> FS
  S1 & S2 & S3 & S5 & S6 & S7 & S8 --> SQL
  S4 & S6 --> CH
  S8 --> OL
  S8 -.opt-in.-> GE
  Worker -->|progress| PS --> R2 --> UI
  UI -->|query| R3 --> QM --> CH
  R3 --> SQL
  R3 --> FUS --> UI
  UI --> R4 --> CH
  UI -->|clique x,y,t| R5 --> QM
  R5 --> OL
  R5 -.opt-in.-> GE
  Worker -.bench.-> ML
```

### 5.3 Stack final e trade-offs (ADRs resumidos)

| ID | Decisão | Escolha | Alternativa considerada | Por quê |
|---|---|---|---|---|
| D-01 | Fila | **RQ + Redis** | Celery 5.x | Um único worker pesado, single-machine; RQ tem menos peças. Nenhum dos dois roda nativo no Windows: o RQ exige `fork()` **[V]** e o Celery declara "Windows is no longer supported" **[V]**. Os dois rodam em container Linux, então isso não pesa. O progresso fica no nosso SQLite + pub/sub, independente da lib, o que permite trocar para Celery sem mudar contratos |
| D-02 | Banco vetorial | **ChromaDB em modo servidor** (container), cliente `HttpClient`, espaço `cosine` via `configuration={"hnsw": {"space": "cosine"}}` **[V]** | Qdrant; pgvector | Exigência da stack, zero custo. O modo servidor evita acesso concorrente de dois processos (api + worker) ao mesmo diretório persistente. Qdrant tem filtros e quantização melhores, mas é desnecessário em < 1M vetores |
| D-03 | Encoder visual | **`google/siglip2-base-patch16-224`** (0,4B, Apache-2.0 **[V]**, multilíngue **[V]**), embedding 768-d **[NV: confirmar em teste via `get_image_features().shape[-1]`]** | `google/siglip-base-patch16-256-multilingual` (SigLIP 1, 0,4B **[V]**); `jinaai/jina-clip-v2` (CC BY-NC 4.0 **[V]**, descartado pela licença); `google/siglip2-so400m-patch16-384` (1B **[V]**, só v2/GPU) | SigLIP 2 é multilíngue (consultas PT-BR), tem licença permissiva e tamanho base viável em CPU. Exige `padding="max_length", max_length=64` e texto em minúsculas **[V]** |
| D-04 | Fala | **faster-whisper** (MIT **[V]**): `small` int8 (cpu), `turbo` float16/int8_float16 (gpu) **[V nomes]**; legendas manuais do YouTube na v1 | Whisper original; só legendas do YouTube | Funciona offline e para uploads. O benchmark publicado mostra 13 min de áudio em 1m42s com `small` int8 em CPU de 8 threads **[V]**. As legendas do YouTube também podem exigir PO token (cliente `web`, "Subs") **[V]** |
| D-05 | Busca textual da fala | **SQLite FTS5 (BM25)** + **`intfloat/multilingual-e5-small`** (MIT, 384-d, 12 camadas, prefixos `query: `/`passage: `, máx. 512 tokens **[V]**) | Elasticsearch/OpenSearch; Whisper+SigLIP texto | FTS5 não adiciona serviço. e5-small cobre paráfrases em PT |
| D-06 | Detector | **RF-DETR Nano** (`pip install rfdetr`; `from rfdetr import RFDETRNano`; `model.predict(img, threshold=0.4)` → objeto com `.xyxy`, `.class_id`, `.confidence` no formato `supervision.Detections` **[I: README usa com anotadores do supervision]**; 30,5M params, COCO AP50:95 48,4, 2,3 ms em T4/TensorRT FP16 **[V: README rf-detr]**; classes COCO via `rfdetr.assets.coco_classes.COCO_CLASSES`; export `model.export(format="onnx")` **[V]**) + tracker **`trackers.ByteTrackTracker`** (`pip install trackers`, Apache-2.0 **[V]**) | **Ultralytics YOLO26n** (2,4M params, COCO mAP 40,9, CPU ONNX 38,9 ms **[V]**) **apenas como baseline de benchmark isolado** (E12) | **Licença:** Ultralytics é AGPL-3.0 e obrigaria o repositório inteiro (e os pesos treinados) a ser AGPL ou exigiria licença Enterprise **[V]**. Decisão do portfólio (igual ao PRD_01): **nenhum código AGPL no caminho servido**; repo Apache-2.0. Usar **somente** RF-DETR N/S/M/L (Apache-2.0); Atto/Femto/Pico/XL/2XL (`rfdetr[plus]`) são **PML 1.0** e ficam proibidos **[V]**. Trade-off: RF-DETR-N é ~12× maior que o YOLO26n em parâmetros, então a latência em CPU será maior (**[NV]**, medir em E6/E12); aceitável porque a detecção roda sob demanda no clique e a `DETECT_FPS` no worker |
| D-07 | Cenas | **PySceneDetect** (BSD-3, v0.7.4 de 2026-12-05 **[V]**), `AdaptiveDetector` **[V]** | Diferença de histograma própria | Robusto a movimento de câmera **[V]** |
| D-08 | VLM/LLM | **Cadeia de providers**: `ollama` (padrão; `qwen3-vl:4b` em GPU, `qwen3-vl:2b` em CPU; exige Ollama ≥ 0.12.7 **[V]**) → `gemini` (opt-in; modelo padrão `gemini-3.5-flash-lite`, que aceita texto/imagem/vídeo/áudio e tem free tier **[V]**) → `none` (heurística) | `gemma3:4b` (texto+imagem, 3,4 GB **[V]**), `qwen2.5vl:3b/7b` (3,2/6,0 GB **[V]**), `llava:7b` (4,7 GB **[V]**) | Local por padrão (privacidade + free tier volátil). Saída estruturada via `format` = JSON schema na API do Ollama **[V]** |
| D-09 | UI | HTML + JS vanilla + CSS em `src/ctrlf/ui/static`, servido pelo FastAPI | Streamlit/Gradio; React | Precisa de `<video>` com seek preciso e canvas de clique; sem build |
| D-10 | Metadados | **SQLite (WAL)** em volume compartilhado | Postgres | Zero ops; volume de escrita baixo |
| D-11 | Progresso | SSE (`text/event-stream`) + polling como fallback | WebSocket | Unidirecional e simples; o navegador tem `EventSource` nativo |
| D-12 | Inferência otimizada | **ONNX Runtime** (CPU EP; CUDA EP no perfil gpu) para as torres do SigLIP 2 (export próprio via `torch.onnx.export`; ONNX pronto de SigLIP 2 no `onnx-community` **[NV]**) e RF-DETR-N (`model.export(format="onnx")` **[V]**) | TensorRT | Ganho em CPU sem acoplar ao hardware; TensorRT fica fora do escopo |
| D-13 | MLOps | **MLflow** (container, backend SQLite, artefatos em volume) | W&B | Local e gratuito |
| D-14 | Gerência de pacotes | **uv** + `pyproject.toml` + `uv.lock`; Python **3.11** | pip/poetry | Reprodutível e rápido |
| D-15 | YouTube | **yt-dlp** via API Python, `yt-dlp[default]` (inclui `yt-dlp-ejs`) + **Deno ≥ 2.3.0** na imagem do worker (runtime JS exigido para resolver desafios do YouTube **[V]**) | pytubefix etc. | Mais mantido; mesmo assim é best-effort (seção 7) |

### 5.4 Árvore de diretórios (completa)

```
video_semantic_search/
├── LICENSE                           # Apache-2.0
├── README.md
├── pyproject.toml                    # deps, ruff, pytest, coverage
├── uv.lock
├── .env.example
├── .gitignore                        # data/, models/, mlruns/, .env
├── compose.yaml                      # perfil cpu (padrão)
├── compose.gpu.yaml                  # override: worker com GPU
├── config/
│   ├── models.yaml                   # IDs + revisions dos modelos por perfil
│   └── vocab/
│       ├── coco80_ptbr.tsv           # classe_en \t rótulo_pt
│       └── objects_ptbr.txt          # ~300 objetos comuns (PT-BR) p/ zero-shot
├── docker/
│   ├── api.Dockerfile
│   ├── worker.Dockerfile             # cpu: python:3.11-slim + ffmpeg + deno
│   └── worker.gpu.Dockerfile         # base CUDA 12 + cuDNN 9
├── src/ctrlf/
│   ├── __init__.py                   # __version__
│   ├── config.py                     # Settings (pydantic-settings)
│   ├── logging.py                    # JSON logging
│   ├── errors.py                     # ErrorCode enum + AppError
│   ├── api/
│   │   ├── main.py                   # create_app(); monta /ui
│   │   ├── deps.py                   # singletons (db, chroma, models)
│   │   ├── sse.py
│   │   └── routes/
│   │       ├── health.py  videos.py  jobs.py  search.py
│   │       ├── chapters.py  similar.py  identify.py  frames.py
│   ├── schemas/
│   │   ├── common.py  videos.py  jobs.py  search.py
│   │   ├── chapters.py  similar.py  identify.py  tasks.py
│   ├── db/
│   │   ├── sqlite.py                 # conexão, PRAGMAs, migrations runner
│   │   ├── repo.py                   # VideoRepo, JobRepo, ...
│   │   └── migrations/0001_init.sql
│   ├── queue/
│   │   ├── client.py                 # enqueue_index(), enqueue_chapters()
│   │   ├── tasks.py                  # funções executadas pelo RQ
│   │   ├── progress.py               # ProgressReporter (SQLite + pub/sub)
│   │   └── worker_main.py            # entrypoint do worker
│   ├── ingest/
│   │   ├── upload.py  youtube.py  probe.py
│   ├── video/
│   │   ├── decode.py                 # OpenCV: frame em t, iteração por fps
│   │   ├── scenes.py                 # PySceneDetect wrapper
│   │   └── sampling.py               # amostragem híbrida + dedup
│   ├── asr/
│   │   ├── base.py  faster_whisper_asr.py  youtube_subs.py  vtt.py  fake.py
│   ├── embed/
│   │   ├── base.py                   # Protocols ImageEmbedder/TextEmbedder
│   │   ├── siglip_torch.py  siglip_onnx.py  e5.py  fake.py
│   ├── detect/
│   │   ├── base.py                   # Protocol Detector
│   │   ├── rfdetr_detector.py  tracking.py  fake.py   # tracking.py usa trackers.ByteTrackTracker
│   ├── index/
│   │   ├── chroma_store.py           # wrapper + nomes de coleções
│   │   └── fts.py                    # consultas BM25
│   ├── search/
│   │   ├── visual.py  speech.py  fusion.py  service.py  similar.py
│   ├── chapters/
│   │   ├── segment.py  summarize.py
│   ├── vlm/
│   │   ├── base.py  ollama.py  gemini.py  ratelimit.py  prompts.py
│   │   └── identify.py               # orquestra detect→crop→zero-shot→VLM
│   ├── pipeline/
│   │   ├── stages.py                 # Stage enum, pesos, registry
│   │   └── index_video.py            # executor idempotente
│   ├── eval/
│   │   ├── validate.py  metrics.py  golden.py  qvh.py
│   └── ui/static/
│       ├── index.html  app.js  style.css
├── scripts/
│   ├── make_fixture_video.py
│   ├── download_pexels.py
│   ├── export_onnx.py                # siglip2 (vision/text) e rfdetr-nano
│   ├── bench_index.py  bench_search.py  bench_identify.py
│   ├── eval_golden.py  eval_qvh.py  eval_identify.py  eval_chapters.py
│   └── wait_job.sh                   # polling até status terminal
├── eval/
│   ├── golden/videos.csv  golden_v1.jsonl  chapters_gt.jsonl  crops_gt.jsonl
│   └── qvh/val_subset_ids.txt
├── training/                          # OPCIONAL (v2), roda na DGX
│   ├── README.md
│   ├── siglip_lora/train.py  export.py
│   └── rfdetr_finetune/train.py      # model.train(dataset_dir=..., epochs=...) + export ONNX
├── third_party_baselines/             # AGPL isolado, NÃO importado por src/, ambiente uv separado
│   └── ultralytics/{README.md, LICENSE, bench_yolo26n.py, pyproject.toml}
├── tests/
│   ├── conftest.py                   # fixtures: app, db tmp, fake models
│   ├── fixtures/                     # sample_3scenes.mp4 (gerado), sample.vtt, transcript.json
│   ├── unit/
│   ├── integration/
│   └── e2e/
├── data/                              # gitignored (volume)
│   ├── videos/ thumbs/ crops/ sqlite/ chroma/ mlflow/
└── .github/workflows/
    ├── ci.yml
    └── nightly-models.yml            # opcional: testes `slow` com modelos tiny em CPU
```

### 5.5 Configuração (variáveis de ambiente — `src/ctrlf/config.py`)

| Variável | Padrão | Descrição |
|---|---|---|
| `CTRLF_PROFILE` | `cpu` | `cpu` \| `gpu` \| `gpu-small` (seleciona os blocos de `config/models.yaml`) |
| `CTRLF_FAKE_MODELS` | `0` | `1` = embedders/ASR/detector fake determinísticos (CI) |
| `DATA_DIR` | `/data` | Raiz dos volumes |
| `SQLITE_PATH` | `/data/sqlite/ctrlf.db` | |
| `REDIS_URL` | `redis://redis:6379/0` | |
| `CHROMA_HOST` / `CHROMA_PORT` | `chroma` / `8000` | |
| `MLFLOW_TRACKING_URI` | `http://mlflow:5000` | |
| `VISUAL_FPS` | `0.5` (cpu) / `1.0` (gpu) | Amostragem uniforme |
| `FRAME_DEDUP_COS` | `0.95` | |
| `DETECT_FPS` | `2` (cpu) / `5` (gpu) | v1 |
| `ASR_ENGINE` | `faster_whisper` | `faster_whisper` \| `none` |
| `WHISPER_MODEL` / `WHISPER_COMPUTE` | `small`/`int8` (cpu); `turbo`/`int8_float16` (gpu) | |
| `ENABLE_YOUTUBE_INGEST` | `false` | Ver seção 7 (ToS) |
| `YTDLP_COOKIES_FILE` | vazio | **Desencorajado** (seção 7) |
| `MAX_VIDEO_MINUTES` / `MAX_UPLOAD_MB` | `60` / `2048` | |
| `VLM_PROVIDER_CHAIN` | `ollama,none` | Ex.: `ollama,gemini,none` |
| `OLLAMA_BASE_URL` | `http://host.docker.internal:11434` | Ollama nativo no host |
| `OLLAMA_VLM_MODEL` | `qwen3-vl:2b` (cpu) / `qwen3-vl:4b` (gpu) | |
| `GEMINI_API_KEY` | vazio | Sem chave → provider desativado |
| `GEMINI_MODEL` | `gemini-3.5-flash-lite` | Configurável, **não** hardcoded |
| `GEMINI_RPM` / `GEMINI_RPD` | `5` / `150` | Fatia deste app na cota do projeto (`gemini-3.5-flash-lite` = 15 RPM / 250K TPM / 500 RPD [V-AI Studio: painel de rate limits do projeto do autor, 2026-12-13]); ver orçamento na seção 5.14 |
| `GEMINI_FALLBACK_MODEL` | `gemini-3.1-flash-lite` | Mesma cota (15/500); usado se o modelo padrão for descontinuado |
| `RRF_K` | `60` | |
| `FUSION_BUCKET_S` | `10` | |
| `FUSION_W_VISUAL` / `FUSION_W_SPEECH_SEM` / `FUSION_W_SPEECH_BM25` | `1.0` / `1.0` / `0.7` | Recalibrar no golden set (v1) |
| `TEMPORAL_NMS_S` | `15` | |

`config/models.yaml` (contrato; os hashes de revision são preenchidos na Fase 0):
```yaml
cpu:
  visual: {hf_id: google/siglip2-base-patch16-224, revision: "<sha>", runtime: torch, device: cpu}
  text_speech: {hf_id: intfloat/multilingual-e5-small, revision: "<sha>"}
  asr: {name: small, compute_type: int8}
  detector: {model: rfdetr-nano, weights: models/onnx/rfdetr_nano.onnx, runtime: onnx}
  vlm_local: qwen3-vl:2b
gpu:
  visual: {hf_id: google/siglip2-base-patch16-224, revision: "<sha>", runtime: torch, device: cuda, dtype: float16}
  text_speech: {hf_id: intfloat/multilingual-e5-small, revision: "<sha>"}
  asr: {name: turbo, compute_type: int8_float16}
  detector: {model: rfdetr-nano, runtime: torch}
  vlm_local: qwen3-vl:4b
gpu-small:
  inherits: gpu
  asr: {name: small, compute_type: int8_float16}
  vlm_local: qwen3-vl:2b
```

### 5.6 Schemas Pydantic (contrato — Pydantic v2)

```python
# src/ctrlf/schemas/common.py
from __future__ import annotations
from datetime import datetime
from enum import StrEnum
from typing import Literal
from pydantic import BaseModel, ConfigDict, Field, HttpUrl

class StrictModel(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=False)

class ErrorCode(StrEnum):
    UNSUPPORTED_MEDIA = "UNSUPPORTED_MEDIA"
    FILE_TOO_LARGE = "FILE_TOO_LARGE"
    DURATION_EXCEEDED = "DURATION_EXCEEDED"
    YOUTUBE_DISABLED = "YOUTUBE_DISABLED"
    YOUTUBE_PLAYLIST_NOT_ALLOWED = "YOUTUBE_PLAYLIST_NOT_ALLOWED"
    YOUTUBE_BOT_CHECK = "YOUTUBE_BOT_CHECK"          # "Sign in to confirm..." / 403 / PO token
    YOUTUBE_UNAVAILABLE = "YOUTUBE_UNAVAILABLE"      # privado, removido, geo-block
    YOUTUBE_JS_RUNTIME_MISSING = "YOUTUBE_JS_RUNTIME_MISSING"
    VIDEO_NOT_FOUND = "VIDEO_NOT_FOUND"
    VIDEO_NOT_READY = "VIDEO_NOT_READY"
    JOB_NOT_FOUND = "JOB_NOT_FOUND"
    STAGE_FAILED = "STAGE_FAILED"
    VLM_UNAVAILABLE = "VLM_UNAVAILABLE"
    VLM_RATE_LIMITED = "VLM_RATE_LIMITED"
    CLOUD_NOT_ALLOWED = "CLOUD_NOT_ALLOWED"

class ErrorBody(StrictModel):
    code: ErrorCode
    message: str
    hint: str | None = None          # ex.: "Envie o arquivo .mp4 via upload."

class ErrorResponse(StrictModel):
    error: ErrorBody

class Modality(StrEnum):
    VISUAL = "visual"
    SPEECH_SEM = "speech_sem"
    SPEECH_BM25 = "speech_bm25"
```

```python
# src/ctrlf/schemas/videos.py
class VideoSource(StrEnum):
    UPLOAD = "upload"; YOUTUBE = "youtube"; PEXELS = "pexels"; DATASET = "dataset"

class VideoStatus(StrEnum):
    PENDING = "pending"; INDEXING = "indexing"; READY = "ready"; FAILED = "failed"

class YouTubeIngestRequest(StrictModel):
    url: HttpUrl
    use_youtube_captions: bool = True
    cloud_vlm_allowed: bool = False
    title: str | None = Field(default=None, max_length=200)

class UploadOptions(StrictModel):            # enviado como campo form "options" (JSON)
    cloud_vlm_allowed: bool = False
    license: Literal["own", "pexels", "cc-by", "cc-by-sa", "unknown"] = "unknown"
    title: str | None = Field(default=None, max_length=200)

class IngestResponse(StrictModel):
    video_id: str
    job_id: str | None                      # None quando deduplicated=True e já indexado
    deduplicated: bool = False
    status_url: str                         # "/jobs/{job_id}"
    events_url: str                         # "/jobs/{job_id}/events"

class VideoOut(StrictModel):
    id: str
    source: VideoSource
    source_ref: str | None
    title: str | None
    license: str
    duration_s: float | None
    fps: float | None
    width: int | None
    height: int | None
    has_audio: bool | None
    status: VideoStatus
    cloud_vlm_allowed: bool
    n_scenes: int = 0
    n_frames: int = 0
    n_segments: int = 0
    created_at: datetime
    stream_url: str                         # "/videos/{id}/stream"
```

```python
# src/ctrlf/schemas/jobs.py
class JobStatus(StrEnum):
    QUEUED = "queued"; RUNNING = "running"; SUCCEEDED = "succeeded"
    FAILED = "failed"; CANCELLED = "cancelled"

class Stage(StrEnum):
    DOWNLOAD = "download"; PROBE = "probe"; SCENES = "scenes"; FRAMES = "frames"
    VISUAL_EMBED = "visual_embed"; TRANSCRIBE = "transcribe"; SPEECH_INDEX = "speech_index"
    DETECT_TRACK = "detect_track"; CHAPTERS = "chapters"; FINALIZE = "finalize"

# Pesos para o progresso global (somam 1.0). Estágios desativados têm o peso
# redistribuído proporcionalmente entre os ativos.
STAGE_WEIGHTS: dict[Stage, float] = {
    Stage.DOWNLOAD: 0.10, Stage.PROBE: 0.02, Stage.SCENES: 0.10, Stage.FRAMES: 0.08,
    Stage.VISUAL_EMBED: 0.25, Stage.TRANSCRIBE: 0.25, Stage.SPEECH_INDEX: 0.05,
    Stage.DETECT_TRACK: 0.10, Stage.CHAPTERS: 0.04, Stage.FINALIZE: 0.01,
}

class JobError(StrictModel):
    code: ErrorCode
    message: str
    stage: Stage | None = None

class JobProgress(StrictModel):
    job_id: str
    video_id: str
    kind: Literal["index_video", "chapters", "reindex"]
    status: JobStatus
    stage: Stage | None
    progress: float = Field(ge=0.0, le=1.0)          # global
    stage_progress: float = Field(ge=0.0, le=1.0)
    message: str | None = None                       # ex.: "frames 120/256"
    stages_done: list[Stage] = []
    eta_seconds: float | None = None
    error: JobError | None = None
    created_at: datetime
    started_at: datetime | None = None
    finished_at: datetime | None = None
```

```python
# src/ctrlf/schemas/search.py
class SearchMode(StrEnum):
    VISUAL = "visual"; SPEECH = "speech"; HYBRID = "hybrid"

class FusionWeights(StrictModel):
    visual: float = Field(default=1.0, ge=0.0, le=5.0)
    speech_sem: float = Field(default=1.0, ge=0.0, le=5.0)
    speech_bm25: float = Field(default=0.7, ge=0.0, le=5.0)

class SearchRequest(StrictModel):
    query: str = Field(min_length=1, max_length=300)
    mode: SearchMode = SearchMode.HYBRID
    top_k: int = Field(default=10, ge=1, le=50)
    video_ids: list[str] | None = None
    object_classes: list[str] | None = None          # v1: filtra hits cuja janela contém track da classe
    weights: FusionWeights | None = None             # None => valores do Settings
    debug: bool = False

class SearchHit(StrictModel):
    rank: int = Field(ge=1)
    video_id: str
    video_title: str | None
    t_start: float = Field(ge=0)
    t_end: float = Field(ge=0)
    t_best: float = Field(ge=0)                      # timestamp para seek
    score: float                                     # score RRF fundido
    modalities: list[Modality]
    thumbnail_url: str | None                        # "/frames/{frame_id}.jpg"
    transcript_snippet: str | None = Field(default=None, max_length=300)
    debug: dict[str, float | int] | None = None      # ranks/scores por modalidade

class SearchResponse(StrictModel):
    query: str
    mode: SearchMode
    hits: list[SearchHit]
    latency_ms: float
    degraded: list[str] = []                         # ex.: ["speech_sem: chroma timeout"]
```

```python
# src/ctrlf/schemas/chapters.py / similar.py
class Chapter(StrictModel):
    idx: int = Field(ge=0)
    t_start: float
    t_end: float
    title: str = Field(max_length=60)
    summary: str = Field(max_length=300)
    keywords: list[str] = Field(default_factory=list, max_length=8)
    source: Literal["llm:ollama", "llm:gemini", "heuristic"]

class ChaptersResponse(StrictModel):
    video_id: str
    chapters: list[Chapter]

class SimilarRequest(StrictModel):
    video_id: str
    t: float = Field(ge=0)
    top_k: int = Field(default=10, ge=1, le=50)
    exclude_same_video: bool = False

class SimilarHit(StrictModel):
    video_id: str
    scene_idx: int
    t_start: float
    t_end: float
    t_best: float
    similarity: float = Field(ge=-1.0, le=1.0)
    thumbnail_url: str

class SimilarResponse(StrictModel):
    query_scene: SimilarHit
    hits: list[SimilarHit]
```

```python
# src/ctrlf/schemas/identify.py
class BBox(StrictModel):                 # coordenadas normalizadas [0,1]
    x1: float = Field(ge=0, le=1); y1: float = Field(ge=0, le=1)
    x2: float = Field(ge=0, le=1); y2: float = Field(ge=0, le=1)

class IdentifyRequest(StrictModel):
    video_id: str
    t: float = Field(ge=0)
    x: float = Field(ge=0, le=1)
    y: float = Field(ge=0, le=1)
    provider: Literal["auto", "ollama", "gemini", "none"] = "auto"
    top_k: int = Field(default=5, ge=1, le=10)

class Candidate(StrictModel):
    label_pt: str
    label_en: str
    prob: float = Field(ge=0, le=1)      # softmax dos logits SigLIP no vocabulário

class VLMVerdict(StrictModel):
    provider: Literal["ollama", "gemini"]
    model: str
    label_pt: str
    picked_from_candidates: bool
    self_confidence: float = Field(ge=0, le=1)  # autodeclarada => NÃO calibrada
    rationale: str = Field(max_length=200)

class SearchLink(StrictModel):
    engine: Literal["google", "bing", "duckduckgo"]
    url: str

class IdentifyResponse(StrictModel):
    id: str
    box: BBox
    box_source: Literal["detector", "fallback_window"]  # sem caixa: janela 25% centrada no clique
    detector_class: str | None
    detector_conf: float | None
    candidates: list[Candidate]
    vlm: VLMVerdict | None
    final_label_pt: str
    confidence: float = Field(ge=0, le=1)
    confidence_level: Literal["alta", "media", "baixa"]
    calibrated: bool                     # True só após calibração no eval (seção 6.5)
    search_links: list[SearchLink]
    crop_url: str
    warnings: list[str] = []
    latency_ms: float
```

```python
# src/ctrlf/schemas/tasks.py  (payload das tasks RQ — serializado como JSON)
class IndexOptions(StrictModel):
    profile: Literal["cpu", "gpu", "gpu-small"]
    visual_fps: float = Field(gt=0, le=5)
    asr_engine: Literal["faster_whisper", "none"]
    use_youtube_captions: bool
    detect_track: bool                    # P1
    chapters: bool                        # P1

class IndexVideoTask(StrictModel):
    task: Literal["index_video"] = "index_video"
    schema_version: Literal[1] = 1
    job_id: str
    video_id: str
    source: VideoSource
    source_ref: str                       # caminho local ou URL
    options: IndexOptions
    resume: bool = False                  # True em retry: pula stages_done

class ChaptersTask(StrictModel):
    task: Literal["chapters"] = "chapters"
    schema_version: Literal[1] = 1
    job_id: str
    video_id: str
    provider_chain: list[Literal["ollama", "gemini", "none"]]
```

**IDs:** `video_id` = `vid_` + 12 hex (uuid4); `job_id` = `job_` + 12 hex; `frame_id` = `{video_id}_f{t_ms:09d}` (determinístico → upsert idempotente); `scene_id` = `{video_id}_s{idx:04d}`; `seg_id` = `{video_id}_w{idx:05d}`.

### 5.7 Endpoints FastAPI

| Método & rota | Prioridade | Request | Resposta | Códigos |
|---|---|---|---|---|
| `GET /health` | P0 | — | `{"status":"ok","version":"0.1.0","profile":"cpu","deps":{"sqlite":"ok","redis":"ok","chroma":"ok"},"fake_models":false}` | 200; 503 com `status:"degraded"` se alguma dependência falhar |
| `POST /videos/upload` | P0 | multipart: `file`, `options` (JSON `UploadOptions`) | `IngestResponse` | 202; 200 (dedup); 413 `FILE_TOO_LARGE`; 415 `UNSUPPORTED_MEDIA` |
| `POST /videos/youtube` | P0 | `YouTubeIngestRequest` | `IngestResponse` | 202; 403 `YOUTUBE_DISABLED`; 422 `YOUTUBE_PLAYLIST_NOT_ALLOWED` |
| `GET /videos` | P0 | `?status=ready` | `list[VideoOut]` | 200 |
| `GET /videos/{id}` | P0 | — | `VideoOut` | 200; 404 |
| `GET /videos/{id}/stream` | P0 | header `Range` | bytes `video/mp4` | 200; **206**; 404 |
| `DELETE /videos/{id}` | P0 | — | `{"deleted": true}` | 200; 404 |
| `GET /jobs/{id}` | P0 | — | `JobProgress` | 200; 404 |
| `GET /jobs/{id}/events` | P0 | — | SSE (formato abaixo) | 200 |
| `POST /jobs/{id}:retry` | P1 | — | `JobProgress` | 202; 409 se o job não estiver `failed` |
| `POST /jobs/{id}:cancel` | P1 | — | `JobProgress` | 202 |
| `POST /search` | P0 | `SearchRequest` | `SearchResponse` | 200; 422 |
| `GET /frames/{frame_id}.jpg` | P0 | — | `image/jpeg` | 200; 404 |
| `GET /videos/{id}/scenes` | P0 | — | `[{"idx":0,"t_start":0.0,"t_end":4.0,"thumbnail_url":"..."}]` | 200 |
| `GET /videos/{id}/transcript` | P0 | — | `[{"t_start":..,"t_end":..,"text":..,"source":"asr"}]` | 200 |
| `GET /videos/{id}/chapters` | P1 | — | `ChaptersResponse` | 200; 409 `VIDEO_NOT_READY` |
| `POST /videos/{id}/chapters:regenerate` | P1 | `{"provider_chain":["ollama","none"]}` | `{"job_id": "..."}` | 202 |
| `POST /similar` | P1 | `SimilarRequest` | `SimilarResponse` | 200; 404 |
| `POST /identify` | P1 | `IdentifyRequest` | `IdentifyResponse` | 200; 403 `CLOUD_NOT_ALLOWED` (provider=gemini sem opt-in) |
| `GET /videos/{id}/tracks` | P1 | `?cls=car` | `[{"track_id":3,"cls":"car","t_start":..,"t_end":..,"best_frame_t":..}]` | 200 |
| `GET /metrics` | P1 | — | texto Prometheus (`prometheus-client`) | 200 |
| `GET /ui` | P0 | — | `index.html` estático | 200 |

**SSE (`/jobs/{id}/events`), contrato exato:**
```
event: progress
data: {"job_id":"job_ab12cd34ef56","status":"running","stage":"visual_embed","progress":0.47,"stage_progress":0.60,"message":"frames 154/256"}

: heartbeat            <- comentário a cada 15 s

event: done
data: {"job_id":"job_ab12cd34ef56","status":"succeeded","progress":1.0}
```
- Ao conectar, o servidor DEVE emitir de imediato o estado atual (lido do SQLite) e depois assinar o canal Redis `job:{job_id}`. Encerra após `done` (status terminal). O polling `GET /jobs/{id}` é sempre equivalente.
- O worker publica no máximo **2 eventos/s** por job (throttle) e sempre publica nas transições de estágio.

**Erros:** todos os 4xx/5xx retornam `ErrorResponse`.

### 5.8 Coleções ChromaDB

| Coleção | Dimensão | Métrica | ID | Metadados (todos escalares) | Escrita | Uso |
|---|---|---|---|---|---|---|
| `visual_frames__siglip2-b16-224` | 768 **[NV: assert em teste]** | `cosine` | `frame_id` | `video_id:str, t_sec:float, scene_idx:int, source:"uniform"\|"scene_key", model_rev:str` | worker (upsert) | busca texto→frame |
| `scenes__siglip2-b16-224` | 768 | `cosine` | `scene_id` | `video_id:str, scene_idx:int, t_start:float, t_end:float, t_best:float, keyframe_id:str` | worker | cenas semelhantes; embedding = média L2-normalizada dos frames da cena |
| `speech_segments__me5-small` | 384 **[V]** | `cosine` | `seg_id` | `video_id:str, t_start:float, t_end:float, lang:str, source:"asr"\|"yt_manual"\|"yt_auto"` | worker | busca semântica da fala; documento = texto da janela |

Regras:
- Criar com `client.get_or_create_collection(name, configuration={"hnsw": {"space": "cosine"}}, embedding_function=None)`. **Os embeddings sempre são calculados por nós** e passados em `embeddings=`.
- O nome da coleção inclui o slug do modelo. Trocar de modelo = **nova coleção + reindexação** (nunca misturar espaços vetoriais). O slug é derivado em `index/collections.py` e validado em teste contra as regras de nome do Chroma.
- Todos os vetores são L2-normalizados antes de gravar.
- Filtro por vídeo: `where={"video_id": {"$in": video_ids}}`.
- Remoção de vídeo: `collection.delete(where={"video_id": video_id})` nas 3 coleções.

### 5.9 Tabelas SQLite (DDL — `src/ctrlf/db/migrations/0001_init.sql`)

```sql
PRAGMA journal_mode = WAL;
PRAGMA foreign_keys = ON;

CREATE TABLE IF NOT EXISTS schema_migrations (
  version INTEGER PRIMARY KEY,
  applied_at TEXT NOT NULL DEFAULT (strftime('%Y-%m-%dT%H:%M:%fZ','now'))
);

CREATE TABLE IF NOT EXISTS videos (
  id               TEXT PRIMARY KEY,
  source           TEXT NOT NULL CHECK (source IN ('upload','youtube','pexels','dataset')),
  source_ref       TEXT,
  youtube_id       TEXT UNIQUE,
  sha256           TEXT UNIQUE,
  title            TEXT,
  license          TEXT NOT NULL DEFAULT 'unknown',
  duration_s       REAL,
  fps              REAL,
  width            INTEGER,
  height           INTEGER,
  has_audio        INTEGER,
  file_path        TEXT,
  cloud_vlm_allowed INTEGER NOT NULL DEFAULT 0,
  status           TEXT NOT NULL DEFAULT 'pending'
                   CHECK (status IN ('pending','indexing','ready','failed')),
  index_version    INTEGER NOT NULL DEFAULT 1,
  created_at       TEXT NOT NULL DEFAULT (strftime('%Y-%m-%dT%H:%M:%fZ','now')),
  updated_at       TEXT NOT NULL DEFAULT (strftime('%Y-%m-%dT%H:%M:%fZ','now'))
);

CREATE TABLE IF NOT EXISTS jobs (
  id            TEXT PRIMARY KEY,
  video_id      TEXT NOT NULL REFERENCES videos(id) ON DELETE CASCADE,
  kind          TEXT NOT NULL CHECK (kind IN ('index_video','chapters','reindex')),
  status        TEXT NOT NULL CHECK (status IN ('queued','running','succeeded','failed','cancelled')),
  stage         TEXT,
  progress      REAL NOT NULL DEFAULT 0 CHECK (progress BETWEEN 0 AND 1),
  stage_progress REAL NOT NULL DEFAULT 0 CHECK (stage_progress BETWEEN 0 AND 1),
  message       TEXT,
  stages_done   TEXT NOT NULL DEFAULT '[]',   -- JSON array de Stage
  error_code    TEXT,
  error_message TEXT,
  attempts      INTEGER NOT NULL DEFAULT 0,
  rq_job_id     TEXT,
  payload_json  TEXT NOT NULL,                -- IndexVideoTask/ChaptersTask
  metrics_json  TEXT,                         -- {"stage_seconds": {...}, "peak_vram_mb": ...}
  created_at    TEXT NOT NULL DEFAULT (strftime('%Y-%m-%dT%H:%M:%fZ','now')),
  started_at    TEXT,
  finished_at   TEXT
);
CREATE INDEX IF NOT EXISTS idx_jobs_video ON jobs(video_id);

CREATE TABLE IF NOT EXISTS scenes (
  video_id    TEXT NOT NULL REFERENCES videos(id) ON DELETE CASCADE,
  idx         INTEGER NOT NULL,
  t_start     REAL NOT NULL,
  t_end       REAL NOT NULL,
  keyframe_id TEXT,
  PRIMARY KEY (video_id, idx),
  CHECK (t_end > t_start)
);

CREATE TABLE IF NOT EXISTS frames (
  id         TEXT PRIMARY KEY,                -- {video_id}_f{t_ms:09d}
  video_id   TEXT NOT NULL REFERENCES videos(id) ON DELETE CASCADE,
  t_sec      REAL NOT NULL,
  scene_idx  INTEGER,
  source     TEXT NOT NULL CHECK (source IN ('uniform','scene_key')),
  thumb_path TEXT NOT NULL,
  embedded   INTEGER NOT NULL DEFAULT 0
);
CREATE INDEX IF NOT EXISTS idx_frames_video_t ON frames(video_id, t_sec);

CREATE TABLE IF NOT EXISTS transcript_segments (
  id          INTEGER PRIMARY KEY AUTOINCREMENT,
  video_id    TEXT NOT NULL REFERENCES videos(id) ON DELETE CASCADE,
  t_start     REAL NOT NULL,
  t_end       REAL NOT NULL,
  text        TEXT NOT NULL,
  lang        TEXT,
  source      TEXT NOT NULL CHECK (source IN ('asr','yt_manual','yt_auto')),
  avg_logprob REAL
);
CREATE INDEX IF NOT EXISTS idx_seg_video_t ON transcript_segments(video_id, t_start);

CREATE VIRTUAL TABLE IF NOT EXISTS transcript_fts USING fts5(
  text, content='transcript_segments', content_rowid='id',
  tokenize = 'unicode61 remove_diacritics 2'
);
CREATE TRIGGER IF NOT EXISTS seg_ai AFTER INSERT ON transcript_segments BEGIN
  INSERT INTO transcript_fts(rowid, text) VALUES (new.id, new.text);
END;
CREATE TRIGGER IF NOT EXISTS seg_ad AFTER DELETE ON transcript_segments BEGIN
  INSERT INTO transcript_fts(transcript_fts, rowid, text) VALUES ('delete', old.id, old.text);
END;
CREATE TRIGGER IF NOT EXISTS seg_au AFTER UPDATE ON transcript_segments BEGIN
  INSERT INTO transcript_fts(transcript_fts, rowid, text) VALUES ('delete', old.id, old.text);
  INSERT INTO transcript_fts(rowid, text) VALUES (new.id, new.text);
END;

CREATE TABLE IF NOT EXISTS speech_windows (       -- janelas ~30 s indexadas no Chroma
  id        TEXT PRIMARY KEY,                     -- seg_id
  video_id  TEXT NOT NULL REFERENCES videos(id) ON DELETE CASCADE,
  t_start   REAL NOT NULL,
  t_end     REAL NOT NULL,
  text      TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS detections (           -- v1
  id        INTEGER PRIMARY KEY AUTOINCREMENT,
  video_id  TEXT NOT NULL REFERENCES videos(id) ON DELETE CASCADE,
  t_sec     REAL NOT NULL,
  track_id  INTEGER,
  cls       TEXT NOT NULL,
  conf      REAL NOT NULL,
  x1 REAL NOT NULL, y1 REAL NOT NULL, x2 REAL NOT NULL, y2 REAL NOT NULL  -- normalizados
);
CREATE INDEX IF NOT EXISTS idx_det_video_t ON detections(video_id, t_sec);

CREATE TABLE IF NOT EXISTS tracks (               -- v1
  video_id     TEXT NOT NULL REFERENCES videos(id) ON DELETE CASCADE,
  track_id     INTEGER NOT NULL,
  cls          TEXT NOT NULL,
  t_start      REAL NOT NULL,
  t_end        REAL NOT NULL,
  n_obs        INTEGER NOT NULL,
  best_conf    REAL NOT NULL,
  best_frame_t REAL NOT NULL,
  PRIMARY KEY (video_id, track_id)
);
CREATE INDEX IF NOT EXISTS idx_tracks_cls ON tracks(cls);

CREATE TABLE IF NOT EXISTS chapters (             -- v1
  video_id      TEXT NOT NULL REFERENCES videos(id) ON DELETE CASCADE,
  idx           INTEGER NOT NULL,
  t_start       REAL NOT NULL,
  t_end         REAL NOT NULL,
  title         TEXT NOT NULL,
  summary       TEXT NOT NULL,
  keywords_json TEXT NOT NULL DEFAULT '[]',
  source        TEXT NOT NULL CHECK (source IN ('llm:ollama','llm:gemini','heuristic')),
  PRIMARY KEY (video_id, idx)
);

CREATE TABLE IF NOT EXISTS identifications (      -- v1 (auditoria + dataset de calibração)
  id          TEXT PRIMARY KEY,
  video_id    TEXT NOT NULL REFERENCES videos(id) ON DELETE CASCADE,
  t_sec       REAL NOT NULL,
  x REAL NOT NULL, y REAL NOT NULL,
  result_json TEXT NOT NULL,
  provider    TEXT,
  latency_ms  REAL,
  user_feedback TEXT CHECK (user_feedback IN ('correct','wrong') OR user_feedback IS NULL),
  created_at  TEXT NOT NULL DEFAULT (strftime('%Y-%m-%dT%H:%M:%fZ','now'))
);

CREATE TABLE IF NOT EXISTS vlm_usage (
  day      TEXT NOT NULL,          -- data no fuso America/Los_Angeles (reset do RPD do Gemini [V])
  provider TEXT NOT NULL,
  model    TEXT NOT NULL,
  requests INTEGER NOT NULL DEFAULT 0,
  errors_429 INTEGER NOT NULL DEFAULT 0,
  PRIMARY KEY (day, provider, model)
);

INSERT OR IGNORE INTO schema_migrations(version) VALUES (1);
```

### 5.10 Fila (RQ) e pipeline de indexação

- **Filas:** `index` (tasks `index_video`) e `chapters` (tasks `chapters`). **1 worker**, que escuta `index,chapters` nessa ordem (`rq worker index chapters --with-scheduler`), com concorrência 1. Isso serializa o uso de GPU.
- **Enfileiramento:** `queue.enqueue("ctrlf.queue.tasks.run_index_video", payload_json, job_id=rq_id, job_timeout="2h", result_ttl=86400, failure_ttl=7*86400)`, onde `payload_json = IndexVideoTask.model_dump_json()`. Retentativas **automáticas** só no estágio `download` (`Retry(max=2, interval=[30, 120])`, só para erros de rede). Os demais usam retry manual (RF-26).
- **Executor (`pipeline/index_video.py`):** itera `Stage` na ordem; pula os que estão em `stages_done` quando `resume=True`; cada estágio é uma função `run(ctx) -> None` que chama `ctx.progress(stage_progress, message)`; ao terminar, faz append em `stages_done` e grava `stage_seconds`. Exceção → `status=failed`, `error_code` mapeado, `stage` preservado.
- **Gestão de memória (gpu):** os modelos são carregados por estágio e descarregados ao final (`del model; gc.collect(); torch.cuda.empty_cache()`), de modo que o pico de VRAM seja o máximo entre estágios, não a soma.
- **Detalhes por estágio:**

| Estágio | Implementação | Saída |
|---|---|---|
| download | upload: mover de `data/incoming/` para `data/videos/{video_id}.mp4`. YouTube: `yt_dlp.YoutubeDL(opts).extract_info(url, download=True)` com `noplaylist=True`, `format="bv*[height<=720][ext=mp4]+ba[ext=m4a]/b[height<=720][ext=mp4]/b[height<=720]"`, `merge_output_format="mp4"`, `match_filter` de duração, `writesubtitles` + `writeautomaticsub` com `subtitleslangs=["pt.*","en.*"]` e `subtitlesformat="vtt"`. Hook de progresso do yt-dlp → `stage_progress` | arquivo + VTT opcional |
| probe | `ffprobe -v error -print_format json -show_streams -show_format` | `videos.duration_s/fps/width/height/has_audio` |
| scenes | `scenedetect.detect(path, AdaptiveDetector())`; sem cortes → 1 cena = vídeo inteiro | `scenes` |
| frames | `sampling.select_timestamps(scenes, duration, visual_fps)` = união(meio de cada cena, `k/visual_fps`), ordenada; decode via `cv2.VideoCapture` + `CAP_PROP_POS_MSEC`; thumbnail JPEG de 320 px de largura, qualidade 80 | `frames`, `data/thumbs/{video_id}/` |
| visual_embed | lotes de 32 (cpu: 8); L2-norm; dedup: descarta o frame `uniform` cujo cosseno com o anterior mantido > 0,95 (keyframes de cena nunca são descartados); upsert no Chroma; calcula a média por cena → coleção `scenes__*` | embeddings |
| transcribe | legenda manual YouTube (se RF-19) **ou** `WhisperModel(name, device, compute_type).transcribe(path, vad_filter=True, beam_size=5)`; idioma autodetectado; sem áudio → estágio pulado com `message="no audio"` | `transcript_segments` |
| speech_index | agrupa segmentos em janelas de ≤ 30 s com sobreposição de 1 segmento; embeda com e5 (`"passage: " + text`) | `speech_windows` + Chroma |
| detect_track (v1) | `dets = detector.predict(frame, threshold=DETECT_CONF)` (RF-DETR-N) → `dets = tracker.update(dets)` (`ByteTrackTracker`, 1 instância por vídeo, `reset()` no início) em frames a `DETECT_FPS`; passar `timestamp=t` se a amostragem for irregular; ignorar linhas com `tracker_id == -1`/ausente; agrega `tracks` **[V: docs trackers]** | `detections`, `tracks` |
| chapters (v1) | seção 5.12 | `chapters` |
| finalize | `videos.status='ready'`; publica `done` | — |

### 5.11 Busca híbrida e fusão (fórmula)

**Recuperação por modalidade** (para query `q`; `V` = conjunto de vídeos filtrado):
1. **Visual:** `e_q = SigLIP2_text(lower(q), padding="max_length", max_length=64)`, L2-normalizado → Chroma `visual_frames__*`, `n_results = 200` → lista ordenada `L_vis` de `(video_id, t_sec, sim)`.
2. **Fala semântica:** `e5("query: " + q)` → Chroma `speech_segments__*`, `n_results = 50` → `L_sem` de `(video_id, t_start, t_end, sim)`.
3. **Fala BM25:** a query é tokenizada e cada termo vira `"termo"` unido por `OR` (escape de aspas). Executa `SELECT id, video_id, t_start, t_end, bm25(transcript_fts) AS s FROM transcript_fts JOIN transcript_segments ... ORDER BY s LIMIT 50` (no FTS5, menor = melhor) → `L_bm25`.

**Unidade de fusão = bucket temporal** `b = (video_id, ⌊t / W⌋)`, com `W = FUSION_BUCKET_S = 10 s`. Um item com intervalo `[t_s, t_e]` é mapeado ao bucket de `t_s` (fala) ou de `t_sec` (frame). Dentro de cada lista, o **rank do bucket** é o rank do seu **melhor** item (primeira ocorrência). Os buckets da lista são re-rankeados densamente (1, 2, 3...).

**RRF ponderado** (Cormack et al., 2009; `k = 60`, referência clássica **[NV nesta sessão]**):

$$\text{score}(b) = \sum_{m \in M} \frac{w_m}{k + \text{rank}_m(b)}, \quad M = \{\text{vis}, \text{sem}, \text{bm25}\}$$

Termos com `rank_m(b)` indefinido (bucket ausente da lista `m`) contribuem 0. Modo `visual` ⇒ `M = {vis}`; modo `speech` ⇒ `M = {sem, bm25}`.

**Pós-processamento:**
- `t_best(b)`: timestamp do frame de maior similaridade visual no bucket. Se o bucket não tem hit visual, usa o `t_start` do melhor segmento de fala.
- `t_start/t_end`: limites da cena (`scenes`) que contém `t_best`, interseccionados com `[t_best − 15 s, t_best + 15 s]`.
- **NMS temporal:** em ordem decrescente de score, descartar buckets do mesmo vídeo com `|t_best − t_best'| < TEMPORAL_NMS_S (15 s)`.
- `object_classes` (v1): mantém apenas os hits cuja janela intersecta um `track` de alguma das classes.
- Retorna `top_k`. Com `debug=true`, `SearchHit.debug = {"rank_vis":..,"rank_sem":..,"rank_bm25":..,"sim_vis":..}`.
- **Degradação:** se uma modalidade falhar (timeout de 2 s por modalidade), a fusão segue com as demais e o nome da modalidade vai para `degraded`.

**Teste de referência (unitário obrigatório):** com `k=60`, pesos `1/1/0.7` e `L_vis=[A,B]`, `L_sem=[B]`, `L_bm25=[C,B]`, o resultado esperado é `score(B) = 1/62 + 1/61 + 0.7/62 ≈ 0.04381`, `score(A) = 1/61 ≈ 0.01639`, `score(C) = 0.7/61 ≈ 0.01148`, e a ordem final é `[B, A, C]`.

### 5.12 Capítulos (v1)

1. **Fronteiras candidatas:** os cortes entre cenas `i` e `i+1`.
2. **Score de fronteira:**
   `s_i = 0.5·(1 − cos(E_scene_i, E_scene_{i+1})) + 0.3·(1 − cos(T_before, T_after)) + 0.2·min(gap_fala_i / 3 s, 1)`, onde `T_before/T_after` são embeddings e5 da fala nos 60 s antes/depois do corte (0 se não houver fala) e `gap_fala_i` é o silêncio ao redor do corte.
3. **Seleção:** número alvo `N = clamp(round(duração/120 s), 2, 15)`. Seleção gulosa pelas maiores `s_i`, respeitando capítulo mínimo de 45 s e máximo de 300 s (acima de 300 s, força a quebra no maior `s_i` interno, ou ao meio se não houver).
4. **Rotulagem por LLM:** **uma chamada por vídeo** (economiza RPD). Entrada: para cada capítulo, a transcrição truncada em 1.200 caracteres + as top-3 classes do detector. No Gemini (opt-in), também até 8 keyframes de 384 px. Saída restrita a JSON schema `{"chapters":[{"idx":int,"title":str<=60,"summary":str<=300}]}` (Ollama `format`, Gemini structured output). Validação via Pydantic. Em falha: 1 retry e depois fallback.
5. **Fallback `heuristic`:** título = top-3 termos TF-IDF da transcrição do capítulo (stopwords PT/EN) ou, sem fala, "Cena: " + top-2 classes do detector; resumo = primeiras 2 frases da transcrição.

### 5.13 Identificação de objeto (v1)

1. Decodificar o frame exato em `t` (OpenCV, `CAP_PROP_POS_MSEC`).
2. Rodar RF-DETR-N (CPU/ONNX, na API) no frame e escolher a caixa de **menor área** que contém `(x, y)`. Sem caixa → `box_source="fallback_window"`: janela quadrada de 25% do lado menor, centrada no clique.
3. Se `detector_class == "person"`: resposta `final_label_pt="pessoa"`, `confidence=detector_conf`, sem VLM e sem links de busca (RF-24).
4. Fazer o crop com 10% de margem e salvar em `data/crops/{id}.jpg`.
5. **Zero-shot SigLIP 2:** vocabulário = `coco80_ptbr.tsv` ∪ `objects_ptbr.txt`, com prompt `"uma foto de {label_pt}"`. Os embeddings de texto do vocabulário são **pré-computados e cacheados** em disco por `model_rev`. `prob = softmax(logits)` sobre o vocabulário → top-K `candidates`.
6. **Validação por VLM** (cadeia `VLM_PROVIDER_CHAIN`, respeitando `cloud_vlm_allowed` e o rate limit): prompt PT-BR com o crop + a lista top-K. O modelo deve escolher **um** candidato ou `"outro: <rótulo>"` e devolver JSON `{"label_pt":str,"picked_from_candidates":bool,"self_confidence":float,"rationale":str}`. Timeout de 60 s.
7. **Confiança final (heurística, `calibrated=false` até a seção 6.5):**
   - sem VLM: `c = p_sig(top1)`;
   - VLM concorda com o top-1: `c = 0.6·p_sig(top1) + 0.4·self_conf`;
   - VLM escolhe outro candidato `j` do top-K: `c = 0.6·p_sig(j) + 0.4·self_conf·0.8`, com `final = j`;
   - VLM responde fora da lista: `c = 0.4·self_conf·0.5`, `final = rótulo do VLM`, warning `"rótulo fora do vocabulário; confiança reduzida"`.
   - Nível: `alta` se `c ≥ 0.70`, `media` se `0.40 ≤ c < 0.70`, `baixa` caso contrário. Após calibração (v1), aplicar regressão isotônica treinada em `eval/golden/crops_gt.jsonl` e marcar `calibrated=true`.
8. **Links de busca:** `https://www.google.com/search?q=<label>`, `https://www.bing.com/search?q=<label>` e `https://duckduckgo.com/?q=<label>` (URL-encoded). Nenhuma requisição é feita pelo servidor.
9. Persistir em `identifications`. A UI oferece 👍/👎 → `user_feedback`, que alimenta a calibração.

### 5.14 Rate limiting e cadeia VLM

- **Orçamento de cota Gemini (portfólio):**

| Modelo (nome no AI Studio) | RPM | TPM | RPD | Uso no portfólio |
|---|---|---|---|---|
| Gemini 3.5 Flash Lite (`gemini-3.5-flash-lite`) | 15 | 250K | 500 | **Padrão** de texto/imagem (P2, P3, P4) |
| Gemini 3.1 Flash Lite (`gemini-3.1-flash-lite`) | 15 | 250K | 500 | Fallback de modelo (mesma cota) |
| Gemini 3.8 Flash / 3.6 Flash / 3 Flash | 5 | 250K | 20 | Só tarefas raras de maior qualidade; nunca em lote |
| Gemini 4 Hydrogen (ID da API **[NV]**: conferir no AI Studio) | 5 | 250K | 20 | Mesmo perfil do 3.8 Flash: só tarefas raras; nunca em lote |
| Gemini 2.5 Flash Lite | 10 | 250K | 20 | Não usar (RPD baixo) |
| Gemma 4 26B / 31B | 30 | 16K | 14.4K | Alternativa para volume com prompts curtos (TPM baixo) |
| Gemini 3.8 Flash TTS / 3.1 Flash TTS / 2.5 Flash TTS | 3 | 10K | 10 | Inviável para TTS diário → TTS local (Piper) |
| Gemini Embedding 1 / 2 | 100 | 30K | 1K | Não usado (embeddings locais) |
| Modelos Pro (3.1 Pro), geração de imagem (Nano Banana) | 0 | 0 | 0 | **Sem free tier** |

A cota é **por projeto Google Cloud**, compartilhada por todas as chaves e apps do mesmo projeto. Não criar projetos extras para multiplicar cota (contornar limites viola os termos da API). Orçamento diário padrão no `gemini-3.5-flash-lite` (soma ≤ 15 RPM / 500 RPD): **P2 vídeo = 5 RPM / 150 RPD**, **P3 memória = 8 RPM / 250 RPD**, **P4 whisper = sem limiter, uso esporádico (~100 RPD restantes)**; o P1 só usa Gemini como opção P2/v2, com a sobra. Em HTTP 429, todos caem para o modelo local.

- `vlm/ratelimit.py`: **token bucket no Redis** por `(provider, model)`: chave `rl:gemini:{model}:min` (capacidade `GEMINI_RPM`, refill por minuto) e contador diário `rl:gemini:{model}:day:{YYYY-MM-DD PT}` com TTL de 48 h. O limite diário é checado **antes** da chamada; esgotado → provider pulado (sem chamada) e warning `"gemini: cota diária local esgotada"`.
- 429 do Gemini → incrementa `errors_429` e faz backoff de 2/4/8 s; depois de 3 tentativas, pula para o próximo provider.
- Ollama: `POST {OLLAMA_BASE_URL}/api/chat` com `images` (base64) na mensagem, `format=<JSON schema>` e `keep_alive="2m"` **[V]**. Erro de conexão/OOM → próximo provider.
- **Política de dados:** o provider `gemini` só é elegível se `settings.gemini_api_key` estiver definido **e** `video.cloud_vlm_allowed == 1`. A UI exibe, no checkbox de opt-in: "No plano gratuito do Gemini, o conteúdo enviado pode ser usado pelo Google para melhorar produtos."

### 5.15 Docker Compose (contrato)

```yaml
# compose.yaml (perfil cpu)
services:
  redis:
    image: redis:7-alpine
    ports: ["6379:6379"]
    healthcheck: {test: ["CMD", "redis-cli", "ping"], interval: 5s, retries: 10}
  chroma:
    image: chromadb/chroma:<pin na Fase 0>
    ports: ["8001:8000"]
    volumes: ["./data/chroma:/data"]     # caminho interno: confirmar na doc da imagem fixada [NV]
  api:
    build: {context: ., dockerfile: docker/api.Dockerfile}
    env_file: .env
    ports: ["8000:8000"]
    volumes: ["./data:/data", "./config:/app/config:ro", "./models:/models"]
    depends_on: {redis: {condition: service_healthy}, chroma: {condition: service_started}}
    extra_hosts: ["host.docker.internal:host-gateway"]
    command: ["uvicorn", "ctrlf.api.main:create_app", "--factory", "--host", "0.0.0.0", "--port", "8000"]
  worker:
    build: {context: ., dockerfile: docker/worker.Dockerfile}
    env_file: .env
    volumes: ["./data:/data", "./config:/app/config:ro", "./models:/models", "hf-cache:/root/.cache/huggingface"]
    depends_on: {redis: {condition: service_healthy}, chroma: {condition: service_started}}
    extra_hosts: ["host.docker.internal:host-gateway"]
    command: ["python", "-m", "ctrlf.queue.worker_main"]
  mlflow:
    profiles: ["mlops"]
    image: ghcr.io/mlflow/mlflow:<pin>
    ports: ["5000:5000"]
    volumes: ["./data/mlflow:/mlflow"]
    command: ["mlflow", "server", "--host", "0.0.0.0", "--backend-store-uri", "sqlite:////mlflow/mlflow.db", "--artifacts-destination", "/mlflow/artifacts"]
volumes:
  hf-cache: {}
```
- `compose.gpu.yaml`: sobrescreve `worker.build.dockerfile=docker/worker.gpu.Dockerfile`, define `CTRLF_PROFILE=gpu` e `deploy.resources.reservations.devices: [{driver: nvidia, count: 1, capabilities: [gpu]}]`. No Windows, requer Docker Desktop + WSL2 + driver NVIDIA com suporte a WSL.
- **Ollama roda nativo no host** (instalador oficial), acessado via `host.docker.internal:11434`. Ele não faz parte do compose, para simplificar o acesso à GPU no Windows.
- `worker.Dockerfile` DEVE instalar `ffmpeg` e **Deno ≥ 2.3.0** (exigência do yt-dlp **[V]**) e `pip install "yt-dlp[default]"`.

---

## 6. Plano de Treino, Benchmarks e Avaliação (Evals)

### 6.1 Princípio

O MVP **não treina nada**: todos os modelos são pré-treinados e zero-shot. O esforço de ML está em **medir**: baselines, ablações e latência. Fine-tuning é P2, condicionado aos resultados (seção 6.6).

### 6.2 Métricas (definições exatas)

- **Acerto de um hit** (golden set): o hit `(video_id, t_best)` acerta a query se existe um intervalo relevante `r` com `video_id == r.video` e `r.start − 2 s ≤ t_best ≤ r.end + 2 s`.
- **Recall@K**: fração de queries com ≥ 1 acerto entre os K primeiros (K ∈ {1, 5, 10}).
- **MRR@10**: média de `1/rank` do primeiro acerto (0 se não houver acerto no top-10).
- **R1@IoU=θ** (moment retrieval, QVHighlights): fração de queries em que a **janela top-1** prevista tem IoU temporal ≥ θ com alguma janela GT, θ ∈ {0.5, 0.7}. Janela prevista: scores SigLIP por clipe de 2 s (frame central), suavizados com média móvel de 3; threshold = `mean + 0.5·std`; a janela é o trecho contíguo acima do threshold que contém o argmax.
- **WER** (ASR): `jiwer.wer` (biblioteca, licença **[NV]**) sobre 5 min de transcrição manual PT-BR, normalizada (minúsculas, sem pontuação).
- **Fronteiras de capítulos:** F1 com tolerância de ±5 s contra `eval/golden/chapters_gt.jsonl` (5 vídeos anotados pelo usuário).
- **Identificação:** acurácia top-1 e top-5 sobre `eval/golden/crops_gt.jsonl` (100 cliques anotados: `video_key, t, x, y, label_pt`); **ECE** com 10 bins sobre `confidence`.
- **Performance:** `index_rt_factor = tempo_indexação / duração`, FPS por estágio (`frames processados / s`), p50/p95 de `/search` e `/identify`, pico de VRAM/RAM, `storage_mb_per_hour`.

### 6.3 Baselines e ablações (experimentos obrigatórios)

| Exp | Comparação | Dataset | Métricas | Fase |
|---|---|---|---|---|
| E1 | **BM25 só** vs **e5 só** vs **BM25+e5 (RRF)** (fala) | golden `speech` | R@1/5/10, MRR | 1 |
| E2 | **Visual SigLIP 2 só** vs **fala só** vs **híbrido RRF** | golden completo e por `type` | R@1/5/10, MRR | 1 |
| E3 | Consultas **PT vs EN** paralelas (10 pares) no visual | golden `visual` pares | ΔR@5 (gap PT) | 1 |
| E4 | `siglip2-base-patch16-224` vs `siglip-base-patch16-256-multilingual` | golden `visual` | R@5, MRR, tempo/frame | 2 |
| E5 | Amostragem **uniforme 0,5 fps** vs **1 fps** vs **só keyframes de cena** vs **híbrida** (padrão) | golden `visual` | R@5, nº frames, storage, tempo | 2 |
| E6 | **PyTorch vs ONNX Runtime** (SigLIP 2 vision/text; RF-DETR-N) em CPU (e GPU se houver) | 256 frames do golden | latência/imagem, throughput, paridade de cosseno, ΔR@5 | 2 |
| E7 | whisper `small` int8 vs `turbo` (gpu) vs legendas manuais YouTube (se houver) | 5 min PT-BR | WER, tempo | 2 |
| E8 | Pesos RRF: grid `w_vis ∈ {0.5,1,1.5}`, `w_sem ∈ {0.5,1,1.5}`, `w_bm25 ∈ {0.3,0.7,1}` | golden (split 50/50 por query, tune/teste) | MRR no split de teste | 2 |
| E9 | Identificação: zero-shot só vs zero-shot + VLM (`qwen3-vl:2b`, `qwen3-vl:4b`, Gemini opt-in) | crops_gt (100) | top-1, ECE, latência | 2 |
| E10 | Moment retrieval zero-shot SigLIP 2 (janela por threshold) | QVHighlights `val`, 100 queries | R1@0.5, R1@0.7 | 2 (exploratório) |
| E11 | Tracking ByteTrack sobre RF-DETR-N a 2 vs 5 fps | 2 seqs MOT17 train | nº de IDs por GT track (fragmentação), FPS; MOTA/IDF1 via TrackEval **[NV]** opcional | 2 (opcional) |
| E12 | **RF-DETR-N vs YOLO26n** (baseline AGPL isolado, rodado de `third_party_baselines/ultralytics/` em ambiente separado) | 256 frames do golden + 2 seqs MOT17 | latência CPU ONNX p50/p95, nº de detecções concordantes (IoU ≥ 0,5), ΔIDs no tracking | v2 (opcional) |

### 6.4 Metas de qualidade (todas **[META]**, não são números publicados)

| Métrica | MVP (Fase 1) | v1 (Fase 2) |
|---|---|---|
| Golden híbrido R@5 | ≥ 0,60 | ≥ 0,70 |
| Golden híbrido MRR@10 | ≥ 0,45 | ≥ 0,55 |
| Híbrido vs melhor modalidade isolada (R@10, golden completo) | ≥ melhor − 0,02 | > melhor (estrito) no subset `mixed` |
| Gap PT vs EN (R@5 visual) | registrar | ≤ 0,10 (senão, ativar E3b: traduzir PT→EN com LLM local e comparar) |
| ONNX vs PyTorch: cosseno médio / mínimo | — | ≥ 0,999 / ≥ 0,995; ΔR@5 ≤ 0,01 |
| ONNX speedup em CPU (SigLIP vision) | — | ≥ 1,3× |
| WER whisper `small` int8 (PT-BR próprio) | ≤ 0,20 | — |
| Capítulos F1@±5 s | — | ≥ 0,50 |
| Identify top-1 (zero-shot + VLM) | — | ≥ 0,70; ECE ≤ 0,15 após calibração |
| QVHighlights R1@0.5 (zero-shot) | — | só registrar (sem limiar; não comparar com SOTA supervisionado) |

### 6.5 Calibração da confiança (v1)

1. Rodar `scripts/eval_identify.py` sobre `crops_gt.jsonl` para coletar `(confidence_heurística, acerto)`.
2. Ajustar `sklearn.isotonic.IsotonicRegression(out_of_bounds="clip")`, salvar em `models/calibration/identify_isotonic.pkl` e registrar o ECE antes/depois no MLflow.
3. Com o arquivo presente, `/identify` aplica a calibração e retorna `calibrated=true`. Com menos de 100 amostras, **não** calibrar (`calibrated=false` e aviso no README).

### 6.6 Fine-tuning opcional (P2, somente na DGX)

- **Gatilho:** só se E3 mostrar gap PT vs EN > 0,10 **ou** se o golden visual R@5 < 0,60 após E5/E8.
- **SigLIP 2 LoRA:** pares (frame, legenda PT) gerados pelo próprio usuário (≥ 2.000 pares de vídeos próprios/Pexels, legendados com VLM local + revisão amostral de 10%). Hiperparâmetros e script em `training/siglip_lora/`. Export: merge LoRA → `torch.onnx.export` das torres vision/text → copiar para `models/siglip2-ft/` → **nova coleção Chroma** (`visual_frames__siglip2-ft-v1`) + reindex. **Aceite:** golden R@5 ≥ baseline + 0,05 no split de teste, sem regressão > 0,02 nas queries EN.
- **RF-DETR fine-tune:** só para um domínio específico do usuário (classes fora do COCO); `training/rfdetr_finetune/` com `RFDETRNano().train(dataset_dir=..., epochs=..., batch_size=...)` (dataset COCO `_annotations.coco.json` ou YOLO `data.yaml`, auto-detectado **[V]**) e export `model.export(format="onnx")`. Pesos resultantes seguem Apache-2.0 (tamanhos N/S/M/L).

### 6.7 MLflow (o que logar)

| Experimento | Params | Métricas | Artefatos |
|---|---|---|---|
| `indexing-bench` | profile, modelos+revisions, visual_fps, detect_fps, runtime (torch/onnx), device, duração do vídeo | `index_rt_factor`, `stage_seconds.*`, `fps.visual_embed`, `fps.detect`, `peak_vram_mb`, `peak_ram_mb`, `storage_mb_per_hour` | `metrics_json` do job |
| `search-eval` | modo, pesos RRF, W, k, modelo visual, sampling | R@1/5/10, MRR, por `type`/`lang` | `per_query.csv`, `failures.md` (top-20 erros com thumbnails) |
| `search-latency` | n_vectors, profile | p50/p95/p99 por modalidade e total | histograma PNG |
| `onnx-parity` | modelo, opset, EP | cos_mean, cos_min, speedup, ΔR@5 | — |
| `identify-eval` | provider chain, modelo VLM | top1, top5, ECE, latência p95 | reliability diagram PNG, `.pkl` de calibração |
| `chapters-eval` | provider | F1@5s, nº de capítulos | JSON gerado |
| `qvh-eval` | modelo, smoothing, threshold | R1@0.5, R1@0.7 | per_query.csv |

### 6.8 O que roda no CI (sem GPU, sem YouTube)

- `ruff check`, `ruff format --check`, `pytest -m "not slow and not gpu and not network"` com `CTRLF_FAKE_MODELS=1` e cobertura ≥ 70%.
- **Fakes determinísticos** (`embed/fake.py`):
  - `FakeImageEmbedder`: vetor de 768-d em que as dimensões 0–2 recebem a cor média RGB normalizada do frame, o resto é zero e o vetor é L2-normalizado.
  - `FakeTextEmbedder`: mapeia palavras de cor (`vermelho/red`, `azul/blue`, `verde/green`) para a mesma direção RGB, de modo que "vermelho" retorna o frame da cena vermelha.
  - `FakeASR`: lê `tests/fixtures/transcript.json`.
  - `FakeDetector`: caixa fixa no centro, classe `cup`.
  - `FakeVLM`: resposta JSON fixa.
- **Fixture:** `scripts/make_fixture_video.py` gera `sample_3scenes.mp4` (12 s, 10 fps, 320×240): 0–4 s fundo vermelho + círculo branco; 4–8 s azul + quadrado; 8–12 s verde + triângulo; sem áudio. É gerada no CI (não versionada).
- **Smoke e2e de compose** (job separado): `docker compose -f compose.yaml -f compose.ci.yaml up -d --build` com `CTRLF_FAKE_MODELS=1`, upload da fixture, espera do job e busca por "vermelho".
- **Eval no CI:** apenas o `eval/metrics.py` é testado (com rankings sintéticos). O eval real roda **localmente** e é registrado no MLflow. Os resultados resumidos (`eval/results/latest.json`) são versionados e o README os exibe.
- `nightly-models.yml` (opcional, `workflow_dispatch` + cron): roda testes `slow` com `siglip2-base-patch16-224` e whisper `tiny` em CPU, com cache do HF (`actions/cache`) e asserts de forma/dimensão. Não bloqueia PRs.

---

## 7. Riscos Técnicos, Armadilhas & Mitigações

| # | Risco | Prob. | Impacto | Mitigação |
|---|---|---|---|---|
| R-01 | **ToS do YouTube:** os termos (PT) proíbem "acessar, reproduzir, fazer download..." de conteúdo "exceto: (a) se autorizado de forma expressa pelo Serviço" ou com permissão prévia por escrito, e proíbem acesso por "qualquer meio automatizado (como robôs, botnets ou scrapers)" **[V]** | Alta | Legal/ético | Ingestão de YouTube **desligada por padrão** (`ENABLE_YOUTUBE_INGEST=false`); aviso na UI; uso pessoal e educacional, com vídeos próprios ou com permissão do titular; **demos e evals usam só upload/Pexels/vídeos próprios**; sem lote nem playlists; o README explica a responsabilidade do usuário |
| R-02 | **yt-dlp quebra / anti-bot:** clientes exigem **PO Token** (GVS/Player/Subs); sem ele: "HTTP Error 403" e possível bloqueio de conta/IP **[V]**; yt-dlp exige **runtime JS externo** (Deno ≥ 2.3.0 recomendado) e `yt-dlp-ejs` em versão casada **[V]** | Alta | Feature P0 (flag) indisponível | Deno na imagem; `yt-dlp[default]`; o CI checa diariamente (cron) se há versão nova do yt-dlp e abre aviso; mapeamento de erros para `YOUTUBE_BOT_CHECK` / `YOUTUBE_JS_RUNTIME_MISSING` com `hint` "baixe o arquivo e use upload"; **nenhum teste do CI depende do YouTube**; plugins de PO token **não** fazem parte do escopo |
| R-03 | **Cookies de conta no yt-dlp** podem expor ou comprometer a conta (risco de bloqueio **[NV]**: o guia de PO token só documenta bloqueio por falta de token) | Média | Conta do usuário | `YTDLP_COOKIES_FILE` vazio por padrão; README recomenda conta descartável se usar; nunca logar o caminho/conteúdo dos cookies |
| R-04 | **Gemini Free volátil e compartilhado:** limites atuais [V-AI Studio: painel de rate limits do projeto do autor, 2026-12-13]: `gemini-3.5-flash-lite`/`gemini-3.1-flash-lite` = 15 RPM / 500 RPD; `gemini-3.8-flash`/`3.6-flash`/`3-flash` = 5 RPM / 20 RPD. A cota é do projeto e é dividida com P3/P4; os limites podem mudar sem aviso | Alta | Capítulos/identify pela nuvem degradam | Fatia `GEMINI_RPM=5`, `GEMINI_RPD=150`; nunca usar modelos de 20 RPD em lote; modelo configurável; **1 chamada por vídeo** para capítulos; Ollama é o padrão; o fallback heurístico garante a funcionalidade sem LLM |
| R-05 | **Privacidade no free tier do Gemini:** "Used to improve our products: Yes" **[V]** | Certa | Vazamento de conteúdo privado | Opt-in **por vídeo**; padrão local; teste automatizado garante que não há chamada sem opt-in |
| R-06 | **VRAM** ao rodar SigLIP + Whisper + RF-DETR + VLM juntos (GPU de 6–8 GB) | Média | OOM, job falha | Estágios sequenciais com unload explícito; worker com concorrência 1; API sempre em CPU; perfil `gpu-small` (whisper `small`, `qwen3-vl:2b`); VLM em OOM → próximo provider; RNF-04 medido no `bench_index.py` |
| R-07 | **Tamanho do índice** cresce com fps alto | Baixa | Disco | Dedup por cosseno; `VISUAL_FPS` por perfil; RNF-06 monitorado; Chroma por coleção/modelo |
| R-08 | **Alucinação / confiança mal calibrada do VLM** (autodeclarada) | Alta | Usuário confia em rótulo errado | O VLM só **escolhe entre Top-K** do zero-shot; peso de 40% no score; penalidade para rótulo fora da lista; `calibrated=false` explícito até a calibração isotônica; feedback 👍/👎 |
| R-09 | **Queries PT-BR vs modelos treinados majoritariamente em EN** | Média | Recall visual menor em PT | SigLIP 2 multilíngue **[V]**; e5 multilíngue (100 idiomas **[V]**); experimento E3 mede o gap; E3b (tradução PT→EN local) como fallback; LoRA na DGX (P2) |
| R-10 | **Contaminação de licença:** Ultralytics é AGPL-3.0 (exigiria abrir o projeto inteiro, inclusive pesos) **[V]**; RF-DETR Atto/Femto/Pico/XL/2XL são PML 1.0 **[V]** | Média | Repo deixaria de ser Apache-2.0 | Detector servido = RF-DETR N/S/M/L (Apache-2.0); YOLO só em `third_party_baselines/` com ambiente separado; `test_no_agpl_in_src.py` + job `licenses` (`pip-licenses`) bloqueiam AGPL/GPL/PML no lock principal; `rfdetr[plus]` proibido |
| R-11 | **Licenças não comerciais de datasets** (QVHighlights CC BY-NC-SA 4.0, MOT17 CC BY-NC-SA 3.0, Charades NC) **[V]** | Certa | Uso indevido | Só para eval pessoal; nada redistribuído; seção de licenças no README |
| R-12 | **Concorrência no SQLite** (api + worker) | Baixa | `database is locked` | WAL + `busy_timeout=5000` + transações curtas; só o worker escreve dados pesados |
| R-13 | **Seek impreciso do OpenCV** (`CAP_PROP_POS_MSEC` em vídeos VFR/GOP longo) | Média | Timestamp/frame errado em `/identify` | Normalizar vídeos na ingestão: `ffmpeg -c:v libx264 -g 30 -r <fps CFR>` se `ffprobe` indicar VFR; teste com fixture de seek |
| R-14 | **Granularidade de bucket (10 s)** perde momentos curtos | Média | Recall@1 menor | `t_best` é preciso (frame); E8 testa W ∈ {5, 10, 20} |
| R-15 | **Drift de versões** (transformers v5.x, chromadb, yt-dlp) | Média | Build quebra | `uv.lock`; revisions do HF fixadas; Dependabot semanal; testes de contrato |
| R-16 | **Áudio ausente ou em outro idioma** | Média | Fala vazia | Estágio `transcribe` tolerante (pula); detecção de idioma do Whisper gravada em `lang`; busca híbrida degrada para visual |

---

## 8. Roadmap por Fases & Critérios de Aceite

Estimativa total: **165–225 h** (≈ 8–11 semanas a 20 h/semana). Nível: **avançado** (pleno-sênior em ML engineering).

> **Regra de ouro (SDD):** uma fase só termina quando **todos** os critérios de aceite passam. O agente executa os comandos exatamente como escritos e anexa a saída ao PR da fase.

### Fase 0: Setup & Dados (20–30 h)

**Checklist técnico**
- [ ] 0.1 No repo `video_semantic_search` (já criado, com `docs/PRD.md`), adicionar `LICENSE` (Apache-2.0), `.gitignore` (`data/`, `models/`, `.env`, `mlruns/`), `pyproject.toml` (Python 3.11; ruff com `line-length=100` e regras `E,F,I,UP,B,SIM`; pytest com markers `slow`, `gpu`, `network`; coverage `fail_under=70`).
- [ ] 0.2 `uv` + dependências base: `fastapi`, `uvicorn[standard]`, `pydantic>=2`, `pydantic-settings`, `rq`, `redis`, `chromadb` (cliente), `opencv-python-headless`, `scenedetect`, `faster-whisper`, `transformers`, `torch`, `sentence-transformers` ou `transformers` puro para e5, `onnxruntime`, `rfdetr` (sem o extra `[plus]`), `trackers`, `supervision`, `yt-dlp[default]`, `httpx`, `mlflow`, `prometheus-client`, `scikit-learn`, `jiwer`, `pip-licenses`; dev: `ruff`, `pytest`, `pytest-cov`, `pytest-asyncio`. Gerar `uv.lock`.
- [ ] 0.3 `src/ctrlf/config.py` (Settings da seção 5.5) + `config/models.yaml`, com revisions do HF preenchidas por `scripts/pin_models.py` (usa `huggingface_hub.HfApi().model_info(id).sha`).
- [ ] 0.4 Migrations SQLite (seção 5.9) + runner idempotente.
- [ ] 0.5 Esqueleto FastAPI com `/health` e `/ui` (placeholder) + `create_app()` factory.
- [ ] 0.6 Dockerfiles (api, worker cpu com ffmpeg + Deno) + `compose.yaml` + `.env.example`.
- [ ] 0.7 `scripts/make_fixture_video.py` (seção 6.8).
- [ ] 0.8 `scripts/download_pexels.py`: lê `eval/golden/videos.csv` e baixa por ID via API (header `Authorization: <PEXELS_API_KEY>`) para `data/raw/`, respeitando 200 req/h; calcula o sha256 e confere com o manifesto.
- [ ] 0.9 Golden set v0: escolher 12–15 vídeos Pexels + 3–5 vídeos próprios; preencher `videos.csv`; escrever ≥ 60 queries em `golden_v1.jsonl` (composição da seção 3.3); implementar `ctrlf.eval.validate`.
- [ ] 0.10 Ollama instalado no host; `ollama pull qwen3-vl:2b` (e `qwen3-vl:4b` se houver GPU).
- [ ] 0.11 Esqueleto do CI (`ci.yml` com lint + pytest).

**Critérios de aceite (todos obrigatórios)**
```bash
# A0.1 ambiente e lint
uv sync --all-extras && uv run ruff check . && uv run ruff format --check .
# esperado: exit code 0

# A0.2 testes de configuração e migrations
uv run pytest tests/unit/test_config.py tests/unit/test_migrations.py -q
# esperado: "N passed" e 0 failed; test_migrations verifica as 12 tabelas (schema_migrations, videos, jobs, scenes, frames, transcript_segments, speech_windows, detections, tracks, chapters, identifications, vlm_usage) + transcript_fts

# A0.2b política de licença do detector
uv run pytest tests/unit/test_no_agpl_in_src.py -q && ! grep -q '^name = "ultralytics"' uv.lock && ! grep -rq 'import ultralytics\|from ultralytics' src/
# esperado: passed e exit code 0 (nenhum Ultralytics no ambiente do serviço)

# A0.3 fixture
uv run python scripts/make_fixture_video.py --out tests/fixtures/sample_3scenes.mp4
ffprobe -v error -show_entries format=duration -of csv=p=0 tests/fixtures/sample_3scenes.mp4
# esperado: valor entre 11.9 e 12.1

# A0.4 stack sobe
docker compose up -d --build && sleep 20 && curl -s localhost:8000/health
# esperado (JSON): {"status":"ok","version":"0.1.0","profile":"cpu","deps":{"sqlite":"ok","redis":"ok","chroma":"ok"},"fake_models":false}

# A0.5 golden set válido
uv run python -m ctrlf.eval.validate eval/golden/golden_v1.jsonl --videos eval/golden/videos.csv
# esperado: "OK: >=60 queries, >=15 videos, 0 erros"

# A0.6 dados baixados
uv run python scripts/download_pexels.py --manifest eval/golden/videos.csv --out data/raw --verify
# esperado: "verified N/N sha256 OK"

# A0.7 Ollama acessível
curl -s localhost:11434/api/tags | python -c "import sys,json; print([m['name'] for m in json.load(sys.stdin)['models']])"
# esperado: lista contendo "qwen3-vl:2b"
```

### Fase 1: MVP Funcional (60–80 h)

**Checklist técnico**
- [ ] 1.1 `ingest/upload.py` (stream para `data/incoming/`, sha256, dedup, ffprobe) + `POST /videos/upload`.
- [ ] 1.2 `ingest/youtube.py` (seção 5.10, opções exatas; mapeamento de erros; flag) + `POST /videos/youtube`. Testes com `yt_dlp.YoutubeDL` mockado (sucesso, playlist, bot-check, duração excedida).
- [ ] 1.3 `queue/` (client, tasks, progress com throttle de 2 eventos/s, worker_main) + `pipeline/` executor idempotente com `stages_done`.
- [ ] 1.4 `video/scenes.py`, `video/sampling.py`, `video/decode.py` (+ normalização VFR → CFR, R-13).
- [ ] 1.5 `embed/siglip_torch.py` (lowercase, `padding="max_length"`, `max_length=64`; batch; L2-norm), `embed/e5.py` (prefixos), `embed/fake.py`.
- [ ] 1.6 `asr/faster_whisper_asr.py` (VAD), `asr/fake.py`.
- [ ] 1.7 `index/chroma_store.py` (3 coleções; a de scenes é gravada já no MVP, mas só é usada na v1) + `index/fts.py`.
- [ ] 1.8 `search/` (visual, speech, fusion RRF com o teste de referência da seção 5.11, NMS, service) + `POST /search`.
- [ ] 1.9 `GET /jobs/{id}`, SSE `/jobs/{id}/events`, `GET /videos*`, `/stream` com Range, `/frames`, `DELETE`.
- [ ] 1.10 UI estática: biblioteca, upload com barra de progresso via `EventSource`, URL do YouTube (oculta se a flag estiver off), player, busca com seletor de modo, resultados clicáveis (seek em `t_best`).
- [ ] 1.11 `scripts/eval_golden.py` (E1, E2, E3) e `scripts/bench_index.py`, `scripts/bench_search.py`, com logging no MLflow (`docker compose --profile mlops up -d mlflow`).
- [ ] 1.12 Indexar toda a biblioteca do golden set (~60–90 min de vídeo) no perfil `cpu`.

**Critérios de aceite**
```bash
# A1.1 unit + integração com fakes
CTRLF_FAKE_MODELS=1 uv run pytest tests/unit tests/integration -q -m "not slow and not gpu and not network"
# esperado: 0 failed; inclui test_fusion_reference (ordem [B, A, C], score(B)≈0.04381 ±1e-5)

# A1.2 e2e com fakes no compose
CTRLF_FAKE_MODELS=1 docker compose up -d --build
VID_JOB=$(curl -s -F "file=@tests/fixtures/sample_3scenes.mp4" -F 'options={"license":"own"}' localhost:8000/videos/upload)
echo "$VID_JOB"            # esperado: HTTP 202 com {"video_id":"vid_...","job_id":"job_...","deduplicated":false,...}
JOB=$(echo "$VID_JOB" | python -c "import sys,json;print(json.load(sys.stdin)['job_id'])")
bash scripts/wait_job.sh "$JOB" 120   # faz polling em /jobs/$JOB; exit 0 se status=succeeded em <=120 s
curl -s localhost:8000/jobs/$JOB | python -c "import sys,json;d=json.load(sys.stdin);assert d['status']=='succeeded' and d['progress']==1.0;print('OK')"
curl -s -X POST localhost:8000/search -H 'content-type: application/json' \
  -d '{"query":"vermelho","mode":"visual","top_k":3}' \
  | python -c "import sys,json;h=json.load(sys.stdin)['hits'];assert 0<=h[0]['t_best']<4.0, h;print('OK')"
# esperado: OK, OK

# A1.3 SSE
curl -sN --max-time 60 localhost:8000/jobs/$JOB/events | head -n 4
# esperado: começa com "event: progress" ou "event: done" e "data: {...\"job_id\":...}"

# A1.4 dedup e Range
curl -s -o /dev/null -w "%{http_code}\n" -F "file=@tests/fixtures/sample_3scenes.mp4" localhost:8000/videos/upload   # esperado: 200
VID=$(echo "$VID_JOB" | python -c "import sys,json;print(json.load(sys.stdin)['video_id'])")
curl -s -o /dev/null -w "%{http_code}\n" -H "Range: bytes=0-99" localhost:8000/videos/$VID/stream             # esperado: 206

# A1.5 cenas da fixture (modelos reais não são necessários)
curl -s localhost:8000/videos/$VID/scenes | python -c "import sys,json;s=json.load(sys.stdin);assert len(s)==3;assert abs(s[1]['t_start']-4.0)<=0.5 and abs(s[2]['t_start']-8.0)<=0.5;print('OK')"

# A1.6 qualidade real (local, modelos reais, perfil cpu) — metas [META]
uv run python scripts/eval_golden.py --golden eval/golden/golden_v1.jsonl --modes visual,speech,hybrid --mlflow
# esperado: tabela impressa + eval/results/latest.json com hybrid.recall@5 >= 0.60 e hybrid.mrr@10 >= 0.45,
#           e hybrid.recall@10 >= max(visual, speech).recall@10 - 0.02

# A1.7 performance — metas [META]
uv run python scripts/bench_index.py --video data/raw/<video_10min>.mp4 --profile cpu --mlflow
# esperado: index_rt_factor <= 1.0 ; peak_ram_mb <= 8192 ; storage_mb_per_hour <= 150
uv run python scripts/bench_search.py --n 200 --mlflow
# esperado: p95_ms <= 1000 (cpu) com a biblioteca do golden indexada

# A1.8 YouTube (manual, best-effort, NÃO bloqueante se o YouTube impedir; registrar o resultado)
ENABLE_YOUTUBE_INGEST=true docker compose up -d
curl -s -X POST localhost:8000/videos/youtube -H 'content-type: application/json' -d '{"url":"<URL de vídeo próprio ou com permissão>"}'
# esperado: 202, job succeeded; OU job failed com error.code em {YOUTUBE_BOT_CHECK, YOUTUBE_UNAVAILABLE} e hint preenchido
```
- **Checklist manual da UI (anexar GIF/screenshot ao PR):** upload mostra a barra de progresso avançando; a busca retorna resultados com thumbnails; clicar no resultado faz o player pular para `t_best` (±1 s).

### Fase 2: Produto Completo & Otimização (60–80 h)

**Checklist técnico**
- [ ] 2.1 RF-19: legendas manuais do YouTube (parser VTT, dedup de linhas roll-up) com precedência sobre o ASR.
- [ ] 2.2 Capítulos (seção 5.12): `chapters/segment.py`, `chapters/summarize.py`, task `chapters` e endpoints; timeline na UI (barra segmentada clicável).
- [ ] 2.3 Cenas semelhantes: `search/similar.py` + `POST /similar` + botão "cenas semelhantes" no player.
- [ ] 2.4 Identify (seção 5.13): `vlm/` (ollama, gemini, ratelimit, prompts), vocabulário PT, cache de embeddings de texto, `POST /identify`, overlay de clique na UI (pausa → clique → caixa + card com rótulo, nível de confiança e links), 👍/👎.
- [ ] 2.5 Detecção + ByteTrack (RF-25), `/videos/{id}/tracks`, filtro `object_classes`, "timeline de objetos" na UI. Demo com 2 sequências MOT17 convertidas: `ffmpeg -framerate 30 -i MOT17-02-FRCNN/img1/%06d.jpg -c:v libx264 -pix_fmt yuv420p mot17_02.mp4`.
- [ ] 2.6 Perfil GPU: `worker.gpu.Dockerfile` + `compose.gpu.yaml`; unload entre estágios; medição de VRAM.
- [ ] 2.7 ONNX: `scripts/export_onnx.py` (SigLIP 2 vision e text, opset 17, eixos dinâmicos de batch; RF-DETR-N via `model.export(format="onnx")`), `embed/siglip_onnx.py` e teste de paridade.
- [ ] 2.8 Experimentos E4–E10 (E11 opcional) no MLflow; ajuste dos pesos RRF (E8) e atualização dos defaults se o MRR no split de teste melhorar ≥ 0,02.
- [ ] 2.9 Calibração isotônica (seção 6.5) com `crops_gt.jsonl` (100 cliques anotados).
- [ ] 2.10 Retry/cancel de jobs (RF-26/27); `/metrics` Prometheus.

**Critérios de aceite**
```bash
# A2.1 testes novos com fakes
CTRLF_FAKE_MODELS=1 uv run pytest tests/unit tests/integration -q -m "not slow and not gpu and not network"
# esperado: 0 failed; inclui test_chapters_fallback_heuristic, test_identify_person_no_vlm,
#           test_gemini_never_called_without_optin, test_ratelimit_rpd_blocks, test_job_resume_skips_done_stages

# A2.2 capítulos (vídeo real >= 5 min)
curl -s localhost:8000/videos/$VID_LONG/chapters | python -c "import sys,json;c=json.load(sys.stdin)['chapters'];assert 2<=len(c)<=15;assert all(x['t_end']>x['t_start'] for x in c);assert all(c[i]['t_end']<=c[i+1]['t_start']+0.01 for i in range(len(c)-1));print('OK',len(c))"
uv run python scripts/eval_chapters.py --gt eval/golden/chapters_gt.jsonl --mlflow
# esperado: f1_at_5s >= 0.50 [META]

# A2.3 similar
curl -s -X POST localhost:8000/similar -H 'content-type: application/json' -d "{\"video_id\":\"$VID\",\"t\":2.0,\"top_k\":5}" \
 | python -c "import sys,json;d=json.load(sys.stdin);assert d['hits'][0]['video_id']==d['query_scene']['video_id'] and d['hits'][0]['scene_idx']==d['query_scene']['scene_idx'];print('OK')"

# A2.4 identify (real)
curl -s -X POST localhost:8000/identify -H 'content-type: application/json' -d "{\"video_id\":\"$VID_OBJ\",\"t\":5.0,\"x\":0.5,\"y\":0.5,\"provider\":\"ollama\"}" \
 | python -c "import sys,json;d=json.load(sys.stdin);assert d['confidence_level'] in ('alta','media','baixa');assert 0<=d['confidence']<=1;assert len(d['candidates'])>=1;print('OK',d['final_label_pt'],d['confidence'])"
uv run python scripts/eval_identify.py --gt eval/golden/crops_gt.jsonl --providers none,ollama --calibrate --mlflow
# esperado [META]: top1(ollama) >= 0.70 ; ece_after <= 0.15 ; models/calibration/identify_isotonic.pkl criado

# A2.5 ONNX paridade e speedup [META]
uv run python scripts/export_onnx.py --model siglip2 --out models/onnx/ && uv run python scripts/export_onnx.py --model rfdetr-nano --out models/onnx/
uv run pytest tests/integration/test_onnx_parity.py -q -m slow
# esperado: passed (cos_mean >= 0.999, cos_min >= 0.995)
uv run python scripts/bench_index.py --stage visual_embed --runtime torch,onnx --profile cpu --mlflow
# esperado: speedup_onnx_cpu >= 1.3

# A2.6 perfil GPU (se houver GPU) [META]
docker compose -f compose.yaml -f compose.gpu.yaml up -d --build
uv run python scripts/bench_index.py --video data/raw/<video_10min>.mp4 --profile gpu --mlflow
# esperado: index_rt_factor <= 0.25 ; peak_vram_mb <= 6144

# A2.7 qualidade v1 [META]
uv run python scripts/eval_golden.py --golden eval/golden/golden_v1.jsonl --modes visual,speech,hybrid --split test --mlflow
# esperado: hybrid.recall@5 >= 0.70 ; hybrid.mrr@10 >= 0.55 ; no subset mixed: hybrid.recall@10 > max(visual,speech).recall@10
uv run python scripts/eval_qvh.py --ids eval/qvh/val_subset_ids.txt --mlflow
# esperado: imprime R1@0.5 e R1@0.7 (sem limiar) e registra no MLflow

# A2.8 retry
CTRLF_FAKE_MODELS=1 CTRLF_FAIL_AT_STAGE=visual_embed uv run pytest tests/integration/test_retry.py -q
# esperado: passed (após o retry, stages_done preserva download/probe/scenes/frames e o job termina succeeded)
```

### Fase 3: Testes, CI, Observabilidade e README (25–35 h)

**Checklist técnico**
- [ ] 3.1 `.github/workflows/ci.yml` com jobs:
  - `lint`: `ruff check`, `ruff format --check`;
  - `test`: ubuntu-latest, Python 3.11, `uv sync`, gera a fixture, `CTRLF_FAKE_MODELS=1 pytest --cov=src/ctrlf --cov-fail-under=70 -m "not slow and not gpu and not network"`;
  - `licenses`: `pip-licenses --fail-on` (fora da allowlist RNF-16) + `pytest tests/unit/test_no_agpl_in_src.py`;
  - `docker`: build das imagens api/worker (sem push) + smoke e2e com `compose.ci.yaml` (fakes).
- [ ] 3.2 `nightly-models.yml` (opcional): testes `slow` com modelos tiny em CPU e cache do HF.
- [ ] 3.3 Testes de contrato: o schema OpenAPI gerado (`/openapi.json`) é comparado com o snapshot `tests/contract/openapi.snapshot.json`. Mudanças exigem atualizar o snapshot conscientemente.
- [ ] 3.4 Observabilidade: logs JSON (RNF-14); `/metrics` com `ctrlf_search_latency_seconds` (histogram), `ctrlf_jobs_total{status}`, `ctrlf_index_rt_factor` (gauge do último job), `ctrlf_vlm_requests_total{provider,outcome}`.
- [ ] 3.5 README: o problema, um GIF da demo, a arquitetura (Mermaid), quickstart (`docker compose up`), perfis cpu/gpu, tabela de resultados (lida de `eval/results/latest.json`: E1, E2, E3, E5, E6, E9), limitações honestas (YouTube/ToS, Gemini Free, datasets NC, por que RF-DETR e não YOLO no serviço), uma seção "DGX só para treino" e as licenças de modelos e datasets.
- [ ] 3.6 Dependabot (pip + github-actions + docker) semanal.
- [ ] 3.7 `make`-less: `scripts/dev.sh` com `up`, `down`, `test` e `eval` (funciona no Git Bash).

**Critérios de aceite**
```bash
# A3.1 CI verde no GitHub
gh run list --workflow ci.yml --limit 1 --json conclusion -q '.[0].conclusion'
# esperado: success

# A3.2 cobertura e tempo local
CTRLF_FAKE_MODELS=1 uv run pytest --cov=src/ctrlf --cov-report=term -m "not slow and not gpu and not network" -q
# esperado: TOTAL >= 70% ; duração total < 300 s

# A3.3 contrato
uv run pytest tests/contract -q
# esperado: passed

# A3.4 métricas
curl -s localhost:8000/metrics | grep -E "^ctrlf_(search_latency_seconds_bucket|jobs_total)" | head -n 3
# esperado: >= 1 linha de cada métrica

# A3.5 logs estruturados
docker compose logs worker --tail 50 | grep -c '"job_id"'
# esperado: >= 1

# A3.6 reprodutibilidade do zero (máquina limpa ou após `docker compose down -v`)
rm -rf data && docker compose up -d --build && sleep 30 && curl -s localhost:8000/health
# esperado: {"status":"ok",...}

# A3.7 README
grep -cE "^## (Quickstart|Arquitetura|Resultados|Limitações|Licenças)" README.md
# esperado: 5
```

### Resumo de esforço por fase

| Fase | Horas | Entregável principal |
|---|---|---|
| 0 | 20–30 | Repo, compose, fixture, golden set, Ollama |
| 1 | 60–80 | MVP: upload/YouTube (flag), progresso, busca híbrida, UI, eval E1–E3 |
| 2 | 60–80 | Capítulos, similar, identify, tracking, GPU, ONNX, E4–E10, calibração |
| 3 | 25–35 | CI completo, contrato, observabilidade, README com resultados |
| (P2 opcional) | 20–40 | Benchmark E12 (RF-DETR vs YOLO26n isolado), LoRA na DGX, re-ranking por VLM |

---

## 9. Referências

### 9.1 Verificadas nesta pesquisa (2026-12-13)

**Modelos e bibliotecas**
- SigLIP 2, coleção oficial (IDs e tamanhos): https://huggingface.co/collections/google/siglip2-67b5dcef38c175486e240107
- `google/siglip2-base-patch16-224` (Apache-2.0): https://huggingface.co/google/siglip2-base-patch16-224
- Documentação SigLIP2 no Transformers (multilíngue, NaFlex/FixRes, `max_length=64`, lowercase): https://huggingface.co/docs/transformers/model_doc/siglip2
- `google/siglip-base-patch16-256-multilingual`: https://huggingface.co/google/siglip-base-patch16-256-multilingual
- `jinaai/jina-clip-v2` (CC BY-NC 4.0): https://huggingface.co/jinaai/jina-clip-v2
- `intfloat/multilingual-e5-small` (MIT, 384-d): https://huggingface.co/intfloat/multilingual-e5-small
- faster-whisper (MIT, benchmarks, CUDA 12/cuDNN 9): https://github.com/SYSTRAN/faster-whisper
- PySceneDetect (BSD-3, v0.7.4): https://github.com/Breakthrough/PySceneDetect
- ByteTrack (MIT; MOT17 test 80.3 MOTA / 77.3 IDF1 / 63.1 HOTA, 29.6 FPS em V100): https://github.com/ifzhang/ByteTrack
- Roboflow `trackers` (Apache-2.0): https://github.com/roboflow/trackers
- RF-DETR (Apache-2.0 / PML 1.0 por tamanho): https://github.com/roboflow/rf-detr · docs: https://rfdetr.roboflow.com/latest/ · formatos de dataset: https://rfdetr.roboflow.com/latest/learn/train/dataset-formats/
- Roboflow `trackers`, guia de tracking (`update()` → `tracker_id`): https://trackers.roboflow.com/latest/guides/track/
- Ultralytics, licença AGPL-3.0 / Enterprise (motivo do isolamento do baseline): https://www.ultralytics.com/license
- Ultralytics, modelos (YOLO26 é o mais recente lançado): https://docs.ultralytics.com/models/
- Ultralytics YOLO26 (checkpoints, mAP, latências): https://docs.ultralytics.com/models/yolo26/
- Ultralytics Track mode (`bytetrack.yaml`, `persist=True`, `boxes.id`): https://docs.ultralytics.com/modes/track/
- ChromaDB, configuração de coleção (HNSW `space`): https://docs.trychroma.com/docs/collections/configure
- RQ (exige `fork()`; sem Windows nativo): https://python-rq.org/docs/
- Celery FAQ (Windows não suportado; v5.7.0 estável): https://docs.celeryq.dev/en/stable/faq.html
- Ollama API (`images`, `format`, `keep_alive`): https://github.com/ollama/ollama/blob/main/docs/api.md
- Ollama `qwen3-vl` (2b/4b/8b/...; requer ≥ 0.12.7): https://ollama.com/library/qwen3-vl
- Ollama `qwen2.5vl`: https://ollama.com/library/qwen2.5vl
- Ollama `gemma3`: https://ollama.com/library/gemma3
- Ollama `llava`: https://ollama.com/library/llava

**YouTube / yt-dlp**
- Termos de Serviço do YouTube: https://www.youtube.com/static?template=terms
- yt-dlp PO Token Guide: https://github.com/yt-dlp/yt-dlp/wiki/PO-Token-Guide
- yt-dlp EJS (runtime JS: Deno ≥ 2.3.0 recomendado; `yt-dlp[default]`): https://github.com/yt-dlp/yt-dlp/wiki/EJS

**Gemini**
- Preços e free tier por modelo ("Used to improve our products"): https://aistudio.google.com/docs/pricing
- Rate limits (por projeto; números por modelo no AI Studio): https://aistudio.google.com/docs/rate-limits

**Datasets e fontes**
- Pexels API (200 req/h, 20.000 req/mês): https://www.pexels.com/api/documentation/
- Pexels License: https://www.pexels.com/license/
- QVHighlights / Moment-DETR (anotações CC BY-NC-SA 4.0): https://github.com/jayleicn/moment_detr e https://github.com/jayleicn/moment_detr/blob/main/data/README.md
- Paper QVHighlights: https://arxiv.org/abs/2107.09609
- MOT17 (CC BY-NC-SA 3.0): https://motchallenge.net/data/MOT17/
- VIRAT Video Dataset: https://viratdata.org/
- DiDeMo: https://github.com/LisaAnne/LocalizingMoments
- ActivityNet Captions: https://cs.stanford.edu/people/ranjaykrishna/densevid/
- Charades-STA (espelho HF): https://huggingface.co/datasets/lmms-lab/charades_sta
- Charades (AI2; licença não comercial, via resultado de busca): https://allenai.org/data/charades

**Produtos e repos de referência**
- Twelve Labs, preços/planos: https://www.twelvelabs.io/pricing
- Google Cloud Video Intelligence, features: https://docs.cloud.google.com/video-intelligence/docs/features
- Frigate, Semantic Search: https://docs.frigate.video/configuration/semantic_search/
- clifs: https://github.com/johanmodin/clifs
- natural-language-youtube-search: https://github.com/haltakov/natural-language-youtube-search

### 9.2 Não verificado (o agente DEVE confirmar antes de depender)

| Item | Situação |
|---|---|
| ~~RPM/RPD do free tier~~ | **Resolvido** [V-AI Studio: painel de rate limits do projeto do autor, 2026-12-13]. Revalidar no AI Studio antes da Fase 2 (limites podem mudar) |
| Modalidades de entrada de `gemini-3.8-flash` / `gemini-3.6-flash` | Não informadas na página de preços |
| Dimensão do embedding do `siglip2-base-patch16-224` (esperado 768) | Assert em teste na Fase 0 |
| ONNX pronto de SigLIP 2 no `onnx-community` | Não encontrado; o plano é export próprio |
| Licença e estatísticas oficiais do MSR-VTT | Fonte oficial não localizada |
| Licença do YouCook2 | Fontes conflitantes |
| Licença do ActivityNet Captions | Não declarada na página |
| Tamanho do tar.gz de vídeos brutos do QVHighlights | Não informado |
| Free tier do Google Video Intelligence | Não informado na página de features |
| Caminho interno de persistência da imagem `chromadb/chroma` | Conferir na documentação da tag fixada |
| RRF (Cormack, Clarke & Büttcher, SIGIR 2009) com `k=60` | Referência clássica, não reaberta nesta sessão |
| Licenças de `jiwer` e TrackEval | Conferir no `pip-licenses` / repo |
| Risco de banimento de conta ao usar cookies no yt-dlp | Relatos comuns, mas não documentado no guia oficial consultado |
