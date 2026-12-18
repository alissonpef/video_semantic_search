"""Capítulos automáticos (PRD 5.12): segmentação por cortes de cena + rótulos por LLM/heurística.

- ``segment``: score das fronteiras e seleção gulosa (45 s ≤ capítulo ≤ 300 s).
- ``summarize``: uma chamada à cadeia VLM por vídeo, validação Pydantic, 1 retry e fallback.
- ``heuristic``: título por TF-IDF (stopwords PT/EN) e resumo pelas primeiras frases.
"""
