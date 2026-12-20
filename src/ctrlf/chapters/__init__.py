"""Automatic chapters (PRD 5.12): scene-cut segmentation + LLM/heuristic labels.

- ``segment``: boundary scoring and greedy selection (45 s <= chapter <= 300 s).
- ``summarize``: single VLM chain call per video, Pydantic validation, 1 retry, and fallback.
- ``heuristic``: TF-IDF title (PT/EN stopwords) and first-sentences summary.
"""
