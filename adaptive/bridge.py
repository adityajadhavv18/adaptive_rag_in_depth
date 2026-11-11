"""Reuse Contextual RAG #2 and RAG Fusion #3 as-is: same chunks, Qdrant collections, retrievers, caches and scoring.

Both import their own modules by bare name, so their folders go on sys.path (Contextual's cricket/ through Fusion's
contextual.py). Our modules must not reuse any of their names:
    Contextual #2: chunks, ingest, retrieve, hyde, llm_rerank, notes, ladder, answer
    Fusion #3:     contextual, rewrite, rag_fusion, diagnose, fusion_ladder, fusion_answer
Their data paths come from their own __file__, so the HyDE, rerank and rewrite caches are read (and extended) where
they already live.
"""

import sys
from pathlib import Path

RAGS = Path(__file__).resolve().parents[2]
FUSION = RAGS / "rag_fusion_in_depth" / "fusion"
sys.path.append(str(FUSION))

import contextual  # noqa: E402, F401  (Fusion's bridge: adds contextual_rag_in_depth/cricket)
