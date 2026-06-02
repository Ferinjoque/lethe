"""ACT-R-inspired retrieval scoring for agent memories.

Score formula:
  activation = (w_recency * recency) + (w_importance * importance) + (w_relevance * relevance)
  final_score = activation * fidelity^0.5

Components:
  recency    = (elapsed_ticks + 1)^-0.5  (Ebbinghaus power-law forgetting)
  importance = memory.importance / 10
  relevance  = cosine_similarity(memory.embedding, query_embedding)  [0 if no embedding]
  fidelity^0.5 — memories that have decayed are harder to recall
"""
from __future__ import annotations

import numpy as np

from .models import Memory

W_RECENCY = 0.40
W_IMPORTANCE = 0.30
W_RELEVANCE = 0.30

# Mood-congruent recall: memories whose emotional valence matches the agent's
# current mood are slightly more accessible (+15%). This is a well-documented
# human effect — sad people recall sad things, amplifying mood spirals.
MOOD_CONGRUENCE_BOOST = 0.15


def score_memory(
    memory: Memory,
    current_tick: int,
    query_embedding: np.ndarray | None = None,
    agent_valence: float | None = None,
) -> float:
    elapsed = max(current_tick - memory.last_accessed_tick, 0)
    recency = (elapsed + 1) ** -0.5

    importance = memory.importance / 10.0

    relevance = 0.0
    if query_embedding is not None and memory.embedding is not None:
        relevance = float(np.dot(memory.embedding, query_embedding))
        relevance = max(0.0, min(1.0, relevance))   # clamp to [0,1]

    activation = W_RECENCY * recency + W_IMPORTANCE * importance + W_RELEVANCE * relevance
    base_score = activation * (memory.fidelity ** 0.5)

    # Mood-congruent recall: if agent is in a clearly positive or negative mood,
    # memories with matching valence are slightly more salient.
    if agent_valence is not None and abs(agent_valence) >= 0.15:
        mood_sign = 1 if agent_valence > 0 else -1
        mem_sign = (
            1 if memory.emotional_valence > 0.1
            else (-1 if memory.emotional_valence < -0.1 else 0)
        )
        if mood_sign == mem_sign:
            base_score *= (1.0 + MOOD_CONGRUENCE_BOOST)

    return base_score


def rank_memories(
    memories: list[Memory],
    current_tick: int,
    query_embedding: np.ndarray | None = None,
    top_k: int = 10,
    agent_valence: float | None = None,
) -> list[Memory]:
    """Return top-k memories sorted by descending activation score.

    Pass agent_valence to enable mood-congruent recall bias.
    """
    scored = [
        (score_memory(m, current_tick, query_embedding, agent_valence), m)
        for m in memories
    ]
    scored.sort(key=lambda x: x[0], reverse=True)
    return [m for _, m in scored[:top_k]]
