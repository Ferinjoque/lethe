"""SQLite-backed memory store with retrieval, decay, and distortion."""
from __future__ import annotations

import json
import sqlite3
from typing import Any

import numpy as np

from .models import Memory
from .retrieval import rank_memories
from ..config import settings


class MemoryStore:
    """Agent memory store backed by SQLite.

    One store is shared across all agents (distinguished by agent_id).
    """

    def __init__(self, conn: sqlite3.Connection) -> None:
        self._conn = conn

    # ------------------------------------------------------------------
    # Write
    # ------------------------------------------------------------------

    # Thresholds for marking a memory as a core (traumatic/defining) memory.
    CORE_IMPORTANCE_THRESHOLD = 8.0
    CORE_VALENCE_THRESHOLD    = 0.6   # |emotional_valence| must exceed this

    # Youth phase: lower thresholds — formative experiences mark agents more deeply
    YOUTH_CORE_IMPORTANCE_THRESHOLD = 6.0
    YOUTH_CORE_VALENCE_THRESHOLD    = 0.4
    YOUTH_TICKS = 20  # ticks from birth_tick during which youth rules apply

    def add(self, memory: Memory, agent_birth_tick: int = 0, current_tick: int = 0) -> Memory:
        """Persist a new memory. Auto-promotes to core if importance + valence qualify.

        Pass agent_birth_tick + current_tick to apply youth-phase thresholds:
        younger agents are more impressionable and more memories stick.
        """
        age = max(0, current_tick - agent_birth_tick)
        in_youth = age < self.YOUTH_TICKS

        imp_threshold = self.YOUTH_CORE_IMPORTANCE_THRESHOLD if in_youth else self.CORE_IMPORTANCE_THRESHOLD
        val_threshold = self.YOUTH_CORE_VALENCE_THRESHOLD    if in_youth else self.CORE_VALENCE_THRESHOLD

        if (
            not memory.is_core
            and memory.importance >= imp_threshold
            and abs(memory.emotional_valence) >= val_threshold
        ):
            memory.is_core = True

        row = memory.to_db_row()
        self._conn.execute(
            """
            INSERT INTO memories
                (id, agent_id, content, embedding, created_tick, last_accessed_tick,
                 importance, access_count, fidelity, emotional_valence, source,
                 distortion_level, provenance_chain, participants, is_core)
            VALUES
                (:id, :agent_id, :content, :embedding, :created_tick, :last_accessed_tick,
                 :importance, :access_count, :fidelity, :emotional_valence, :source,
                 :distortion_level, :provenance_chain, :participants, :is_core)
            """,
            row,
        )
        self._conn.commit()
        return memory

    def update(self, memory: Memory) -> None:
        """Persist changes to an existing memory (content, fidelity, access stats)."""
        self._conn.execute(
            """
            UPDATE memories SET
                content            = :content,
                fidelity           = :fidelity,
                last_accessed_tick = :last_accessed_tick,
                access_count       = :access_count,
                emotional_valence  = :emotional_valence,
                source             = :source,
                provenance_chain   = :provenance_chain
            WHERE id = :id
            """,
            {
                "content": memory.content,
                "fidelity": memory.fidelity,
                "last_accessed_tick": memory.last_accessed_tick,
                "access_count": memory.access_count,
                "emotional_valence": memory.emotional_valence,
                "source": memory.source,
                "provenance_chain": json.dumps(memory.provenance_chain),
                "id": memory.id,
            },
        )
        self._conn.commit()

    # ------------------------------------------------------------------
    # Read
    # ------------------------------------------------------------------

    def get(self, memory_id: str) -> Memory | None:
        row = self._conn.execute(
            "SELECT * FROM memories WHERE id = ?", (memory_id,)
        ).fetchone()
        return Memory.from_db_row(row) if row else None

    def all_for_agent(self, agent_id: str) -> list[Memory]:
        rows = self._conn.execute(
            "SELECT * FROM memories WHERE agent_id = ?", (agent_id,)
        ).fetchall()
        return [Memory.from_db_row(r) for r in rows]

    def retrieve(
        self,
        agent_id: str,
        current_tick: int,
        query_embedding: np.ndarray | None = None,
        top_k: int | None = None,
        agent_valence: float | None = None,
    ) -> list[Memory]:
        """Return top-k memories by ACT-R activation, updating access stats.

        Core (traumatic) memories intrude when the query is semantically close:
        they are forced into the result set even if their ACT-R score is lower,
        displacing the lowest-scoring non-core memory.
        """
        k = top_k or settings.max_memories_retrieved
        memories = self.all_for_agent(agent_id)
        ranked = rank_memories(
            memories, current_tick, query_embedding, top_k=k,
            agent_valence=agent_valence,
        )

        # Traumatic intrusion: core memories whose embedding is close to the
        # query force their way in regardless of recency/fidelity.
        if query_embedding is not None:
            core_mems = [m for m in memories if m.is_core and m not in ranked]
            for cm in core_mems:
                if cm.embedding is not None:
                    sim = float(np.dot(cm.embedding, query_embedding))
                    if sim >= 0.45:   # semantic proximity threshold for intrusion
                        # Displace the lowest-scoring non-core memory
                        non_core_idx = next(
                            (i for i in range(len(ranked) - 1, -1, -1)
                             if not ranked[i].is_core),
                            None,
                        )
                        if non_core_idx is not None:
                            ranked[non_core_idx] = cm
                        elif len(ranked) < k:
                            ranked.append(cm)

        # Record access
        for m in ranked:
            m.access_count += 1
            m.last_accessed_tick = current_tick
            self.update(m)
        return ranked

    def get_core_memories(self, agent_id: str) -> list[Memory]:
        """Return all core memories for an agent."""
        rows = self._conn.execute(
            "SELECT * FROM memories WHERE agent_id=? AND is_core=1", (agent_id,)
        ).fetchall()
        return [Memory.from_db_row(r) for r in rows]

    # ------------------------------------------------------------------
    # Decay
    # ------------------------------------------------------------------

    def apply_decay(self, current_tick: int) -> list[Memory]:
        """Compute and persist fidelity decay for all memories. Return changed memories."""
        all_memories: list[Memory] = self._conn.execute("SELECT * FROM memories").fetchall()
        changed: list[Memory] = []
        for row in all_memories:
            m = Memory.from_db_row(row)
            new_fidelity = m.decay_fidelity(current_tick - m.last_accessed_tick)
            if abs(new_fidelity - m.fidelity) > 1e-6:
                m.fidelity = new_fidelity
                self.update(m)
                changed.append(m)
        return changed

    def count(self, agent_id: str | None = None) -> int:
        if agent_id:
            return self._conn.execute(
                "SELECT COUNT(*) FROM memories WHERE agent_id = ?", (agent_id,)
            ).fetchone()[0]
        return self._conn.execute("SELECT COUNT(*) FROM memories").fetchone()[0]
