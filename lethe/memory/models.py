"""Memory record model and decay math."""
from __future__ import annotations

import json
import math
import uuid
from dataclasses import dataclass, field
from typing import Literal

import numpy as np

Source = Literal["witnessed", "told_by", "inferred", "god"]

# Fidelity distortion thresholds
THRESHOLD_DRIFT = 0.70          # detail drift — minor textual rewrites
THRESHOLD_MISATTRIBUTE = 0.40   # actor confusion — wrong "who"
THRESHOLD_CONFLATE = 0.10       # merge with another memory


@dataclass
class Memory:
    agent_id: str
    content: str
    created_tick: int
    last_accessed_tick: int

    id: str = field(default_factory=lambda: str(uuid.uuid4()))
    embedding: np.ndarray | None = field(default=None, repr=False)
    importance: float = 5.0            # 0–10
    access_count: int = 0
    fidelity: float = 1.0              # 0–1; our key differentiator
    emotional_valence: float = 0.0    # −1 to 1
    source: str = "witnessed"          # Source literal or "told_by:<name>"
    provenance_chain: list[str] = field(default_factory=list)   # agent IDs the info passed through
    participants: list[str] = field(default_factory=list)

    # Internal: set by distortion engine to mark what level was applied
    distortion_level: str = "none"     # none | drift | misattribute | conflate

    # Core memory flag: importance >= 8 AND |emotional_valence| >= 0.6.
    # Core memories decay ~10x slower and can intrude on retrieval.
    is_core: bool = False

    def embedding_bytes(self) -> bytes | None:
        if self.embedding is None:
            return None
        return self.embedding.astype(np.float32).tobytes()

    @classmethod
    def embedding_from_bytes(cls, b: bytes) -> np.ndarray:
        return np.frombuffer(b, dtype=np.float32)

    def decay_fidelity(self, elapsed_ticks: int) -> float:
        """Compute new fidelity after *elapsed_ticks* sim-ticks without reinforcement.

        Decay rate slows for high-importance and emotionally charged memories
        (flashbulb effect). Core memories decay ~10x slower — they are the
        defining moments of an agent's life.
        """
        from ..config import settings
        base_rate = settings.fidelity_base_decay_rate
        # Importance reduces decay (scale 0–1)
        importance_factor = 1.0 - 0.7 * (self.importance / 10.0)
        # Strong emotion (pos or neg) also reduces decay
        emotion_factor = 1.0 - 0.5 * abs(self.emotional_valence)
        rate = base_rate * importance_factor * emotion_factor
        # Core memories are nearly indelible
        if self.is_core:
            rate *= 0.10
        new_fidelity = self.fidelity * math.exp(-rate * elapsed_ticks)
        return max(0.0, min(1.0, new_fidelity))

    def distortion_stage(self) -> str:
        """Which distortion stage applies at the current fidelity."""
        if self.fidelity < THRESHOLD_CONFLATE:
            return "conflate"
        if self.fidelity < THRESHOLD_MISATTRIBUTE:
            return "misattribute"
        if self.fidelity < THRESHOLD_DRIFT:
            return "drift"
        return "none"

    def to_db_row(self) -> dict:
        return {
            "id": self.id,
            "agent_id": self.agent_id,
            "content": self.content,
            "embedding": self.embedding_bytes(),
            "created_tick": self.created_tick,
            "last_accessed_tick": self.last_accessed_tick,
            "importance": self.importance,
            "access_count": self.access_count,
            "fidelity": self.fidelity,
            "emotional_valence": self.emotional_valence,
            "source": self.source,
            "distortion_level": self.distortion_level,
            "provenance_chain": json.dumps(self.provenance_chain),
            "participants": json.dumps(self.participants),
            "is_core": 1 if self.is_core else 0,
        }

    @classmethod
    def from_db_row(cls, row) -> "Memory":
        emb_bytes = row["embedding"]
        keys = row.keys() if hasattr(row, "keys") else []
        return cls(
            id=row["id"],
            agent_id=row["agent_id"],
            content=row["content"],
            embedding=cls.embedding_from_bytes(emb_bytes) if emb_bytes else None,
            created_tick=row["created_tick"],
            last_accessed_tick=row["last_accessed_tick"],
            importance=row["importance"],
            access_count=row["access_count"],
            fidelity=row["fidelity"],
            emotional_valence=row["emotional_valence"],
            source=row["source"],
            distortion_level=row["distortion_level"] if "distortion_level" in keys else "none",
            provenance_chain=json.loads(row["provenance_chain"] or "[]"),
            participants=json.loads(row["participants"] or "[]"),
            is_core=bool(row["is_core"]) if "is_core" in keys and row["is_core"] is not None else False,
        )
