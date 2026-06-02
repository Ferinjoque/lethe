"""Relationship graph — tracks trust, familiarity, and affection between agents."""
from __future__ import annotations

import sqlite3
from dataclasses import dataclass


@dataclass
class Relationship:
    agent_a: str
    agent_b: str
    trust: float = 0.5
    familiarity: float = 0.0
    affection: float = 0.0
    interaction_count: int = 0
    last_interaction_tick: int | None = None

    def to_row(self) -> dict:
        return {
            "agent_a": self.agent_a,
            "agent_b": self.agent_b,
            "trust": self.trust,
            "familiarity": self.familiarity,
            "affection": self.affection,
            "interaction_count": self.interaction_count,
            "last_interaction_tick": self.last_interaction_tick,
        }

    @classmethod
    def from_row(cls, row) -> "Relationship":
        return cls(
            agent_a=row["agent_a"],
            agent_b=row["agent_b"],
            trust=row["trust"],
            familiarity=row["familiarity"],
            affection=row["affection"],
            interaction_count=row["interaction_count"],
            last_interaction_tick=row["last_interaction_tick"],
        )


class SocialGraph:
    """Read/write wrapper around the relationships table."""

    def __init__(self, conn: sqlite3.Connection) -> None:
        self._conn = conn

    def _key(self, a: str, b: str) -> tuple[str, str]:
        """Canonical ordering so (a,b) and (b,a) resolve to the same row."""
        return (a, b) if a < b else (b, a)

    def get(self, a: str, b: str) -> Relationship:
        ka, kb = self._key(a, b)
        row = self._conn.execute(
            "SELECT * FROM relationships WHERE agent_a=? AND agent_b=?", (ka, kb)
        ).fetchone()
        if row:
            return Relationship.from_row(row)
        return Relationship(agent_a=ka, agent_b=kb)

    def upsert(self, rel: Relationship) -> None:
        ka, kb = self._key(rel.agent_a, rel.agent_b)
        self._conn.execute(
            """
            INSERT INTO relationships
                (agent_a, agent_b, trust, familiarity, affection, interaction_count, last_interaction_tick)
            VALUES
                (:agent_a, :agent_b, :trust, :familiarity, :affection, :interaction_count, :last_interaction_tick)
            ON CONFLICT(agent_a, agent_b) DO UPDATE SET
                trust = excluded.trust,
                familiarity = excluded.familiarity,
                affection = excluded.affection,
                interaction_count = excluded.interaction_count,
                last_interaction_tick = excluded.last_interaction_tick
            """,
            {**rel.to_row(), "agent_a": ka, "agent_b": kb},
        )
        self._conn.commit()

    def record_interaction(
        self,
        a: str,
        b: str,
        tick: int,
        trust_delta: float = 0.0,
        affection_delta: float = 0.0,
    ) -> Relationship:
        """Update relationship stats after an interaction."""
        rel = self.get(a, b)
        rel.interaction_count += 1
        rel.last_interaction_tick = tick
        # Familiarity grows with each interaction (diminishing returns)
        rel.familiarity = min(1.0, rel.familiarity + (1.0 - rel.familiarity) * 0.05)
        rel.trust = max(0.0, min(1.0, rel.trust + trust_delta))
        rel.affection = max(-1.0, min(1.0, rel.affection + affection_delta))
        self.upsert(rel)
        return rel

    def all_relationships(self) -> list[Relationship]:
        rows = self._conn.execute("SELECT * FROM relationships").fetchall()
        return [Relationship.from_row(r) for r in rows]
