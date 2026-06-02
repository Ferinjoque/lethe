"""Belief system — agents hold propositions with a confidence score.

Beliefs are formed by the consolidation step (LLM reflects on memories and
extracts world-views) and updated by dialogue (social persuasion). Updates
use a confirmation bias: congruent evidence weighs more than contradictory.

This is deterministic except for the LLM belief-extraction call in
consolidation.py, which already happens every 10 ticks — no new LLM cost.
"""
from __future__ import annotations

import sqlite3
import uuid
from dataclasses import dataclass


# Confirmation bias: congruent evidence has this extra weight multiplier
CONFIRMATION_BIAS = 1.6   # reinforcing evidence is 60% more effective than contradictory


@dataclass
class Belief:
    id: str
    agent_id: str
    proposition: str
    confidence: float         # 0..1
    formed_tick: int
    last_reinforced_tick: int
    source: str = "inferred"  # "inferred" | "told_by:<agent_id>" | "god"

    def to_row(self) -> dict:
        return {
            "id": self.id,
            "agent_id": self.agent_id,
            "proposition": self.proposition,
            "confidence": self.confidence,
            "formed_tick": self.formed_tick,
            "last_reinforced_tick": self.last_reinforced_tick,
            "source": self.source,
        }

    @classmethod
    def from_row(cls, row) -> "Belief":
        return cls(
            id=row["id"],
            agent_id=row["agent_id"],
            proposition=row["proposition"],
            confidence=float(row["confidence"]),
            formed_tick=row["formed_tick"],
            last_reinforced_tick=row["last_reinforced_tick"],
            source=row["source"] or "inferred",
        )


class BeliefStore:
    """SQLite-backed belief store."""

    # Max beliefs per agent — old low-confidence ones are pruned
    MAX_BELIEFS = 12

    def __init__(self, conn: sqlite3.Connection) -> None:
        self._conn = conn

    def add(self, belief: Belief) -> Belief:
        self._conn.execute(
            """
            INSERT INTO beliefs
                (id, agent_id, proposition, confidence, formed_tick,
                 last_reinforced_tick, source)
            VALUES
                (:id, :agent_id, :proposition, :confidence, :formed_tick,
                 :last_reinforced_tick, :source)
            """,
            belief.to_row(),
        )
        self._conn.commit()
        self._prune(belief.agent_id)
        return belief

    def update(self, belief: Belief) -> None:
        self._conn.execute(
            "UPDATE beliefs SET confidence=?, last_reinforced_tick=? WHERE id=?",
            (belief.confidence, belief.last_reinforced_tick, belief.id),
        )
        self._conn.commit()

    def all_for_agent(self, agent_id: str) -> list[Belief]:
        rows = self._conn.execute(
            "SELECT * FROM beliefs WHERE agent_id=? ORDER BY confidence DESC",
            (agent_id,),
        ).fetchall()
        return [Belief.from_row(r) for r in rows]

    def _prune(self, agent_id: str) -> None:
        """Keep only the MAX_BELIEFS strongest beliefs per agent."""
        rows = self._conn.execute(
            "SELECT id FROM beliefs WHERE agent_id=? ORDER BY confidence DESC",
            (agent_id,),
        ).fetchall()
        if len(rows) > self.MAX_BELIEFS:
            to_delete = [r["id"] for r in rows[self.MAX_BELIEFS:]]
            for bid in to_delete:
                self._conn.execute("DELETE FROM beliefs WHERE id=?", (bid,))
            self._conn.commit()

    # ── Belief formation ─────────────────────────────────────────────────

    def form_belief(
        self,
        agent_id: str,
        proposition: str,
        confidence: float,
        tick: int,
        source: str = "inferred",
    ) -> Belief:
        """Record a new belief or reinforce an existing similar one.

        Similarity is string-prefix based (first 50 chars) — cheap and good
        enough for deduplication without embeddings.
        """
        key = proposition[:50].lower()
        existing = next(
            (b for b in self.all_for_agent(agent_id)
             if b.proposition[:50].lower() == key),
            None,
        )
        if existing:
            # Reinforce with confirmation bias
            existing.confidence = min(
                1.0, existing.confidence + (confidence - existing.confidence) * 0.3 * CONFIRMATION_BIAS
            )
            existing.last_reinforced_tick = tick
            self.update(existing)
            return existing
        else:
            belief = Belief(
                id=str(uuid.uuid4()),
                agent_id=agent_id,
                proposition=proposition,
                confidence=min(1.0, max(0.0, confidence)),
                formed_tick=tick,
                last_reinforced_tick=tick,
                source=source,
            )
            return self.add(belief)

    # ── Dialogue transmission ────────────────────────────────────────────

    def transmit(
        self,
        from_agent_id: str,
        to_agent_id: str,
        tick: int,
        openness: float = 0.5,
        familiarity: float = 0.3,
        trust: float = 0.5,
    ) -> list[Belief]:
        """Speaker tries to influence listener's beliefs.

        High openness, familiarity, and trust all increase receptiveness.
        Returns the beliefs transmitted.
        """
        speaker_beliefs = self.all_for_agent(from_agent_id)
        if not speaker_beliefs:
            return []

        # Persuasion multiplier: 0.05–0.30 per interaction
        persuasion = 0.05 + 0.10 * openness + 0.08 * familiarity + 0.07 * trust
        persuasion = min(0.30, persuasion)

        transmitted: list[Belief] = []
        # Top-3 most confident beliefs can be transmitted
        for belief in speaker_beliefs[:3]:
            if belief.confidence < 0.4:
                continue   # don't spread low-confidence hunches
            received_confidence = belief.confidence * persuasion
            new_belief = self.form_belief(
                agent_id=to_agent_id,
                proposition=belief.proposition,
                confidence=received_confidence,
                tick=tick,
                source=f"told_by:{from_agent_id}",
            )
            transmitted.append(new_belief)

        return transmitted

    # ── Contradiction handling (weakens confidence) ─────────────────────

    def contradict(
        self,
        agent_id: str,
        proposition: str,
        tick: int,
        strength: float = 0.1,
    ) -> bool:
        """Weaken the agent's confidence in a proposition if they hold it.

        Confirmation bias means this is less effective than reinforcement.
        Returns True if a belief was weakened.
        """
        key = proposition[:50].lower()
        existing = next(
            (b for b in self.all_for_agent(agent_id)
             if b.proposition[:50].lower() == key),
            None,
        )
        if not existing:
            return False
        # Contradictory evidence is less effective (confirmation bias)
        effective_strength = strength / CONFIRMATION_BIAS
        existing.confidence = max(0.0, existing.confidence - effective_strength)
        existing.last_reinforced_tick = tick
        self.update(existing)
        return True
