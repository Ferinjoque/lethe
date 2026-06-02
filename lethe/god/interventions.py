"""God API — invisible interventions into the world.

You are the unseen hand. Agents never know you intervened.
All actions are logged to world_events with event_type='god'.
"""
from __future__ import annotations

import json
import logging
import sqlite3
import uuid

from ..agents.models import Agent, Personality
from ..memory.models import Memory
from ..memory.store import MemoryStore
from ..social.graph import SocialGraph
from ..social.rumor import RumorTracker

log = logging.getLogger(__name__)


class GodAPI:
    """Intervention toolkit for the world observer."""

    def __init__(self, conn: sqlite3.Connection, embedder=None) -> None:
        self._conn = conn
        self._memory = MemoryStore(conn)
        self._social = SocialGraph(conn)
        self._rumors = RumorTracker(conn)
        self._embedder = embedder

    # ------------------------------------------------------------------
    # Core interventions
    # ------------------------------------------------------------------

    def whisper(
        self,
        agent_id: str,
        content: str,
        tick: int,
        importance: float = 7.0,
        emotional_valence: float = 0.0,
    ) -> Memory:
        """Plant a false (or true) memory directly in an agent's mind.

        The agent believes they witnessed this event. No source flagged.
        """
        embedding = self._embedder.embed_one(content) if self._embedder else None
        mem = Memory(
            agent_id=agent_id,
            content=content,
            embedding=embedding,
            created_tick=tick,
            last_accessed_tick=tick,
            importance=importance,
            fidelity=1.0,
            emotional_valence=emotional_valence,
            source="god",           # stored internally; agent's prompt never shows this
        )
        self._memory.add(mem)
        self._log(tick, [agent_id], f"[GOD] Whispered to {agent_id}: {content[:60]}",
                  {"type": "whisper", "content": content})
        log.info("Whispered to %s: %s", agent_id, content[:60])
        return mem

    def introduce_stranger(
        self,
        name: str,
        personality: dict | None = None,
        goals: list[str] | None = None,
        backstory: str = "",
        tick: int = 0,
    ) -> Agent:
        """Drop a new agent into the world mid-simulation."""
        agent_id = f"stranger_{name.lower().replace(' ', '_')}"
        p = Personality.from_dict(personality or {})
        agent = Agent(
            id=agent_id,
            name=name,
            personality=p,
            goals=goals or ["fit in", "observe"],
            backstory=backstory or f"A mysterious newcomer named {name} who just arrived.",
        )
        row = agent.to_db_row()
        self._conn.execute(
            "INSERT OR IGNORE INTO agents "
            "(id, name, personality, goals, current_location, state, valence, arousal, base_valence, "
            "resilience, coping_style, birth_tick) "
            "VALUES (:id, :name, :personality, :goals, :current_location, :state, "
            ":valence, :arousal, :base_valence, :resilience, :coping_style, :birth_tick)",
            row,
        )
        self._conn.commit()
        self._log(tick, [agent_id], f"[GOD] Introduced stranger: {name}",
                  {"type": "introduce_stranger", "agent_id": agent_id})
        log.info("Introduced stranger: %s (%s)", name, agent_id)
        return agent

    def scarcity_event(
        self,
        resource: str,
        severity: float,
        tick: int,
        affected_agents: list[str] | None = None,
    ) -> None:
        """Trigger a scarcity event. Plants an alarming memory in all (or specified) agents.

        severity: 0.0–1.0 (0.0 = mild shortage, 1.0 = crisis)
        """
        agents = affected_agents or self._all_agent_ids()
        valence = -(0.3 + 0.7 * severity)   # negative emotion, scales with severity

        if severity < 0.4:
            content = f"Heard there might be a shortage of {resource} in the village."
        elif severity < 0.7:
            content = f"The {resource} supply is running dangerously low. People are worried."
        else:
            content = f"Crisis: there is almost no {resource} left. Panic is setting in."

        for agent_id in agents:
            embedding = self._embedder.embed_one(content) if self._embedder else None
            mem = Memory(
                agent_id=agent_id,
                content=content,
                embedding=embedding,
                created_tick=tick,
                last_accessed_tick=tick,
                importance=6.0 + severity * 3.0,
                fidelity=1.0,
                emotional_valence=valence,
                source="god",
            )
            self._memory.add(mem)

        self._log(tick, agents,
                  f"[GOD] Scarcity event: {resource} (severity {severity:.1f})",
                  {"type": "scarcity", "resource": resource, "severity": severity})
        log.info("Scarcity event: %s (severity %.2f), %d agents affected",
                 resource, severity, len(agents))

    def nudge_relationship(
        self,
        agent_a: str,
        agent_b: str,
        tick: int,
        delta_trust: float = 0.0,
        delta_affection: float = 0.0,
    ) -> None:
        """Silently shift the trust or affection between two agents."""
        self._social.record_interaction(
            agent_a, agent_b, tick,
            trust_delta=delta_trust,
            affection_delta=delta_affection,
        )
        self._log(tick, [agent_a, agent_b],
                  f"[GOD] Nudged {agent_a}↔{agent_b}: trust{delta_trust:+.2f} affection{delta_affection:+.2f}",
                  {"type": "nudge", "delta_trust": delta_trust, "delta_affection": delta_affection})
        log.info("Nudged %s↔%s trust%+.2f", agent_a, agent_b, delta_trust)

    def plant_rumor(
        self,
        origin_agent: str,
        content: str,
        tick: int,
    ) -> None:
        """Start a rumor that will propagate through the social graph."""
        self._rumors.plant(origin_agent, tick, content)
        self._log(tick, [origin_agent],
                  f"[GOD] Planted rumor via {origin_agent}: {content[:60]}",
                  {"type": "plant_rumor", "content": content})
        log.info("Rumor planted via %s: %s", origin_agent, content[:60])

    def reveal_truth(
        self,
        agent_id: str,
        truth: str,
        tick: int,
        importance: float = 8.0,
    ) -> Memory:
        """Give an agent a sudden, vivid, high-importance accurate memory — an 'epiphany'."""
        return self.whisper(agent_id, truth, tick, importance=importance, emotional_valence=0.6)

    # ------------------------------------------------------------------
    # Helpers
    # ------------------------------------------------------------------

    def _all_agent_ids(self) -> list[str]:
        rows = self._conn.execute("SELECT id FROM agents").fetchall()
        return [r["id"] for r in rows]

    def _log(self, tick: int, participants: list[str], content: str, metadata: dict) -> None:
        self._conn.execute(
            "INSERT INTO world_events (id, tick, event_type, participants, content, metadata) "
            "VALUES (?,?,?,?,?,?)",
            (str(uuid.uuid4()), tick, "god", json.dumps(participants),
             content, json.dumps(metadata)),
        )
        self._conn.commit()
