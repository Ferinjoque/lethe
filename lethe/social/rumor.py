"""Rumor propagation with full mutation lineage tracking.

A rumor is a belief that spreads agent-to-agent. Each hop:
  - may mutate the content (LLM-assisted or simple truncation)
  - is weighted by the passing agent's trust relationship with recipient
  - is recorded in a provenance chain for visualization

Schema used: rumors table
  id, origin_agent, origin_tick, original_content,
  mutations (JSON list of {tick, from, to, content}),
  believers (JSON list of agent IDs)
"""
from __future__ import annotations

import json
import logging
import random
import sqlite3
import uuid

log = logging.getLogger(__name__)


class Rumor:
    def __init__(
        self,
        id: str,
        origin_agent: str,
        origin_tick: int,
        original_content: str,
        mutations: list[dict],
        believers: list[str],
    ) -> None:
        self.id = id
        self.origin_agent = origin_agent
        self.origin_tick = origin_tick
        self.original_content = original_content
        self.mutations = mutations      # [{tick, from, to, content}]
        self.believers = believers      # agent IDs who "know" this rumor

    @property
    def current_content(self) -> str:
        """Most recent version of the rumor (last mutation, or original)."""
        return self.mutations[-1]["content"] if self.mutations else self.original_content

    def to_row(self) -> dict:
        return {
            "id": self.id,
            "origin_agent": self.origin_agent,
            "origin_tick": self.origin_tick,
            "original_content": self.original_content,
            "mutations": json.dumps(self.mutations),
            "believers": json.dumps(self.believers),
        }

    @classmethod
    def from_row(cls, row) -> "Rumor":
        return cls(
            id=row["id"],
            origin_agent=row["origin_agent"],
            origin_tick=row["origin_tick"],
            original_content=row["original_content"],
            mutations=json.loads(row["mutations"] or "[]"),
            believers=json.loads(row["believers"] or "[]"),
        )


class RumorTracker:
    """Read/write wrapper around the rumors table."""

    def __init__(self, conn: sqlite3.Connection) -> None:
        self._conn = conn

    def plant(self, origin_agent: str, tick: int, content: str) -> Rumor:
        """Create a new rumor originating from an agent."""
        rumor = Rumor(
            id=str(uuid.uuid4()),
            origin_agent=origin_agent,
            origin_tick=tick,
            original_content=content,
            mutations=[],
            believers=[origin_agent],
        )
        self._conn.execute(
            "INSERT INTO rumors (id, origin_agent, origin_tick, original_content, mutations, believers) "
            "VALUES (:id, :origin_agent, :origin_tick, :original_content, :mutations, :believers)",
            rumor.to_row(),
        )
        self._conn.commit()
        log.debug("Rumor planted by %s: %s", origin_agent, content[:60])
        return rumor

    def record_hop(
        self,
        rumor_content_or_id: str,
        from_agent: str,
        to_agent: str,
        tick: int,
        mutation: str | None = None,
    ) -> Rumor | None:
        """Record that from_agent passed the rumor to to_agent (possibly with mutation)."""
        rumor = self._find_by_content_or_id(rumor_content_or_id)
        if rumor is None:
            return None

        if to_agent not in rumor.believers:
            rumor.believers.append(to_agent)

        hop = {
            "tick": tick,
            "from": from_agent,
            "to": to_agent,
            "content": mutation or rumor.current_content,
        }
        rumor.mutations.append(hop)
        self._save(rumor)
        log.debug("Rumor hop: %s → %s (tick %d)", from_agent, to_agent, tick)
        return rumor

    def next_spread_content(self, agent_id: str, tick: int) -> str | None:
        """If this agent knows a rumor they haven't spread this tick, return its content."""
        rows = self._conn.execute("SELECT * FROM rumors").fetchall()
        for row in rows:
            r = Rumor.from_row(row)
            if agent_id in r.believers:
                # Spread probability: 40% chance per tick (keeps it from dominating every dialogue)
                if random.random() < 0.4:
                    return r.current_content
        return None

    def all(self) -> list[Rumor]:
        rows = self._conn.execute("SELECT * FROM rumors").fetchall()
        return [Rumor.from_row(r) for r in rows]

    def get(self, rumor_id: str) -> Rumor | None:
        row = self._conn.execute("SELECT * FROM rumors WHERE id=?", (rumor_id,)).fetchone()
        return Rumor.from_row(row) if row else None

    def mutation_lineage(self, rumor_id: str) -> list[dict]:
        """Return the full mutation chain for a rumor (for visualization)."""
        rumor = self.get(rumor_id)
        if not rumor:
            return []
        chain = [{"tick": rumor.origin_tick, "from": None, "to": rumor.origin_agent,
                  "content": rumor.original_content}]
        chain.extend(rumor.mutations)
        return chain

    def _find_by_content_or_id(self, content_or_id: str) -> Rumor | None:
        # Try as ID first
        r = self.get(content_or_id)
        if r:
            return r
        # Search by content prefix
        rows = self._conn.execute("SELECT * FROM rumors").fetchall()
        for row in rows:
            r = Rumor.from_row(row)
            if r.original_content.startswith(content_or_id[:40]):
                return r
        return None

    def _save(self, rumor: Rumor) -> None:
        self._conn.execute(
            "UPDATE rumors SET mutations=?, believers=? WHERE id=?",
            (json.dumps(rumor.mutations), json.dumps(rumor.believers), rumor.id),
        )
        self._conn.commit()
