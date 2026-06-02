"""Agent aging and generational turnover.

Agents accumulate experience over time. After MAX_AGE_TICKS of world-time,
they "retire" (fade from the active roster) and a new agent is seeded in
their home location, inheriting:
  - A lightly-distorted version of the elder's top memories (hearsay)
  - The village's current doctrines (cultural transmission)
  - A new, slightly-varied personality (genetic + cultural drift)

This models how beliefs and stories survive their originators.
The new agent's hearsay comes from the elder's DECAYED memories, so
generational transmission is imperfect — the thesis applies across lifetimes.
"""
from __future__ import annotations

import json
import logging
import random
import sqlite3
import uuid
from dataclasses import asdict

from ..agents.models import Agent, Personality
from ..memory.models import Memory
from ..memory.store import MemoryStore
from .religion import all_doctrines

log = logging.getLogger(__name__)

# An agent "retires" if they have been in the world this many ticks
MAX_AGE_TICKS = 100

# How many of the elder's memories survive as hearsay to the successor
HEARSAY_COUNT = 5

# Name banks for successors (extends the original cast over time)
_FIRST_NAMES = [
    "Elara", "Theo", "Soren", "Rena", "Finn", "Lila", "Davan", "Maren",
    "Cass", "Oswin", "Petra", "Bram", "Iona", "Lev", "Adela", "Ciro",
]


def _age_of(agent_id: str, conn: sqlite3.Connection, current_tick: int) -> int:
    """Return how many ticks this agent has been alive."""
    # Use the oldest memory creation tick as a proxy for birth tick
    row = conn.execute(
        "SELECT MIN(created_tick) FROM memories WHERE agent_id=?", (agent_id,)
    ).fetchone()
    birth_tick = row[0] if row and row[0] is not None else current_tick
    return max(0, current_tick - birth_tick)


def check_retirements(
    conn: sqlite3.Connection,
    current_tick: int,
) -> list[tuple[str, str]]:
    """Return (retiring_agent_id, successor_agent_id) pairs for agents that have aged out."""
    agent_rows = conn.execute("SELECT id, name, personality FROM agents").fetchall()
    retirements = []

    for row in agent_rows:
        if _age_of(row["id"], conn, current_tick) < MAX_AGE_TICKS:
            continue
        # Don't retire if there are already a lot of agents (keep world small)
        agent_count = conn.execute("SELECT COUNT(*) FROM agents").fetchone()[0]
        if agent_count <= 3:
            continue

        successor_id = _spawn_successor(conn, row, current_tick)
        if successor_id:
            retirements.append((row["id"], successor_id))

    return retirements


def _spawn_successor(
    conn: sqlite3.Connection,
    elder_row,
    current_tick: int,
) -> str | None:
    """Retire the elder and create their successor."""
    elder_id = elder_row["id"]
    elder_name = elder_row["name"]

    try:
        elder_personality = Personality.from_dict(
            json.loads(elder_row["personality"] or "{}")
        )
    except Exception:
        elder_personality = Personality()

    # Pick successor name (avoid duplicates)
    existing_names = {
        r["name"] for r in conn.execute("SELECT name FROM agents").fetchall()
    }
    name = next(
        (n for n in _FIRST_NAMES if n not in existing_names),
        f"Stranger_{current_tick}",
    )
    successor_id = f"gen_{name.lower()}_{current_tick}"

    # Personality: slight drift from elder (cultural + genetic variation)
    p = elder_personality.to_dict()
    drifted = {
        k: max(0.0, min(1.0, v + random.gauss(0, 0.08)))
        for k, v in p.items()
    }
    successor_personality = Personality.from_dict(drifted)

    # Location: same home as elder
    loc_row = conn.execute(
        "SELECT current_location FROM agents WHERE id=?", (elder_id,)
    ).fetchone()
    home = loc_row["current_location"] if loc_row else "town_square"

    successor = Agent(
        id=successor_id,
        name=name,
        personality=successor_personality,
        goals=["find my place in this village", "learn its history"],
        backstory=(
            f"{name} arrived in the village after {elder_name} departed. "
            "They carry fragments of the old stories and half-remembered faces."
        ),
        current_location=home,
        birth_tick=current_tick,
        resilience=0.1,   # new arrivals start fragile — they haven't been tested yet
    )

    row = successor.to_db_row()
    conn.execute(
        "INSERT OR IGNORE INTO agents "
        "(id, name, personality, goals, current_location, state, valence, arousal, base_valence, "
        "resilience, coping_style, birth_tick) "
        "VALUES (:id, :name, :personality, :goals, :current_location, :state, "
        ":valence, :arousal, :base_valence, :resilience, :coping_style, :birth_tick)",
        row,
    )

    # Seed hearsay memories from the elder's top (most important) decayed memories
    store = MemoryStore(conn)
    elder_memories = store.all_for_agent(elder_id)
    elder_memories.sort(key=lambda m: m.importance, reverse=True)

    for mem in elder_memories[:HEARSAY_COUNT]:
        # Hearsay: fidelity already partially decayed by the transfer
        hearsay_fidelity = max(0.15, mem.fidelity * 0.6 + random.gauss(0, 0.05))
        hearsay = Memory(
            agent_id=successor_id,
            content=f"[Heard from elders] {mem.content}",
            embedding=mem.embedding,   # reuse embedding — content close enough
            created_tick=current_tick,
            last_accessed_tick=current_tick,
            importance=mem.importance * 0.8,
            fidelity=hearsay_fidelity,
            emotional_valence=mem.emotional_valence * 0.7,
            source=f"told_by:{elder_id}",
            provenance_chain=[elder_id],
        )
        store.add(hearsay)

    # Transmit doctrines as cultural knowledge
    doctrines = all_doctrines(conn)
    for doc in doctrines[:3]:   # top 3 by formed_tick (newest)
        doctrine_mem = Memory(
            agent_id=successor_id,
            content=f"[Village doctrine — {doc['name']}] {doc['proposition']}",
            embedding=None,
            created_tick=current_tick,
            last_accessed_tick=current_tick,
            importance=7.0,
            fidelity=0.85,
            emotional_valence=0.1,
            source="told_by:village",
            provenance_chain=[elder_id],
        )
        store.add(doctrine_mem)

    # Retire the elder: mark inactive rather than delete (preserve history)
    conn.execute(
        "UPDATE agents SET state='retired', current_location='' WHERE id=?",
        (elder_id,),
    )
    conn.commit()

    log.info(
        "Agent %s (%s) retired at tick %d. Successor: %s (%s)",
        elder_name, elder_id, current_tick, name, successor_id,
    )
    return successor_id
