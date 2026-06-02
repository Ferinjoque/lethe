"""Memory consolidation — the agent's 'sleep' step.

Every N ticks the engine:
  1. Groups recent episodic memories into a short reflection summary (LLM call).
  2. Stores the reflection as a high-importance memory that decays slowly.
  3. Optionally boosts fidelity of important memories that were accessed many times.
  4. Extracts up to 2 beliefs from the reflection (no extra LLM call — parsed
     from the same reflection text with a second lightweight prompt).
"""
from __future__ import annotations

import logging
import sqlite3
from typing import TYPE_CHECKING

from .beliefs import BeliefStore
from .models import Memory
from .store import MemoryStore

if TYPE_CHECKING:
    from ..llm.router import LLMRouter

log = logging.getLogger(__name__)

CONSOLIDATION_INTERVAL = 10   # ticks between consolidation runs
MIN_MEMORIES_TO_CONSOLIDATE = 3


async def maybe_consolidate(
    agent_id: str,
    agent_name: str,
    current_tick: int,
    store: MemoryStore,
    router: "LLMRouter",
    conn: sqlite3.Connection | None = None,
) -> Memory | None:
    """Run consolidation if the tick falls on a consolidation interval.

    Returns the new reflection Memory if one was created, else None.
    Pass conn to enable belief extraction (one extra lightweight LLM call).
    """
    if current_tick % CONSOLIDATION_INTERVAL != 0:
        return None

    recent = [
        m for m in store.all_for_agent(agent_id)
        if m.created_tick > current_tick - CONSOLIDATION_INTERVAL
        and m.distortion_level == "none"   # only consolidate intact memories
    ]
    if len(recent) < MIN_MEMORIES_TO_CONSOLIDATE:
        return None

    memory_list = "\n".join(f"- {m.content}" for m in recent[:12])
    prompt = (
        f"You are {agent_name}. Here are your recent memories:\n{memory_list}\n\n"
        "Write a single brief reflection (2-3 sentences) summarising what has happened "
        "and how you feel about it. Write in first person. Be specific."
    )
    reflection_text = await router.system_complete(
        "You distil a character's recent experiences into a concise personal reflection.",
        prompt,
        max_tokens=1024,
    )

    reflection = Memory(
        agent_id=agent_id,
        content=reflection_text,
        created_tick=current_tick,
        last_accessed_tick=current_tick,
        importance=7.5,           # reflections are important and decay slowly
        fidelity=1.0,
        emotional_valence=0.0,
        source="inferred",
    )
    store.add(reflection)
    log.debug("Consolidated %d memories for %s → reflection stored", len(recent), agent_name)

    # Boost fidelity for frequently-accessed high-importance memories
    for m in recent:
        if m.importance >= 7.0 and m.access_count >= 2:
            m.fidelity = min(1.0, m.fidelity + 0.1)
            store.update(m)

    # Resilience building — survived this consolidation cycle; grow slightly
    if conn is not None:
        avg_valence = (
            sum(m.emotional_valence for m in recent) / len(recent) if recent else 0.0
        )
        had_core = any(m.is_core for m in recent)
        row = conn.execute(
            "SELECT resilience FROM agents WHERE id=?", (agent_id,)
        ).fetchone()
        if row is not None:
            from ..world.mood import build_resilience
            cur_res = float(row["resilience"] or 0.2)
            new_res = build_resilience(cur_res, avg_valence, survived_trauma=had_core)
            if new_res != cur_res:
                conn.execute(
                    "UPDATE agents SET resilience=? WHERE id=?", (new_res, agent_id)
                )
                conn.commit()

    # Belief extraction — one lightweight call using the existing reflection
    if conn is not None:
        await _extract_beliefs(
            agent_id=agent_id,
            agent_name=agent_name,
            reflection_text=reflection_text,
            memory_list=memory_list,
            current_tick=current_tick,
            router=router,
            conn=conn,
        )

    return reflection


async def _extract_beliefs(
    agent_id: str,
    agent_name: str,
    reflection_text: str,
    memory_list: str,
    current_tick: int,
    router: "LLMRouter",
    conn: sqlite3.Connection,
) -> None:
    """Extract at most 2 beliefs from the consolidation context."""
    belief_store = BeliefStore(conn)
    prompt = (
        f"You are {agent_name}. Based on these recent experiences:\n{memory_list}\n\n"
        f"And your reflection: {reflection_text}\n\n"
        "State up to 2 beliefs you now hold about the world or the people around you. "
        "Format: one belief per line, starting with 'I believe'. "
        "Each belief should be a single short sentence. "
        "Only state beliefs you feel fairly certain about (not hunches). "
        "If you have no strong beliefs, respond with exactly: NONE"
    )
    try:
        raw = await router.system_complete(
            "Extract concrete beliefs from a character's experiences. Be concise and specific.",
            prompt,
            max_tokens=200,
        )
    except Exception as exc:
        log.debug("Belief extraction skipped for %s: %s", agent_name, exc)
        return

    if not raw or "NONE" in raw.upper():
        return

    for line in raw.strip().splitlines():
        line = line.strip().lstrip("-•* ")
        if not line or len(line) < 10:
            continue
        # Normalise prefix
        prop = line if line.lower().startswith("i believe") else f"I believe {line.lstrip('I believe').strip()}"
        confidence = 0.55   # moderate initial confidence from consolidation
        belief_store.form_belief(
            agent_id=agent_id,
            proposition=prop[:200],
            confidence=confidence,
            tick=current_tick,
            source="inferred",
        )
    log.debug("Extracted beliefs for %s at tick %d", agent_name, current_tick)
