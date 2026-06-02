"""LLM-powered memory distortion — rewrites stored content as fidelity degrades.

Three stages triggered when fidelity crosses downward thresholds:
  drift        (fidelity < 0.70): minor detail changes, vagueness creeps in
  misattribute (fidelity < 0.40): wrong actor — WHO did/said it shifts
  conflate     (fidelity < 0.10): merges with another memory — two events bleed together

Each stage asks the LLM to rewrite the memory content. The distorted version
*overwrites* the stored content (memory reconsolidation). Provenance is tracked.
Revision history is persisted in `memory_revisions` for the autopsy view (B3).
"""
from __future__ import annotations

import logging
import random
import sqlite3
import uuid
from typing import TYPE_CHECKING

from .models import Memory, THRESHOLD_DRIFT, THRESHOLD_MISATTRIBUTE, THRESHOLD_CONFLATE

if TYPE_CHECKING:
    from ..llm.router import LLMRouter

log = logging.getLogger(__name__)


def _record_revision(
    conn: sqlite3.Connection,
    memory: Memory,
    stage: str,
    content_before: str,
    fidelity_before: float,
    tick: int,
) -> None:
    """Persist one distortion step into memory_revisions for the autopsy view."""
    try:
        conn.execute(
            """
            INSERT INTO memory_revisions
                (id, memory_id, agent_id, tick, stage,
                 fidelity_before, fidelity_after,
                 content_before, content_after)
            VALUES (?,?,?,?,?,?,?,?,?)
            """,
            (
                str(uuid.uuid4()),
                memory.id,
                memory.agent_id,
                tick,
                stage,
                fidelity_before,
                memory.fidelity,
                content_before,
                memory.content,
            ),
        )
        conn.commit()
    except Exception as exc:
        log.debug("Could not record revision for memory %s: %s", memory.id, exc)

# System prompt shared by all distortion calls
_DISTORTION_SYSTEM = (
    "You rewrite memories as they decay in a human mind. "
    "Return ONLY the rewritten memory text — no explanation, no quotes, no preamble. "
    "Keep the same rough length and first-person or third-person perspective as the original."
)


async def apply_distortion(
    memory: Memory,
    router: "LLMRouter",
    all_agent_memories: list[Memory] | None = None,
    agent_name: str = "the agent",
    known_people: list[str] | None = None,
    conn: sqlite3.Connection | None = None,
    tick: int = 0,
) -> Memory:
    """Rewrite memory content in-place based on current fidelity stage.

    Returns the (possibly modified) memory. Caller is responsible for persisting.
    Idempotent for the same stage — distortion_level tracks what was already applied.
    When `conn` is provided, the before/after is persisted into memory_revisions
    for the memory autopsy view.
    """
    stage = memory.distortion_stage()
    if stage == "none" or stage == memory.distortion_level:
        return memory   # nothing to do

    content_before   = memory.content
    fidelity_before  = memory.fidelity

    try:
        if stage == "drift" and memory.distortion_level == "none":
            memory = await _drift(memory, router, agent_name)

        elif stage == "misattribute" and memory.distortion_level in ("none", "drift"):
            memory = await _misattribute(memory, router, agent_name, known_people or [])

        elif stage == "conflate" and memory.distortion_level != "conflate":
            candidates = [
                m for m in (all_agent_memories or [])
                if m.id != memory.id and m.fidelity < THRESHOLD_CONFLATE + 0.1
            ]
            memory = await _conflate(memory, router, candidates, agent_name)

        # Persist revision for autopsy
        if conn is not None and memory.content != content_before:
            _record_revision(conn, memory, stage, content_before, fidelity_before, tick)

    except Exception as exc:
        log.warning("Distortion LLM call failed for memory %s: %s", memory.id, exc)

    return memory


async def _drift(memory: Memory, router: "LLMRouter", agent_name: str) -> Memory:
    """Detail drift: vague, slightly wrong details, timing shifts."""
    prompt = (
        f"Original memory: \"{memory.content}\"\n\n"
        "This memory has partially faded. Rewrite it so some specific details become vague "
        "or slightly wrong (wrong time, wrong place, minor detail errors), "
        "but the core event is still recognisable. Keep it natural — do not signal that memory is failing."
    )
    rewritten = await router.system_complete(_DISTORTION_SYSTEM, prompt, max_tokens=1024,
    )
    memory.content = rewritten
    memory.distortion_level = "drift"
    log.debug("Drift applied to memory %s", memory.id)
    return memory


async def _misattribute(
    memory: Memory,
    router: "LLMRouter",
    agent_name: str,
    known_people: list[str],
) -> Memory:
    """Misattribution: the wrong person is remembered as the actor."""
    wrong_actor = random.choice(known_people) if known_people else "someone else"
    prompt = (
        f"Original memory: \"{memory.content}\"\n\n"
        f"This memory has significantly decayed. Rewrite it so that {wrong_actor} "
        "is now remembered as the person who did or said the key action, instead of the original person. "
        "Keep the event roughly the same but change who performed it. Sound natural."
    )
    rewritten = await router.system_complete(_DISTORTION_SYSTEM, prompt, max_tokens=1024)
    memory.content = rewritten
    memory.distortion_level = "misattribute"
    log.debug("Misattribute applied to memory %s (wrong actor: %s)", memory.id, wrong_actor)
    return memory


async def _conflate(
    memory: Memory,
    router: "LLMRouter",
    candidates: list[Memory],
    agent_name: str,
) -> Memory:
    """Conflation: two memories merge into one confused recollection."""
    if candidates:
        other = random.choice(candidates)
        other_text = f"\"{other.content}\""
    else:
        other_text = "\"a vague earlier event that is hard to recall\""

    prompt = (
        f"Memory A: \"{memory.content}\"\n"
        f"Memory B: {other_text}\n\n"
        "These two memories have severely degraded and blurred together. "
        "Write a single confused memory that merges elements of both — "
        "wrong sequence, mixed-up people or events. Sound like a genuine but confused recollection."
    )
    rewritten = await router.system_complete(_DISTORTION_SYSTEM, prompt, max_tokens=1024)
    memory.content = rewritten
    memory.distortion_level = "conflate"
    log.debug("Conflate applied to memory %s", memory.id)
    return memory
