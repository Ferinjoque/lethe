"""While-you-were-away digest.

Generates a short narrative summary of world events between two ticks.
Called when an observer reconnects to the simulation after being away.
"""
from __future__ import annotations

import json
import sqlite3
from dataclasses import dataclass

from ..llm.router import LLMRouter
from ..world.clock import SimClock

_SYSTEM = (
    "You are a village chronicler. Write a vivid, compact narrative (3–5 sentences) "
    "summarising what happened in the village during the period described. "
    "Write in past tense, third person. Mention specific names and events. "
    "Highlight any conflicts, gossip, surprising moments, or changes in relationships. "
    "Do not list events bullet-point style — weave them into a story."
)


@dataclass
class DigestResult:
    from_tick: int
    to_tick: int
    event_count: int
    narrative: str
    highlights: list[str]   # raw event contents for reference


async def generate_digest(
    conn: sqlite3.Connection,
    router: LLMRouter,
    from_tick: int = 0,
    max_events: int = 40,
) -> DigestResult:
    """Generate a narrative digest of events from from_tick to current tick."""
    clock = SimClock(conn)
    current_tick = clock.tick

    rows = conn.execute(
        """
        SELECT tick, event_type, participants, content
        FROM world_events
        WHERE tick > ? AND event_type != 'heartbeat'
        ORDER BY tick ASC
        LIMIT ?
        """,
        (from_tick, max_events),
    ).fetchall()

    if not rows:
        return DigestResult(
            from_tick=from_tick,
            to_tick=current_tick,
            event_count=0,
            narrative="Nothing happened while you were away. The village rests.",
            highlights=[],
        )

    # Build event summary for the LLM
    event_lines: list[str] = []
    highlights: list[str] = []
    for row in rows:
        etype = row["event_type"]
        content = row["content"]
        tick = row["tick"]
        participants = json.loads(row["participants"] or "[]")

        if etype == "dialogue":
            line = f"Tick {tick}: {content[:120]}"
        elif etype == "distortion":
            line = f"Tick {tick} [memory warped]: {content[:100]}"
        elif etype == "consolidation":
            line = f"Tick {tick} [reflection]: {content[:100]}"
        elif etype == "god":
            line = f"Tick {tick} [hidden force]: {content[:100]}"
        else:
            line = f"Tick {tick} [{etype}]: {content[:100]}"

        event_lines.append(line)
        highlights.append(content[:150])

    events_text = "\n".join(event_lines)
    prompt = (
        f"The village ran from tick {from_tick} to tick {current_tick} "
        f"({current_tick - from_tick} time steps) while the observer was away.\n\n"
        f"Events that occurred:\n{events_text}\n\n"
        "Write the chronicle."
    )

    narrative = await router.system_complete(_SYSTEM, prompt, max_tokens=1024)

    return DigestResult(
        from_tick=from_tick,
        to_tick=current_tick,
        event_count=len(rows),
        narrative=narrative,
        highlights=highlights[:10],
    )
