"""Async message system — agents can send letters to non-co-located agents.

Messages bridge the physical proximity constraint: an agent can reach out to
someone they cannot visit right now. This creates asynchronous social dynamics
and lets influence flow across the village even when agents don't co-locate.

Mechanics:
  - Each tick, each agent has a SEND_CHANCE chance of drafting a message.
  - Target: the non-co-located agent they most want to reach (based on memories
    + relationships) — uses the same intent-picking logic as directed visits.
  - Content: one LLM call generates the letter (reuses the system prompt).
  - Delivery: 1-tick delay. Fidelity decreases slightly in transit
    (FIDELITY_LOSS_RANGE) — as if words were imperfectly transcribed.
  - On delivery: both sender and recipient form memories of the exchange.
  - Avoidant agents are less likely to send; displaced agents send more often.
"""
from __future__ import annotations

import json
import random
import sqlite3
import uuid
from typing import TYPE_CHECKING

from ..agents.models import Agent
from ..memory.models import Memory
from ..memory.store import MemoryStore

if TYPE_CHECKING:
    from ..llm.router import LLMRouter
    from ..llm.embeddings import MockEmbedder

SEND_CHANCE = 0.08          # base chance per agent per tick to send a message
FIDELITY_LOSS_MIN = 0.85    # minimum fidelity after transit
FIDELITY_LOSS_MAX = 0.97    # maximum fidelity after transit


def _fidelity_loss() -> float:
    return random.uniform(FIDELITY_LOSS_MIN, FIDELITY_LOSS_MAX)


async def maybe_send_message(
    agent: Agent,
    all_agents: list[Agent],
    tick: int,
    conn: sqlite3.Connection,
    router: "LLMRouter",
    embedder: "MockEmbedder",
    coping_style: str = "none",
) -> dict | None:
    """Maybe draft and queue a message from agent to a non-co-located agent.

    Returns the created message dict if one was sent, else None.
    """
    from ..memory.store import MemoryStore

    # Coping adjustment
    from .coping import RUMOUR_SPREAD_MULT  # displacement → more outreach
    mult = RUMOUR_SPREAD_MULT.get(coping_style, 1.0)
    if random.random() >= SEND_CHANCE * mult:
        return None

    # Pick a non-co-located recipient with highest familiarity
    others = [
        a for a in all_agents
        if a.id != agent.id and a.current_location != agent.current_location
    ]
    if not others:
        return None

    from ..social.graph import SocialGraph
    sg = SocialGraph(conn)
    best = max(
        others,
        key=lambda a: sg.get(agent.id, a.id).familiarity,
        default=None,
    )
    if best is None:
        return None

    rel = sg.get(agent.id, best.id)
    if rel.familiarity < 0.1:
        return None   # don't write to a stranger

    # Generate the letter
    store = MemoryStore(conn)
    query_emb = embedder.embed_one(f"writing to {best.name}")
    recent = store.retrieve(agent.id, tick, query_embedding=query_emb, top_k=4,
                            agent_valence=agent.valence)
    mem_text = "\n".join(f"- {m.content}" for m in recent) if recent else ""

    try:
        content = await router.system_complete(
            system=(
                agent.system_prompt(mem_text)
                + f"\nYou are writing a short message to {best.name}, who is not nearby."
            ),
            user=(
                f"Write a brief, personal message (2–3 sentences) to {best.name}. "
                "Write as if sending a note — direct, in your voice."
            ),
            max_tokens=256,
        )
    except Exception:
        return None

    msg_id = str(uuid.uuid4())
    fidelity = _fidelity_loss()
    conn.execute(
        """
        INSERT INTO messages
            (id, sender_id, recipient_id, content, sent_tick, delivered_tick,
             fidelity_at_send, fidelity_at_deliver)
        VALUES (?, ?, ?, ?, ?, ?, ?, ?)
        """,
        (msg_id, agent.id, best.id, content, tick, tick + 1, 1.0, fidelity),
    )
    conn.commit()

    return {
        "id": msg_id,
        "sender": agent.name,
        "recipient": best.name,
        "sender_id": agent.id,
        "recipient_id": best.id,
        "content": content,
        "sent_tick": tick,
        "fidelity": fidelity,
    }


def deliver_pending_messages(
    conn: sqlite3.Connection,
    tick: int,
    embedder,
) -> list[dict]:
    """Deliver any messages whose delivered_tick <= current tick.

    Both sender and recipient form memories from the exchange.
    Returns list of delivered message dicts.
    """
    store = MemoryStore(conn)
    rows = conn.execute(
        "SELECT * FROM messages WHERE delivered_tick <= ? AND delivered_tick IS NOT NULL",
        (tick,),
    ).fetchall()

    delivered = []
    for row in rows:
        msg = dict(row)
        fid = float(msg.get("fidelity_at_deliver") or 0.9)

        # Recipient memory: what they received (slightly degraded)
        recipient_content = msg["content"]
        if fid < 0.9:
            # Subtle fidelity signal: the message might feel slightly garbled
            recipient_content = msg["content"]  # content itself isn't altered — fidelity tracked separately

        # Sender memory — "I wrote to …"
        store.add(Memory(
            agent_id=msg["sender_id"],
            content=f"I sent a message to {msg.get('recipient_id', '?')}: \"{msg['content'][:80]}\"",
            embedding=embedder.embed_one(msg["content"]),
            created_tick=tick,
            last_accessed_tick=tick,
            importance=3.5,
            fidelity=1.0,
            source="witnessed",
        ))

        # Recipient memory — "I received a message from …"
        store.add(Memory(
            agent_id=msg["recipient_id"],
            content=f"I received a message: \"{recipient_content[:120]}\"",
            embedding=embedder.embed_one(recipient_content),
            created_tick=tick,
            last_accessed_tick=tick,
            importance=4.0,
            fidelity=fid,
            source=f"told_by:{msg['sender_id']}",
            provenance_chain=[msg["sender_id"]],
        ))

        # Mark delivered (set to NULL so we don't re-process)
        conn.execute(
            "UPDATE messages SET delivered_tick = NULL WHERE id=?", (msg["id"],)
        )
        conn.commit()
        delivered.append(msg)

    return delivered


def recent_messages(conn: sqlite3.Connection, limit: int = 20) -> list[dict]:
    """Return recent messages for the API."""
    rows = conn.execute(
        "SELECT * FROM messages ORDER BY sent_tick DESC LIMIT ?", (limit,)
    ).fetchall()
    return [dict(r) for r in rows]
