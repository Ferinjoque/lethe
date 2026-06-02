"""Emergent religion — doctrine crystallisation and ritual detection.

When detect_proto_myth() finds a shared belief held by ≥ 3 agents, this
module:
  1. Calls the LLM once (gated by cost guard) to give the doctrine a name in
     the style of a recovered historical text.
  2. Persists the doctrine to the `doctrines` table.
  3. Marks town meetings involving all believers as rituals.

One LLM call fires at most once per proto-myth (deduplicated by proposition
prefix).  It is gated by the router's cost guard, so if OpenAI is over the
daily cap the naming falls back to a deterministic template instead.
"""
from __future__ import annotations

import json
import logging
import sqlite3
import uuid
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from ..llm.router import LLMRouter

log = logging.getLogger(__name__)


async def maybe_crystallise_doctrine(
    conn: sqlite3.Connection,
    proto_myth: dict,
    router: "LLMRouter",
    tick: int,
) -> dict | None:
    """If the proto-myth hasn't been named yet, name it and persist it.

    Returns the doctrine dict if newly created, else None.
    """
    proposition = proto_myth.get("proposition", "")
    key = proposition[:60].lower()

    # Deduplicate: don't re-name an existing doctrine
    existing = conn.execute(
        "SELECT id FROM doctrines WHERE LOWER(SUBSTR(proposition,1,60))=?",
        (key,),
    ).fetchone()
    if existing:
        return None

    # Name the doctrine
    name = await _name_doctrine(proposition, proto_myth, router)

    doctrine_id = str(uuid.uuid4())
    believers_json = json.dumps(proto_myth.get("believers", []))
    conn.execute(
        """
        INSERT INTO doctrines
            (id, name, proposition, believers, formed_tick, is_god_attributed, ritual_count)
        VALUES (?, ?, ?, ?, ?, ?, 0)
        """,
        (
            doctrine_id, name, proposition, believers_json, tick,
            1 if proto_myth.get("is_god_attribution") else 0,
        ),
    )
    conn.commit()

    log.info(
        "Doctrine crystallised at tick %d: %r (god_attr=%s, believers=%d)",
        tick, name, proto_myth.get("is_god_attribution"),
        len(proto_myth.get("believers", [])),
    )
    return {
        "id": doctrine_id,
        "name": name,
        "proposition": proposition,
        "believers": proto_myth.get("believers", []),
        "formed_tick": tick,
        "is_god_attributed": proto_myth.get("is_god_attribution", False),
    }


async def _name_doctrine(
    proposition: str,
    proto_myth: dict,
    router: "LLMRouter",
) -> str:
    """LLM gives the shared belief a sacred name (one call, never retried)."""
    god_line = (
        " The villagers believe this truth was revealed by an unseen force or deity."
        if proto_myth.get("is_god_attribution") else ""
    )
    prompt = (
        f"A group of villagers in a small medieval settlement have come to share this belief:\n"
        f'"{proposition}"\n\n'
        f"{god_line}\n"
        "Give this shared belief a short sacred name — 2 to 4 words — in the style of "
        "a recovered historical doctrine or folk creed. "
        "Respond with ONLY the name, nothing else. No punctuation after the name."
    )
    try:
        name = await router.system_complete(
            "You name folk doctrines in the style of recovered medieval texts. "
            "Reply with only the name.",
            prompt,
            max_tokens=32,
        )
        name = name.strip().strip('"').strip("'").strip()[:80]
        if not name or len(name) < 3:
            raise ValueError("empty name")
        return name
    except Exception as exc:
        log.debug("Doctrine naming fallback: %s", exc)
        # Deterministic fallback — no LLM cost
        words = proposition.split()
        key_word = next(
            (w for w in words if len(w) > 4 and w[0].isupper()), words[0] if words else "Truth"
        )
        return f"The Doctrine of {key_word}"


def increment_ritual_count(conn: sqlite3.Connection, proposition_key: str) -> None:
    """Increment ritual_count for a doctrine when a town meeting is a ritual."""
    conn.execute(
        "UPDATE doctrines SET ritual_count = ritual_count + 1 "
        "WHERE LOWER(SUBSTR(proposition,1,60))=?",
        (proposition_key[:60].lower(),),
    )
    conn.commit()


def all_doctrines(conn: sqlite3.Connection) -> list[dict]:
    """Return all doctrines, newest first."""
    rows = conn.execute(
        "SELECT * FROM doctrines ORDER BY formed_tick DESC"
    ).fetchall()
    result = []
    for r in rows:
        d = dict(r)
        try:
            d["believers"] = json.loads(d.get("believers") or "[]")
        except Exception:
            d["believers"] = []
        result.append(d)
    return result
