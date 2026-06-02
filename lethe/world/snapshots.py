"""World snapshot writer and reader for the replay scrubber.

A snapshot is a lightweight JSON record of the world state at a given tick:
  - Agent positions, mood, and memory health
  - Pairwise relationship trust/familiarity
  - Agent beliefs (top 5 per agent)
  - Top active rumours

Written every SNAPSHOT_INTERVAL ticks by the TickEngine.
Read back by the replay API to re-render the map/graph at any past tick.
"""
from __future__ import annotations

import json
import sqlite3


SNAPSHOT_INTERVAL = 5   # write a snapshot every N ticks


def write_snapshot(conn: sqlite3.Connection, tick: int) -> None:
    """Capture and persist the current world state as a snapshot."""
    snapshot = _capture(conn, tick)
    conn.execute(
        "INSERT OR REPLACE INTO world_snapshots (tick, snapshot) VALUES (?, ?)",
        (tick, json.dumps(snapshot)),
    )
    conn.commit()


def _capture(conn: sqlite3.Connection, tick: int) -> dict:
    # Agents
    agent_rows = conn.execute(
        "SELECT id, name, current_location, valence, arousal, state FROM agents"
    ).fetchall()
    mem_rows = conn.execute(
        "SELECT agent_id, COUNT(*) AS n, AVG(fidelity) AS avg_fid FROM memories GROUP BY agent_id"
    ).fetchall()
    mem_stats = {r["agent_id"]: (r["n"], r["avg_fid"]) for r in mem_rows}

    agents = []
    for a in agent_rows:
        n, avg_fid = mem_stats.get(a["id"], (0, None))
        agents.append({
            "id": a["id"],
            "name": a["name"],
            "location": a["current_location"] or "town_square",
            "valence": round(float(a["valence"] or 0), 3),
            "arousal": round(float(a["arousal"] or 0.5), 3),
            "state": a["state"] or "idle",
            "memory_count": n,
            "avg_fidelity": round(avg_fid, 3) if avg_fid is not None else 1.0,
        })

    # Relationships
    rel_rows = conn.execute(
        "SELECT agent_a, agent_b, trust, familiarity FROM relationships"
    ).fetchall()
    relationships = [
        {
            "a": r["agent_a"], "b": r["agent_b"],
            "trust": round(float(r["trust"]), 3),
            "familiarity": round(float(r["familiarity"]), 3),
        }
        for r in rel_rows
    ]

    # Beliefs — top 3 per agent
    try:
        belief_rows = conn.execute(
            "SELECT agent_id, proposition, confidence FROM beliefs "
            "ORDER BY agent_id, confidence DESC"
        ).fetchall()
        by_agent: dict[str, list] = {}
        for b in belief_rows:
            by_agent.setdefault(b["agent_id"], []).append({
                "proposition": b["proposition"][:80],
                "confidence": round(float(b["confidence"]), 3),
            })
        beliefs = [
            {"agent_id": aid, "beliefs": bs[:3]}
            for aid, bs in by_agent.items()
        ]
    except Exception:
        beliefs = []

    # Top rumours
    try:
        rumour_rows = conn.execute(
            "SELECT id, original_content, mutations FROM rumors"
        ).fetchall()
        top_rumors = []
        for r in rumour_rows:
            try:
                hops = len(json.loads(r["mutations"] or "[]"))
            except Exception:
                hops = 0
            top_rumors.append({
                "id": r["id"],
                "content_preview": (r["original_content"] or "")[:60],
                "hop_count": hops,
            })
        top_rumors.sort(key=lambda x: x["hop_count"], reverse=True)
        top_rumors = top_rumors[:5]
    except Exception:
        top_rumors = []

    return {
        "tick": tick,
        "agents": agents,
        "relationships": relationships,
        "beliefs": beliefs,
        "top_rumors": top_rumors,
    }


def list_snapshot_ticks(conn: sqlite3.Connection) -> list[int]:
    """Return sorted list of all ticks for which a snapshot exists."""
    rows = conn.execute(
        "SELECT tick FROM world_snapshots ORDER BY tick ASC"
    ).fetchall()
    return [r["tick"] for r in rows]


def get_snapshot(conn: sqlite3.Connection, tick: int) -> dict | None:
    """Return the snapshot for the given tick, or None if not found."""
    row = conn.execute(
        "SELECT snapshot FROM world_snapshots WHERE tick=?", (tick,)
    ).fetchone()
    if not row:
        return None
    try:
        return json.loads(row["snapshot"])
    except Exception:
        return None


def get_nearest_snapshot(conn: sqlite3.Connection, tick: int) -> dict | None:
    """Return the snapshot at or before the given tick."""
    row = conn.execute(
        "SELECT snapshot FROM world_snapshots WHERE tick <= ? ORDER BY tick DESC LIMIT 1",
        (tick,),
    ).fetchone()
    if not row:
        return None
    try:
        return json.loads(row["snapshot"])
    except Exception:
        return None
