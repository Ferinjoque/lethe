"""What-if branching — fork the DB, apply a different intervention, compare outcomes.

Usage (via POST /world/whatif):
  {
    "fork_tick": 15,              # snapshot tick to branch from (nearest-or-before)
    "change": {                   # the hypothetical change to apply
      "type": "nudge",            # whisper | nudge | plant_rumor | scarcity | none
      "agent_id": "alice",
      "content": "...",           # for whisper / plant_rumor
      "importance": 8.0,          # for whisper
      "emotional_valence": -0.7,  # for whisper
      "agent_a": "alice",         # for nudge
      "agent_b": "bob",
      "delta_trust": -0.5,        # for nudge
      "resource": "grain",        # for scarcity
      "severity": 0.8,            # for scarcity
    },
    "simulate_ticks": 10,         # how many ticks to run forward (max 30 to cap cost)
  }

Returns a diff between the forked world and the baseline (current real world).
Uses the stub LLM (zero cost) for the hypothetical run.
"""
from __future__ import annotations

import asyncio
import json
import logging
import os
import shutil
import sqlite3
import tempfile
from typing import Any

log = logging.getLogger(__name__)

MAX_SIMULATE_TICKS = 30   # safety ceiling

# ── Metric snapshot (same fields as experiment.py) ──────────────────────────

def _metrics(conn: sqlite3.Connection) -> dict:
    from .analysis import compute_emergence, detect_arc, god_attribution_rate, detect_proto_myth

    em = compute_emergence(conn)
    arc = detect_arc(conn)["arc"]

    total_mems = conn.execute("SELECT COUNT(*) FROM memories").fetchone()[0] or 0
    dist_mems  = conn.execute(
        "SELECT COUNT(*) FROM memories WHERE distortion_level != 'none'"
    ).fetchone()[0] or 0
    mean_trust = conn.execute("SELECT AVG(trust) FROM relationships").fetchone()[0] or 0.5
    rumour_count = conn.execute("SELECT COUNT(*) FROM rumors").fetchone()[0] or 0

    try:
        belief_count = conn.execute("SELECT COUNT(*) FROM beliefs").fetchone()[0] or 0
    except Exception:
        belief_count = 0
    try:
        doctrine_count = conn.execute("SELECT COUNT(*) FROM doctrines").fetchone()[0] or 0
    except Exception:
        doctrine_count = 0

    proto = detect_proto_myth(conn)
    god_attr = god_attribution_rate(conn)

    return {
        "arc": arc,
        "emergence": round(em.score, 4),
        "distortion_rate": round(em.distortion_rate, 4),
        "rumour_depth": round(em.rumour_depth, 4),
        "trust_divergence": round(em.trust_divergence, 4),
        "location_entropy": round(em.location_entropy, 4),
        "total_memories": total_mems,
        "distorted_memories": dist_mems,
        "mean_trust": round(float(mean_trust), 4),
        "rumour_count": rumour_count,
        "belief_count": belief_count,
        "doctrine_count": doctrine_count,
        "proto_myth": proto is not None,
        "god_attribution_rate": round(god_attr, 4),
    }


def _diff(baseline: dict, forked: dict) -> dict:
    """Return {metric: {baseline, forked, delta}} for numeric fields."""
    result = {}
    for k in baseline:
        bv = baseline[k]
        fv = forked.get(k, bv)
        if isinstance(bv, (int, float)) and isinstance(fv, (int, float)):
            delta = round(fv - bv, 4)
            result[k] = {"baseline": bv, "forked": fv, "delta": delta}
        else:
            result[k] = {"baseline": bv, "forked": fv, "delta": None}
    return result


# ── Fork helpers ─────────────────────────────────────────────────────────────

def _checkpoint_wal(conn: sqlite3.Connection) -> None:
    """Force a WAL checkpoint so the DB file is consistent for copying."""
    try:
        conn.execute("PRAGMA wal_checkpoint(TRUNCATE)")
    except Exception:
        pass


def _fork_db(source_path: str, tmp_dir: str) -> str:
    """Copy the DB to a temp location and return the new path."""
    dest = os.path.join(tmp_dir, "fork.db")
    shutil.copy2(source_path, dest)
    # Copy WAL/SHM if they exist
    for ext in (".db-wal", ".db-shm"):
        src_sidecar = source_path + ext if not source_path.endswith(".db") else source_path[:-3] + ext
        dst_sidecar = dest[:-3] + ext
        if os.path.exists(src_sidecar):
            shutil.copy2(src_sidecar, dst_sidecar)
    return dest


def _restore_snapshot(conn: sqlite3.Connection, snapshot: dict) -> None:
    """Overwrite the fork DB's agent locations/state with snapshot data."""
    for agent in snapshot.get("agents", []):
        conn.execute(
            "UPDATE agents SET current_location=?, valence=?, arousal=?, state=? WHERE id=?",
            (agent["location"], agent.get("valence", 0), agent.get("arousal", 0.5),
             "idle", agent["id"]),
        )
    # Restore trust values
    for rel in snapshot.get("relationships", []):
        conn.execute(
            "UPDATE relationships SET trust=?, familiarity=? WHERE agent_a=? AND agent_b=?",
            (rel["trust"], rel["familiarity"], rel["a"], rel["b"]),
        )
    conn.commit()


# ── Main entry point ──────────────────────────────────────────────────────────

async def run_whatif(
    real_db_path: str,
    real_conn: sqlite3.Connection,
    fork_tick: int,
    change: dict,
    simulate_ticks: int,
) -> dict:
    """Fork at fork_tick, apply change, simulate forward, return diff."""
    from .snapshots import get_nearest_snapshot
    from ..persistence.db import get_connection, init_db
    from ..llm.embeddings import MockEmbedder
    from ..llm.providers import LLMResponse

    simulate_ticks = min(simulate_ticks, MAX_SIMULATE_TICKS)

    # 1. Get baseline metrics right now
    baseline_metrics = _metrics(real_conn)

    # 2. Get the snapshot at fork_tick
    snapshot = get_nearest_snapshot(real_conn, fork_tick)

    # 3. Checkpoint + fork the DB
    _checkpoint_wal(real_conn)
    tmp_dir = tempfile.mkdtemp(prefix="lethe_whatif_")
    try:
        fork_path = _fork_db(real_db_path, tmp_dir)
        fork_conn = get_connection(fork_path)

        # 4. Restore world state to the snapshot tick
        if snapshot:
            _restore_snapshot(fork_conn, snapshot)

        # 5. Apply the hypothetical intervention on the fork
        embedder = MockEmbedder()
        _apply_change(fork_conn, change, fork_tick, embedder)

        # 6. Run N ticks headless using the StubRouter
        from ..llm.router import LLMRouter
        from ..llm.providers import LLMResponse

        class _StubProv:
            name = "stub"; model = "stub-model"
            def can_call(self): return True
            def usage_report(self): return {"name": "stub", "available": True}
            async def complete(self, messages, max_tokens=1024, **_):
                return LLMResponse(content="The village is quiet.", provider="stub", model="stub-model", tokens_used=10)

        class _StubRouter(LLMRouter):
            def __init__(self): super().__init__([_StubProv()])
            def total_tokens_used(self): return 0
            def total_cost_usd(self): return 0.0
            def seed_cost(self, _): pass

        stub_router = _StubRouter()
        from .tick import TickEngine
        engine = TickEngine(fork_conn, stub_router, embedder)

        for _ in range(simulate_ticks):
            try:
                await engine.tick()
            except Exception as exc:
                log.debug("whatif tick error: %s", exc)
                break

        # 7. Collect forked metrics and diff
        forked_metrics = _metrics(fork_conn)
        fork_conn.close()

    finally:
        shutil.rmtree(tmp_dir, ignore_errors=True)

    return {
        "fork_tick": fork_tick,
        "simulate_ticks": simulate_ticks,
        "change": change,
        "baseline": baseline_metrics,
        "forked": forked_metrics,
        "diff": _diff(baseline_metrics, forked_metrics),
    }


def _apply_change(
    conn: sqlite3.Connection,
    change: dict,
    tick: int,
    embedder,
) -> None:
    """Apply one hypothetical intervention to the fork DB."""
    from ..god.interventions import GodAPI
    god = GodAPI(conn, embedder)
    ctype = change.get("type", "none")

    if ctype == "whisper":
        god.whisper(
            agent_id=change["agent_id"],
            content=change.get("content", "Something feels different."),
            tick=tick,
            importance=float(change.get("importance", 7.0)),
            emotional_valence=float(change.get("emotional_valence", 0.0)),
        )
    elif ctype == "nudge":
        god.nudge_relationship(
            agent_a=change["agent_a"],
            agent_b=change["agent_b"],
            tick=tick,
            delta_trust=float(change.get("delta_trust", 0.0)),
            delta_affection=float(change.get("delta_affection", 0.0)),
        )
    elif ctype == "plant_rumor":
        god.plant_rumor(
            origin_agent=change["agent_id"],
            content=change.get("content", "Something strange happened."),
            tick=tick,
        )
    elif ctype == "scarcity":
        god.scarcity_event(
            resource=change.get("resource", "grain"),
            severity=float(change.get("severity", 0.5)),
            tick=tick,
        )
    # "none" = run forward with no change (pure baseline comparison at fork_tick)
