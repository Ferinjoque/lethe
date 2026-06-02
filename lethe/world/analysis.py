"""Emergent-narrative analysis — deterministic, no LLM cost.

Extended in Phase 5 with:
  detect_proto_myth(conn) → checks whether a shared belief about an unexplained
    event is held by ≥ 3 agents (confidence ≥ 0.45). If so, marks it as a
    proto-myth and (separately, in tick.py) triggers a doctrine-naming call.
  god_attribution_rate(conn) → fraction of god-seeded beliefs vs all beliefs,
    indicating how much the agents are attributing unexplained events to a
    supernatural cause (i.e. you).


Two read-only signals over the world state:

  compute_emergence(conn) → a 0..1 "emergence score": how far the world has
    drifted from a clean starting state. Components: memory distortion rate,
    rumour mutation depth, trust divergence from the 0.5 baseline, and the
    Shannon entropy of agent locations.

  detect_arc(conn) → classifies the current story into one of:
    paranoia_spiral · conflict_building · information_cascade · resolution ·
    isolation · quiet. Heuristic and explainable (every branch has a reason),
    so it is cheap to run on every poll and trivially unit-testable.

Both are pure functions of the DB snapshot — no randomness, no network.
"""
from __future__ import annotations

import json
import math
import sqlite3
from collections import Counter
from dataclasses import dataclass


def _scalar(conn: sqlite3.Connection, sql: str, args=()) -> float:
    row = conn.execute(sql, args).fetchone()
    val = row[0] if row else None
    return float(val) if val is not None else 0.0


def _distortion_rate(conn: sqlite3.Connection) -> float:
    total = _scalar(conn, "SELECT COUNT(*) FROM memories")
    if total <= 0:
        return 0.0
    distorted = _scalar(
        conn, "SELECT COUNT(*) FROM memories WHERE distortion_level != 'none'"
    )
    return distorted / total


def _rumour_depth(conn: sqlite3.Connection) -> float:
    """Mean hop depth across rumours, squashed to 0..1 (saturates around 6 hops)."""
    rows = conn.execute("SELECT mutations FROM rumors").fetchall()
    if not rows:
        return 0.0
    hops = []
    for r in rows:
        try:
            hops.append(len(json.loads(r[0] or "[]")))
        except (json.JSONDecodeError, TypeError):
            hops.append(0)
    if not hops:
        return 0.0
    mean = sum(hops) / len(hops)
    return min(1.0, mean / 6.0)


def _trust_divergence(conn: sqlite3.Connection) -> float:
    """Mean absolute deviation of trust from the 0.5 neutral baseline, scaled to 0..1."""
    rows = conn.execute("SELECT trust FROM relationships").fetchall()
    if not rows:
        return 0.0
    devs = [abs(float(r[0]) - 0.5) for r in rows]
    return min(1.0, (sum(devs) / len(devs)) / 0.5)


def _location_entropy(conn: sqlite3.Connection) -> float:
    """Normalised Shannon entropy of agent locations (0 = all together, 1 = maximally spread)."""
    rows = conn.execute("SELECT current_location FROM agents").fetchall()
    locs = [r[0] for r in rows if r[0]]
    n = len(locs)
    if n <= 1:
        return 0.0
    counts = Counter(locs)
    entropy = -sum((c / n) * math.log2(c / n) for c in counts.values())
    max_entropy = math.log2(min(n, len(counts))) if len(counts) > 1 else 1.0
    return min(1.0, entropy / max_entropy) if max_entropy > 0 else 0.0


@dataclass
class Emergence:
    score: float
    distortion_rate: float
    rumour_depth: float
    trust_divergence: float
    location_entropy: float

    def as_dict(self) -> dict:
        return {
            "score": round(self.score, 3),
            "components": {
                "distortion_rate": round(self.distortion_rate, 3),
                "rumour_depth": round(self.rumour_depth, 3),
                "trust_divergence": round(self.trust_divergence, 3),
                "location_entropy": round(self.location_entropy, 3),
            },
        }


def compute_emergence(conn: sqlite3.Connection) -> Emergence:
    d = _distortion_rate(conn)
    r = _rumour_depth(conn)
    t = _trust_divergence(conn)
    e = _location_entropy(conn)
    # Weighted blend — distortion and rumour mutation are the thesis, so they
    # carry the most weight; trust drift and dispersion round it out.
    score = 0.35 * d + 0.30 * r + 0.20 * t + 0.15 * e
    return Emergence(score=min(1.0, score), distortion_rate=d, rumour_depth=r,
                     trust_divergence=t, location_entropy=e)


# ── Proto-myth / emergent religion detection ─────────────────────────────────

def detect_proto_myth(conn: sqlite3.Connection) -> dict | None:
    """Return the first proto-myth if one exists, else None.

    A proto-myth is a belief about an unexplained / uncaused event held by
    ≥ 3 agents with confidence ≥ 0.45.  "Unexplained" = its source traces
    back to a god-whisper or a bad distortion (not a direct witnessed event).

    Returns {proposition, believers, avg_confidence, is_god_attribution}.
    """
    try:
        rows = conn.execute(
            """
            SELECT proposition, agent_id, confidence, source
            FROM beliefs
            WHERE confidence >= 0.45
            ORDER BY proposition, confidence DESC
            """
        ).fetchall()
    except Exception:
        return None   # beliefs table may not exist in older DBs

    if not rows:
        return None

    # Group by proposition prefix (first 60 chars) to cluster near-duplicates
    by_prop: dict[str, list[dict]] = {}
    for r in rows:
        key = r["proposition"][:60].lower()
        by_prop.setdefault(key, []).append({
            "proposition": r["proposition"],
            "agent_id": r["agent_id"],
            "confidence": float(r["confidence"]),
            "source": r["source"] or "",
        })

    for key, entries in by_prop.items():
        if len(entries) < 3:
            continue
        avg_conf = sum(e["confidence"] for e in entries) / len(entries)
        god_attributed = any("god" in e["source"] or "told_by" in e["source"] for e in entries)
        return {
            "proposition": entries[0]["proposition"],
            "believers": [e["agent_id"] for e in entries],
            "avg_confidence": round(avg_conf, 3),
            "is_god_attribution": god_attributed,
            "believer_count": len(entries),
        }
    return None


def god_attribution_rate(conn: sqlite3.Connection) -> float:
    """Fraction of beliefs traceable to god-seeded or distortion sources.

    0 = all beliefs are self-formed; 1 = everything traces to the invisible hand.
    """
    try:
        total = _scalar(conn, "SELECT COUNT(*) FROM beliefs")
        if total <= 0:
            return 0.0
        god_seeded = _scalar(
            conn,
            "SELECT COUNT(*) FROM beliefs WHERE source='god' OR source LIKE 'told_by:%'"
        )
        return min(1.0, god_seeded / total)
    except Exception:
        return 0.0


_ARC_LABELS = {
    "paranoia_spiral": "paranoia spiral",
    "conflict_building": "conflict building",
    "information_cascade": "information cascade",
    "resolution": "resolution",
    "isolation": "isolation",
    "quiet": "quiet",
}


def _recent_negative_valence(conn: sqlite3.Connection) -> float:
    """Fraction of recent memories carrying negative emotional valence."""
    total = _scalar(conn, "SELECT COUNT(*) FROM memories")
    if total <= 0:
        return 0.0
    neg = _scalar(conn, "SELECT COUNT(*) FROM memories WHERE emotional_valence < -0.15")
    return neg / total


def detect_arc(conn: sqlite3.Connection) -> dict:
    """Classify the emergent narrative. Returns {arc, label, detail, emergence}."""
    em = compute_emergence(conn)
    distortion = em.distortion_rate
    trust_div = em.trust_divergence
    rumour_depth = em.rumour_depth
    loc_entropy = em.location_entropy
    neg = _recent_negative_valence(conn)

    mean_trust = _scalar(conn, "SELECT AVG(trust) FROM relationships")
    has_rels = _scalar(conn, "SELECT COUNT(*) FROM relationships") > 0

    # Ordered by specificity — first matching branch wins.
    if distortion >= 0.30 and (mean_trust < 0.45 or neg >= 0.25):
        arc, detail = "paranoia_spiral", (
            f"{round(distortion*100)}% of memories distorted while trust erodes")
    elif rumour_depth >= 0.5:
        arc, detail = "information_cascade", "a rumour is spreading deep through the village"
    elif has_rels and mean_trust < 0.42:
        arc, detail = "conflict_building", "trust is falling between the villagers"
    elif loc_entropy >= 0.85:
        arc, detail = "isolation", "the villagers are scattering apart"
    elif has_rels and mean_trust > 0.6 and distortion < 0.15:
        arc, detail = "resolution", "trust is recovering and memories hold"
    else:
        arc, detail = "quiet", "the village is calm for now"

    proto_myth = detect_proto_myth(conn)
    god_attr   = god_attribution_rate(conn)

    return {
        "arc": arc,
        "label": _ARC_LABELS[arc],
        "detail": detail,
        "emergence": em.as_dict(),
        "proto_myth": proto_myth,
        "god_attribution_rate": round(god_attr, 3),
    }
