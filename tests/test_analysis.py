"""Tests for the deterministic narrative-arc / emergence analysis."""
from __future__ import annotations

import json
import uuid

import pytest

from lethe.persistence.db import init_db
from lethe.world.analysis import compute_emergence, detect_arc


@pytest.fixture
def conn():
    c = init_db(":memory:")
    yield c
    c.close()


def _agent(conn, aid, loc="town_square"):
    conn.execute("INSERT INTO agents (id, name, current_location) VALUES (?,?,?)",
                 (aid, aid.title(), loc))


def _memory(conn, aid, *, distortion="none", valence=0.0, fidelity=1.0):
    conn.execute(
        "INSERT INTO memories (id, agent_id, content, created_tick, last_accessed_tick, "
        "importance, fidelity, emotional_valence, distortion_level) VALUES (?,?,?,?,?,?,?,?,?)",
        (str(uuid.uuid4()), aid, "m", 1, 1, 5.0, fidelity, valence, distortion),
    )


def _rel(conn, a, b, trust=0.5):
    lo, hi = sorted([a, b])
    conn.execute("INSERT INTO relationships (agent_a, agent_b, trust) VALUES (?,?,?)",
                 (lo, hi, trust))


def _rumour(conn, hops=0):
    muts = json.dumps([{"to": "x", "tick": i} for i in range(hops)])
    conn.execute("INSERT INTO rumors (id, origin_agent, origin_tick, original_content, mutations) "
                 "VALUES (?,?,?,?,?)", (str(uuid.uuid4()), "a", 0, "c", muts))


# ── emergence components ─────────────────────────────────────────
def test_empty_world_zero_emergence(conn):
    em = compute_emergence(conn)
    assert em.score == 0.0
    assert em.distortion_rate == 0.0
    assert em.rumour_depth == 0.0


def test_distortion_rate(conn):
    _agent(conn, "alice")
    _memory(conn, "alice", distortion="none")
    _memory(conn, "alice", distortion="drift")
    _memory(conn, "alice", distortion="misattribute")
    conn.commit()
    em = compute_emergence(conn)
    assert em.distortion_rate == pytest.approx(2 / 3)
    assert em.score > 0


def test_trust_divergence(conn):
    _agent(conn, "alice"); _agent(conn, "bob")
    _rel(conn, "alice", "bob", trust=1.0)   # max divergence from 0.5
    conn.commit()
    em = compute_emergence(conn)
    assert em.trust_divergence == pytest.approx(1.0)


def test_rumour_depth_saturates(conn):
    _rumour(conn, hops=12)   # deep
    conn.commit()
    em = compute_emergence(conn)
    assert em.rumour_depth == 1.0


def test_location_entropy_all_together_is_zero(conn):
    for a in ("alice", "bob", "carol"):
        _agent(conn, a, loc="tavern")
    conn.commit()
    assert compute_emergence(conn).location_entropy == 0.0


def test_location_entropy_spread_is_high(conn):
    for a, loc in [("alice", "bakery"), ("bob", "farm"), ("carol", "tavern")]:
        _agent(conn, a, loc=loc)
    conn.commit()
    assert compute_emergence(conn).location_entropy == pytest.approx(1.0)


def test_emergence_as_dict_shape(conn):
    d = compute_emergence(conn).as_dict()
    assert "score" in d and "components" in d
    assert set(d["components"]) == {"distortion_rate", "rumour_depth",
                                    "trust_divergence", "location_entropy"}


# ── arc classification branches ──────────────────────────────────
def test_arc_quiet_by_default(conn):
    _agent(conn, "alice"); _agent(conn, "bob")
    _rel(conn, "alice", "bob", trust=0.5)
    conn.commit()
    assert detect_arc(conn)["arc"] == "quiet"


def test_arc_paranoia_spiral(conn):
    _agent(conn, "alice"); _agent(conn, "bob")
    _rel(conn, "alice", "bob", trust=0.3)   # low trust
    for _ in range(7):
        _memory(conn, "alice", distortion="misattribute", valence=-0.5)
    for _ in range(3):
        _memory(conn, "alice", distortion="none")
    conn.commit()
    assert detect_arc(conn)["arc"] == "paranoia_spiral"


def test_arc_information_cascade(conn):
    _agent(conn, "alice")
    _rumour(conn, hops=4)   # depth >= 0.5
    conn.commit()
    assert detect_arc(conn)["arc"] == "information_cascade"


def test_arc_conflict_building(conn):
    _agent(conn, "alice"); _agent(conn, "bob")
    _rel(conn, "alice", "bob", trust=0.35)   # falling trust, no heavy distortion
    _memory(conn, "alice", distortion="none")
    conn.commit()
    assert detect_arc(conn)["arc"] == "conflict_building"


def test_arc_resolution(conn):
    _agent(conn, "alice"); _agent(conn, "bob")
    _rel(conn, "alice", "bob", trust=0.75)   # high trust, low distortion
    _memory(conn, "alice", distortion="none")
    conn.commit()
    assert detect_arc(conn)["arc"] == "resolution"


def test_arc_has_label_and_detail(conn):
    _agent(conn, "alice")
    conn.commit()
    out = detect_arc(conn)
    assert "label" in out and "detail" in out and "emergence" in out
