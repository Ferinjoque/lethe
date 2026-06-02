"""Tests for distortion-spawned rumours (garbled memory becomes gossip)."""
from __future__ import annotations

import json
import uuid

import pytest

from lethe.config import settings
from lethe.llm.embeddings import MockEmbedder
from lethe.persistence.db import init_db
from lethe.world.tick import TickEngine


@pytest.fixture
def engine():
    conn = init_db(":memory:")
    conn.execute(
        "INSERT INTO agents (id, name, personality, current_location) "
        "VALUES ('alice', 'Alice', '{}', 'bakery')"
    )
    conn.execute("INSERT INTO world_state VALUES ('current_tick', '5')")
    conn.commit()
    eng = TickEngine(conn, None, MockEmbedder())   # router unused by spawn logic
    yield eng, conn
    conn.close()


def _agent(eng):
    return eng._load_agents()[0]


def _seed_rumor(conn, content):
    conn.execute(
        "INSERT INTO rumors (id, origin_agent, origin_tick, original_content, mutations, believers) "
        "VALUES (?,?,?,?,?,?)",
        (str(uuid.uuid4()), "alice", 0, content, "[]", json.dumps(["alice"])),
    )
    conn.commit()


def test_conflate_spawns_rumor(engine, monkeypatch):
    eng, conn = engine
    monkeypatch.setattr(settings, "distortion_rumor_chance", 1.0)
    assert len(eng._rumors.all()) == 0
    eng._maybe_spawn_rumor(_agent(eng), "conflate", "Bob did something terrible at midnight", tick=5)
    assert len(eng._rumors.all()) == 1
    # A world_event of type 'rumor' is logged for the stream
    types = [r["event_type"] for r in conn.execute("SELECT event_type FROM world_events").fetchall()]
    assert "rumor" in types


def test_misattribute_can_spawn(engine, monkeypatch):
    eng, _ = engine
    monkeypatch.setattr(settings, "distortion_rumor_chance", 1.0)
    eng._maybe_spawn_rumor(_agent(eng), "misattribute", "Someone took the grain", tick=5)
    assert len(eng._rumors.all()) == 1


def test_drift_never_spawns(engine, monkeypatch):
    eng, _ = engine
    monkeypatch.setattr(settings, "distortion_rumor_chance", 1.0)
    eng._maybe_spawn_rumor(_agent(eng), "drift", "vague detail", tick=5)
    assert len(eng._rumors.all()) == 0


def test_zero_chance_never_spawns(engine, monkeypatch):
    eng, _ = engine
    monkeypatch.setattr(settings, "distortion_rumor_chance", 0.0)
    eng._maybe_spawn_rumor(_agent(eng), "conflate", "garbled", tick=5)
    assert len(eng._rumors.all()) == 0


def test_cap_blocks_spawn(engine, monkeypatch):
    eng, conn = engine
    monkeypatch.setattr(settings, "distortion_rumor_chance", 1.0)
    monkeypatch.setattr(settings, "max_active_rumors", 2)
    _seed_rumor(conn, "rumour one")
    _seed_rumor(conn, "rumour two")
    eng._maybe_spawn_rumor(_agent(eng), "conflate", "a third distinct rumour", tick=5)
    assert len(eng._rumors.all()) == 2   # cap respected


def test_dedupe_near_identical(engine, monkeypatch):
    eng, conn = engine
    monkeypatch.setattr(settings, "distortion_rumor_chance", 1.0)
    content = "Bob was seen stealing grain from the communal store at night"
    _seed_rumor(conn, content)
    eng._maybe_spawn_rumor(_agent(eng), "conflate", content, tick=5)
    assert len(eng._rumors.all()) == 1   # same prefix → not duplicated
