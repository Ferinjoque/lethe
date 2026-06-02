"""Tests for the God API interventions."""
from __future__ import annotations

import pytest
from lethe.god.interventions import GodAPI
from lethe.llm.embeddings import MockEmbedder
from lethe.memory.store import MemoryStore
from lethe.persistence.db import init_db
from lethe.social.graph import SocialGraph
from lethe.social.rumor import RumorTracker


@pytest.fixture
def db():
    conn = init_db(":memory:")
    conn.execute("INSERT INTO agents (id, name) VALUES ('alice', 'Alice')")
    conn.execute("INSERT INTO agents (id, name) VALUES ('bob', 'Bob')")
    conn.commit()
    yield conn
    conn.close()


@pytest.fixture
def god(db):
    return GodAPI(db, MockEmbedder())


# ---------------------------------------------------------------------------
# Whisper
# ---------------------------------------------------------------------------

def test_whisper_creates_memory(god, db):
    mem = god.whisper("alice", "Bob stole the bread last winter.", tick=1)
    store = MemoryStore(db)
    fetched = store.get(mem.id)
    assert fetched is not None
    assert fetched.content == "Bob stole the bread last winter."


def test_whisper_source_is_god(god, db):
    mem = god.whisper("alice", "A secret.", tick=1)
    store = MemoryStore(db)
    fetched = store.get(mem.id)
    assert fetched.source == "god"


def test_whisper_uses_provided_importance(god, db):
    mem = god.whisper("alice", "Important!", tick=1, importance=9.5)
    store = MemoryStore(db)
    fetched = store.get(mem.id)
    assert abs(fetched.importance - 9.5) < 1e-5


def test_whisper_logs_event(god, db):
    god.whisper("alice", "Secret message", tick=5)
    rows = db.execute("SELECT * FROM world_events WHERE event_type='god'").fetchall()
    assert len(rows) == 1
    assert "alice" in rows[0]["participants"]


# ---------------------------------------------------------------------------
# Introduce stranger
# ---------------------------------------------------------------------------

def test_introduce_stranger_creates_agent(god, db):
    agent = god.introduce_stranger("Vex", tick=1)
    row = db.execute("SELECT * FROM agents WHERE name='Vex'").fetchone()
    assert row is not None


def test_introduce_stranger_with_personality(god, db):
    agent = god.introduce_stranger("Vex", personality={"openness": 0.9}, tick=1)
    import json
    row = db.execute("SELECT personality FROM agents WHERE id=?", (agent.id,)).fetchone()
    p = json.loads(row["personality"])
    assert abs(p["openness"] - 0.9) < 1e-5


def test_introduce_stranger_idempotent(god, db):
    god.introduce_stranger("Vex", tick=1)
    god.introduce_stranger("Vex", tick=2)   # INSERT OR IGNORE — should not raise
    rows = db.execute("SELECT * FROM agents WHERE name='Vex'").fetchall()
    assert len(rows) == 1


# ---------------------------------------------------------------------------
# Scarcity event
# ---------------------------------------------------------------------------

def test_scarcity_plants_memories_in_all_agents(god, db):
    god.scarcity_event("food", severity=0.8, tick=3)
    store = MemoryStore(db)
    alice_mems = store.all_for_agent("alice")
    bob_mems = store.all_for_agent("bob")
    assert len(alice_mems) == 1
    assert len(bob_mems) == 1


def test_scarcity_high_severity_high_importance(god, db):
    god.scarcity_event("water", severity=1.0, tick=1)
    store = MemoryStore(db)
    mem = store.all_for_agent("alice")[0]
    assert mem.importance > 8.0


def test_scarcity_low_severity_lower_importance(god, db):
    god.scarcity_event("wood", severity=0.0, tick=1)
    store = MemoryStore(db)
    mem = store.all_for_agent("alice")[0]
    assert mem.importance < 7.0


def test_scarcity_negative_valence(god, db):
    god.scarcity_event("food", severity=0.5, tick=1)
    store = MemoryStore(db)
    mem = store.all_for_agent("alice")[0]
    assert mem.emotional_valence < 0.0


def test_scarcity_targeted_agents(god, db):
    god.scarcity_event("grain", severity=0.5, tick=1, affected_agents=["alice"])
    store = MemoryStore(db)
    assert len(store.all_for_agent("alice")) == 1
    assert len(store.all_for_agent("bob")) == 0


# ---------------------------------------------------------------------------
# Nudge relationship
# ---------------------------------------------------------------------------

def test_nudge_changes_trust(god, db):
    god.nudge_relationship("alice", "bob", tick=1, delta_trust=0.2)
    sg = SocialGraph(db)
    rel = sg.get("alice", "bob")
    assert rel.trust > 0.5


def test_nudge_negative_trust(god, db):
    god.nudge_relationship("alice", "bob", tick=1, delta_trust=-0.3)
    sg = SocialGraph(db)
    rel = sg.get("alice", "bob")
    assert rel.trust < 0.5


# ---------------------------------------------------------------------------
# Plant rumor
# ---------------------------------------------------------------------------

def test_plant_rumor_creates_rumor(god, db):
    god.plant_rumor("alice", "Bob cheats at cards.", tick=1)
    rt = RumorTracker(db)
    rumors = rt.all()
    assert len(rumors) == 1
    assert "Bob cheats" in rumors[0].original_content


# ---------------------------------------------------------------------------
# Reveal truth
# ---------------------------------------------------------------------------

def test_reveal_truth_high_importance(god, db):
    mem = god.reveal_truth("alice", "The truth is out.", tick=1)
    store = MemoryStore(db)
    fetched = store.get(mem.id)
    assert fetched.importance >= 8.0
    assert fetched.emotional_valence > 0.0
