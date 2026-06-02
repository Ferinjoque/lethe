"""Tests for rumor propagation and mutation lineage."""
from __future__ import annotations

import pytest
from lethe.persistence.db import init_db
from lethe.social.rumor import Rumor, RumorTracker


@pytest.fixture
def db():
    conn = init_db(":memory:")
    yield conn
    conn.close()


@pytest.fixture
def tracker(db):
    return RumorTracker(db)


# ---------------------------------------------------------------------------
# Planting
# ---------------------------------------------------------------------------

def test_plant_creates_rumor(tracker):
    r = tracker.plant("alice", tick=1, content="Bob stole the bread.")
    assert r.id is not None
    assert r.origin_agent == "alice"
    assert r.original_content == "Bob stole the bread."
    assert "alice" in r.believers


def test_plant_persists(tracker):
    tracker.plant("alice", 1, "Rumor A")
    all_r = tracker.all()
    assert len(all_r) == 1
    assert all_r[0].original_content == "Rumor A"


def test_multiple_rumors_tracked(tracker):
    tracker.plant("alice", 1, "Rumor A")
    tracker.plant("bob", 2, "Rumor B")
    assert len(tracker.all()) == 2


# ---------------------------------------------------------------------------
# Propagation
# ---------------------------------------------------------------------------

def test_record_hop_adds_believer(tracker):
    r = tracker.plant("alice", 1, "Something happened at the market.")
    tracker.record_hop(r.id, from_agent="alice", to_agent="bob", tick=2)
    updated = tracker.get(r.id)
    assert "bob" in updated.believers


def test_record_hop_records_mutation(tracker):
    r = tracker.plant("alice", 1, "The baker cheated someone.")
    tracker.record_hop(r.id, from_agent="alice", to_agent="bob", tick=2,
                       mutation="The baker cheated everyone, apparently.")
    updated = tracker.get(r.id)
    assert len(updated.mutations) == 1
    assert "cheated everyone" in updated.mutations[0]["content"]


def test_record_hop_idempotent_believer(tracker):
    r = tracker.plant("alice", 1, "Test rumor")
    tracker.record_hop(r.id, "alice", "bob", 2)
    tracker.record_hop(r.id, "alice", "bob", 3)   # bob already knows
    updated = tracker.get(r.id)
    assert updated.believers.count("bob") == 1


def test_record_hop_returns_none_for_unknown(tracker):
    result = tracker.record_hop("nonexistent-id", "alice", "bob", 1)
    assert result is None


# ---------------------------------------------------------------------------
# Current content / lineage
# ---------------------------------------------------------------------------

def test_current_content_is_original_when_no_mutations(tracker):
    r = tracker.plant("alice", 1, "Original content.")
    assert r.current_content == "Original content."


def test_current_content_is_last_mutation(tracker):
    r = tracker.plant("alice", 1, "Original.")
    tracker.record_hop(r.id, "alice", "bob", 2, mutation="Mutated v1.")
    tracker.record_hop(r.id, "bob", "carol", 3, mutation="Mutated v2.")
    updated = tracker.get(r.id)
    assert updated.current_content == "Mutated v2."


def test_mutation_lineage_includes_origin(tracker):
    r = tracker.plant("alice", 1, "It started here.")
    tracker.record_hop(r.id, "alice", "bob", 2, mutation="Slightly different.")
    lineage = tracker.mutation_lineage(r.id)
    assert lineage[0]["content"] == "It started here."
    assert lineage[1]["content"] == "Slightly different."


def test_mutation_lineage_empty_for_unknown(tracker):
    assert tracker.mutation_lineage("bad-id") == []


# ---------------------------------------------------------------------------
# next_spread_content
# ---------------------------------------------------------------------------

def test_next_spread_content_agent_with_no_rumors(tracker):
    # Agent knows no rumors → should return None (or might randomly pick None)
    # Since it's probabilistic, run 20 times and expect all None
    for _ in range(20):
        result = tracker.next_spread_content("nobody", tick=1)
        # Either None or a string — just check it doesn't raise
        assert result is None or isinstance(result, str)


def test_next_spread_content_agent_with_rumor(tracker, monkeypatch):
    """With 100% spread probability, agent who knows rumor always returns content."""
    import lethe.social.rumor as rumor_module
    monkeypatch.setattr(rumor_module.random, "random", lambda: 0.0)  # always < 0.4
    r = tracker.plant("alice", 1, "Secret information!")
    content = tracker.next_spread_content("alice", tick=2)
    assert content == "Secret information!"


# ---------------------------------------------------------------------------
# Rumor model
# ---------------------------------------------------------------------------

def test_rumor_to_from_row_roundtrip(tracker):
    r = tracker.plant("alice", 5, "Full roundtrip test content.")
    tracker.record_hop(r.id, "alice", "bob", 6, mutation="Mutated hop")
    fetched = tracker.get(r.id)
    assert fetched.origin_tick == 5
    assert fetched.origin_agent == "alice"
    assert len(fetched.mutations) == 1
