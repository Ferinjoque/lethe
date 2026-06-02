"""Tests for memory models, retrieval scoring, and the MemoryStore."""
from __future__ import annotations

import math
import numpy as np
import pytest

from lethe.memory.models import Memory, THRESHOLD_DRIFT, THRESHOLD_MISATTRIBUTE, THRESHOLD_CONFLATE
from lethe.memory.retrieval import score_memory, rank_memories
from lethe.memory.store import MemoryStore
from lethe.persistence.db import init_db


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------

@pytest.fixture
def db():
    conn = init_db(":memory:")
    conn.execute("INSERT INTO agents (id, name) VALUES ('alice', 'Alice')")
    conn.execute("INSERT INTO agents (id, name) VALUES ('bob', 'Bob')")
    conn.commit()
    yield conn
    conn.close()


@pytest.fixture
def store(db):
    return MemoryStore(db)


def make_memory(agent_id="alice", content="test", tick=0, importance=5.0,
                fidelity=1.0, valence=0.0, embedding=None) -> Memory:
    return Memory(
        agent_id=agent_id,
        content=content,
        created_tick=tick,
        last_accessed_tick=tick,
        importance=importance,
        fidelity=fidelity,
        emotional_valence=valence,
        embedding=embedding,
    )


# ---------------------------------------------------------------------------
# Memory model tests
# ---------------------------------------------------------------------------

def test_memory_has_uuid_id():
    m = make_memory()
    assert len(m.id) == 36  # UUID4 format


def test_embedding_roundtrip():
    v = np.random.default_rng(42).random(384).astype(np.float32)
    m = make_memory(embedding=v)
    b = m.embedding_bytes()
    recovered = Memory.embedding_from_bytes(b)
    assert np.allclose(v, recovered)


def test_decay_fidelity_decreases_over_time():
    m = make_memory(fidelity=1.0, importance=5.0)
    f10 = m.decay_fidelity(10)
    f100 = m.decay_fidelity(100)
    assert f100 < f10 < 1.0


def test_high_importance_decays_slower():
    m_low = make_memory(importance=1.0)
    m_high = make_memory(importance=9.0)
    f_low = m_low.decay_fidelity(100)
    f_high = m_high.decay_fidelity(100)
    assert f_high > f_low


def test_emotional_valence_slows_decay():
    m_neutral = make_memory(valence=0.0)
    m_emotional = make_memory(valence=1.0)  # max positive emotion
    f_neutral = m_neutral.decay_fidelity(100)
    f_emotional = m_emotional.decay_fidelity(100)
    assert f_emotional > f_neutral


def test_fidelity_never_goes_negative():
    m = make_memory(fidelity=0.001, importance=1.0)
    assert m.decay_fidelity(100_000) >= 0.0


def test_distortion_stage_none_when_high_fidelity():
    m = make_memory(fidelity=0.9)
    assert m.distortion_stage() == "none"


def test_distortion_stage_drift():
    m = make_memory(fidelity=THRESHOLD_DRIFT - 0.01)
    assert m.distortion_stage() == "drift"


def test_distortion_stage_misattribute():
    m = make_memory(fidelity=THRESHOLD_MISATTRIBUTE - 0.01)
    assert m.distortion_stage() == "misattribute"


def test_distortion_stage_conflate():
    m = make_memory(fidelity=THRESHOLD_CONFLATE - 0.01)
    assert m.distortion_stage() == "conflate"


# ---------------------------------------------------------------------------
# Retrieval scoring tests
# ---------------------------------------------------------------------------

def test_score_is_positive():
    m = make_memory()
    assert score_memory(m, current_tick=0) > 0


def test_recent_memory_scores_higher_than_old():
    m_recent = make_memory(tick=90)
    m_old = make_memory(tick=0)
    current = 100
    assert score_memory(m_recent, current) > score_memory(m_old, current)


def test_important_memory_scores_higher():
    m_high = make_memory(importance=9.0, tick=0)
    m_low = make_memory(importance=1.0, tick=0)
    # Use same tick so recency is equal; no embedding so relevance=0
    assert score_memory(m_high, current_tick=0) > score_memory(m_low, current_tick=0)


def test_low_fidelity_penalises_score():
    m_full = make_memory(fidelity=1.0)
    m_degraded = make_memory(fidelity=0.1)
    assert score_memory(m_full, 0) > score_memory(m_degraded, 0)


def test_relevant_embedding_boosts_score():
    from lethe.llm.embeddings import MockEmbedder
    e = MockEmbedder()
    query = e.embed_one("Alice stole bread")
    v_relevant = e.embed_one("Alice stole bread")      # cosine ~1
    v_irrelevant = e.embed_one("The weather is nice today and sunny")

    m_rel = make_memory(embedding=v_relevant)
    m_irr = make_memory(embedding=v_irrelevant)
    assert score_memory(m_rel, 0, query) > score_memory(m_irr, 0, query)


def test_rank_memories_returns_top_k():
    memories = [make_memory(tick=i) for i in range(20)]
    ranked = rank_memories(memories, current_tick=20, top_k=5)
    assert len(ranked) == 5


def test_rank_memories_descending_order():
    memories = [make_memory(tick=i, importance=i * 0.5) for i in range(10)]
    ranked = rank_memories(memories, current_tick=10, top_k=10)
    scores = [score_memory(m, 10) for m in ranked]
    assert scores == sorted(scores, reverse=True)


def test_rank_empty_list():
    assert rank_memories([], current_tick=0) == []


# ---------------------------------------------------------------------------
# MemoryStore tests
# ---------------------------------------------------------------------------

def test_store_add_and_count(store):
    m = make_memory()
    store.add(m)
    assert store.count("alice") == 1


def test_store_get_by_id(store):
    m = make_memory(content="unique content here")
    store.add(m)
    fetched = store.get(m.id)
    assert fetched is not None
    assert fetched.content == "unique content here"


def test_store_get_nonexistent_returns_none(store):
    assert store.get("does-not-exist") is None


def test_store_all_for_agent(store):
    store.add(make_memory(agent_id="alice", content="a1"))
    store.add(make_memory(agent_id="alice", content="a2"))
    store.add(make_memory(agent_id="bob", content="b1"))
    assert len(store.all_for_agent("alice")) == 2
    assert len(store.all_for_agent("bob")) == 1


def test_store_update_changes_content(store):
    m = make_memory(content="original")
    store.add(m)
    m.content = "distorted version"
    m.fidelity = 0.5
    store.update(m)
    fetched = store.get(m.id)
    assert fetched.content == "distorted version"
    assert abs(fetched.fidelity - 0.5) < 1e-6


def test_store_retrieve_increments_access(store):
    m = make_memory(tick=0)
    store.add(m)
    result = store.retrieve("alice", current_tick=1)
    assert result[0].access_count == 1


def test_store_retrieve_respects_top_k(store):
    for i in range(15):
        store.add(make_memory(content=f"memory {i}", tick=i))
    result = store.retrieve("alice", current_tick=15, top_k=5)
    assert len(result) <= 5


def test_store_apply_decay_reduces_fidelity(store, db):
    m = make_memory(fidelity=1.0, importance=1.0)  # low importance = faster decay
    store.add(m)
    changed = store.apply_decay(current_tick=10_000)  # big elapsed time
    assert len(changed) == 1
    fetched = store.get(m.id)
    assert fetched.fidelity < 1.0


def test_store_embedding_persists(store):
    from lethe.llm.embeddings import MockEmbedder
    v = MockEmbedder().embed_one("embedded text")
    m = make_memory(embedding=v)
    store.add(m)
    fetched = store.get(m.id)
    assert fetched.embedding is not None
    assert np.allclose(v, fetched.embedding)
