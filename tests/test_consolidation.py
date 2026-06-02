"""Tests for memory consolidation (the agent 'sleep' step)."""
from __future__ import annotations

import pytest
from lethe.memory.consolidation import maybe_consolidate, CONSOLIDATION_INTERVAL, MIN_MEMORIES_TO_CONSOLIDATE
from lethe.memory.models import Memory
from lethe.memory.store import MemoryStore
from lethe.persistence.db import init_db


class _MockRouter:
    async def system_complete(self, system, user, max_tokens=512):
        return "It has been a difficult week. Much happened that I must process."


@pytest.fixture
def db():
    conn = init_db(":memory:")
    conn.execute("INSERT INTO agents (id, name) VALUES ('alice', 'Alice')")
    conn.commit()
    yield conn
    conn.close()


@pytest.fixture
def store(db):
    return MemoryStore(db)


@pytest.fixture
def router():
    return _MockRouter()


def _add_memories(store, agent_id, n, tick=1):
    for i in range(n):
        store.add(Memory(
            agent_id=agent_id,
            content=f"Memory {i}: something happened today.",
            created_tick=tick,
            last_accessed_tick=tick,
            importance=5.0 + (i % 3),
        ))


# ---------------------------------------------------------------------------
# When consolidation should NOT run
# ---------------------------------------------------------------------------

@pytest.mark.asyncio
async def test_consolidation_skips_non_interval_tick(db, store, router):
    _add_memories(store, "alice", 5, tick=1)
    result = await maybe_consolidate("alice", "Alice", 7, store, router)   # 7 % 10 != 0
    assert result is None


@pytest.mark.asyncio
async def test_consolidation_skips_when_too_few_memories(db, store, router):
    _add_memories(store, "alice", MIN_MEMORIES_TO_CONSOLIDATE - 1, tick=9)
    result = await maybe_consolidate("alice", "Alice", CONSOLIDATION_INTERVAL, store, router)
    assert result is None


@pytest.mark.asyncio
async def test_consolidation_skips_distorted_memories(db, store, router):
    for i in range(5):
        m = Memory(agent_id="alice", content=f"Distorted memory {i}",
                   created_tick=9, last_accessed_tick=9)
        m.distortion_level = "drift"
        store.add(m)
    result = await maybe_consolidate("alice", "Alice", CONSOLIDATION_INTERVAL, store, router)
    assert result is None   # all memories are distorted, none qualify


# ---------------------------------------------------------------------------
# When consolidation SHOULD run
# ---------------------------------------------------------------------------

@pytest.mark.asyncio
async def test_consolidation_creates_reflection(db, store, router):
    _add_memories(store, "alice", MIN_MEMORIES_TO_CONSOLIDATE + 2, tick=9)
    result = await maybe_consolidate("alice", "Alice", CONSOLIDATION_INTERVAL, store, router)
    assert result is not None
    assert result.source == "inferred"
    assert result.importance >= 7.0
    assert result.fidelity == 1.0


@pytest.mark.asyncio
async def test_consolidation_reflection_stored_in_db(db, store, router):
    _add_memories(store, "alice", 5, tick=9)
    reflection = await maybe_consolidate("alice", "Alice", CONSOLIDATION_INTERVAL, store, router)
    assert reflection is not None
    fetched = store.get(reflection.id)
    assert fetched is not None
    assert fetched.content == reflection.content


@pytest.mark.asyncio
async def test_consolidation_boosts_frequently_accessed_important_memories(db, store, router):
    for i in range(5):
        m = Memory(agent_id="alice", content=f"Important memory {i}",
                   created_tick=9, last_accessed_tick=9,
                   importance=8.0, fidelity=0.8, access_count=3)
        store.add(m)
    await maybe_consolidate("alice", "Alice", CONSOLIDATION_INTERVAL, store, router)
    # Important + frequently accessed memories should have higher fidelity after consolidation
    mems = [m for m in store.all_for_agent("alice") if m.importance >= 7.0 and m.source != "inferred"]
    for m in mems:
        assert m.fidelity > 0.8


@pytest.mark.asyncio
async def test_consolidation_uses_router(db, store, router):
    _add_memories(store, "alice", 5, tick=9)
    result = await maybe_consolidate("alice", "Alice", CONSOLIDATION_INTERVAL, store, router)
    assert result is not None
    assert "difficult" in result.content or "happened" in result.content


@pytest.mark.asyncio
async def test_consolidation_only_includes_recent_memories(db, store, router):
    # Old memories (outside the consolidation window)
    _add_memories(store, "alice", 5, tick=0)
    # Recent memories (within window of tick 10)
    _add_memories(store, "alice", MIN_MEMORIES_TO_CONSOLIDATE + 1, tick=9)
    result = await maybe_consolidate("alice", "Alice", CONSOLIDATION_INTERVAL, store, router)
    assert result is not None   # recent memories qualify
