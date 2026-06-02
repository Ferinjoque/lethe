"""Tests for the while-you-were-away digest."""
from __future__ import annotations

import pytest
from lethe.llm.providers import LLMResponse
from lethe.llm.router import LLMRouter
from lethe.persistence.db import init_db
from lethe.world.digest import generate_digest, DigestResult


class _MockRouter:
    async def system_complete(self, system, user, max_tokens=512):
        return "The village was quiet. Nothing of note occurred."


@pytest.fixture
def db():
    conn = init_db(":memory:")
    conn.execute("INSERT INTO agents (id, name) VALUES ('alice', 'Alice')")
    conn.execute("INSERT INTO agents (id, name) VALUES ('bob', 'Bob')")
    conn.execute("INSERT INTO world_state VALUES ('current_tick', '5')")
    conn.execute("INSERT INTO world_state VALUES ('world_wall_start', '0.0')")
    conn.commit()
    yield conn
    conn.close()


@pytest.fixture
def router():
    return _MockRouter()


def _add_event(conn, tick, etype, content):
    import json, uuid
    conn.execute(
        "INSERT INTO world_events (id, tick, event_type, participants, content) VALUES (?,?,?,?,?)",
        (str(uuid.uuid4()), tick, etype, json.dumps(["alice", "bob"]), content)
    )
    conn.commit()


@pytest.mark.asyncio
async def test_digest_no_events(db, router):
    result = await generate_digest(db, router, from_tick=0)
    assert isinstance(result, DigestResult)
    assert result.event_count == 0
    assert "nothing" in result.narrative.lower()


@pytest.mark.asyncio
async def test_digest_with_events(db, router):
    _add_event(db, 1, "dialogue", "Alice said hello to Bob.")
    _add_event(db, 2, "dialogue", "Bob grunted at Alice.")
    _add_event(db, 3, "distortion", "Alice's memory warped.")
    result = await generate_digest(db, router, from_tick=0)
    assert result.event_count == 3
    assert result.narrative   # non-empty


@pytest.mark.asyncio
async def test_digest_from_tick_filters(db, router):
    _add_event(db, 1, "dialogue", "Early event.")
    _add_event(db, 4, "dialogue", "Recent event.")
    result = await generate_digest(db, router, from_tick=2)
    assert result.event_count == 1
    assert result.from_tick == 2


@pytest.mark.asyncio
async def test_digest_to_tick_is_current(db, router):
    result = await generate_digest(db, router, from_tick=0)
    assert result.to_tick == 5   # from world_state


@pytest.mark.asyncio
async def test_digest_highlights_capped(db, router):
    for i in range(20):
        _add_event(db, i, "dialogue", f"Event {i}")
    result = await generate_digest(db, router, from_tick=0, max_events=40)
    assert len(result.highlights) <= 10
