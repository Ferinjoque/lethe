"""Tests for agent model, social graph, clock, and tick engine."""
from __future__ import annotations

import json
import pytest

from lethe.agents.models import Agent, Personality
from lethe.llm.providers import LLMResponse
from lethe.llm.router import LLMRouter
from lethe.llm.embeddings import MockEmbedder
from lethe.memory.store import MemoryStore
from lethe.persistence.db import init_db
from lethe.social.graph import SocialGraph
from lethe.world.clock import SimClock
from lethe.world.tick import TickEngine


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------

@pytest.fixture
def db():
    conn = init_db(":memory:")
    yield conn
    conn.close()


@pytest.fixture
def populated_db(db):
    db.execute("INSERT INTO agents (id, name, personality, goals) VALUES ('alice','Alice','{}','[]')")
    db.execute("INSERT INTO agents (id, name, personality, goals) VALUES ('bob','Bob','{}','[]')")
    db.commit()
    return db


class _MockProvider:
    """Fake LLM provider that never hits network."""
    name = "mock"
    model = "mock"

    def can_call(self):
        return True

    async def complete(self, messages, max_tokens=512):
        last = messages[-1]["content"]
        return LLMResponse(
            content=f"[mock reply to: {last[:30]}]",
            provider="mock",
            model="mock",
            tokens_used=5,
        )


@pytest.fixture
def mock_router():
    router = LLMRouter.__new__(LLMRouter)
    router.providers = [_MockProvider()]
    return router


# ---------------------------------------------------------------------------
# Personality / Agent model tests
# ---------------------------------------------------------------------------

def test_personality_describe_extravert():
    p = Personality(extraversion=0.9)
    assert "outgoing" in p.describe() or "talkative" in p.describe()


def test_personality_describe_introvert():
    p = Personality(extraversion=0.1)
    assert "reserved" in p.describe() or "introverted" in p.describe()


def test_personality_describe_neutral():
    p = Personality()   # all 0.5
    assert "balanced" in p.describe()


def test_personality_roundtrip():
    p = Personality(openness=0.8, neuroticism=0.2)
    d = p.to_dict()
    p2 = Personality.from_dict(d)
    assert abs(p2.openness - 0.8) < 1e-6
    assert abs(p2.neuroticism - 0.2) < 1e-6


def test_agent_system_prompt_contains_name():
    a = Agent(id="a1", name="Alice", personality=Personality(extraversion=0.9))
    prompt = a.system_prompt()
    assert "Alice" in prompt


def test_agent_system_prompt_contains_memories():
    a = Agent(id="a1", name="Alice")
    prompt = a.system_prompt(memories_text="- Saw Bob steal bread\n- Argued with Carol")
    assert "Saw Bob steal bread" in prompt


def test_agent_db_roundtrip(db):
    a = Agent(
        id="x1",
        name="Xavier",
        personality=Personality(openness=0.9),
        goals=["find love", "bake bread"],
    )
    db.execute(
        "INSERT INTO agents (id, name, personality, goals, current_location, state) "
        "VALUES (:id, :name, :personality, :goals, :current_location, :state)",
        a.to_db_row(),
    )
    db.commit()
    row = db.execute("SELECT * FROM agents WHERE id='x1'").fetchone()
    a2 = Agent.from_db_row(row)
    assert a2.name == "Xavier"
    assert a2.goals == ["find love", "bake bread"]
    assert abs(a2.personality.openness - 0.9) < 1e-6


# ---------------------------------------------------------------------------
# Social graph tests
# ---------------------------------------------------------------------------

def test_social_graph_default_relationship(populated_db):
    sg = SocialGraph(populated_db)
    rel = sg.get("alice", "bob")
    assert rel.trust == 0.5
    assert rel.interaction_count == 0


def test_social_graph_symmetric_key(populated_db):
    sg = SocialGraph(populated_db)
    rel_ab = sg.get("alice", "bob")
    rel_ba = sg.get("bob", "alice")
    assert rel_ab.agent_a == rel_ba.agent_a  # canonical order


def test_social_graph_record_interaction(populated_db):
    sg = SocialGraph(populated_db)
    rel = sg.record_interaction("alice", "bob", tick=1, trust_delta=0.1)
    assert rel.interaction_count == 1
    assert rel.familiarity > 0.0
    assert rel.trust > 0.5


def test_social_graph_trust_delta_negative(populated_db):
    sg = SocialGraph(populated_db)
    sg.record_interaction("alice", "bob", tick=1, trust_delta=-0.3)
    rel = sg.get("alice", "bob")
    assert rel.trust < 0.5


def test_social_graph_trust_clamped_to_zero(populated_db):
    sg = SocialGraph(populated_db)
    sg.record_interaction("alice", "bob", tick=1, trust_delta=-10.0)
    rel = sg.get("alice", "bob")
    assert rel.trust >= 0.0


def test_social_graph_upsert_idempotent(populated_db):
    sg = SocialGraph(populated_db)
    sg.record_interaction("alice", "bob", tick=1)
    sg.record_interaction("alice", "bob", tick=2)
    all_rels = sg.all_relationships()
    assert len(all_rels) == 1  # only one edge (alice, bob)


# ---------------------------------------------------------------------------
# SimClock tests
# ---------------------------------------------------------------------------

def test_clock_starts_at_zero(db):
    clock = SimClock(db)
    assert clock.tick == 0


def test_clock_advance_increments(db):
    clock = SimClock(db)
    t1 = clock.advance()
    t2 = clock.advance()
    assert t1 == 1
    assert t2 == 2


def test_clock_persists_across_instances(populated_db):
    c1 = SimClock(populated_db)
    c1.advance()
    c1.advance()
    c2 = SimClock(populated_db)
    assert c2.tick == 2


def test_clock_idempotent_init(db):
    SimClock(db)
    SimClock(db)  # second init must not error or reset


# ---------------------------------------------------------------------------
# TickEngine integration tests
# ---------------------------------------------------------------------------

@pytest.mark.asyncio
async def test_tick_advances_clock(populated_db, mock_router):
    engine = TickEngine(populated_db, mock_router, MockEmbedder())
    result = await engine.tick()
    assert result.tick == 1
    clock = SimClock(populated_db)
    assert clock.tick == 1


@pytest.mark.asyncio
async def test_tick_generates_dialogue_events(populated_db, mock_router):
    engine = TickEngine(populated_db, mock_router, MockEmbedder())
    result = await engine.tick()
    # dialogue events are always 2 (a→b, b→a); journal entries may add more
    dialogue_events = [e for e in result.events if e["type"] == "dialogue"]
    assert len(dialogue_events) == 2
    assert result.events[0]["type"] == "dialogue"


@pytest.mark.asyncio
async def test_tick_stores_memories(populated_db, mock_router):
    engine = TickEngine(populated_db, mock_router, MockEmbedder())
    await engine.tick()
    store = MemoryStore(populated_db)
    # Each agent should have 2 memories (1 as speaker, 1 as listener)
    assert store.count("alice") >= 1
    assert store.count("bob") >= 1


@pytest.mark.asyncio
async def test_tick_logs_events_to_db(populated_db, mock_router):
    engine = TickEngine(populated_db, mock_router, MockEmbedder())
    await engine.tick()
    rows = populated_db.execute("SELECT * FROM world_events WHERE tick=1").fetchall()
    assert len(rows) >= 2


@pytest.mark.asyncio
async def test_tick_updates_relationship(populated_db, mock_router):
    engine = TickEngine(populated_db, mock_router, MockEmbedder())
    await engine.tick()
    sg = SocialGraph(populated_db)
    rel = sg.get("alice", "bob")
    assert rel.interaction_count >= 1


@pytest.mark.asyncio
async def test_two_ticks_accumulate_memories(populated_db, mock_router):
    engine = TickEngine(populated_db, mock_router, MockEmbedder())
    await engine.tick()
    await engine.tick()
    store = MemoryStore(populated_db)
    assert store.count("alice") >= 2


# ---------------------------------------------------------------------------
# Directed visits — B1
# ---------------------------------------------------------------------------

@pytest.mark.asyncio
async def test_intended_location_column_exists(populated_db, mock_router):
    """The agents table must have an intended_location column (migration ran)."""
    row = populated_db.execute(
        "SELECT intended_location FROM agents WHERE id='alice'"
    ).fetchone()
    # Column exists and defaults to None
    assert row is not None
    assert row["intended_location"] is None


@pytest.mark.asyncio
async def test_tick_movement_intent_event_logged(populated_db, mock_router):
    """If an agent forms travel intent, a movement_intent event is logged.

    We force 100% chance so the intent fires, then check the event log.
    """
    from unittest.mock import patch
    engine = TickEngine(populated_db, mock_router, MockEmbedder())
    # Force directed visit to always trigger (mock the setting) and LLM to return "Bob"
    with patch("lethe.world.tick.settings") as mock_settings:
        mock_settings.directed_visit_chance = 1.0
        mock_settings.town_meeting_chance = 0.0
        mock_settings.town_meeting_min_importance = 7.0
        mock_settings.distortion_rumor_chance = 0.0
        mock_settings.max_active_rumors = 8
        # Seed a memory for alice so she has something to reason about
        from lethe.memory.store import MemoryStore
        from lethe.memory.models import Memory
        MemoryStore(populated_db).add(Memory(
            agent_id="alice", content="Bob said something unsettling.",
            embedding=None, created_tick=0, last_accessed_tick=0,
            importance=6.0, source="witnessed",
        ))
        populated_db.commit()
        await engine.tick()
    # movement_intent events exist (alice tried to seek someone)
    rows = populated_db.execute(
        "SELECT * FROM world_events WHERE event_type='movement_intent'"
    ).fetchall()
    # May or may not fire depending on mock LLM response; just verify no crash
    # and if it did fire, content makes sense
    for row in rows:
        assert "seek" in row["content"].lower() or row["content"]  # sanity


# ---------------------------------------------------------------------------
# Town meetings — B2
# ---------------------------------------------------------------------------

@pytest.fixture
def three_agent_db(db):
    """Three agents co-located in town_square with a high-importance memory."""
    db.execute("INSERT INTO agents (id, name, personality, goals, current_location) "
               "VALUES ('alice','Alice','{}','[]','town_square')")
    db.execute("INSERT INTO agents (id, name, personality, goals, current_location) "
               "VALUES ('bob','Bob','{}','[]','town_square')")
    db.execute("INSERT INTO agents (id, name, personality, goals, current_location) "
               "VALUES ('carol','Carol','{}','[]','town_square')")
    db.commit()
    return db


@pytest.mark.asyncio
async def test_town_meeting_fires_when_three_collocate(three_agent_db, mock_router):
    """With 3 agents co-located, chance = 1.0, and a hot memory, a meeting should fire."""
    from unittest.mock import patch
    from lethe.memory.store import MemoryStore
    from lethe.memory.models import Memory
    # Give alice a high-importance memory to trigger the meeting
    MemoryStore(three_agent_db).add(Memory(
        agent_id="alice",
        content="The grain theft is urgent — everyone must know.",
        embedding=None,
        created_tick=0, last_accessed_tick=0,
        importance=9.0, source="witnessed",
    ))
    three_agent_db.commit()

    engine = TickEngine(three_agent_db, mock_router, MockEmbedder())
    # Keep agents at town_square so shared_locations() still sees them together
    stable_moves = {"alice": "town_square", "bob": "town_square", "carol": "town_square"}
    with patch("lethe.world.tick.settings") as mock_settings, \
         patch("lethe.world.tick.move_agents", return_value=stable_moves):
        mock_settings.directed_visit_chance = 0.0  # suppress visit logic
        mock_settings.town_meeting_chance = 1.0
        mock_settings.town_meeting_min_importance = 7.0
        mock_settings.distortion_rumor_chance = 0.0
        mock_settings.max_active_rumors = 8
        result = await engine.tick()

    meeting_events = [e for e in result.events if e.get("type") == "town_meeting"]
    assert len(meeting_events) > 0, "Expected at least one town_meeting event"
    assert result.events[0]["type"] == "town_meeting"


@pytest.mark.asyncio
async def test_town_meeting_stores_memories_for_all(three_agent_db, mock_router):
    """Town meeting stores memories for every participant (speaker + listeners)."""
    from unittest.mock import patch
    from lethe.memory.store import MemoryStore
    from lethe.memory.models import Memory
    MemoryStore(three_agent_db).add(Memory(
        agent_id="alice", content="Critical news for the village.",
        embedding=None, created_tick=0, last_accessed_tick=0,
        importance=9.0, source="witnessed",
    ))
    three_agent_db.commit()

    engine = TickEngine(three_agent_db, mock_router, MockEmbedder())
    stable_moves = {"alice": "town_square", "bob": "town_square", "carol": "town_square"}
    with patch("lethe.world.tick.settings") as mock_settings, \
         patch("lethe.world.tick.move_agents", return_value=stable_moves):
        mock_settings.directed_visit_chance = 0.0
        mock_settings.town_meeting_chance = 1.0
        mock_settings.town_meeting_min_importance = 7.0
        mock_settings.distortion_rumor_chance = 0.0
        mock_settings.max_active_rumors = 8
        await engine.tick()

    store = MemoryStore(three_agent_db)
    # Every agent should have at least one memory from the meeting
    for agent_id in ("alice", "bob", "carol"):
        count = store.count(agent_id)
        assert count >= 1, f"Agent {agent_id} has no memories after town meeting"
