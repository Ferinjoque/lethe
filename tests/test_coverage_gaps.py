"""Targeted tests for previously uncovered code paths.

Covers: personality branches, tick _pick_pair, provider budget_summary,
embeddings env-var guard, clock wall_start, digest error path.
"""
from __future__ import annotations

import pytest
import numpy as np

# ---------------------------------------------------------------------------
# Personality describe — all trait branches
# ---------------------------------------------------------------------------

from lethe.agents.models import Personality


def test_personality_curious():
    assert "curious" in Personality(openness=0.9).describe()


def test_personality_practical():
    assert "practical" in Personality(openness=0.1).describe()


def test_personality_warm():
    assert "warm" in Personality(agreeableness=0.9).describe()


def test_personality_competitive():
    assert "competitive" in Personality(agreeableness=0.1).describe()


def test_personality_anxious():
    desc = Personality(neuroticism=0.9).describe()
    assert "anxiety" in desc or "mood" in desc


def test_personality_calm():
    desc = Personality(neuroticism=0.1).describe()
    assert "stable" in desc or "calm" in desc


def test_personality_multiple_traits():
    p = Personality(openness=0.9, extraversion=0.9, neuroticism=0.9)
    desc = p.describe()
    assert len(desc) > 10   # should have multiple trait descriptions joined


# ---------------------------------------------------------------------------
# Provider budget_summary
# ---------------------------------------------------------------------------

from lethe.llm.providers import OpenAICompatibleProvider


def test_budget_summary_zero():
    p = OpenAICompatibleProvider("test", "m", "http://x", "key", rpd_limit=1000)
    summary = p.budget_summary()
    assert "0/1000" in summary


def test_budget_summary_increments():
    p = OpenAICompatibleProvider("test", "m", "http://x", "key", rpd_limit=500, tpd_limit=10000)
    p._record(tokens=100)
    summary = p.budget_summary()
    assert "1/500" in summary
    assert "100/10000" in summary


def test_budget_summary_unlimited():
    p = OpenAICompatibleProvider("test", "m", "http://x", "key")  # no rpd_limit
    summary = p.budget_summary()
    assert "/∞" in summary or "/0" not in summary   # shows infinity or similar


def test_strip_thoughts_removes_tags():
    from lethe.llm.providers import _strip_thoughts
    result = _strip_thoughts("<thought>This is my reasoning.</thought>The answer is 42.")
    assert result == "The answer is 42."


def test_strip_thoughts_multiline():
    from lethe.llm.providers import _strip_thoughts
    result = _strip_thoughts("<thought>\nlong\nthinking\n</thought>Short answer.")
    assert "thinking" not in result
    assert "Short answer." in result


def test_strip_thoughts_no_tags():
    from lethe.llm.providers import _strip_thoughts
    result = _strip_thoughts("Plain text with no thought tags.")
    assert result == "Plain text with no thought tags."


# ---------------------------------------------------------------------------
# Embeddings — env var set, MockEmbedder batch
# ---------------------------------------------------------------------------

def test_hf_symlink_warning_env_var_set():
    import os
    assert os.environ.get("HF_HUB_DISABLE_SYMLINKS_WARNING") == "1"


def test_mock_embedder_batch():
    from lethe.llm.embeddings import MockEmbedder
    e = MockEmbedder()
    result = e.embed(["apple", "banana", "cherry"])
    assert result.shape == (3, 384)
    # Each row should be a unit vector
    norms = np.linalg.norm(result, axis=1)
    assert np.allclose(norms, 1.0, atol=1e-5)


# ---------------------------------------------------------------------------
# SimClock — wall_start
# ---------------------------------------------------------------------------

from lethe.persistence.db import init_db
from lethe.world.clock import SimClock


def test_clock_wall_start_returns_float():
    conn = init_db(":memory:")
    clock = SimClock(conn)
    ws = clock.wall_start()
    assert isinstance(ws, float)
    assert ws > 0
    conn.close()


# ---------------------------------------------------------------------------
# Tick engine — _pick_pair with 3+ agents
# ---------------------------------------------------------------------------

from lethe.world.tick import TickEngine
from lethe.llm.router import LLMRouter
from lethe.llm.providers import LLMResponse


class _MockProvider:
    name = "mock"; model = "mock"
    def can_call(self): return True
    async def complete(self, messages, max_tokens=512):
        return LLMResponse(content="[mock]", provider="mock", model="mock", tokens_used=1)


@pytest.fixture
def three_agent_db():
    conn = init_db(":memory:")
    conn.execute("INSERT INTO agents (id, name, current_location) VALUES ('a','Alice','town_square')")
    conn.execute("INSERT INTO agents (id, name, current_location) VALUES ('b','Bob','town_square')")
    conn.execute("INSERT INTO agents (id, name, current_location) VALUES ('c','Carol','town_square')")
    conn.commit()
    yield conn
    conn.close()


def test_pick_pair_two_agents(three_agent_db):
    router = LLMRouter.__new__(LLMRouter)
    router.providers = [_MockProvider()]
    engine = TickEngine(three_agent_db, router)
    pair = engine._pick_pair(["a", "b"])
    assert set(pair) == {"a", "b"}


def test_pick_pair_three_agents_returns_two(three_agent_db):
    router = LLMRouter.__new__(LLMRouter)
    router.providers = [_MockProvider()]
    engine = TickEngine(three_agent_db, router)
    pair = engine._pick_pair(["a", "b", "c"])
    assert len(pair) == 2
    assert pair[0] in ["a", "b", "c"]
    assert pair[1] in ["a", "b", "c"]
    assert pair[0] != pair[1]


def test_pick_pair_prefers_least_recently_seen(three_agent_db):
    from lethe.social.graph import SocialGraph
    router = LLMRouter.__new__(LLMRouter)
    router.providers = [_MockProvider()]
    engine = TickEngine(three_agent_db, router)
    sg = SocialGraph(three_agent_db)
    # Force a+b to have met recently, a+c and b+c never met
    sg.record_interaction("a", "b", tick=99)
    # Should prefer a+c or b+c (never met) over a+b (just met)
    # Run many times to confirm bias
    counts = {"ab": 0, "ac": 0, "bc": 0}
    for _ in range(50):
        p = engine._pick_pair(["a", "b", "c"])
        key = "".join(sorted(p))
        counts[key] = counts.get(key, 0) + 1
    # a+b (recently met) should be picked less often
    assert counts.get("ab", 0) < counts.get("ac", 0) + counts.get("bc", 0)


@pytest.mark.asyncio
async def test_tick_fallback_when_no_colocation(three_agent_db):
    """When all agents are at different locations, fallback picks a random pair."""
    three_agent_db.execute("UPDATE agents SET current_location='bakery' WHERE id='a'")
    three_agent_db.execute("UPDATE agents SET current_location='farm' WHERE id='b'")
    three_agent_db.execute("UPDATE agents SET current_location='church' WHERE id='c'")
    three_agent_db.commit()

    router = LLMRouter.__new__(LLMRouter)
    router.providers = [_MockProvider()]
    engine = TickEngine(three_agent_db, router)
    result = await engine.tick()
    # Should still produce at least one dialogue via fallback
    assert len(result.events) >= 2
    assert result.tick == 1


# ---------------------------------------------------------------------------
# Digest — fallback when no world_state tick (edge case)
# ---------------------------------------------------------------------------

@pytest.mark.asyncio
async def test_digest_handles_missing_tick_state():
    from lethe.world.digest import generate_digest

    class _Router:
        async def system_complete(self, *a, **kw):
            return "Chronicle generated."

    conn = init_db(":memory:")
    # Don't init world_state — clock will create it on first SimClock access
    from lethe.world.clock import SimClock
    SimClock(conn)   # initialises tick=0
    result = await generate_digest(conn, _Router(), from_tick=0)
    assert result is not None
    conn.close()
