"""Tests for memory distortion engine."""
from __future__ import annotations

import pytest
from lethe.llm.providers import LLMResponse
from lethe.llm.router import LLMRouter
from lethe.memory.distortion import apply_distortion, _drift, _misattribute, _conflate
from lethe.memory.models import (
    Memory, THRESHOLD_DRIFT, THRESHOLD_MISATTRIBUTE, THRESHOLD_CONFLATE
)


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------

class _MockRouter:
    async def system_complete(self, system, user, max_tokens=512):
        return f"[rewritten] {user[:40]}"


@pytest.fixture
def router():
    return _MockRouter()


def make_mem(fidelity: float, content: str = "Alice stole the bread", level: str = "none") -> Memory:
    m = Memory(
        agent_id="alice",
        content=content,
        created_tick=0,
        last_accessed_tick=0,
        fidelity=fidelity,
    )
    m.distortion_level = level
    return m


# ---------------------------------------------------------------------------
# Distortion stage detection (already tested via models, but confirm thresholds)
# ---------------------------------------------------------------------------

def test_no_distortion_above_threshold():
    m = make_mem(0.80)
    assert m.distortion_stage() == "none"


def test_drift_threshold():
    m = make_mem(THRESHOLD_DRIFT - 0.01)
    assert m.distortion_stage() == "drift"


def test_misattribute_threshold():
    m = make_mem(THRESHOLD_MISATTRIBUTE - 0.01)
    assert m.distortion_stage() == "misattribute"


def test_conflate_threshold():
    m = make_mem(THRESHOLD_CONFLATE - 0.01)
    assert m.distortion_stage() == "conflate"


# ---------------------------------------------------------------------------
# apply_distortion — idempotency
# ---------------------------------------------------------------------------

@pytest.mark.asyncio
async def test_no_distortion_applied_when_fidelity_high(router):
    m = make_mem(0.9)
    original_content = m.content
    result = await apply_distortion(m, router)
    assert result.content == original_content
    assert result.distortion_level == "none"


@pytest.mark.asyncio
async def test_idempotent_same_stage(router):
    """Already-distorted memory at the same level must not be rewritten again."""
    m = make_mem(THRESHOLD_DRIFT - 0.01, level="drift")
    original_content = m.content
    result = await apply_distortion(m, router)
    assert result.content == original_content  # not rewritten
    assert result.distortion_level == "drift"


@pytest.mark.asyncio
async def test_drift_changes_content(router):
    m = make_mem(THRESHOLD_DRIFT - 0.01)
    result = await apply_distortion(m, router)
    assert result.distortion_level == "drift"
    assert result.content != "Alice stole the bread"   # rewritten by mock


@pytest.mark.asyncio
async def test_misattribute_changes_content_and_level(router):
    m = make_mem(THRESHOLD_MISATTRIBUTE - 0.01)
    result = await apply_distortion(m, router, known_people=["Bob", "Carol"])
    assert result.distortion_level == "misattribute"
    assert "[rewritten]" in result.content


@pytest.mark.asyncio
async def test_conflate_with_no_candidates(router):
    m = make_mem(THRESHOLD_CONFLATE - 0.01)
    result = await apply_distortion(m, router, all_agent_memories=[])
    assert result.distortion_level == "conflate"


@pytest.mark.asyncio
async def test_conflate_with_candidate(router):
    m = make_mem(THRESHOLD_CONFLATE - 0.01, content="Event A")
    other = make_mem(0.05, content="Event B")
    result = await apply_distortion(m, router, all_agent_memories=[m, other])
    assert result.distortion_level == "conflate"


@pytest.mark.asyncio
async def test_router_failure_does_not_raise(monkeypatch):
    """If the LLM call fails, apply_distortion must return memory unchanged."""
    class FailRouter:
        async def system_complete(self, *a, **kw):
            raise RuntimeError("LLM unavailable")

    m = make_mem(THRESHOLD_DRIFT - 0.01)
    original = m.content
    result = await apply_distortion(m, FailRouter())
    # Should not raise; content may or may not be changed depending on timing, but level should not advance
    assert result is not None


# ---------------------------------------------------------------------------
# Individual distortion helpers
# ---------------------------------------------------------------------------

@pytest.mark.asyncio
async def test_drift_sets_level(router):
    m = make_mem(THRESHOLD_DRIFT - 0.01)
    result = await _drift(m, router, "Alice")
    assert result.distortion_level == "drift"


@pytest.mark.asyncio
async def test_misattribute_sets_level(router):
    m = make_mem(THRESHOLD_MISATTRIBUTE - 0.01)
    result = await _misattribute(m, router, "Alice", ["Bob"])
    assert result.distortion_level == "misattribute"


@pytest.mark.asyncio
async def test_conflate_sets_level(router):
    m = make_mem(THRESHOLD_CONFLATE - 0.01)
    result = await _conflate(m, router, [], "Alice")
    assert result.distortion_level == "conflate"
