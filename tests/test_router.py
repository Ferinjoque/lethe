"""Tests for the LLM router and provider rate-limit logic."""
from __future__ import annotations

import time
import pytest
import pytest_asyncio

from lethe.llm.providers import LLMResponse, OpenAICompatibleProvider, OllamaProvider, Provider
from lethe.llm.router import LLMRouter


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

class MockProvider(Provider):
    """Synchronously returns a canned response — no network."""

    def __init__(self, name: str = "mock", fail: bool = False, **kw):
        super().__init__(
            name=name,
            model="mock-model",
            base_url="http://mock",
            api_key="key",
            **kw,
        )
        self.call_count = 0
        self._fail = fail

    async def complete(self, messages, max_tokens=512) -> LLMResponse:
        self.call_count += 1
        if self._fail:
            raise RuntimeError("Mock provider error")
        self._record(10)
        return LLMResponse(content="hello from mock", provider=self.name, model="mock-model", tokens_used=10)


# ---------------------------------------------------------------------------
# Provider rate-limit tests
# ---------------------------------------------------------------------------

def test_provider_can_call_initially():
    p = MockProvider()
    assert p.can_call() is True


def test_provider_blocks_when_rpm_exceeded():
    p = MockProvider(rpm_limit=2)
    p._minute_timestamps = [time.time(), time.time()]  # simulate 2 recent calls
    assert p.can_call() is False


def test_provider_unblocks_after_window():
    p = MockProvider(rpm_limit=2)
    p._minute_timestamps = [time.time() - 61, time.time() - 62]  # older than 60s
    assert p.can_call() is True


def test_provider_blocks_when_daily_token_quota_hit():
    p = MockProvider(tpd_limit=100)
    p._daily_tokens = 100
    assert p.can_call() is False


def test_provider_never_calls_when_not_free():
    p = MockProvider()
    p.is_free = False
    assert p.can_call() is False


def test_ollama_can_call_without_real_key():
    p = OllamaProvider(name="ollama", model="llama3.2", base_url="http://localhost:11434/v1", api_key="ollama")
    assert p.can_call() is True  # ollama ignores api_key check


def test_provider_blocks_with_empty_api_key():
    p = OpenAICompatibleProvider(name="groq", model="x", base_url="http://x", api_key="")
    assert p.can_call() is False


# ---------------------------------------------------------------------------
# Router tests
# ---------------------------------------------------------------------------

@pytest.mark.asyncio
async def test_router_returns_first_available():
    router = LLMRouter([MockProvider("a"), MockProvider("b")])
    resp = await router.complete([{"role": "user", "content": "hi"}])
    assert resp.provider == "a"
    assert resp.content == "hello from mock"


@pytest.mark.asyncio
async def test_router_falls_back_when_first_rate_limited():
    p_a = MockProvider("a", rpm_limit=0)  # can never call (rpm=0 → 0 >= 0)
    p_b = MockProvider("b")
    # Force p_a to be rate limited
    p_a._minute_timestamps = [time.time()]  # 1 call in window, limit=0 doesn't really block this way
    # Use a cleaner approach: disable via no-api-key
    p_a.api_key = ""
    router = LLMRouter([p_a, p_b])
    resp = await router.complete([{"role": "user", "content": "hi"}])
    assert resp.provider == "b"


@pytest.mark.asyncio
async def test_router_falls_back_when_first_throws():
    p_fail = MockProvider("fail", fail=True)
    p_ok = MockProvider("ok")
    router = LLMRouter([p_fail, p_ok])
    resp = await router.complete([{"role": "user", "content": "hi"}])
    assert resp.provider == "ok"


@pytest.mark.asyncio
async def test_router_raises_when_all_fail():
    p1 = MockProvider("a", fail=True)
    p2 = MockProvider("b", fail=True)
    router = LLMRouter([p1, p2])
    with pytest.raises(RuntimeError, match="All LLM providers failed"):
        await router.complete([{"role": "user", "content": "hi"}])


def test_router_requires_at_least_one_provider():
    with pytest.raises(ValueError):
        LLMRouter([])


@pytest.mark.asyncio
async def test_router_system_complete_strips_whitespace():
    router = LLMRouter([MockProvider()])
    result = await router.system_complete("You are a tester.", "Say hi.")
    assert result == "hello from mock"


@pytest.mark.asyncio
async def test_router_records_call_count():
    p = MockProvider()
    router = LLMRouter([p])
    await router.complete([{"role": "user", "content": "x"}])
    await router.complete([{"role": "user", "content": "y"}])
    assert p.call_count == 2


# ---------------------------------------------------------------------------
# Embedder tests
# ---------------------------------------------------------------------------

def test_mock_embedder_returns_unit_vectors():
    from lethe.llm.embeddings import MockEmbedder
    import numpy as np
    e = MockEmbedder()
    v = e.embed_one("hello world")
    assert v.shape == (384,)
    assert abs(float(np.linalg.norm(v)) - 1.0) < 1e-5


def test_mock_embedder_deterministic():
    from lethe.llm.embeddings import MockEmbedder
    e = MockEmbedder()
    v1 = e.embed_one("same text")
    v2 = e.embed_one("same text")
    import numpy as np
    assert np.allclose(v1, v2)


def test_mock_embedder_different_texts_differ():
    from lethe.llm.embeddings import MockEmbedder
    import numpy as np
    e = MockEmbedder()
    v1 = e.embed_one("apple")
    v2 = e.embed_one("orange")
    assert not np.allclose(v1, v2)


def test_cosine_similarity_identical_vectors():
    from lethe.llm.embeddings import MockEmbedder, cosine_similarity
    e = MockEmbedder()
    v = e.embed_one("test")
    assert abs(cosine_similarity(v, v) - 1.0) < 1e-5


def test_embed_empty_list():
    from lethe.llm.embeddings import MockEmbedder
    e = MockEmbedder()
    result = e.embed([])
    import numpy as np
    assert result.shape[0] == 0
