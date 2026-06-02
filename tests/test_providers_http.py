"""Coverage for OpenAICompatibleProvider.complete() — the live HTTP path, mocked."""
from __future__ import annotations

import pytest

import lethe.llm.providers as providers_mod
from lethe.llm.providers import (
    OpenAICompatibleProvider,
    OllamaProvider,
    _strip_thoughts,
    _parse_reset,
)


class _FakeResp:
    def __init__(self, data, status=200, headers=None):
        self._data = data
        self.status_code = status
        self.headers = headers or {}

    def raise_for_status(self):
        if self.status_code >= 400:
            raise RuntimeError(f"HTTP {self.status_code}")

    def json(self):
        return self._data


class _FakeClient:
    """Async context-manager stand-in for httpx.AsyncClient."""
    last_payload = None

    def __init__(self, resp, **_):
        self._resp = resp

    async def __aenter__(self):
        return self

    async def __aexit__(self, *exc):
        return False

    async def post(self, url, headers=None, json=None):
        _FakeClient.last_payload = json
        return self._resp


def _patch_client(monkeypatch, resp):
    monkeypatch.setattr(providers_mod.httpx, "AsyncClient",
                        lambda **kw: _FakeClient(resp, **kw))


def _provider(**kw):
    base = dict(name="test", model="m", base_url="https://x/v1", api_key="k")
    base.update(kw)
    return OpenAICompatibleProvider(**base)


async def test_complete_success(monkeypatch):
    _patch_client(monkeypatch, _FakeResp({
        "choices": [{"message": {"content": "hello world"}, "finish_reason": "stop"}],
        "usage": {"total_tokens": 42},
    }))
    p = _provider()
    resp = await p.complete([{"role": "user", "content": "hi"}], max_tokens=100)
    assert resp.content == "hello world"
    assert resp.tokens_used == 42
    assert p._daily_tokens == 42  # _record ran


async def test_complete_empty_content_raises(monkeypatch):
    _patch_client(monkeypatch, _FakeResp({
        "choices": [{"message": {"content": ""}, "finish_reason": "length"}],
        "usage": {"total_tokens": 10},
    }))
    p = _provider()
    with pytest.raises(RuntimeError, match="Empty content"):
        await p.complete([{"role": "user", "content": "hi"}])


async def test_complete_strips_thoughts(monkeypatch):
    _patch_client(monkeypatch, _FakeResp({
        "choices": [{"message": {"content": "<thought>plan</thought>real answer"},
                     "finish_reason": "stop"}],
        "usage": {"total_tokens": 5},
    }))
    p = _provider()
    p.strip_thoughts = True
    resp = await p.complete([{"role": "user", "content": "hi"}])
    assert resp.content == "real answer"


async def test_complete_only_thoughts_raises(monkeypatch):
    _patch_client(monkeypatch, _FakeResp({
        "choices": [{"message": {"content": "<thought>only thinking</thought>"},
                     "finish_reason": "stop"}],
        "usage": {"total_tokens": 5},
    }))
    p = _provider()
    p.strip_thoughts = True
    with pytest.raises(RuntimeError, match="only thinking tokens"):
        await p.complete([{"role": "user", "content": "hi"}])


async def test_no_thinking_config_field(monkeypatch):
    # Regression: the Gemini OpenAI-compat endpoint 400s on thinking_config /
    # reasoning_effort, so the payload must NOT include any thinking-cap field.
    _FakeClient.last_payload = None
    _patch_client(monkeypatch, _FakeResp({
        "choices": [{"message": {"content": "ok"}, "finish_reason": "stop"}],
        "usage": {"total_tokens": 1},
    }))
    p = _provider()
    p.strip_thoughts = True
    await p.complete([{"role": "user", "content": "hi"}], max_tokens=1024)
    assert "thinking_config" not in _FakeClient.last_payload
    assert "reasoning_effort" not in _FakeClient.last_payload
    assert _FakeClient.last_payload["max_tokens"] == 1024


async def test_http_error_propagates(monkeypatch):
    _patch_client(monkeypatch, _FakeResp({}, status=429))
    p = _provider()
    with pytest.raises(RuntimeError, match="HTTP 429"):
        await p.complete([{"role": "user", "content": "hi"}])


def test_ollama_always_callable():
    o = OllamaProvider(name="ollama", model="q", base_url="http://x/v1", api_key="ollama")
    assert o.can_call() is True


def test_strip_thoughts_helper():
    assert _strip_thoughts("<thought>x</thought>answer") == "answer"
    assert _strip_thoughts("plain") == "plain"


# ── cost guard ───────────────────────────────────────────────────
def test_cost_of_split_pricing():
    p = _provider(price_in_per_1m=0.15, price_out_per_1m=0.60)
    # 1M in + 1M out = $0.15 + $0.60
    assert p.cost_of(1_000_000, 1_000_000) == pytest.approx(0.75)
    assert p.cost_of(26, 4) == pytest.approx((26 * 0.15 + 4 * 0.60) / 1_000_000)


async def test_complete_accumulates_cost(monkeypatch):
    _patch_client(monkeypatch, _FakeResp({
        "choices": [{"message": {"content": "ok"}, "finish_reason": "stop"}],
        "usage": {"total_tokens": 30, "prompt_tokens": 26, "completion_tokens": 4},
    }))
    p = _provider(price_in_per_1m=0.15, price_out_per_1m=0.60)
    await p.complete([{"role": "user", "content": "hi"}])
    assert p._daily_tokens == 30
    assert p._daily_cost == pytest.approx((26 * 0.15 + 4 * 0.60) / 1_000_000)


def test_cost_cap_blocks_can_call():
    p = _provider(price_in_per_1m=0.15, price_out_per_1m=0.60, max_daily_cost_usd=0.001)
    assert p.can_call() is True
    p._record(100_000, prompt_tokens=0, completion_tokens=100_000)  # $0.06 spent
    assert p._daily_cost > 0.001
    assert p.can_call() is False   # over cap → router will fall back


def test_no_cap_never_blocks_on_cost():
    p = _provider(price_in_per_1m=0.15, price_out_per_1m=0.60, max_daily_cost_usd=0.0)
    p._record(10_000_000, prompt_tokens=0, completion_tokens=10_000_000)
    assert p.can_call() is True   # 0 cap = unlimited


def test_budget_summary_includes_cost():
    p = _provider(price_in_per_1m=0.15, price_out_per_1m=0.60, max_daily_cost_usd=1.0)
    p._record(1_000, prompt_tokens=500, completion_tokens=500)
    assert "$" in p.budget_summary()


# ── rate-limit pre-emption ───────────────────────────────────────
def test_parse_reset_formats():
    assert _parse_reset("8.64s") == pytest.approx(8.64)
    assert _parse_reset("5ms") == pytest.approx(0.005)
    assert _parse_reset("1m30s") == pytest.approx(90.0)
    assert _parse_reset("12") == pytest.approx(12.0)
    assert _parse_reset(None) == 0.0
    assert _parse_reset("") == 0.0


async def test_429_enters_cooldown(monkeypatch):
    _patch_client(monkeypatch, _FakeResp({}, status=429,
                                         headers={"retry-after": "30"}))
    p = _provider()
    assert p.can_call() is True
    with pytest.raises(RuntimeError):
        await p.complete([{"role": "user", "content": "hi"}])
    # After a 429 the provider cools down → router will skip it
    assert p.can_call() is False
    assert p._cooldown_until > 0


async def test_low_token_headroom_preempts(monkeypatch):
    _patch_client(monkeypatch, _FakeResp({
        "choices": [{"message": {"content": "ok"}, "finish_reason": "stop"}],
        "usage": {"total_tokens": 5},
    }, headers={"x-ratelimit-remaining-tokens": "100",
                "x-ratelimit-reset-tokens": "3s"}))
    p = _provider()
    await p.complete([{"role": "user", "content": "hi"}])
    # Remaining tokens (100) < headroom (2000) → proactive cooldown
    assert p.can_call() is False


async def test_healthy_headroom_no_cooldown(monkeypatch):
    _patch_client(monkeypatch, _FakeResp({
        "choices": [{"message": {"content": "ok"}, "finish_reason": "stop"}],
        "usage": {"total_tokens": 5},
    }, headers={"x-ratelimit-remaining-tokens": "199000",
                "x-ratelimit-remaining-requests": "9999"}))
    p = _provider()
    await p.complete([{"role": "user", "content": "hi"}])
    assert p.can_call() is True
    assert p._rl_remaining_tokens == 199000
