"""LLM provider abstractions — all free-tier only.

Every provider exposes:
  - can_call()   → bool  (rate-limit guard: RPM + RPD + TPD, sync)
  - complete()   → LLMResponse  (async)

Hard invariant: providers with is_free=False are never called.
"""
from __future__ import annotations

import re
import time
from typing import Any

import httpx

# Strip Gemma-style <thought>...</thought> reasoning traces
_THOUGHT_RE = re.compile(r"<thought>.*?</thought>", re.DOTALL | re.IGNORECASE)


def _strip_thoughts(text: str) -> str:
    return _THOUGHT_RE.sub("", text).strip()


_DUR_RE = re.compile(r"(\d+(?:\.\d+)?)(ms|s|m|h)")


def _parse_reset(value: str | None) -> float:
    """Parse an OpenAI rate-limit reset string ('8.64s', '5ms', '1m30s') to seconds."""
    if not value:
        return 0.0
    total = 0.0
    mult = {"ms": 0.001, "s": 1.0, "m": 60.0, "h": 3600.0}
    found = False
    for num, unit in _DUR_RE.findall(value):
        total += float(num) * mult[unit]
        found = True
    if found:
        return total
    try:
        return float(value)   # bare seconds (e.g. Retry-After: 12)
    except ValueError:
        return 0.0


class LLMResponse:
    __slots__ = ("content", "provider", "model", "tokens_used")

    def __init__(self, content: str, provider: str, model: str, tokens_used: int = 0):
        self.content = content
        self.provider = provider
        self.model = model
        self.tokens_used = tokens_used


class Provider:
    """Base provider with RPM + RPD + daily-token tracking."""

    is_free: bool = True

    def __init__(
        self,
        name: str,
        model: str,
        base_url: str,
        api_key: str,
        rpm_limit: int = 30,
        rpd_limit: int = 0,    # 0 = no RPD limit tracked
        tpd_limit: int = 0,    # 0 = no token/day limit tracked
        price_in_per_1m: float = 0.0,    # USD per 1M prompt tokens (0 = free)
        price_out_per_1m: float = 0.0,   # USD per 1M completion tokens
        max_daily_cost_usd: float = 0.0,  # 0 = no cost cap
    ) -> None:
        self.name = name
        self.model = model
        self.base_url = base_url.rstrip("/")
        self.api_key = api_key
        self.rpm_limit = rpm_limit
        self.rpd_limit = rpd_limit
        self.tpd_limit = tpd_limit
        self.price_in_per_1m = price_in_per_1m
        self.price_out_per_1m = price_out_per_1m
        self.max_daily_cost_usd = max_daily_cost_usd
        self._minute_timestamps: list[float] = []
        self._daily_requests: int = 0
        self._daily_tokens: int = 0
        self._daily_cost: float = 0.0
        self._day_start: float = time.time()
        # Rate-limit pre-emption (populated from x-ratelimit-* response headers)
        self._cooldown_until: float = 0.0
        self._rl_remaining_tokens: int | None = None
        self._rl_remaining_requests: int | None = None

    def _reset_daily_if_needed(self) -> None:
        if time.time() - self._day_start > 86400:
            self._daily_requests = 0
            self._daily_tokens = 0
            self._daily_cost = 0.0
            self._day_start = time.time()

    def cost_of(self, prompt_tokens: int, completion_tokens: int) -> float:
        """USD cost of a single call given its token split."""
        return (prompt_tokens * self.price_in_per_1m
                + completion_tokens * self.price_out_per_1m) / 1_000_000

    def can_call(self) -> bool:
        if not self.is_free:
            return False
        if not self.api_key:
            return False
        self._reset_daily_if_needed()
        # RPM check (sliding 60-second window)
        now = time.time()
        self._minute_timestamps = [t for t in self._minute_timestamps if now - t < 60]
        if len(self._minute_timestamps) >= self.rpm_limit:
            return False
        # RPD check
        if self.rpd_limit and self._daily_requests >= self.rpd_limit:
            return False
        # TPD check
        if self.tpd_limit and self._daily_tokens >= self.tpd_limit:
            return False
        # Cost cap — once today's spend hits the cap, skip (router falls back)
        if self.max_daily_cost_usd and self._daily_cost >= self.max_daily_cost_usd:
            return False
        # Rate-limit cooldown — back off until the window resets (set on a 429 or
        # when the provider reports it is nearly out of per-minute headroom)
        if now < self._cooldown_until:
            return False
        return True

    def _record(self, tokens: int = 0, prompt_tokens: int = 0,
                completion_tokens: int = 0) -> None:
        self._minute_timestamps.append(time.time())
        self._daily_requests += 1
        self._daily_tokens += tokens
        # Prefer the precise split when available; else attribute all to output.
        if prompt_tokens or completion_tokens:
            self._daily_cost += self.cost_of(prompt_tokens, completion_tokens)
        elif tokens:
            self._daily_cost += self.cost_of(0, tokens)

    # Headroom below which we proactively cool down to avoid the next 429.
    _RL_TOKEN_HEADROOM = 2000
    _RL_REQUEST_HEADROOM = 2

    def _note_rate_limits(self, headers) -> None:
        """Record remaining-headroom from x-ratelimit-* and pre-empt if low."""
        rt = headers.get("x-ratelimit-remaining-tokens")
        rr = headers.get("x-ratelimit-remaining-requests")
        try:
            self._rl_remaining_tokens = int(rt) if rt is not None else None
        except ValueError:
            self._rl_remaining_tokens = None
        try:
            self._rl_remaining_requests = int(rr) if rr is not None else None
        except ValueError:
            self._rl_remaining_requests = None

        low_tokens = (self._rl_remaining_tokens is not None
                      and self._rl_remaining_tokens < self._RL_TOKEN_HEADROOM)
        low_requests = (self._rl_remaining_requests is not None
                        and self._rl_remaining_requests < self._RL_REQUEST_HEADROOM)
        if low_tokens or low_requests:
            reset = max(_parse_reset(headers.get("x-ratelimit-reset-tokens")),
                        _parse_reset(headers.get("x-ratelimit-reset-requests")))
            self._enter_cooldown(reset or 1.0)

    def _enter_cooldown(self, seconds: float) -> None:
        seconds = max(0.5, min(seconds, 120.0))   # clamp to a sane range
        self._cooldown_until = time.time() + seconds

    def budget_summary(self) -> str:
        self._reset_daily_if_needed()
        rpd = f"{self._daily_requests}/{self.rpd_limit}" if self.rpd_limit else f"{self._daily_requests}/∞"
        tpd = f"{self._daily_tokens}/{self.tpd_limit}" if self.tpd_limit else f"{self._daily_tokens}/∞"
        cost = f", ${self._daily_cost:.4f}/{self.max_daily_cost_usd:.2f}" if self.max_daily_cost_usd else ""
        return f"{self.name}: req {rpd}, tok {tpd}{cost}"

    async def complete(self, messages: list[dict[str, str]], max_tokens: int = 256) -> LLMResponse:
        raise NotImplementedError


class OpenAICompatibleProvider(Provider):
    """Works for Groq, Cerebras, Ollama, Gemini/Gemma, OpenAI — all speak the OpenAI chat format."""

    strip_thoughts: bool = False   # set True for Gemma thinking models

    async def complete(
        self, messages: list[dict[str, str]], max_tokens: int = 256
    ) -> LLMResponse:
        payload: dict[str, Any] = {
            "model": self.model,
            "messages": messages,
            "max_tokens": max_tokens,
        }
        # NOTE: the Gemini OpenAI-compat endpoint rejects any thinking-cap field
        # ("thinking_config" → unknown field 400; "reasoning_effort" → "Thinking
        # level is not supported"). Gemma 4 thinks internally and leaks
        # <thought>…</thought>, which strip_thoughts removes; max_tokens=1024
        # leaves enough headroom for both thought and answer.
        async with httpx.AsyncClient(timeout=30.0) as client:
            r = await client.post(
                f"{self.base_url}/chat/completions",
                headers={
                    "Authorization": f"Bearer {self.api_key}",
                    "Content-Type": "application/json",
                },
                json=payload,
            )

        # Capture rate-limit headroom (may pre-emptively cool down for next call)
        self._note_rate_limits(r.headers)

        # On a 429, back off until the limit resets so we stop hammering it, then
        # raise so the router falls back to the next provider this time.
        if r.status_code == 429:
            retry = _parse_reset(r.headers.get("retry-after")) or max(
                _parse_reset(r.headers.get("x-ratelimit-reset-tokens")),
                _parse_reset(r.headers.get("x-ratelimit-reset-requests")),
            )
            self._enter_cooldown(retry or 10.0)

        r.raise_for_status()
        data = r.json()

        msg = data["choices"][0]["message"]
        content = msg.get("content") or ""

        if not content:
            finish = data["choices"][0].get("finish_reason", "unknown")
            raise RuntimeError(
                f"Empty content from {self.name} (finish_reason={finish}). "
                "Increase max_tokens — thinking models need extra headroom."
            )

        if self.strip_thoughts:
            content = _strip_thoughts(content)

        # Gemma sometimes uses all tokens for reasoning with nothing left for the answer
        if not content:
            raise RuntimeError(
                f"{self.name} produced only thinking tokens at max_tokens={max_tokens}. "
                "Increase max_tokens."
            )

        usage = data.get("usage", {}) or {}
        tokens = usage.get("total_tokens", 0)
        prompt_t = usage.get("prompt_tokens", 0)
        completion_t = usage.get("completion_tokens", 0)
        self._record(tokens, prompt_tokens=prompt_t, completion_tokens=completion_t)
        return LLMResponse(content=content, provider=self.name, model=self.model, tokens_used=tokens)


class OllamaProvider(OpenAICompatibleProvider):
    """Local Ollama — always free, no API key required."""

    def can_call(self) -> bool:
        now = time.time()
        self._minute_timestamps = [t for t in self._minute_timestamps if now - t < 60]
        return True  # always available as last-resort fallback


def build_providers(settings: Any) -> list[Provider]:
    """Build the ordered provider list from settings.

    Priority order:
      OpenAI         → 2.5M TPD (gpt-4o-mini) — reliable, no thinking overhead
      Gemma 4 31B    → 1,500 RPD fallback — thinking_budget capped at 512
      Gemma 4 26B    → 1,500 RPD fallback — separate Google quota
      OpenRouter     →   200 RPD
      Groq           → 1,000 RPD, 500K TPD (fast)
      Cerebras       → 1,000 RPD, 1M TPD
      Ollama         → unlimited, local last resort
    """
    providers: list[Provider] = []

    if settings.openai_api_key:
        # Primary: OpenAI gpt-4o-mini — 2.5M TPD, ~980 ticks/day, no thinking overhead
        providers.append(OpenAICompatibleProvider(
            name="openai",
            model=settings.openai_model,
            base_url=settings.openai_base_url,
            api_key=settings.openai_api_key,
            rpm_limit=500,
            tpd_limit=2_500_000,
            price_in_per_1m=settings.openai_price_in_per_1m,
            price_out_per_1m=settings.openai_price_out_per_1m,
            max_daily_cost_usd=settings.openai_max_daily_cost_usd,
        ))

    if settings.gemini_api_key:
        # Primary: Gemma 4 31B — 1,500 RPD, thinking_budget=512 reserves output tokens
        gemma31 = OpenAICompatibleProvider(
            name="gemma-4-31b",
            model="gemma-4-31b-it",
            base_url="https://generativelanguage.googleapis.com/v1beta/openai",
            api_key=settings.gemini_api_key,
            rpm_limit=15,
            rpd_limit=1500,
        )
        gemma31.strip_thoughts   = True   # endpoint rejects thinking caps; strip leaked <thought>
        providers.append(gemma31)

        # Secondary: Gemma 4 26B — separate quota from 31B, same thinking cap
        gemma26 = OpenAICompatibleProvider(
            name="gemma-4-26b",
            model="gemma-4-26b-a4b-it",
            base_url="https://generativelanguage.googleapis.com/v1beta/openai",
            api_key=settings.gemini_api_key,
            rpm_limit=15,
            rpd_limit=1500,
        )
        gemma26.strip_thoughts  = True
        providers.append(gemma26)

    if settings.openrouter_api_key:
        # OpenRouter free tier: ~200 RPD, OpenAI-compatible, no credit card
        # Get a free key at https://openrouter.ai — dozens of free models available
        providers.append(OpenAICompatibleProvider(
            name="openrouter",
            model=settings.openrouter_model,
            base_url="https://openrouter.ai/api/v1",
            api_key=settings.openrouter_api_key,
            rpm_limit=20,
            rpd_limit=200,
        ))

    if settings.groq_api_key:
        # Llama 4 Scout: best token budget on Groq free tier (30K TPM, 500K TPD, 1K RPD)
        providers.append(OpenAICompatibleProvider(
            name="groq",
            model="meta-llama/llama-4-scout-17b-16e-instruct",
            base_url="https://api.groq.com/openai/v1",
            api_key=settings.groq_api_key,
            rpm_limit=30,
            rpd_limit=1000,
            tpd_limit=500_000,
        ))

    if settings.cerebras_api_key:
        providers.append(OpenAICompatibleProvider(
            name="cerebras",
            model="gpt-oss-120b",
            base_url="https://api.cerebras.ai/v1",
            api_key=settings.cerebras_api_key,
            rpm_limit=30,
            rpd_limit=1000,
            tpd_limit=1_000_000,
        ))

    # Ollama — local fallback, always last
    providers.append(OllamaProvider(
        name="ollama",
        model=settings.ollama_model,
        base_url=settings.ollama_base_url,
        api_key="ollama",
        rpm_limit=999,
    ))

    return providers
