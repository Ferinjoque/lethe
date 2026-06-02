"""LLM router: tries providers in order, falls back on failure or rate-limit."""
from __future__ import annotations

import logging
from typing import Any

from .providers import LLMResponse, Provider, build_providers
from ..config import settings as _default_settings

log = logging.getLogger(__name__)


class LLMRouter:
    """Round-robin with fallback across free-tier providers.

    Usage:
        router = LLMRouter.from_settings()
        response = await router.complete([{"role": "user", "content": "..."}])
    """

    def __init__(self, providers: list[Provider]) -> None:
        if not providers:
            raise ValueError("LLMRouter requires at least one provider")
        self.providers = providers

    @classmethod
    def from_settings(cls, settings: Any = None) -> "LLMRouter":
        s = settings or _default_settings
        return cls(build_providers(s))

    def total_tokens_used(self) -> int:
        """Sum of tokens consumed across all providers this process-day.

        Used by the world runner to measure per-tick token cost for adaptive
        cadence. Counters reset per provider on their own 24h boundary.
        """
        return sum(getattr(p, "_daily_tokens", 0) for p in self.providers)

    def total_cost_usd(self) -> float:
        """Sum of estimated USD spend across paid providers this process-day."""
        return sum(getattr(p, "_daily_cost", 0.0) for p in self.providers)

    def seed_cost(self, cost_usd: float) -> None:
        """Seed already-spent USD (loaded from the DB on startup) onto the paid
        provider, so the daily cost cap carries across process restarts."""
        if cost_usd <= 0:
            return
        for p in self.providers:
            if getattr(p, "max_daily_cost_usd", 0.0):
                p._daily_cost = max(getattr(p, "_daily_cost", 0.0), cost_usd)
                break

    def usage_report(self) -> list[dict]:
        """Per-provider usage for the topbar / health endpoint."""
        report = []
        for p in self.providers:
            report.append({
                "name": p.name,
                "available": p.can_call(),
                "requests_today": getattr(p, "_daily_requests", 0),
                "tokens_today": getattr(p, "_daily_tokens", 0),
                "cost_usd": round(getattr(p, "_daily_cost", 0.0), 6),
                "max_daily_cost_usd": getattr(p, "max_daily_cost_usd", 0.0),
            })
        return report

    def budget_summary(self) -> list[str]:
        return [p.budget_summary() for p in self.providers]

    async def complete(
        self,
        messages: list[dict[str, str]],
        max_tokens: int = 512,
    ) -> LLMResponse:
        """Try each provider in order; raise if all fail."""
        errors: list[str] = []
        for provider in self.providers:
            if not provider.can_call():
                log.debug("Skipping %s (rate-limited or quota exhausted)", provider.name)
                continue
            try:
                log.debug("Calling %s/%s", provider.name, provider.model)
                return await provider.complete(messages, max_tokens=max_tokens)
            except Exception as exc:
                errors.append(f"{provider.name}: {exc}")
                log.warning("Provider %s failed: %s", provider.name, exc)
        raise RuntimeError(f"All LLM providers failed: {'; '.join(errors)}")

    async def system_complete(
        self,
        system: str,
        user: str,
        max_tokens: int = 512,
    ) -> str:
        """Convenience wrapper: system + user message → content string."""
        response = await self.complete(
            [
                {"role": "system", "content": system},
                {"role": "user", "content": user},
            ],
            max_tokens=max_tokens,
        )
        return response.content.strip()
