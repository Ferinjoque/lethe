"""In-process world runner — drives the simulation inside the API process.

This removes the two-terminal dance: with `LETHE_AUTORUN=1`, a single
`uvicorn lethe.api.server:app` runs the API, serves the frontend, AND ticks the
world on an adaptive schedule. Events are pushed to an optional callback (the
SSE queue) the instant they happen, so the live stream works without a separate
daemon polling the DB.

Design:
  - One asyncio task owns the loop. Pause/resume/stop are cooperative flags.
  - Every tick is wrapped in try/except: a single failing tick never kills the
    world. Repeated failures back off exponentially (capped) so a dead provider
    doesn't hot-loop.
  - Per-tick token cost is measured from the router and fed to the UsageLedger,
    which the AdaptiveScheduler reads to pace the daily budget.
"""
from __future__ import annotations

import asyncio
import logging
import random
from datetime import datetime
from typing import Awaitable, Callable

from ..config import settings
from ..llm.router import LLMRouter
from .budget import UsageLedger
from .clock import SimClock
from .scheduler import AdaptiveScheduler
from .tick import TickEngine, TickResult

log = logging.getLogger(__name__)

EventCallback = Callable[[dict], None] | Callable[[dict], Awaitable[None]]


class WorldRunner:
    """Owns the world tick loop as a single supervised asyncio task."""

    def __init__(
        self,
        engine: TickEngine,
        scheduler: AdaptiveScheduler,
        ledger: UsageLedger,
        router: LLMRouter,
        clock: SimClock,
        *,
        on_event: EventCallback | None = None,
    ) -> None:
        self._engine = engine
        self._scheduler = scheduler
        self._ledger = ledger
        self._router = router
        self._clock = clock
        self._on_event = on_event

        self._task: asyncio.Task | None = None
        self._running = False
        self._paused = False
        self._stop = asyncio.Event()

        self._total_ticks = 0
        self._error_streak = 0
        self._last_error: str | None = None
        self._last_tokens_per_tick: float = float(scheduler.cfg.est_tokens_per_tick)

        # Cached status fields. status() is called from FastAPI threadpool threads,
        # so it must NOT touch this runner's connection (owned by the loop thread).
        # These are seeded once here (loop thread) and refreshed after each tick.
        self._cached_tick = 0
        self._cached_tokens_today = 0
        self._cached_ticks_today = 0
        self._refresh_cache()

        # Carry persisted daily spend across restarts so the cost cap is honoured
        # even after the process is bounced mid-day.
        try:
            self._router.seed_cost(self._ledger.cost_today())
        except Exception:
            pass

        # Seed Python's RNG when LETHE_RANDOM_SEED >= 0 (experiment mode).
        if settings.random_seed >= 0:
            random.seed(settings.random_seed)
            log.info("WorldRunner: RNG seeded to %d (deterministic mode)", settings.random_seed)

    def _refresh_cache(self) -> None:
        """Read tick/usage from the DB. Only call on the loop thread (init + ticks)."""
        try:
            self._cached_tick = self._clock.tick
            self._cached_tokens_today = self._ledger.tokens_today()
            self._cached_ticks_today = self._ledger.ticks_today()
        except Exception:  # empty/locked DB at startup — leave defaults
            pass

    # ── lifecycle ────────────────────────────────────────────────
    def start(self) -> None:
        if self._running:
            return
        self._running = True
        self._paused = False
        self._stop.clear()
        self._task = asyncio.create_task(self._loop(), name="lethe-world-runner")
        log.info("WorldRunner started at tick %s", self._clock.tick)

    async def stop(self) -> None:
        self._running = False
        self._stop.set()
        if self._task:
            try:
                await asyncio.wait_for(self._task, timeout=5.0)
            except (asyncio.TimeoutError, asyncio.CancelledError):
                self._task.cancel()
        self._task = None
        log.info("WorldRunner stopped at tick %s", self._clock.tick)

    def pause(self) -> None:
        self._paused = True

    def resume(self) -> None:
        self._paused = False

    def set_interval(self, seconds: float | None) -> None:
        """Pin the cadence to a manual value, or None to restore adaptive pacing."""
        self._scheduler.set_override(seconds)

    # ── status ───────────────────────────────────────────────────
    def status(self) -> dict:
        # In-memory only — safe to call from any thread (no DB access).
        return {
            "running": self._running,
            "paused": self._paused,
            "tick": self._cached_tick,
            "ticks_this_run": self._total_ticks,
            "interval_seconds": round(self._scheduler.last_interval, 1),
            "adaptive": self._scheduler.enabled and self._scheduler.fixed_interval is None,
            "tokens_today": self._cached_tokens_today,
            "ticks_today": self._cached_ticks_today,
            "tokens_per_tick": round(self._last_tokens_per_tick, 1),
            "daily_token_budget": self._scheduler.cfg.daily_token_budget,
            "cost_usd": round(self._router.total_cost_usd(), 6),
            "error_streak": self._error_streak,
            "last_error": self._last_error,
        }

    # ── main loop ────────────────────────────────────────────────
    async def _emit(self, event: dict) -> None:
        if not self._on_event:
            return
        try:
            res = self._on_event(event)
            if asyncio.iscoroutine(res):
                await res
        except Exception as exc:  # never let a consumer break the loop
            log.debug("on_event callback raised: %s", exc)

    async def _run_one_tick(self) -> TickResult:
        tokens_before = self._router.total_tokens_used()
        cost_before = self._router.total_cost_usd()
        result = await self._engine.tick()
        tokens_after = self._router.total_tokens_used()
        cost_after = self._router.total_cost_usd()
        spent = max(0, tokens_after - tokens_before)
        cost = max(0.0, cost_after - cost_before)

        self._ledger.record(tokens=spent, ticks=1, cost=cost)
        if spent > 0:
            self._last_tokens_per_tick = self._ledger.average_tokens_per_tick(
                self._scheduler.cfg.est_tokens_per_tick
            )
        self._refresh_cache()   # loop thread — keeps status() values fresh

        # Stream every event (dialogue, journal, distortion, consolidation, …).
        for ev in result.events:
            await self._emit(ev)
        for d in result.distortions:
            await self._emit({"type": "distortion", "tick": result.tick,
                              "agent": d.get("agent", ""), "content": d.get("original_snippet", "")})
        for aid in result.consolidations:
            await self._emit({"type": "consolidation", "tick": result.tick, "agent": aid,
                              "content": "consolidated memories into a reflection"})
        return result

    def _next_interval(self) -> float:
        return self._scheduler.compute_interval(
            now=datetime.now(),
            tokens_used_today=self._ledger.tokens_today(),
            avg_tokens_per_tick=self._last_tokens_per_tick,
        )

    async def _sleep_interruptible(self, seconds: float) -> None:
        """Sleep, but wake immediately on stop."""
        try:
            await asyncio.wait_for(self._stop.wait(), timeout=seconds)
        except asyncio.TimeoutError:
            pass

    async def _loop(self) -> None:
        while self._running and not self._stop.is_set():
            if self._paused:
                await self._sleep_interruptible(1.0)
                continue
            try:
                await self._run_one_tick()
                self._total_ticks += 1
                self._error_streak = 0
                self._last_error = None
                interval = self._next_interval()
            except asyncio.CancelledError:
                raise
            except Exception as exc:
                self._error_streak += 1
                self._last_error = f"{type(exc).__name__}: {exc}"
                log.warning("Tick failed (streak %d): %s", self._error_streak, exc)
                # Exponential backoff, capped at max_interval.
                interval = min(
                    self._scheduler.cfg.max_interval,
                    self._scheduler.cfg.min_interval * (2 ** min(self._error_streak, 6)),
                )
            await self._sleep_interruptible(interval)
        self._running = False
