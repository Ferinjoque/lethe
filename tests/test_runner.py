"""Tests for the in-process WorldRunner — deterministic, no real LLM, no real sleeps."""
from __future__ import annotations

import asyncio
import json

import pytest

from lethe.llm.embeddings import MockEmbedder
from lethe.persistence.db import init_db
from lethe.world.budget import UsageLedger
from lethe.world.clock import SimClock
from lethe.world.runner import WorldRunner
from lethe.world.scheduler import AdaptiveScheduler, CadenceConfig
from lethe.world.tick import TickEngine


class FakeRouter:
    """Deterministic router: counts tokens, optionally fails."""

    def __init__(self, tokens_per_call: int = 50, fail: bool = False):
        self.tokens_per_call = tokens_per_call
        self.fail = fail
        self._tokens = 0
        self.providers = []

    async def system_complete(self, system: str, user: str, max_tokens: int = 512) -> str:
        if self.fail:
            raise RuntimeError("simulated provider failure")
        self._tokens += self.tokens_per_call
        return "Hello, neighbour."

    async def complete(self, messages, max_tokens: int = 512):
        if self.fail:
            raise RuntimeError("simulated provider failure")
        self._tokens += self.tokens_per_call

        class _R:
            content = "Hello, neighbour."
        return _R()

    def total_tokens_used(self) -> int:
        return self._tokens

    def total_cost_usd(self) -> float:
        return 0.0

    def seed_cost(self, cost_usd: float) -> None:
        pass


def _seed_two_agents(conn):
    for aid, name in [("alice", "Alice"), ("bob", "Bob")]:
        conn.execute(
            "INSERT INTO agents (id, name, personality, current_location) VALUES (?,?,?,?)",
            (aid, name, json.dumps({"openness": 0.6, "extraversion": 0.5,
                                    "neuroticism": 0.4}), "town_square"),
        )
    conn.commit()


def _make_runner(fail=False, interval=0.01, on_event=None):
    conn = init_db(":memory:")
    _seed_two_agents(conn)
    router = FakeRouter(fail=fail)
    engine = TickEngine(conn, router, MockEmbedder())
    cfg = CadenceConfig(min_interval=interval, max_interval=0.05)
    sched = AdaptiveScheduler(cfg, enabled=False, fixed_interval=interval)
    runner = WorldRunner(engine, sched, UsageLedger(conn), router, SimClock(conn),
                         on_event=on_event)
    return runner, conn


async def _wait_for(predicate, timeout=5.0, poll=0.02):
    elapsed = 0.0
    while elapsed < timeout:
        if predicate():
            return True
        await asyncio.sleep(poll)
        elapsed += poll
    return False


async def test_runner_ticks_and_advances_clock():
    events = []
    runner, conn = _make_runner(on_event=events.append)
    runner.start()
    ok = await _wait_for(lambda: runner.status()["ticks_this_run"] >= 2)
    await runner.stop()
    assert ok
    assert runner.status()["tick"] >= 2
    assert not runner.status()["running"]
    conn.close()


async def test_runner_emits_events():
    events = []
    runner, conn = _make_runner(on_event=events.append)
    runner.start()
    await _wait_for(lambda: len(events) >= 1)
    await runner.stop()
    assert any(e.get("type") == "dialogue" for e in events)
    conn.close()


async def test_runner_records_token_usage():
    runner, conn = _make_runner()
    runner.start()
    await _wait_for(lambda: runner.status()["tokens_today"] > 0)
    await runner.stop()
    assert runner.status()["tokens_today"] > 0
    assert runner.status()["tokens_per_tick"] > 0
    conn.close()


async def test_runner_pause_resume():
    runner, conn = _make_runner()
    runner.start()
    await _wait_for(lambda: runner.status()["ticks_this_run"] >= 1)
    runner.pause()
    await asyncio.sleep(0.1)
    paused_tick = runner.status()["tick"]
    await asyncio.sleep(0.2)
    assert runner.status()["tick"] == paused_tick  # frozen while paused
    assert runner.status()["paused"] is True
    runner.resume()
    await _wait_for(lambda: runner.status()["tick"] > paused_tick)
    await runner.stop()
    assert runner.status()["tick"] > paused_tick
    conn.close()


async def test_runner_survives_failing_ticks():
    runner, conn = _make_runner(fail=True)
    runner.start()
    ok = await _wait_for(lambda: runner.status()["error_streak"] >= 2)
    # Runner must still be alive despite repeated failures
    assert runner.status()["running"] is True
    assert runner.status()["last_error"] is not None
    await runner.stop()
    assert ok
    conn.close()


async def test_runner_start_idempotent():
    runner, conn = _make_runner()
    runner.start()
    runner.start()  # second call is a no-op, not a crash
    await _wait_for(lambda: runner.status()["ticks_this_run"] >= 1)
    await runner.stop()
    conn.close()


async def test_runner_set_interval_override():
    runner, conn = _make_runner()
    runner.set_interval(42.0)
    assert runner._scheduler.fixed_interval == 42.0
    runner.set_interval(None)
    assert runner._scheduler.fixed_interval is None
    conn.close()
