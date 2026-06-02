"""Tests for the daily usage ledger (persisted in world_state)."""
from __future__ import annotations

from datetime import datetime

import pytest

from lethe.persistence.db import init_db
from lethe.world.budget import UsageLedger, _today_key


@pytest.fixture
def conn():
    c = init_db(":memory:")
    yield c
    c.close()


def test_empty_ledger_reads_zero(conn):
    led = UsageLedger(conn)
    assert led.tokens_today() == 0
    assert led.ticks_today() == 0


def test_record_accumulates(conn):
    led = UsageLedger(conn)
    led.record(tokens=1000, ticks=1)
    led.record(tokens=500, ticks=1)
    assert led.tokens_today() == 1500
    assert led.ticks_today() == 2


def test_negative_values_floored(conn):
    led = UsageLedger(conn)
    led.record(tokens=-50, ticks=-3)
    assert led.tokens_today() == 0
    assert led.ticks_today() == 0


def test_remaining_tokens(conn):
    led = UsageLedger(conn)
    led.record(tokens=200_000)
    assert led.remaining_tokens(2_000_000) == 1_800_000
    led.record(tokens=5_000_000)
    assert led.remaining_tokens(2_000_000) == 0  # never negative


def test_average_tokens_per_tick(conn):
    led = UsageLedger(conn)
    assert led.average_tokens_per_tick(fallback=3500) == 3500.0  # no ticks → fallback
    led.record(tokens=3000, ticks=1)
    led.record(tokens=1000, ticks=1)
    assert led.average_tokens_per_tick(fallback=3500) == 2000.0


def test_day_scoped_keys_reset_next_day(conn):
    led = UsageLedger(conn)
    d1 = datetime(2026, 1, 1, 10, 0)
    d2 = datetime(2026, 1, 2, 10, 0)
    led.record(tokens=9999, when=d1)
    assert led.tokens_today(when=d1) == 9999
    assert led.tokens_today(when=d2) == 0  # new calendar day → fresh counter


def test_persists_across_ledger_instances(conn):
    UsageLedger(conn).record(tokens=4242)
    assert UsageLedger(conn).tokens_today() == 4242


def test_cost_accumulates_and_persists(conn):
    led = UsageLedger(conn)
    assert led.cost_today() == 0.0
    led.record(tokens=1000, cost=0.0123)
    led.record(tokens=500, cost=0.0077)
    assert led.cost_today() == pytest.approx(0.02)
    # survives a fresh ledger instance (persisted in world_state)
    assert UsageLedger(conn).cost_today() == pytest.approx(0.02)


def test_cost_is_day_scoped(conn):
    led = UsageLedger(conn)
    d1 = datetime(2026, 1, 1, 10, 0)
    d2 = datetime(2026, 1, 2, 10, 0)
    led.record(tokens=10, cost=0.5, when=d1)
    assert led.cost_today(when=d1) == pytest.approx(0.5)
    assert led.cost_today(when=d2) == 0.0


def test_today_key_format():
    assert _today_key(datetime(2026, 5, 31)) == "20260531"
