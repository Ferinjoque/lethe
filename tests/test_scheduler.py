"""Tests for the adaptive tick scheduler (pure, no sleeping)."""
from __future__ import annotations

from datetime import datetime

import pytest

from lethe.world.scheduler import (
    AdaptiveScheduler,
    CadenceConfig,
    _is_night,
    _seconds_left_in_active_window,
)


# ── day/night classification ─────────────────────────────────────
def test_is_night_normal_window():
    # active 07:00–23:00
    assert _is_night(datetime(2026, 1, 1, 3, 0), 7, 23) is True
    assert _is_night(datetime(2026, 1, 1, 12, 0), 7, 23) is False
    assert _is_night(datetime(2026, 1, 1, 23, 30), 7, 23) is True
    assert _is_night(datetime(2026, 1, 1, 7, 0), 7, 23) is False


def test_is_night_wrap_around_window():
    # active 22:00–06:00 (overnight active window)
    assert _is_night(datetime(2026, 1, 1, 23, 0), 22, 6) is False
    assert _is_night(datetime(2026, 1, 1, 2, 0), 22, 6) is False
    assert _is_night(datetime(2026, 1, 1, 12, 0), 22, 6) is True


def test_is_night_equal_hours_never_night():
    assert _is_night(datetime(2026, 1, 1, 3, 0), 0, 0) is False


def test_seconds_left_positive_and_floored():
    now = datetime(2026, 1, 1, 22, 30)
    left = _seconds_left_in_active_window(now, 7, 23)
    assert 0 < left <= 1800 + 1
    # Right at the boundary it should still return at least 60s (no zero spike)
    boundary = datetime(2026, 1, 1, 23, 0)
    assert _seconds_left_in_active_window(boundary, 7, 23) >= 60.0


# ── interval computation ─────────────────────────────────────────
def _cfg(**kw):
    base = dict(min_interval=8.0, max_interval=900.0, daily_token_budget=2_000_000,
                day_start_hour=7, night_start_hour=23, night_slowdown=4.0,
                est_tokens_per_tick=3500)
    base.update(kw)
    return CadenceConfig(**base)


def test_interval_clamped_to_min():
    s = AdaptiveScheduler(_cfg())
    # Huge remaining budget, lots of time → interval would be tiny → clamps to min
    interval = s.compute_interval(now=datetime(2026, 1, 1, 8, 0),
                                  tokens_used_today=0, avg_tokens_per_tick=10)
    assert interval == 8.0


def test_interval_grows_as_budget_shrinks():
    s = AdaptiveScheduler(_cfg(min_interval=0.001))
    now = datetime(2026, 1, 1, 8, 0)
    fresh = s.compute_interval(now=now, tokens_used_today=0, avg_tokens_per_tick=3500)
    nearly_spent = s.compute_interval(now=now, tokens_used_today=1_999_000,
                                      avg_tokens_per_tick=3500)
    assert nearly_spent > fresh


def test_budget_exhausted_coasts_at_max():
    s = AdaptiveScheduler(_cfg())
    interval = s.compute_interval(now=datetime(2026, 1, 1, 8, 0),
                                  tokens_used_today=5_000_000, avg_tokens_per_tick=3500)
    assert interval == 900.0


def test_night_slowdown_applied():
    s = AdaptiveScheduler(_cfg(min_interval=0.001))
    day = s.compute_interval(now=datetime(2026, 1, 1, 12, 0),
                             tokens_used_today=1_000_000, avg_tokens_per_tick=3500)
    night = s.compute_interval(now=datetime(2026, 1, 1, 2, 0),
                               tokens_used_today=1_000_000, avg_tokens_per_tick=3500)
    assert night > day


def test_disabled_returns_min():
    s = AdaptiveScheduler(_cfg(), enabled=False)
    assert s.compute_interval(now=datetime(2026, 1, 1, 12, 0),
                              tokens_used_today=0) == 8.0


def test_fixed_override_clamped_and_night_aware():
    s = AdaptiveScheduler(_cfg(), fixed_interval=30.0)
    day = s.compute_interval(now=datetime(2026, 1, 1, 12, 0), tokens_used_today=0)
    assert day == 30.0
    night = s.compute_interval(now=datetime(2026, 1, 1, 2, 0), tokens_used_today=0)
    assert night == 120.0  # 30 * 4 slowdown, under max
    # Clearing the override restores adaptive pacing
    s.set_override(None)
    assert s.fixed_interval is None


def test_last_interval_tracks_latest():
    s = AdaptiveScheduler(_cfg())
    s.compute_interval(now=datetime(2026, 1, 1, 12, 0), tokens_used_today=0)
    assert s.last_interval == s._last_interval
