"""Adaptive tick scheduler — decides how long to wait between world ticks.

The world should run continuously for days on a free API tier without exhausting
it, and idle cheaply overnight. The scheduler computes an interval from three
signals:

  1. Budget pacing — spread the remaining daily token budget evenly across the
     remaining seconds of the active window, given the measured tokens/tick.
  2. Day/night profile — outside active hours, multiply the interval by
     `night_slowdown` so the world breathes slowly while nobody is watching.
  3. Hard clamp — never faster than `min_interval`, never slower than `max_interval`.

`compute_interval` is pure (takes an injected `now` + measured usage), so it is
fully unit-testable without sleeping or patching the clock.
"""
from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, timedelta


@dataclass
class CadenceConfig:
    min_interval: float = 8.0
    max_interval: float = 900.0
    daily_token_budget: int = 2_000_000
    day_start_hour: int = 7
    night_start_hour: int = 23
    night_slowdown: float = 4.0
    est_tokens_per_tick: int = 3500


def _is_night(now: datetime, day_start: int, night_start: int) -> bool:
    """True when `now` is outside the active [day_start, night_start) window.

    Handles both normal windows (day_start < night_start) and wrap-around
    windows (e.g. active 22:00–06:00).
    """
    h = now.hour
    if day_start == night_start:
        return False
    if day_start < night_start:
        return not (day_start <= h < night_start)
    # wrap-around active window
    return not (h >= day_start or h < night_start)


def _seconds_left_in_active_window(now: datetime, day_start: int, night_start: int) -> float:
    """Seconds from `now` until the active window next ends (the next night_start).

    Used to pace the budget. Always returns at least 60s to avoid divide-by-zero
    spikes near the boundary.
    """
    end = now.replace(hour=night_start % 24, minute=0, second=0, microsecond=0)
    if end <= now:
        end = end + timedelta(days=1)
    return max(60.0, (end - now).total_seconds())


class AdaptiveScheduler:
    """Computes the next tick interval from budget + time-of-day."""

    def __init__(self, cfg: CadenceConfig | None = None, *, enabled: bool = True,
                 fixed_interval: float | None = None) -> None:
        self.cfg = cfg or CadenceConfig()
        self.enabled = enabled
        # When adaptive cadence is off (or a manual override is set), this fixed
        # value is returned directly (still clamped).
        self.fixed_interval = fixed_interval
        self._last_interval: float = self.cfg.min_interval

    @property
    def last_interval(self) -> float:
        return self._last_interval

    def set_override(self, seconds: float | None) -> None:
        """Pin the interval to a manual value (None clears it → back to adaptive)."""
        self.fixed_interval = seconds

    def compute_interval(
        self,
        *,
        now: datetime,
        tokens_used_today: int,
        avg_tokens_per_tick: float | None = None,
    ) -> float:
        cfg = self.cfg
        clamp = lambda v: max(cfg.min_interval, min(cfg.max_interval, v))

        if self.fixed_interval is not None:
            interval = self.fixed_interval
            if _is_night(now, cfg.day_start_hour, cfg.night_start_hour):
                interval *= cfg.night_slowdown
            self._last_interval = clamp(interval)
            return self._last_interval

        if not self.enabled:
            self._last_interval = clamp(cfg.min_interval)
            return self._last_interval

        per_tick = avg_tokens_per_tick or float(cfg.est_tokens_per_tick)
        per_tick = max(1.0, per_tick)

        remaining_tokens = max(0, cfg.daily_token_budget - tokens_used_today)
        if remaining_tokens <= 0:
            # Budget spent — coast at the slowest allowed cadence until midnight reset.
            self._last_interval = cfg.max_interval
            return self._last_interval

        seconds_left = _seconds_left_in_active_window(
            now, cfg.day_start_hour, cfg.night_start_hour
        )
        ticks_affordable = remaining_tokens / per_tick
        # Spread the affordable ticks across the time left in the active window.
        interval = seconds_left / max(1.0, ticks_affordable)

        if _is_night(now, cfg.day_start_hour, cfg.night_start_hour):
            interval *= cfg.night_slowdown

        self._last_interval = clamp(interval)
        return self._last_interval
