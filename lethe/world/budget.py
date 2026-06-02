"""Daily token / tick usage ledger — persisted in world_state so it survives restarts.

Keys are date-scoped (`usage:<YYYYMMDD>:tokens`), so a new day resets naturally
without a cron job. The AdaptiveScheduler reads this to spread the daily token
budget across the active hours.
"""
from __future__ import annotations

import sqlite3
from datetime import date, datetime


def _today_key(when: datetime | None = None) -> str:
    d = (when or datetime.now()).date()
    return d.isoformat().replace("-", "")


class UsageLedger:
    """Tracks tokens and ticks consumed per calendar day, persisted in world_state."""

    def __init__(self, conn: sqlite3.Connection) -> None:
        self._conn = conn

    def _get(self, key: str) -> int:
        row = self._conn.execute(
            "SELECT value FROM world_state WHERE key=?", (key,)
        ).fetchone()
        if row is None:
            return 0
        try:
            return int(row["value"])
        except (ValueError, TypeError):
            return 0

    def _set(self, key: str, value: int) -> None:
        self._conn.execute(
            "INSERT INTO world_state (key, value) VALUES (?, ?) "
            "ON CONFLICT(key) DO UPDATE SET value=excluded.value",
            (key, str(value)),
        )
        self._conn.commit()

    def _get_float(self, key: str) -> float:
        row = self._conn.execute(
            "SELECT value FROM world_state WHERE key=?", (key,)
        ).fetchone()
        if row is None:
            return 0.0
        try:
            return float(row["value"])
        except (ValueError, TypeError):
            return 0.0

    def _set_float(self, key: str, value: float) -> None:
        self._conn.execute(
            "INSERT INTO world_state (key, value) VALUES (?, ?) "
            "ON CONFLICT(key) DO UPDATE SET value=excluded.value",
            (key, repr(value)),
        )
        self._conn.commit()

    def tokens_today(self, when: datetime | None = None) -> int:
        return self._get(f"usage:{_today_key(when)}:tokens")

    def ticks_today(self, when: datetime | None = None) -> int:
        return self._get(f"usage:{_today_key(when)}:ticks")

    def cost_today(self, when: datetime | None = None) -> float:
        """Estimated USD spend recorded today (persisted across restarts)."""
        return self._get_float(f"usage:{_today_key(when)}:cost_usd")

    def record(self, tokens: int, ticks: int = 1, cost: float = 0.0,
               when: datetime | None = None) -> None:
        """Add `tokens`, `ticks`, and `cost` (USD) to today's running totals."""
        day = _today_key(when)
        self._set(f"usage:{day}:tokens", self.tokens_today(when) + max(0, tokens))
        self._set(f"usage:{day}:ticks", self.ticks_today(when) + max(0, ticks))
        if cost > 0:
            self._set_float(f"usage:{day}:cost_usd", self.cost_today(when) + cost)

    def remaining_tokens(self, daily_budget: int, when: datetime | None = None) -> int:
        return max(0, daily_budget - self.tokens_today(when))

    def average_tokens_per_tick(self, fallback: int, when: datetime | None = None) -> float:
        ticks = self.ticks_today(when)
        if ticks <= 0:
            return float(fallback)
        return self.tokens_today(when) / ticks
