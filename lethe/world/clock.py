"""Simulation clock — tracks current tick and wall-clock time."""
from __future__ import annotations

import sqlite3
import time


class SimClock:
    """Persistent sim clock stored in world_state."""

    _KEY_TICK = "current_tick"
    _KEY_WALL = "world_wall_start"

    def __init__(self, conn: sqlite3.Connection) -> None:
        self._conn = conn
        self._ensure_initialized()

    def _ensure_initialized(self) -> None:
        # SELECT-guard so the common (already-initialised) path never writes —
        # important because SimClock is constructed on read endpoints across many
        # threads. INSERT OR IGNORE keeps the rare cold-start write race-safe
        # (concurrent first-access can't raise a UNIQUE violation).
        row = self._conn.execute(
            "SELECT value FROM world_state WHERE key=?", (self._KEY_TICK,)
        ).fetchone()
        if row is None:
            self._conn.execute(
                "INSERT OR IGNORE INTO world_state VALUES (?, ?)", (self._KEY_TICK, "0")
            )
            self._conn.execute(
                "INSERT OR IGNORE INTO world_state VALUES (?, ?)",
                (self._KEY_WALL, str(time.time())),
            )
            self._conn.commit()

    @property
    def tick(self) -> int:
        row = self._conn.execute(
            "SELECT value FROM world_state WHERE key=?", (self._KEY_TICK,)
        ).fetchone()
        if row is None or row["value"] is None:
            return 0
        return int(row["value"])

    def advance(self) -> int:
        """Increment tick by 1 and return the new tick value."""
        new_tick = self.tick + 1
        self._conn.execute(
            "UPDATE world_state SET value=? WHERE key=?",
            (str(new_tick), self._KEY_TICK),
        )
        self._conn.commit()
        return new_tick

    def wall_start(self) -> float:
        row = self._conn.execute(
            "SELECT value FROM world_state WHERE key=?", (self._KEY_WALL,)
        ).fetchone()
        return float(row["value"]) if row else time.time()
