"""Background daemon — runs the world continuously while you're away.

NOTE: With `LETHE_AUTORUN=1`, the API server runs the world in-process and you
do NOT need this daemon at all (one `uvicorn` does everything). This script
remains for headless / cron / no-API deployments. It now shares the same
`WorldRunner` + `AdaptiveScheduler` as the server, so cadence behaves identically.

Usage:
    python scripts/daemon.py [--ticks N] [--interval SECONDS] [--adaptive]

With no args: runs indefinitely on the adaptive schedule (budget- and
time-of-day-aware). Pass --interval to pin a fixed cadence instead.
"""
from __future__ import annotations

import argparse
import asyncio
import os
import signal
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

if sys.platform == "win32":
    os.environ.setdefault("PYTHONIOENCODING", "utf-8")
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    sys.stderr.reconfigure(encoding="utf-8", errors="replace")

from rich import print as rprint

from lethe.config import settings
from lethe.llm.embeddings import LocalEmbedder
from lethe.llm.router import LLMRouter
from lethe.persistence.db import init_db
from lethe.world.budget import UsageLedger
from lethe.world.clock import SimClock
from lethe.world.runner import WorldRunner
from lethe.world.scheduler import AdaptiveScheduler, CadenceConfig
from lethe.world.tick import TickEngine


def _print_event(ev: dict) -> None:
    t = ev.get("type", "?")
    tick = ev.get("tick", "?")
    colors = {"dialogue": "cyan", "journal": "yellow", "distortion": "red",
              "consolidation": "magenta", "movement": "dim"}
    style = colors.get(t, "white")
    who = ev.get("speaker") or ev.get("agent") or ""
    to = ev.get("listener", "")
    arrow = f" -> {to}" if to else ""
    content = (ev.get("content") or "")[:90]
    rprint(f"[dim]t{tick}[/dim] [{style}]{t}[/{style}] {who}{arrow}: {content}")


async def run(max_ticks: int | None, interval: float | None, adaptive: bool) -> None:
    conn = init_db()
    clock = SimClock(conn)
    rprint(f"[bold green]Lethe daemon starting.[/bold green] Current tick: {clock.tick}")

    router = LLMRouter.from_settings()
    embedder = LocalEmbedder()
    engine = TickEngine(conn, router, embedder)

    cfg = CadenceConfig(
        min_interval=settings.tick_min_seconds,
        max_interval=settings.tick_max_seconds,
        daily_token_budget=settings.daily_token_budget,
        day_start_hour=settings.day_start_hour,
        night_start_hour=settings.night_start_hour,
        night_slowdown=settings.night_slowdown,
        est_tokens_per_tick=settings.est_tokens_per_tick,
    )
    scheduler = AdaptiveScheduler(
        cfg,
        enabled=adaptive and interval is None,
        fixed_interval=interval,
    )
    runner = WorldRunner(engine, scheduler, UsageLedger(conn), router, clock,
                         on_event=_print_event)

    loop = asyncio.get_running_loop()

    def _shutdown() -> None:
        rprint("\n[yellow]Stopping daemon — world state saved.[/yellow]")
        runner._running = False
        runner._stop.set()

    for sig in (signal.SIGINT, getattr(signal, "SIGTERM", None)):
        if sig is not None:
            try:
                loop.add_signal_handler(sig, _shutdown)
            except NotImplementedError:  # Windows: fall back to signal.signal
                signal.signal(sig, lambda *_: _shutdown())

    runner.start()

    # Honor --ticks for finite runs (used by smoke tests).
    while runner.status()["running"]:
        if max_ticks is not None and runner.status()["ticks_this_run"] >= max_ticks:
            break
        await asyncio.sleep(0.5)

    await runner.stop()
    rprint(f"[dim]Daemon stopped. World at tick {clock.tick}.[/dim]")
    conn.close()


def main() -> None:
    parser = argparse.ArgumentParser(description="Lethe world daemon")
    parser.add_argument("--ticks", type=int, default=None,
                        help="Max ticks to run (default: infinite)")
    parser.add_argument("--interval", type=float, default=None,
                        help="Pin a fixed cadence in seconds (default: adaptive)")
    parser.add_argument("--adaptive", action="store_true", default=True,
                        help="Use the adaptive budget/time-of-day scheduler (default on)")
    args = parser.parse_args()
    asyncio.run(run(args.ticks, args.interval, args.adaptive))


if __name__ == "__main__":
    main()
