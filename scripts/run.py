"""Phase 0 smoke test: two agents have a conversation.

Usage:
    python scripts/run.py

Requires at least one LLM provider configured in .env,
or Ollama running locally (ollama serve / ollama run qwen2.5:7b).
"""
from __future__ import annotations

import asyncio
import os
import sys
from pathlib import Path

# Force UTF-8 on Windows so rich emojis don't crash the terminal
if sys.platform == "win32":
    os.environ.setdefault("PYTHONIOENCODING", "utf-8")
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    sys.stderr.reconfigure(encoding="utf-8", errors="replace")

# allow running from repo root without install
sys.path.insert(0, str(Path(__file__).parent.parent))

from rich import print as rprint
from rich.panel import Panel
from rich.table import Table

from lethe.agents.models import Agent, Personality
from lethe.llm.embeddings import LocalEmbedder
from lethe.llm.router import LLMRouter
from lethe.persistence.db import init_db
from lethe.world.tick import TickEngine


def seed_agents(conn) -> None:
    agents = [
        Agent(
            id="alice",
            name="Alice",
            personality=Personality(openness=0.8, agreeableness=0.7, extraversion=0.6),
            goals=["find love", "become a baker"],
            backstory="A warm-hearted woman who moved to the village after a failed city career.",
        ),
        Agent(
            id="bob",
            name="Bob",
            personality=Personality(openness=0.3, neuroticism=0.65, agreeableness=0.35),
            goals=["protect his land", "distrust outsiders"],
            backstory="A grumpy farmer who has lived here all his life and resents change.",
        ),
    ]
    for a in agents:
        conn.execute(
            "INSERT OR IGNORE INTO agents (id, name, personality, goals, current_location, state) "
            "VALUES (:id, :name, :personality, :goals, :current_location, :state)",
            a.to_db_row(),
        )
    conn.commit()
    rprint("[green]Seeded 2 agents: Alice (warm baker) and Bob (grumpy farmer)[/green]")


async def main() -> None:
    rprint(Panel("[bold magenta]Lethe[/bold magenta] — Phase 0 smoke test", expand=False))

    conn = init_db()   # uses LETHE_DB_PATH from .env or default lethe.db
    seed_agents(conn)

    router = LLMRouter.from_settings()
    rprint(f"[cyan]LLM providers:[/cyan] {[p.name for p in router.providers]}")

    # Use real local embedder (downloads model on first run, ~33 MB)
    embedder = LocalEmbedder()

    engine = TickEngine(conn, router, embedder)

    rprint("\n[bold]Running tick 1…[/bold]")
    result = await engine.tick()

    table = Table(title=f"Tick {result.tick} — World Events")
    table.add_column("Speaker", style="cyan")
    table.add_column("Listener", style="green")
    table.add_column("Said")

    for ev in result.events:
        table.add_row(ev["speaker"], ev["listener"], ev["content"])

    rprint(table)

    # Show memory counts
    from lethe.memory.store import MemoryStore
    store = MemoryStore(conn)
    rprint(f"\n[dim]Memories stored — Alice: {store.count('alice')}, Bob: {store.count('bob')}[/dim]")
    rprint("\n[bold green]✓ Phase 0 complete.[/bold green] World is alive.")
    conn.close()


if __name__ == "__main__":
    asyncio.run(main())
