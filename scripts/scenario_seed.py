"""Portfolio scenario seed — 'The Grain Thief'.

A scripted starting state that showcases every Lethe feature in one demo:
  - 5 distinct agents with opposing personalities
  - God plants a false rumor (the inciting incident)
  - God whispers paranoia and suspicion to specific agents
  - Then you run the daemon and watch the social graph fracture

Run this ONCE on a fresh DB, then start the daemon or API:
    python scripts/scenario_seed.py
    python scripts/daemon.py --interval 15
"""
from __future__ import annotations

import asyncio
import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))
if sys.platform == "win32":
    os.environ.setdefault("PYTHONIOENCODING", "utf-8")
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    sys.stderr.reconfigure(encoding="utf-8", errors="replace")

from rich import print as rprint
from rich.panel import Panel
from rich.table import Table

from lethe.agents.models import Agent, Personality
from lethe.god.interventions import GodAPI
from lethe.llm.embeddings import LocalEmbedder
from lethe.persistence.db import init_db


AGENTS = [
    Agent(
        id="alice",
        name="Alice",
        personality=Personality(openness=0.85, agreeableness=0.8, extraversion=0.7, neuroticism=0.3),
        goals=["run a beloved bakery", "be trusted by everyone"],
        backstory=(
            "Alice moved here two years ago after her fiancé left her in the city. "
            "She poured everything into the bakery. She is generous to a fault and "
            "hates conflict — but her trust, once broken, rarely recovers."
        ),
        current_location="bakery",
    ),
    Agent(
        id="bob",
        name="Bob",
        personality=Personality(openness=0.2, agreeableness=0.25, extraversion=0.35, neuroticism=0.75),
        goals=["protect his family's land", "keep outsiders out"],
        backstory=(
            "Bob's family has farmed this land for three generations. He lost half his crop "
            "to a bad harvest two winters ago and has been scraping by ever since. "
            "He is quick to anger and slow to forgive. He drinks too much."
        ),
        current_location="farm",
    ),
    Agent(
        id="carol",
        name="Carol",
        personality=Personality(openness=0.6, agreeableness=0.55, extraversion=0.95, conscientiousness=0.3),
        goals=["know everything happening in the village", "be at the centre of every story"],
        backstory=(
            "Carol inherited the tavern from her father. She is the village's unofficial "
            "memory — and its biggest liability. She does not lie, but she does embellish, "
            "and she cannot keep a secret to save her life."
        ),
        current_location="tavern",
    ),
    Agent(
        id="dmitri",
        name="Dmitri",
        personality=Personality(openness=0.45, agreeableness=0.6, extraversion=0.3, conscientiousness=0.9, neuroticism=0.15),
        goals=["maintain justice", "protect the community from its own worst impulses"],
        backstory=(
            "Dmitri has been village elder for eleven years. He is not elected — the villagers "
            "simply defer to him because he has always been right. He is patient, measured, "
            "and deeply private. He is the last person to act on rumour."
        ),
        current_location="church",
    ),
    Agent(
        id="mira",
        name="Mira",
        personality=Personality(openness=0.9, agreeableness=0.7, extraversion=0.5, neuroticism=0.5),
        goals=["uncover what is really happening", "document the truth before it is forgotten"],
        backstory=(
            "Mira arrived three weeks ago claiming to be a wandering herbalist. "
            "She keeps a journal. She asks too many questions. Nobody quite trusts her, "
            "but nobody can find a reason to dislike her either."
        ),
        current_location="town_square",
    ),
]


def seed(conn, embedder) -> None:
    rprint(Panel("[bold magenta]Lethe[/bold magenta] — The Grain Thief scenario", expand=False))

    for a in AGENTS:
        row = a.to_db_row()
        conn.execute(
            "INSERT OR IGNORE INTO agents "
            "(id, name, personality, goals, current_location, state, valence, arousal, base_valence, "
            "resilience, coping_style, birth_tick) "
            "VALUES (:id, :name, :personality, :goals, :current_location, :state, "
            ":valence, :arousal, :base_valence, :resilience, :coping_style, :birth_tick)",
            row,
        )
    conn.commit()

    t = Table(title="Agents seeded")
    t.add_column("Name"); t.add_column("Location"); t.add_column("Key trait")
    t.add_row("Alice",  "bakery",      "Generous, trusting, fears betrayal")
    t.add_row("Bob",    "farm",        "Paranoid, bitter, volatile")
    t.add_row("Carol",  "tavern",      "Sociable, gossipy, can't keep secrets")
    t.add_row("Dmitri", "church",      "Patient, just, waits for evidence")
    t.add_row("Mira",   "town_square", "Curious newcomer, secretly observing")
    rprint(t)

    god = GodAPI(conn, embedder)

    # ── The inciting rumour ──────────────────────────────────────────────────
    # God plants a false (or maybe not?) accusation through Carol.
    # Carol will spread it organically through the tavern.
    god.plant_rumor(
        origin_agent="carol",
        content=(
            "I heard from the miller's wife that Bob was seen carrying sacks from the "
            "communal grain store just before the Winter Festival — at night, when nobody "
            "was supposed to be there."
        ),
        tick=0,
    )
    rprint("[red]GOD:[/red] Planted grain-theft rumour via Carol.")

    # ── Private whispers ────────────────────────────────────────────────────
    god.whisper(
        agent_id="alice",
        content=(
            "Last week my bread flour ran low even though I thought I had plenty. "
            "I wonder if someone has been helping themselves."
        ),
        tick=0, importance=6.5, emotional_valence=-0.4,
    )
    god.whisper(
        agent_id="bob",
        content=(
            "People have been looking at me differently lately. I can feel it. "
            "Someone is spreading lies about me."
        ),
        tick=0, importance=7.5, emotional_valence=-0.7,
    )
    god.whisper(
        agent_id="mira",
        content=(
            "The tension in this village feels old. Like something has been simmering "
            "for a long time and is finally close to boiling over."
        ),
        tick=0, importance=6.0, emotional_valence=-0.2,
    )
    rprint("[cyan]GOD:[/cyan] Whispered paranoia to Alice, Bob, and Mira.")

    # ── Relationship priming ─────────────────────────────────────────────────
    god.nudge_relationship("bob", "carol", tick=0, delta_trust=-0.3)       # Bob already distrusts Carol
    god.nudge_relationship("alice", "bob", tick=0, delta_trust=0.2)        # Alice is still naive about Bob
    god.nudge_relationship("dmitri", "carol", tick=0, delta_trust=-0.15)   # Dmitri takes gossip with a grain of salt
    god.nudge_relationship("mira", "dmitri", tick=0, delta_trust=0.1)      # Mira gravitates to the elder
    rprint("[cyan]GOD:[/cyan] Primed relationships (Bob distrusts Carol, Alice naive, Dmitri skeptical).")

    rprint("\n[bold green]Scenario ready.[/bold green]")
    rprint("Next steps:")
    rprint("  [dim]Run the daemon:[/dim]  .venv/Scripts/python scripts/daemon.py --interval 15")
    rprint("  [dim]Run the API:[/dim]     .venv/Scripts/python -m uvicorn lethe.api.server:app --reload --port 8000")
    rprint("  [dim]Open UI:[/dim]         http://localhost:8000")
    rprint("\n[dim]Watch the rumour spread from Carol through the village. "
           "Bob will become defensive. Alice's trust will erode. "
           "Dmitri will wait for evidence. Mira will observe everything.[/dim]")


def reset_db(conn) -> None:
    tables = ["memories", "relationships", "world_events", "rumors", "world_state", "agents"]
    for t in tables:
        conn.execute(f"DELETE FROM {t}")
    conn.commit()
    rprint("[red]RESET:[/red] All tables cleared.")


def main() -> None:
    import argparse
    parser = argparse.ArgumentParser(description="Seed The Grain Thief scenario.")
    parser.add_argument("--reset", action="store_true", help="Wipe the DB before seeding.")
    args = parser.parse_args()

    conn = init_db()

    if args.reset:
        reset_db(conn)
    else:
        existing = conn.execute("SELECT COUNT(*) FROM agents").fetchone()[0]
        if existing:
            rprint(f"[yellow]Warning:[/yellow] DB already has {existing} agents. Use --reset to start fresh.")
            conn.close()
            return

    embedder = LocalEmbedder()
    seed(conn, embedder)
    conn.close()


if __name__ == "__main__":
    main()
