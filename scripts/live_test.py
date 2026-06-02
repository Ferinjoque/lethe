"""Live integration test: 4 agents, 3 ticks, god interventions, real LLMs."""
import asyncio
import sys
import os
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))
if sys.platform == "win32":
    os.environ.setdefault("PYTHONIOENCODING", "utf-8")
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    sys.stderr.reconfigure(encoding="utf-8", errors="replace")

from lethe.agents.models import Agent, Personality
from lethe.god.interventions import GodAPI
from lethe.llm.embeddings import LocalEmbedder
from lethe.llm.router import LLMRouter
from lethe.persistence.db import init_db
from lethe.world.tick import TickEngine


async def main() -> None:
    conn = init_db()

    agents = [
        Agent("alice",  "Alice",
              Personality(openness=0.85, agreeableness=0.8, extraversion=0.7),
              ["become the village baker", "find love"],
              "A warm woman who moved here after a failed city career."),
        Agent("bob",    "Bob",
              Personality(openness=0.25, neuroticism=0.7, agreeableness=0.3),
              ["protect his land", "distrust newcomers"],
              "A grumpy farmer who resents change."),
        Agent("carol",  "Carol",
              Personality(openness=0.6, extraversion=0.9, conscientiousness=0.4),
              ["know everything about everyone", "spread gossip"],
              "The village gossip and innkeeper."),
        Agent("dmitri", "Dmitri",
              Personality(openness=0.5, conscientiousness=0.9, neuroticism=0.2),
              ["maintain order", "keep the peace"],
              "The stoic village elder, slow to trust."),
    ]
    for a in agents:
        conn.execute(
            "INSERT OR IGNORE INTO agents "
            "(id,name,personality,goals,current_location,state) "
            "VALUES (:id,:name,:personality,:goals,:current_location,:state)",
            a.to_db_row(),
        )
    conn.commit()
    print("Seeded 4 agents: Alice, Bob, Carol, Dmitri")

    router = LLMRouter.from_settings()
    print(f"LLM providers: {[p.name for p in router.providers]}")

    embedder = LocalEmbedder()
    engine = TickEngine(conn, router, embedder)
    god = GodAPI(conn, embedder)

    # God interventions before tick 1
    god.plant_rumor(
        "carol",
        "Bob was seen stealing grain from the communal store last winter.",
        tick=0,
    )
    god.whisper(
        "alice",
        "I have a feeling Bob has been watching my bakery a bit too closely.",
        tick=0,
        importance=6.0,
        emotional_valence=-0.3,
    )
    god.nudge_relationship("bob", "carol", tick=0, delta_trust=-0.25)
    print("God: planted rumor via Carol, whispered to Alice, nudged Bob<->Carol trust -0.25")

    # Run 3 ticks
    for t in range(1, 4):
        print(f"\n{'='*60}")
        print(f"TICK {t}")
        print("="*60)
        result = await engine.tick()
        for ev in result.events:
            speaker = ev.get("speaker", "?")
            listener = ev.get("listener", "?")
            content = ev.get("content", "")
            print(f"  [{speaker} -> {listener}]")
            print(f"    {content[:200]}")
        if result.distortions:
            for d in result.distortions:
                print(f"  [DISTORTION/{d['stage']}] {d['agent']}: {d['original_snippet']}...")
        if result.consolidations:
            print(f"  [CONSOLIDATION] agents: {result.consolidations}")

    # Print budget
    print("\n" + "="*60)
    print("BUDGET SUMMARY")
    print("="*60)
    for p in router.providers:
        print(f"  {p.budget_summary()}")

    # Quick memory inspection
    from lethe.memory.store import MemoryStore
    store = MemoryStore(conn)
    print("\nMEMORY COUNTS")
    for a in agents:
        mems = store.all_for_agent(a.id)
        distorted = [m for m in mems if m.distortion_level != "none"]
        print(f"  {a.name}: {len(mems)} memories, {len(distorted)} distorted")

    conn.close()


if __name__ == "__main__":
    asyncio.run(main())
