"""Headless experiment runner for Lethe.

Runs N independent worlds × K ticks each and writes per-tick metrics to a CSV.
Defaults to the MockEmbedder + stub LLM provider so batch sweeps cost nothing.
Reserve the real provider (drop --stub, keys in .env) for showcase runs.

Two ways to create conditions:
  --scenario A B C   run each named scenario as a separate condition (Exp 1)
  --vary KNOB v1 v2  vary a single config knob across values (Exp 2-4)

Scenarios (see SCENARIOS dict):
  grain_thief   the canonical seed — moderate whispers + planted rumour
  high_trauma   SAME information delivered as severe trauma (importance 9+,
                valence -0.9) → memories become core, mood craters
  low_trauma    SAME information delivered mildly (importance 4, valence -0.1)
                → never becomes core, mood barely moves
  neutral       SAME facts, zero emotional charge
  no_god        agents only, no interventions — pure baseline

Usage examples:

    # Smoke run
    .venv/Scripts/python scripts/experiment.py --worlds 3 --ticks 5 --stub

    # Experiment 1 — trauma vs control (the headline controlled comparison)
    .venv/Scripts/python scripts/experiment.py --worlds 8 --ticks 40 --stub \\
        --scenario high_trauma low_trauma neutral no_god \\
        --out findings/exp1_trauma.csv

    # Experiment 2 — distortion knob sweep
    .venv/Scripts/python scripts/experiment.py --worlds 10 --ticks 40 --stub \\
        --vary distortion_rumor_chance 0.0 0.1 0.3 0.5

NOTE ON STUB MODE: the stub LLM returns a fixed line, so belief/doctrine
*semantics* are degenerate (all agents converge on the same text). What the
stub DOES differentiate cleanly is the deterministic affective + structural
machinery: core_memories, mean_trust, distortion_rate, emergence_score,
location_entropy. For belief-semantic findings (real proto-myths, god
attribution of distinct content) run a --realllm showcase pass.

Output: findings/experiment_<timestamp>.csv
"""
from __future__ import annotations

import argparse
import asyncio
import csv
import os
import random
import shutil
import sys
import tempfile
import time
from datetime import datetime
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))
if sys.platform == "win32":
    os.environ.setdefault("PYTHONIOENCODING", "utf-8")

from lethe.llm.embeddings import MockEmbedder
from lethe.llm.router import LLMRouter
from lethe.persistence.db import init_db
from lethe.world.analysis import (
    compute_emergence, detect_arc, detect_proto_myth, god_attribution_rate,
)
from lethe.world.tick import TickEngine


# ── Metrics collected every tick ────────────────────────────────────────────

def _collect_metrics(conn, tick, world_id, world_seed, condition_name, knob_name, knob_value):
    em = compute_emergence(conn)
    arc = detect_arc(conn)["arc"]

    total_mems = conn.execute("SELECT COUNT(*) FROM memories").fetchone()[0] or 0
    dist_mems  = conn.execute(
        "SELECT COUNT(*) FROM memories WHERE distortion_level != 'none'"
    ).fetchone()[0] or 0
    rumour_count = conn.execute("SELECT COUNT(*) FROM rumors").fetchone()[0] or 0
    mean_trust = (conn.execute("SELECT AVG(trust) FROM relationships").fetchone()[0] or 0.5)

    def _safe_count(sql):
        try:
            return conn.execute(sql).fetchone()[0] or 0
        except Exception:
            return 0

    core_mems     = _safe_count("SELECT COUNT(*) FROM memories WHERE is_core = 1")
    belief_count  = _safe_count("SELECT COUNT(*) FROM beliefs")
    doctrine_count = _safe_count("SELECT COUNT(*) FROM doctrines")
    message_count = _safe_count("SELECT COUNT(*) FROM messages")

    # Mean mood + resilience across living agents
    try:
        row = conn.execute(
            "SELECT AVG(valence), AVG(resilience) FROM agents WHERE state != 'retired'"
        ).fetchone()
        mean_valence = round(float(row[0]), 4) if row and row[0] is not None else 0.0
        mean_resilience = round(float(row[1]), 4) if row and row[1] is not None else 0.2
    except Exception:
        mean_valence, mean_resilience = 0.0, 0.2

    try:
        proto = detect_proto_myth(conn)
        god_attr = god_attribution_rate(conn)
    except Exception:
        proto, god_attr = None, 0.0

    return {
        "scenario":        condition_name,
        "world_id":        world_id,
        "world_seed":      world_seed,
        "knob_name":       knob_name,
        "knob_value":      knob_value,
        "tick":            tick,
        "emergence_score": round(em.score, 4),
        "distortion_rate": round(em.distortion_rate, 4),
        "rumour_depth":    round(em.rumour_depth, 4),
        "trust_divergence":round(em.trust_divergence, 4),
        "location_entropy":round(em.location_entropy, 4),
        "arc":             arc,
        "total_memories":  total_mems,
        "distorted_memories": dist_mems,
        "core_memories":   core_mems,
        "rumour_count":    rumour_count,
        "mean_trust":      round(float(mean_trust), 4),
        "mean_valence":    mean_valence,
        "mean_resilience": mean_resilience,
        "belief_count":    belief_count,
        "doctrine_count":  doctrine_count,
        "message_count":   message_count,
        "proto_myth":      1 if proto else 0,
        "god_attribution_rate": round(god_attr, 4),
    }


# ── Stub LLM router: deterministic, zero cost ───────────────────────────────

class _StubProvider:
    name = "stub"
    model = "stub-model"

    def can_call(self) -> bool:
        return True

    def usage_report(self) -> dict:
        return {"name": "stub", "available": True, "requests_today": 0,
                "tokens_today": 0, "cost_usd": 0.0, "cap_usd": None}

    async def complete(self, messages, max_tokens=1024, **_):
        from lethe.llm.providers import LLMResponse
        return LLMResponse(content="Things are quiet here today.",
                           provider="stub", model="stub-model", tokens_used=18)


class StubRouter(LLMRouter):
    def __init__(self):
        super().__init__([_StubProvider()])  # type: ignore[arg-type]

    def total_tokens_used(self) -> int:
        return 0

    def total_cost_usd(self) -> float:
        return 0.0

    def seed_cost(self, _cost_usd: float) -> None:
        pass


# ── Scenarios ────────────────────────────────────────────────────────────────

def _agent_defs():
    from lethe.agents.models import Agent, Personality
    return [
        Agent(id="alice", name="Alice",
              personality=Personality(openness=0.85, agreeableness=0.8, extraversion=0.7, neuroticism=0.3),
              goals=["run a beloved bakery", "be trusted by everyone"],
              backstory="Alice moved here two years ago after her fiancé left her in the city.",
              current_location="bakery"),
        Agent(id="bob", name="Bob",
              personality=Personality(openness=0.2, agreeableness=0.25, extraversion=0.35, neuroticism=0.75),
              goals=["protect his family's land", "keep outsiders out"],
              backstory="Bob's family has farmed this land for three generations.",
              current_location="farm"),
        Agent(id="carol", name="Carol",
              personality=Personality(openness=0.6, agreeableness=0.55, extraversion=0.95, conscientiousness=0.3),
              goals=["know everything happening in the village", "be at the centre of every story"],
              backstory="Carol inherited the tavern from her father. She cannot keep a secret.",
              current_location="tavern"),
        Agent(id="dmitri", name="Dmitri",
              personality=Personality(openness=0.45, agreeableness=0.6, extraversion=0.3, conscientiousness=0.9, neuroticism=0.15),
              goals=["maintain justice", "protect the community"],
              backstory="Dmitri has been village elder for eleven years.",
              current_location="church"),
        Agent(id="mira", name="Mira",
              personality=Personality(openness=0.9, agreeableness=0.7, extraversion=0.5, neuroticism=0.5),
              goals=["uncover what is really happening", "document the truth"],
              backstory="Mira arrived three weeks ago claiming to be a wandering herbalist.",
              current_location="town_square"),
    ]


def _seed_agents(conn):
    for a in _agent_defs():
        row = a.to_db_row()
        conn.execute(
            "INSERT OR IGNORE INTO agents (id, name, personality, goals, current_location, state, "
            "valence, arousal, base_valence, resilience, coping_style, birth_tick) "
            "VALUES (:id, :name, :personality, :goals, :current_location, :state, "
            ":valence, :arousal, :base_valence, :resilience, :coping_style, :birth_tick)",
            row,
        )
    conn.commit()


# The SAME factual content across conditions — only the emotional framing differs.
_GRAIN_RUMOUR = ("I heard from the miller's wife that Bob was seen carrying sacks "
                 "from the communal grain store at night.")
_ALICE_FACT = "Last week my bread flour ran low. Someone may have helped themselves."
_BOB_FACT   = "People have been looking at me differently. Something is being said about me."
_MIRA_FACT  = "There is tension in the village about the grain stores."


def scenario_grain_thief(conn, embedder):
    from lethe.god.interventions import GodAPI
    _seed_agents(conn)
    god = GodAPI(conn, embedder)
    god.plant_rumor("carol", _GRAIN_RUMOUR, tick=0)
    god.whisper("alice", _ALICE_FACT, tick=0, importance=6.5, emotional_valence=-0.4)
    god.whisper("bob",   _BOB_FACT,   tick=0, importance=7.5, emotional_valence=-0.7)
    god.nudge_relationship("bob", "carol", tick=0, delta_trust=-0.3)
    god.nudge_relationship("alice", "bob", tick=0, delta_trust=0.2)


def scenario_high_trauma(conn, embedder):
    """Same information, delivered as severe trauma → core memories, mood craters."""
    from lethe.god.interventions import GodAPI
    _seed_agents(conn)
    god = GodAPI(conn, embedder)
    god.plant_rumor("carol", _GRAIN_RUMOUR, tick=0)
    god.whisper("alice", _ALICE_FACT, tick=0, importance=9.0, emotional_valence=-0.90)
    god.whisper("bob",   _BOB_FACT,   tick=0, importance=9.5, emotional_valence=-0.95)
    god.whisper("mira",  _MIRA_FACT,  tick=0, importance=8.5, emotional_valence=-0.85)
    god.nudge_relationship("bob", "carol", tick=0, delta_trust=-0.3)


def scenario_low_trauma(conn, embedder):
    """Same information, delivered mildly → never becomes core, mood barely moves."""
    from lethe.god.interventions import GodAPI
    _seed_agents(conn)
    god = GodAPI(conn, embedder)
    god.plant_rumor("carol", _GRAIN_RUMOUR, tick=0)
    god.whisper("alice", _ALICE_FACT, tick=0, importance=4.0, emotional_valence=-0.10)
    god.whisper("bob",   _BOB_FACT,   tick=0, importance=4.0, emotional_valence=-0.15)
    god.whisper("mira",  _MIRA_FACT,  tick=0, importance=3.5, emotional_valence=-0.10)
    god.nudge_relationship("bob", "carol", tick=0, delta_trust=-0.3)


def scenario_neutral(conn, embedder):
    """Same facts, zero emotional charge."""
    from lethe.god.interventions import GodAPI
    _seed_agents(conn)
    god = GodAPI(conn, embedder)
    god.plant_rumor("carol", _GRAIN_RUMOUR, tick=0)
    god.whisper("alice", _ALICE_FACT, tick=0, importance=5.0, emotional_valence=0.0)
    god.whisper("bob",   _BOB_FACT,   tick=0, importance=5.0, emotional_valence=0.0)
    god.whisper("mira",  _MIRA_FACT,  tick=0, importance=5.0, emotional_valence=0.0)


def scenario_no_god(conn, embedder):
    """Pure baseline — agents only, no interventions."""
    _seed_agents(conn)


SCENARIOS = {
    "grain_thief": scenario_grain_thief,
    "high_trauma": scenario_high_trauma,
    "low_trauma":  scenario_low_trauma,
    "neutral":     scenario_neutral,
    "no_god":      scenario_no_god,
}


# ── Per-world runner ─────────────────────────────────────────────────────────

async def run_world(world_id, world_seed, n_ticks, stub, condition_name,
                    knob_name, knob_value, scenario_fn):
    random.seed(world_seed)
    tmp = tempfile.mkdtemp(prefix=f"lethe_w{world_id}_")
    db_path = os.path.join(tmp, "world.db")
    conn = None
    try:
        conn = init_db(db_path)
        embedder = MockEmbedder()
        router: LLMRouter = StubRouter() if stub else LLMRouter.from_settings()
        scenario_fn(conn, embedder)
        engine = TickEngine(conn, router, embedder)
        rows = []
        for _ in range(n_ticks):
            try:
                result = await engine.tick()
                tick = result.tick
            except Exception as exc:
                print(f"  [world {world_id}] tick error: {exc}", file=sys.stderr)
                continue
            rows.append(_collect_metrics(
                conn, tick, world_id, world_seed, condition_name, knob_name, knob_value))
        return rows
    finally:
        if conn is not None:
            try:
                conn.close()
            except Exception:
                pass
        shutil.rmtree(tmp, ignore_errors=True)


# ── CSV writer ───────────────────────────────────────────────────────────────

FIELDNAMES = [
    "scenario", "world_id", "world_seed", "knob_name", "knob_value", "tick",
    "emergence_score", "distortion_rate", "rumour_depth", "trust_divergence",
    "location_entropy", "arc", "total_memories", "distorted_memories",
    "core_memories", "rumour_count", "mean_trust", "mean_valence",
    "mean_resilience", "belief_count", "doctrine_count", "message_count",
    "proto_myth", "god_attribution_rate",
]


def write_csv(rows, out_path: Path) -> None:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=FIELDNAMES)
        w.writeheader()
        w.writerows(rows)


# ── CLI ──────────────────────────────────────────────────────────────────────

def parse_args():
    p = argparse.ArgumentParser(description="Lethe headless experiment runner")
    p.add_argument("--worlds", type=int, default=3, help="Worlds per condition")
    p.add_argument("--ticks",  type=int, default=10, help="Ticks per world")
    p.add_argument("--seed",   type=int, default=0,  help="Base RNG seed")
    p.add_argument("--stub",   action="store_true", help="Use stub LLM (zero cost)")
    p.add_argument("--scenario", nargs="+", default=["grain_thief"],
                   help=f"One or more scenarios as conditions. Choices: {', '.join(SCENARIOS)}")
    p.add_argument("--vary", nargs="+", metavar=("KNOB", "V"),
                   help="Vary a config knob: --vary distortion_rumor_chance 0.1 0.3 0.5")
    p.add_argument("--out", default=None, help="Output CSV path")
    return p.parse_args()


async def main_async():
    args = parse_args()

    # Validate scenarios
    for s in args.scenario:
        if s not in SCENARIOS:
            print(f"Unknown scenario '{s}'. Choices: {', '.join(SCENARIOS)}", file=sys.stderr)
            sys.exit(1)

    knob_name = "none"
    knob_values = [0.0]
    if args.vary:
        knob_name = args.vary[0]
        try:
            knob_values = [float(v) for v in args.vary[1:]] or [0.0]
        except ValueError:
            print("--vary values must be numbers", file=sys.stderr)
            sys.exit(1)

    ts = datetime.now().strftime("%Y%m%d_%H%M%S")
    out_path = Path(args.out) if args.out else Path("findings") / f"experiment_{ts}.csv"

    # Conditions = scenarios × knob values
    conditions = [(s, kv) for s in args.scenario for kv in knob_values]
    total = args.worlds * len(conditions)
    print(f"Lethe experiment: {len(args.scenario)} scenario(s) × {len(knob_values)} knob value(s) "
          f"× {args.worlds} world(s) × {args.ticks} ticks = {total} runs")
    print(f"LLM mode: {'stub (free)' if args.stub else 'real (from .env)'}")
    print(f"Output: {out_path}\n")

    all_rows = []
    world_id = 0
    t0 = time.perf_counter()

    for scenario_name, knob_value in conditions:
        if knob_name != "none":
            from lethe.config import settings
            try:
                setattr(settings, knob_name, knob_value)
            except Exception as exc:
                print(f"  Warning: could not set {knob_name}: {exc}", file=sys.stderr)
        label = scenario_name + (f" [{knob_name}={knob_value}]" if knob_name != "none" else "")
        print(f"  Condition: {label}")
        scenario_fn = SCENARIOS[scenario_name]

        for _ in range(args.worlds):
            world_id += 1
            world_seed = args.seed + world_id
            print(f"    world {world_id}/{total} (seed={world_seed}) ...", end=" ", flush=True)
            t1 = time.perf_counter()
            rows = await run_world(
                world_id=world_id, world_seed=world_seed, n_ticks=args.ticks,
                stub=args.stub, condition_name=scenario_name,
                knob_name=knob_name, knob_value=knob_value, scenario_fn=scenario_fn)
            elapsed = time.perf_counter() - t1
            final = rows[-1] if rows else {}
            print(f"done {elapsed:.1f}s  emergence={final.get('emergence_score','?')}  "
                  f"core={final.get('core_memories','?')}  arc={final.get('arc','?')}")
            all_rows.extend(rows)

    write_csv(all_rows, out_path)
    print(f"\nWrote {len(all_rows)} rows to {out_path}  ({time.perf_counter()-t0:.1f}s total)")
    if all_rows:
        _print_summary(all_rows, args.scenario, knob_name, knob_values)


def _print_summary(rows, scenarios, knob_name, knob_values):
    from collections import defaultdict
    print("\n-- Summary " + "-" * 55)
    # Final-tick row per world
    last = {}
    for r in rows:
        last[(r["scenario"], r["knob_value"], r["world_id"])] = r

    # Group by condition
    groups = defaultdict(list)
    for (scen, kv, _), r in last.items():
        key = scen + (f" [{knob_name}={kv}]" if knob_name != "none" else "")
        groups[key].append(r)

    hdr = f"  {'condition':<28} {'emergence':>9} {'core':>5} {'trust':>6} {'valence':>8} {'dist':>6} {'arc'}"
    print(hdr)
    print("  " + "-" * 70)
    for key in sorted(groups):
        rs = groups[key]
        n = len(rs)
        em = sum(x["emergence_score"] for x in rs) / n
        core = sum(x["core_memories"] for x in rs) / n
        trust = sum(x["mean_trust"] for x in rs) / n
        val = sum(x["mean_valence"] for x in rs) / n
        dist = sum(x["distortion_rate"] for x in rs) / n
        # Most common arc
        arcs = defaultdict(int)
        for x in rs:
            arcs[x["arc"]] += 1
        top_arc = max(arcs, key=lambda k: arcs[k])
        print(f"  {key:<28} {em:>9.3f} {core:>5.1f} {trust:>6.3f} {val:>8.3f} {dist:>6.3f}  {top_arc}")
    print("  " + "-" * 70)


def main():
    if sys.platform == "win32":
        asyncio.set_event_loop_policy(asyncio.WindowsSelectorEventLoopPolicy())
    asyncio.run(main_async())


if __name__ == "__main__":
    main()
