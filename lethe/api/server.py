"""FastAPI server — world state, event stream, and God API endpoints.

Run:
    uvicorn lethe.api.server:app --reload --port 8000

SSE stream:
    GET /events/stream   → Server-Sent Events, one JSON object per world event

God interventions (POST):
    POST /god/whisper
    POST /god/introduce
    POST /god/scarcity
    POST /god/nudge
    POST /god/rumor
"""
from __future__ import annotations

import asyncio
import contextlib
import json
import logging
import threading
import time
from typing import AsyncGenerator

from pathlib import Path

from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, StreamingResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel

_FRONTEND = Path(__file__).parent.parent.parent / "frontend"

from ..config import settings
from ..god.interventions import GodAPI
from ..llm.embeddings import LocalEmbedder
from ..llm.router import LLMRouter
from ..memory.store import MemoryStore
from ..persistence.db import get_connection, init_db
from ..social.graph import SocialGraph
from ..social.rumor import RumorTracker
from ..world.budget import UsageLedger
from ..world.clock import SimClock
from ..world.digest import generate_digest
from ..world.runner import WorldRunner
from ..world.scheduler import AdaptiveScheduler, CadenceConfig
from ..world.tick import TickEngine

log = logging.getLogger(__name__)
_start_time = time.time()


@contextlib.asynccontextmanager
async def _lifespan(app: FastAPI):
    """Build the in-process world runner and (optionally) start it on boot."""
    runner = _get_runner()
    if settings.autorun:
        runner.start()
        log.info("Autorun enabled — world is ticking in-process.")
    try:
        yield
    finally:
        await runner.stop()


app = FastAPI(title="Lethe World API", version="0.2.0", lifespan=_lifespan)

# Serve frontend static files
if _FRONTEND.exists():
    app.mount("/static", StaticFiles(directory=str(_FRONTEND)), name="static")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],   # tighten in production
    allow_methods=["*"],
    allow_headers=["*"],
)

# Module-level singletons (created on first request)
_conn = None                       # test override only; real conns are thread-local
_local = threading.local()         # per-thread SQLite connections
_schema_ready = False
_schema_lock = threading.Lock()
_router: LLMRouter | None = None   # shared (provider rate-limit counters)
_embedder: LocalEmbedder | None = None  # shared (model loads once)
_engine: TickEngine | None = None  # unused now (engine is per-call); kept for tests
_god: GodAPI | None = None         # unused now (god is per-call); kept for tests
_runner: WorldRunner | None = None
_event_queue: asyncio.Queue = asyncio.Queue(maxsize=256)


def _push_event(event: dict) -> None:
    """Non-blocking SSE push. Drops the oldest event if the queue is full so a
    stalled/absent SSE consumer can never block the world loop."""
    try:
        _event_queue.put_nowait(event)
    except asyncio.QueueFull:
        with contextlib.suppress(asyncio.QueueEmpty):
            _event_queue.get_nowait()
        with contextlib.suppress(asyncio.QueueFull):
            _event_queue.put_nowait(event)


@app.get("/")
def serve_frontend():
    index = _FRONTEND / "index.html"
    if index.exists():
        return FileResponse(str(index))
    return {"message": "Lethe API running. Frontend not found — check /static/"}


@app.get("/health")
def health():
    """Server health: uptime, tick, memory count, provider availability."""
    conn = _get_conn()
    clock = SimClock(conn)
    agent_count  = conn.execute("SELECT COUNT(*) FROM agents").fetchone()[0]
    memory_count = conn.execute("SELECT COUNT(*) FROM memories").fetchone()[0]
    rumour_count = conn.execute("SELECT COUNT(*) FROM rumors").fetchone()[0]
    router = _get_router()
    # Per-provider usage incl. estimated USD spend (only paid providers cost > 0).
    providers = router.usage_report()
    runner_status = _get_runner().status()
    return {
        "ok": True,
        "uptime_seconds": round(time.time() - _start_time),
        "tick": clock.tick,
        "agents": agent_count,
        "memories": memory_count,
        "rumours": rumour_count,
        "providers": providers,
        "world": {
            "running": runner_status["running"],
            "paused": runner_status["paused"],
            "interval_seconds": runner_status["interval_seconds"],
            "adaptive": runner_status["adaptive"],
            "tokens_today": runner_status["tokens_today"],
            "daily_token_budget": runner_status["daily_token_budget"],
        },
    }


def _get_conn():
    """Return a connection scoped to the CURRENT thread.

    FastAPI runs sync endpoints in a threadpool; a single shared SQLite
    connection used concurrently across threads raises "bad parameter or other
    API misuse" and returns interleaved/None rows. Each thread gets its own
    connection instead — WAL mode makes concurrent reads safe and busy_timeout
    serialises writes. Tests monkeypatch this, so honour an explicit override.
    """
    global _conn
    if _conn is not None:          # test fixtures pin a single in-memory conn
        return _conn
    _ensure_schema()
    conn = getattr(_local, "conn", None)
    if conn is None:
        conn = get_connection(settings.db_path)
        _local.conn = conn
    return conn


def _ensure_schema() -> None:
    global _schema_ready
    if _schema_ready:
        return
    with _schema_lock:
        if not _schema_ready:
            c = init_db(settings.db_path)
            c.close()
            _schema_ready = True


def _get_router() -> LLMRouter:
    """Process-wide router singleton (provider rate-limit counters live here)."""
    global _router
    if _router is None:
        _router = LLMRouter.from_settings()
    return _router


def _get_embedder() -> LocalEmbedder:
    """Process-wide embedder singleton (the model loads once)."""
    global _embedder
    if _embedder is None:
        _embedder = LocalEmbedder()
    return _embedder


def _get_engine() -> TickEngine:
    """Per-call engine bound to the calling thread's connection."""
    return TickEngine(_get_conn(), _get_router(), _get_embedder())


def _get_god() -> GodAPI:
    """Per-call God API bound to the calling thread's connection."""
    return GodAPI(_get_conn(), _get_embedder())


def _get_runner() -> WorldRunner:
    global _runner
    if _runner is None:
        # Built during lifespan startup (loop thread), so conn is the loop
        # thread's connection. The runner ticks only on the loop thread; it is
        # shared only with cooperative async endpoints (safe), never the
        # threadpool workers (which get their own thread-local connections).
        conn = _get_conn()
        engine = TickEngine(conn, _get_router(), _get_embedder())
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
            enabled=settings.adaptive_cadence,
            fixed_interval=None if settings.adaptive_cadence else settings.tick_interval_seconds,
        )
        _runner = WorldRunner(
            engine=engine,
            scheduler=scheduler,
            ledger=UsageLedger(conn),
            router=_get_router(),
            clock=SimClock(conn),
            on_event=_push_event,
        )
    return _runner


# ------------------------------------------------------------------
# World state endpoints
# ------------------------------------------------------------------

@app.get("/world/state")
def world_state():
    conn = _get_conn()
    clock = SimClock(conn)
    agents = conn.execute(
        "SELECT id, name, personality, current_location, intended_location, state, "
        "valence, arousal, base_valence, resilience, coping_style, birth_tick "
        "FROM agents WHERE state != 'retired'"
    ).fetchall()
    # Per-agent memory aggregates (one query, grouped) — drives node size & fade
    mem_rows = conn.execute(
        "SELECT agent_id, COUNT(*) AS n, AVG(fidelity) AS avg_fid "
        "FROM memories GROUP BY agent_id"
    ).fetchall()
    mem_stats = {r["agent_id"]: (r["n"], r["avg_fid"]) for r in mem_rows}

    from ..world.locations import LOCATIONS, COORDS, NEIGHBORS, shared_locations
    coloc = shared_locations(conn)

    agent_list = []
    for a in agents:
        d = dict(a)
        try:
            d["personality"] = json.loads(d.get("personality") or "{}")
        except (json.JSONDecodeError, TypeError):
            d["personality"] = {}
        n, avg_fid = mem_stats.get(a["id"], (0, None))
        d["memory_count"] = n
        d["avg_fidelity"] = round(avg_fid, 3) if avg_fid is not None else 1.0
        d["valence"]      = round(float(d.get("valence") or 0.0), 3)
        d["arousal"]      = round(float(d.get("arousal") or 0.5), 3)
        d["resilience"]   = round(float(d.get("resilience") or 0.2), 3)
        d["coping_style"] = d.get("coping_style") or "none"
        d["birth_tick"]   = d.get("birth_tick") or 0
        agent_list.append(d)

    # Build per-location object with coords, neighbors, and resident agents
    agent_locs: dict[str, list[str]] = {}
    for a in agents:
        loc = a["current_location"] or "town_square"
        agent_locs.setdefault(loc, []).append(a["id"])

    location_list = [
        {
            "name": name,
            "description": desc,
            "x": COORDS.get(name, (0.5, 0.5))[0],
            "y": COORDS.get(name, (0.5, 0.5))[1],
            "neighbors": NEIGHBORS.get(name, []),
            "agents": agent_locs.get(name, []),
        }
        for name, desc in LOCATIONS.items()
    ]

    return {
        "tick": clock.tick,
        "agents": agent_list,
        "location_map": location_list,
        "co_located": coloc,
    }


@app.get("/world/locations")
def world_locations():
    """Static village map: coords, neighbors, descriptions. No agent state."""
    from ..world.locations import LOCATIONS, COORDS, NEIGHBORS
    return [
        {
            "name": name,
            "description": desc,
            "x": COORDS.get(name, (0.5, 0.5))[0],
            "y": COORDS.get(name, (0.5, 0.5))[1],
            "neighbors": NEIGHBORS.get(name, []),
        }
        for name, desc in LOCATIONS.items()
    ]


@app.get("/world/digest")
async def world_digest(from_tick: int = 0):
    """Generate a narrative digest of everything that happened since from_tick."""
    conn = _get_conn()
    router = _get_router()
    result = await generate_digest(conn, router, from_tick=from_tick)
    return {
        "from_tick": result.from_tick,
        "to_tick": result.to_tick,
        "event_count": result.event_count,
        "narrative": result.narrative,
        "highlights": result.highlights,
    }


@app.get("/world/snapshots")
def world_snapshot_ticks():
    """Return the list of ticks for which a replay snapshot exists."""
    from ..world.snapshots import list_snapshot_ticks
    return {"ticks": list_snapshot_ticks(_get_conn())}


@app.get("/world/snapshot/{tick}")
def world_snapshot_at(tick: int):
    """Return the world snapshot at (or just before) the requested tick."""
    from ..world.snapshots import get_nearest_snapshot
    snap = get_nearest_snapshot(_get_conn(), tick)
    if snap is None:
        from fastapi import HTTPException
        raise HTTPException(status_code=404, detail="No snapshot available at or before that tick")
    return snap


@app.get("/world/consequence_graph")
def world_consequence_graph(max_nodes: int = 120):
    """Causal DAG derived from world_events metadata. Returns {nodes, edges}."""
    from ..world.consequence import build_consequence_graph
    return build_consequence_graph(_get_conn(), max_nodes=max_nodes)


class WhatIfRequest(BaseModel):
    fork_tick: int = 0
    change: dict = {}
    simulate_ticks: int = 10


@app.post("/world/whatif")
async def world_whatif(req: WhatIfRequest):
    """Fork the world DB at fork_tick, apply a change, simulate forward, return metrics diff."""
    from ..world.whatif import run_whatif
    result = await run_whatif(
        real_db_path=settings.db_path,
        real_conn=_get_conn(),
        fork_tick=req.fork_tick,
        change=req.change,
        simulate_ticks=req.simulate_ticks,
    )
    return result


@app.get("/world/messages")
def world_messages(limit: int = 20):
    """Recent async messages between agents."""
    from ..world.messages import recent_messages
    return recent_messages(_get_conn(), limit=limit)


@app.get("/world/doctrines")
def world_doctrines():
    """Return all crystallised doctrines (emergent religions)."""
    from ..world.religion import all_doctrines
    return all_doctrines(_get_conn())


@app.get("/world/arc")
def world_arc():
    """Deterministic emergent-narrative classification + emergence score."""
    from ..world.analysis import detect_arc
    return detect_arc(_get_conn())


@app.get("/world/emergence")
def world_emergence():
    """How far the world has drifted from a clean starting state (0..1 + components)."""
    from ..world.analysis import compute_emergence
    return compute_emergence(_get_conn()).as_dict()


@app.get("/world/events")
def world_events(limit: int = 50, tick_from: int = 0):
    conn = _get_conn()
    rows = conn.execute(
        "SELECT * FROM world_events WHERE tick >= ? ORDER BY tick DESC LIMIT ?",
        (tick_from, limit),
    ).fetchall()
    return [dict(r) for r in rows]


@app.get("/agents/{agent_id}/memories")
def agent_memories(agent_id: str, limit: int = 20):
    conn = _get_conn()
    rows = conn.execute(
        "SELECT id, content, importance, fidelity, distortion_level, created_tick, source, is_core "
        "FROM memories WHERE agent_id=? ORDER BY created_tick DESC, importance DESC LIMIT ?",
        (agent_id, limit),
    ).fetchall()
    # distortion_level may not exist in older DBs — handle gracefully
    result = []
    for r in rows:
        d = dict(r)
        result.append(d)
    return result


@app.get("/agents/{agent_id}/memories/decay_curves")
def agent_decay_curves(agent_id: str):
    """Return fidelity decay curves for an agent's memories.

    Each curve runs from the memory's creation tick (fidelity 1.0) to the
    current tick, descending to the memory's REAL current fidelity. The decay
    rate is back-solved from the stored fidelity (fidelity = e^(-rate·elapsed)),
    so the curve genuinely traces how far that memory has faded — not a
    theoretical projection. This is the Ebbinghaus forgetting curve, made real.
    """
    conn = _get_conn()
    clock = SimClock(conn)
    current_tick = clock.tick
    rows = conn.execute(
        """
        SELECT id, content, importance, fidelity, emotional_valence,
               created_tick, source, distortion_level, is_core
        FROM memories WHERE agent_id=? ORDER BY created_tick ASC
        """,
        (agent_id,),
    ).fetchall()

    import math

    result = []
    for r in rows:
        start = r["created_tick"]
        end   = max(current_tick, start)
        elapsed = max(end - start, 0)
        f_now = max(min(r["fidelity"] if r["fidelity"] is not None else 1.0, 1.0), 0.001)

        # Back-solve the effective decay rate so the curve ends at the real
        # current fidelity. rate = -ln(f_now) / elapsed.
        if elapsed <= 0:
            rate = 0.0
        else:
            rate = -math.log(f_now) / elapsed

        # Sample the curve (cap at ~60 points for transport efficiency)
        n_points = min(elapsed + 1, 60)
        curve = []
        if elapsed <= 0:
            curve = [{"tick": start, "fidelity": round(f_now, 4)}]
        else:
            for i in range(n_points):
                t = start + round(i * elapsed / (n_points - 1))
                e = t - start
                fid = math.exp(-rate * e)
                curve.append({"tick": t, "fidelity": round(fid, 4)})

        result.append({
            "id":               r["id"],
            "content_preview":  (r["content"] or "")[:60],
            "importance":       r["importance"],
            "current_fidelity": round(f_now, 4),
            "distortion_level": r["distortion_level"] or "none",
            "source":           r["source"],
            "created_tick":     r["created_tick"],
            "is_core":          bool(r["is_core"]) if r["is_core"] is not None else False,
            "curve":            curve,
        })
    return result


@app.get("/agents/{agent_id}/memories/{memory_id}/trace")
def memory_trace(agent_id: str, memory_id: str):
    """Autopsy: full distortion history for one memory — before/after each rewrite."""
    conn = _get_conn()
    # Verify the memory belongs to this agent
    mem_row = conn.execute(
        "SELECT id, content, fidelity, distortion_level, created_tick, source "
        "FROM memories WHERE id=? AND agent_id=?",
        (memory_id, agent_id),
    ).fetchone()
    if not mem_row:
        raise HTTPException(404, "Memory not found")

    revisions = conn.execute(
        """
        SELECT id, tick, stage, fidelity_before, fidelity_after, content_before, content_after
        FROM memory_revisions
        WHERE memory_id=? ORDER BY tick ASC
        """,
        (memory_id,),
    ).fetchall()

    return {
        "memory_id": memory_id,
        "agent_id": agent_id,
        "current": {
            "content":          mem_row["content"],
            "fidelity":         mem_row["fidelity"],
            "distortion_level": mem_row["distortion_level"],
            "created_tick":     mem_row["created_tick"],
            "source":           mem_row["source"],
        },
        "revisions": [dict(r) for r in revisions],
    }


@app.get("/agents/{agent_id}/relationships")
def agent_relationships(agent_id: str):
    conn = _get_conn()
    sg = SocialGraph(conn)
    all_rels = sg.all_relationships()
    relevant = [
        {
            "other": r.agent_b if r.agent_a == agent_id else r.agent_a,
            "trust": r.trust,
            "familiarity": r.familiarity,
            "affection": r.affection,
            "interaction_count": r.interaction_count,
            "last_interaction_tick": r.last_interaction_tick,
        }
        for r in all_rels
        if r.agent_a == agent_id or r.agent_b == agent_id
    ]
    return relevant


@app.get("/agents/{agent_id}/beliefs")
def agent_beliefs(agent_id: str):
    """Return the agent's current beliefs sorted by confidence (descending)."""
    from ..memory.beliefs import BeliefStore
    conn = _get_conn()
    bs = BeliefStore(conn)
    return [
        {
            "id": b.id,
            "proposition": b.proposition,
            "confidence": round(b.confidence, 3),
            "formed_tick": b.formed_tick,
            "last_reinforced_tick": b.last_reinforced_tick,
            "source": b.source,
        }
        for b in bs.all_for_agent(agent_id)
    ]


@app.get("/rumors")
def list_rumors():
    conn = _get_conn()
    rt = RumorTracker(conn)
    return [
        {
            "id": r.id,
            "origin_agent": r.origin_agent,
            "origin_tick": r.origin_tick,
            "original_content": r.original_content,
            "current_content": r.current_content,
            "believers": r.believers,
            "hops": len(r.mutations),
        }
        for r in rt.all()
    ]


@app.get("/rumors/{rumor_id}/beliefs")
def rumor_beliefs(rumor_id: str):
    """For each believer of this rumour, return their current stored version.

    Searches each believer's memories for content that overlaps with the
    rumour's original content (keyword substring match, no embeddings needed).
    Used by the Belief Map view (C3) to compare versions across agents.
    """
    conn = _get_conn()
    rt = RumorTracker(conn)
    rt = RumorTracker(conn)
    rumor_obj = rt.get(rumor_id)
    if not rumor_obj:
        raise HTTPException(404, "Rumour not found")

    believers = rumor_obj.believers
    original  = rumor_obj.original_content or ""

    # Extract key search terms (longest words from the original content)
    words = sorted(set(original.lower().split()), key=len, reverse=True)
    search_terms = [w for w in words if len(w) > 4][:4]

    results = []
    agent_names = {
        r["id"]: r["name"]
        for r in conn.execute("SELECT id, name FROM agents").fetchall()
    }

    for agent_id in believers:
        agent_name = agent_names.get(agent_id, agent_id)
        # Find memories that mention any search term
        matching = []
        mem_rows = conn.execute(
            "SELECT id, content, fidelity, distortion_level, created_tick "
            "FROM memories WHERE agent_id=? ORDER BY last_accessed_tick DESC LIMIT 60",
            (agent_id,),
        ).fetchall()
        for mr in mem_rows:
            c = (mr["content"] or "").lower()
            if any(t in c for t in search_terms):
                matching.append({
                    "memory_id":       mr["id"],
                    "content":         mr["content"],
                    "fidelity":        mr["fidelity"],
                    "distortion_level":mr["distortion_level"] or "none",
                    "created_tick":    mr["created_tick"],
                })
                break  # take the most recent matching memory per agent
        results.append({
            "agent_id":   agent_id,
            "agent_name": agent_name,
            "memory":     matching[0] if matching else None,
        })

    return {
        "rumor_id":       rumor_id,
        "original":       original,
        "believers":      results,
    }


@app.get("/rumors/{rumor_id}/lineage")
def rumor_lineage(rumor_id: str):
    conn = _get_conn()
    rt = RumorTracker(conn)
    chain = rt.mutation_lineage(rumor_id)
    if not chain:
        raise HTTPException(404, "Rumor not found")

    # Compute drift score per hop — Levenshtein-ratio vs previous content.
    # Scores are 0 (identical) → 1 (completely different). Drives D3 tree color.
    import difflib
    enriched = []
    for i, hop in enumerate(chain):
        h = dict(hop)
        if i == 0:
            h["drift_score"] = 0.0
        else:
            prev = chain[i - 1].get("content", "")
            curr = h.get("content", "")
            ratio = difflib.SequenceMatcher(None, prev, curr).ratio()
            h["drift_score"] = round(1.0 - ratio, 3)
        enriched.append(h)
    return enriched


# ------------------------------------------------------------------
# Server-Sent Events stream
# ------------------------------------------------------------------

async def _event_generator() -> AsyncGenerator[str, None]:
    """Yield SSE-formatted events from the queue."""
    while True:
        try:
            event = await asyncio.wait_for(_event_queue.get(), timeout=30.0)
            yield f"data: {json.dumps(event)}\n\n"
        except asyncio.TimeoutError:
            yield "data: {\"type\": \"heartbeat\"}\n\n"


@app.get("/events/stream")
def event_stream():
    return StreamingResponse(
        _event_generator(),
        media_type="text/event-stream",
        headers={
            "Cache-Control": "no-cache",
            "X-Accel-Buffering": "no",
        },
    )


# ------------------------------------------------------------------
# Manual tick trigger (for development / debugging)
# ------------------------------------------------------------------

@app.post("/world/tick")
async def manual_tick():
    engine = _get_engine()
    result = await engine.tick()
    payload = {
        "tick": result.tick,
        "events": result.events,
        "distortions": result.distortions,
        "consolidations": result.consolidations,
    }
    # Push to SSE queue (non-blocking, drops oldest if full)
    for ev in result.events:
        _push_event(ev)
    return payload


# ------------------------------------------------------------------
# In-process world runner control (no separate daemon needed)
# ------------------------------------------------------------------

class IntervalRequest(BaseModel):
    seconds: float | None = None   # None → restore adaptive pacing


@app.get("/world/status")
def world_status():
    """Live runner status: running/paused, cadence, daily token budget usage."""
    return _get_runner().status()


@app.post("/world/run")
async def world_run():
    """Start (or resume) the in-process world loop.

    Async so `runner.start()` runs inside the event loop — `asyncio.create_task`
    requires a running loop, which a sync (threadpool) endpoint would not have.
    """
    runner = _get_runner()
    if not runner.status()["running"]:
        runner.start()
    else:
        runner.resume()
    return runner.status()


@app.post("/world/pause")
def world_pause():
    """Pause ticking without tearing down the loop."""
    runner = _get_runner()
    runner.pause()
    return runner.status()


@app.post("/world/interval")
def world_interval(req: IntervalRequest):
    """Pin the tick interval (seconds) or clear it (null) to resume adaptive pacing."""
    runner = _get_runner()
    runner.set_interval(req.seconds)
    return runner.status()


# ------------------------------------------------------------------
# God API endpoints
# ------------------------------------------------------------------

class WhisperRequest(BaseModel):
    agent_id: str
    content: str
    tick: int = 0
    importance: float = 7.0
    emotional_valence: float = 0.0


class IntroduceRequest(BaseModel):
    name: str
    personality: dict = {}
    goals: list[str] = []
    backstory: str = ""
    tick: int = 0


class ScarcityRequest(BaseModel):
    resource: str
    severity: float = 0.5
    tick: int = 0
    affected_agents: list[str] | None = None


class NudgeRequest(BaseModel):
    agent_a: str
    agent_b: str
    tick: int = 0
    delta_trust: float = 0.0
    delta_affection: float = 0.0


class RumorRequest(BaseModel):
    origin_agent: str
    content: str
    tick: int = 0


@app.post("/god/whisper")
def god_whisper(req: WhisperRequest):
    god = _get_god()
    mem = god.whisper(req.agent_id, req.content, req.tick, req.importance, req.emotional_valence)
    try:
        _event_queue.put_nowait({"type": "god_whisper", "agent": req.agent_id, "content": req.content})
    except asyncio.QueueFull:
        pass
    return {"memory_id": mem.id, "agent_id": req.agent_id}


@app.post("/god/introduce")
def god_introduce(req: IntroduceRequest):
    god = _get_god()
    agent = god.introduce_stranger(req.name, req.personality, req.goals, req.backstory, req.tick)
    return {"agent_id": agent.id, "name": agent.name}


@app.post("/god/scarcity")
def god_scarcity(req: ScarcityRequest):
    god = _get_god()
    god.scarcity_event(req.resource, req.severity, req.tick, req.affected_agents)
    return {"status": "ok", "resource": req.resource, "severity": req.severity}


@app.post("/god/nudge")
def god_nudge(req: NudgeRequest):
    god = _get_god()
    god.nudge_relationship(req.agent_a, req.agent_b, req.tick, req.delta_trust, req.delta_affection)
    return {"status": "ok"}


@app.post("/god/rumor")
def god_rumor(req: RumorRequest):
    god = _get_god()
    god.plant_rumor(req.origin_agent, req.content, req.tick)
    return {"status": "ok", "origin": req.origin_agent}
