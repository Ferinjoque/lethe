"""Tests for the FastAPI server endpoints."""
from __future__ import annotations

import pytest
from fastapi.testclient import TestClient

# Patch the DB before importing app
import lethe.api.server as server_module
from lethe.persistence.db import init_db
from lethe.llm.embeddings import MockEmbedder


@pytest.fixture(autouse=True)
def reset_server_state():
    """Reset module-level singletons before each test."""
    server_module._conn = None
    server_module._engine = None
    server_module._god = None
    import asyncio
    server_module._event_queue = asyncio.Queue(maxsize=256)
    yield
    if server_module._conn:
        server_module._conn.close()
        server_module._conn = None


@pytest.fixture
def seeded_db(tmp_path, monkeypatch):
    """Patch init_db to use a fresh in-memory DB seeded with agents."""
    conn = init_db(":memory:")
    conn.execute("INSERT INTO agents (id, name) VALUES ('alice', 'Alice')")
    conn.execute("INSERT INTO agents (id, name) VALUES ('bob', 'Bob')")
    conn.commit()

    monkeypatch.setattr(server_module, "_get_conn", lambda: conn)
    monkeypatch.setattr(server_module, "_get_god",
                        lambda: __import__("lethe.god.interventions", fromlist=["GodAPI"]).GodAPI(conn, MockEmbedder()))
    return conn


@pytest.fixture
def client(seeded_db):
    from lethe.api.server import app
    return TestClient(app)


# ---------------------------------------------------------------------------
# World state
# ---------------------------------------------------------------------------

def test_world_state_returns_tick(client):
    resp = client.get("/world/state")
    assert resp.status_code == 200
    data = resp.json()
    assert "tick" in data
    assert isinstance(data["tick"], int)


def test_world_state_has_agents(client):
    resp = client.get("/world/state")
    agents = resp.json()["agents"]
    names = [a["name"] for a in agents]
    assert "Alice" in names
    assert "Bob" in names


def test_world_events_empty_initially(client):
    resp = client.get("/world/events")
    assert resp.status_code == 200
    assert isinstance(resp.json(), list)


# ---------------------------------------------------------------------------
# Agent memories / relationships
# ---------------------------------------------------------------------------

def test_agent_memories_empty_initially(client):
    resp = client.get("/agents/alice/memories")
    assert resp.status_code == 200
    assert resp.json() == []


def test_agent_relationships_empty_initially(client):
    resp = client.get("/agents/alice/relationships")
    assert resp.status_code == 200
    assert resp.json() == []


# ---------------------------------------------------------------------------
# Rumors
# ---------------------------------------------------------------------------

def test_rumors_empty_initially(client):
    resp = client.get("/rumors")
    assert resp.status_code == 200
    assert resp.json() == []


def test_rumor_lineage_404(client):
    resp = client.get("/rumors/nonexistent/lineage")
    assert resp.status_code == 404


# ---------------------------------------------------------------------------
# Emergent-narrative analysis
# ---------------------------------------------------------------------------

def test_world_arc(client):
    resp = client.get("/world/arc")
    assert resp.status_code == 200
    data = resp.json()
    assert data["arc"] in {"quiet", "conflict_building", "paranoia_spiral",
                           "information_cascade", "resolution", "isolation"}
    assert "label" in data and "emergence" in data


def test_world_emergence(client):
    resp = client.get("/world/emergence")
    assert resp.status_code == 200
    data = resp.json()
    assert 0.0 <= data["score"] <= 1.0
    assert set(data["components"]) == {"distortion_rate", "rumour_depth",
                                       "trust_divergence", "location_entropy"}


# ---------------------------------------------------------------------------
# God endpoints
# ---------------------------------------------------------------------------

def test_god_whisper(client, seeded_db):
    resp = client.post("/god/whisper", json={
        "agent_id": "alice",
        "content": "Bob stole the bread.",
        "tick": 1,
    })
    assert resp.status_code == 200
    data = resp.json()
    assert "memory_id" in data
    # Verify it's in DB
    from lethe.memory.store import MemoryStore
    store = MemoryStore(seeded_db)
    mems = store.all_for_agent("alice")
    assert any(m.content == "Bob stole the bread." for m in mems)


def test_god_introduce(client):
    resp = client.post("/god/introduce", json={
        "name": "Vex",
        "tick": 1,
    })
    assert resp.status_code == 200
    assert resp.json()["name"] == "Vex"


def test_god_scarcity(client):
    resp = client.post("/god/scarcity", json={
        "resource": "food",
        "severity": 0.7,
        "tick": 2,
    })
    assert resp.status_code == 200
    assert resp.json()["status"] == "ok"


def test_god_nudge(client):
    resp = client.post("/god/nudge", json={
        "agent_a": "alice",
        "agent_b": "bob",
        "tick": 1,
        "delta_trust": -0.2,
    })
    assert resp.status_code == 200
    assert resp.json()["status"] == "ok"


def test_god_rumor(client):
    resp = client.post("/god/rumor", json={
        "origin_agent": "alice",
        "content": "The miller is a spy.",
        "tick": 3,
    })
    assert resp.status_code == 200
    assert resp.json()["status"] == "ok"
    # Verify rumor exists
    rumors = client.get("/rumors").json()
    assert any("spy" in r["original_content"] for r in rumors)


# ---------------------------------------------------------------------------
# Location map — Phase A1 spatial data
# ---------------------------------------------------------------------------

def test_world_state_has_location_map(client):
    """world/state now returns a location_map list with spatial data."""
    data = client.get("/world/state").json()
    assert "location_map" in data
    locs = data["location_map"]
    assert isinstance(locs, list)
    assert len(locs) == 8   # 8 named places


def test_location_map_has_coords(client):
    """Each location in location_map has x, y, neighbors, agents fields."""
    locs = client.get("/world/state").json()["location_map"]
    names = {l["name"] for l in locs}
    assert "town_square" in names
    assert "forest_edge" in names
    for loc in locs:
        assert "x" in loc and "y" in loc
        assert 0.0 <= loc["x"] <= 1.0
        assert 0.0 <= loc["y"] <= 1.0
        assert "neighbors" in loc
        assert isinstance(loc["neighbors"], list)
        assert "agents" in loc


def test_location_map_agents_placed(client, seeded_db):
    """Agents appear in the location_map under their current_location."""
    seeded_db.execute("UPDATE agents SET current_location='bakery' WHERE id='alice'")
    seeded_db.execute("UPDATE agents SET current_location='farm' WHERE id='bob'")
    seeded_db.commit()
    locs = client.get("/world/state").json()["location_map"]
    loc_by_name = {l["name"]: l for l in locs}
    assert "alice" in loc_by_name["bakery"]["agents"]
    assert "bob" in loc_by_name["farm"]["agents"]


def test_world_locations_endpoint(client):
    """/world/locations returns static map with coords and neighbors."""
    resp = client.get("/world/locations")
    assert resp.status_code == 200
    data = resp.json()
    assert isinstance(data, list)
    assert len(data) == 8
    names = {l["name"] for l in data}
    assert "town_square" in names
    assert "forest_edge" in names
    for loc in data:
        assert 0.0 <= loc["x"] <= 1.0
        assert "neighbors" in loc
        assert "description" in loc


# ---------------------------------------------------------------------------
# Memory autopsy — Phase B3
# ---------------------------------------------------------------------------

def test_memory_trace_404_for_unknown(client):
    """Trace endpoint 404s for unknown memory."""
    resp = client.get("/agents/alice/memories/nonexistent/trace")
    assert resp.status_code == 404


def test_memory_trace_returns_current(client, seeded_db):
    """Trace endpoint returns current memory state even with no revisions."""
    from lethe.memory.store import MemoryStore
    from lethe.memory.models import Memory
    store = MemoryStore(seeded_db)
    mem = Memory(
        agent_id="alice",
        content="Alice saw Bob at the market.",
        embedding=None,
        created_tick=1, last_accessed_tick=1,
        importance=5.0, source="witnessed",
    )
    store.add(mem)

    resp = client.get(f"/agents/alice/memories/{mem.id}/trace")
    assert resp.status_code == 200
    data = resp.json()
    assert data["memory_id"] == mem.id
    assert data["current"]["content"] == "Alice saw Bob at the market."
    assert data["revisions"] == []  # no distortions yet


def test_decay_curves_empty_agent(client):
    """decay_curves returns empty list for agent with no memories."""
    resp = client.get("/agents/alice/memories/decay_curves")
    assert resp.status_code == 200
    assert resp.json() == []


def test_decay_curves_with_memory(client, seeded_db):
    """decay_curves returns curve data for each memory."""
    from lethe.memory.store import MemoryStore
    from lethe.memory.models import Memory
    MemoryStore(seeded_db).add(Memory(
        agent_id="alice",
        content="Test memory for curve.",
        embedding=None,
        created_tick=1, last_accessed_tick=1,
        importance=7.0, source="witnessed",
    ))
    resp = client.get("/agents/alice/memories/decay_curves")
    assert resp.status_code == 200
    data = resp.json()
    assert len(data) == 1
    curve_entry = data[0]
    assert "curve" in curve_entry
    assert "importance" in curve_entry
    assert "current_fidelity" in curve_entry
    assert len(curve_entry["curve"]) >= 1
    # Curve should start at fidelity=1.0 at creation tick
    first_pt = curve_entry["curve"][0]
    assert abs(first_pt["fidelity"] - 1.0) < 0.05


def test_decay_curve_ends_at_real_fidelity(client, seeded_db):
    """Regression: the curve must descend to the memory's ACTUAL current fidelity,
    not a theoretical projection. (Earlier bug: curves stayed near 1.0 regardless.)"""
    from lethe.memory.store import MemoryStore
    from lethe.memory.models import Memory
    from lethe.world.clock import SimClock

    # Advance the world clock so there's elapsed time to decay over
    clock = SimClock(seeded_db)
    for _ in range(40):
        clock.advance()

    mem = Memory(
        agent_id="alice",
        content="A memory that has faded badly.",
        embedding=None,
        created_tick=1, last_accessed_tick=1,
        importance=3.0, source="witnessed",
        fidelity=0.42,   # explicitly faded
    )
    MemoryStore(seeded_db).add(mem)

    data = client.get("/agents/alice/memories/decay_curves").json()
    entry = next(c for c in data if c["id"] == mem.id)
    # current_fidelity reflects the stored value
    assert abs(entry["current_fidelity"] - 0.42) < 0.01
    # The curve's LAST point must land on (about) the real fidelity, not ~1.0
    last_fid = entry["curve"][-1]["fidelity"]
    assert abs(last_fid - 0.42) < 0.05, f"curve ended at {last_fid}, expected ~0.42"
    # And it must start at 1.0 (memories are vivid at creation)
    assert abs(entry["curve"][0]["fidelity"] - 1.0) < 0.05


def test_rumor_beliefs_404(client):
    """beliefs endpoint 404s for unknown rumour."""
    resp = client.get("/rumors/nonexistent/beliefs")
    assert resp.status_code == 404


def test_rumor_beliefs_empty_believers(client, seeded_db):
    """beliefs returns no believers when rumour has no believers."""
    from lethe.social.rumor import RumorTracker
    rt = RumorTracker(seeded_db)
    rumor = rt.plant(origin_agent="alice", tick=1, content="Someone took the grain.")
    resp = client.get(f"/rumors/{rumor.id}/beliefs")
    assert resp.status_code == 200
    data = resp.json()
    assert "believers" in data
    # No believers yet (just planted)
    assert isinstance(data["believers"], list)


def test_rumor_lineage_drift_score(client, seeded_db):
    """lineage now includes drift_score per hop."""
    from lethe.social.rumor import RumorTracker
    rt = RumorTracker(seeded_db)
    rumor = rt.plant(origin_agent="alice", tick=1, content="Bob stole grain.")
    rt.record_hop(
        rumor_content_or_id=rumor.id,
        from_agent="alice", to_agent="bob",
        tick=2, mutation="Someone stole grain from the store last night."
    )
    resp = client.get(f"/rumors/{rumor.id}/lineage")
    assert resp.status_code == 200
    chain = resp.json()
    assert len(chain) >= 1
    for hop in chain:
        assert "drift_score" in hop
        assert 0.0 <= hop["drift_score"] <= 1.0


def test_memory_trace_wrong_agent_404(client, seeded_db):
    """Trace endpoint 404s if memory belongs to a different agent."""
    from lethe.memory.store import MemoryStore
    from lethe.memory.models import Memory
    mem = Memory(
        agent_id="alice",
        content="Private memory.",
        embedding=None,
        created_tick=1, last_accessed_tick=1,
        importance=5.0, source="witnessed",
    )
    MemoryStore(seeded_db).add(mem)

    resp = client.get(f"/agents/bob/memories/{mem.id}/trace")
    assert resp.status_code == 404
