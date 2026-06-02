"""Tests for the location system."""
from __future__ import annotations

import random
import pytest
from lethe.persistence.db import init_db
from lethe.world.locations import (
    LOCATIONS, next_location, move_agents, agents_at, shared_locations
)


@pytest.fixture
def db():
    conn = init_db(":memory:")
    conn.execute("INSERT INTO agents (id, name, current_location) VALUES ('alice','Alice','bakery')")
    conn.execute("INSERT INTO agents (id, name, current_location) VALUES ('bob','Bob','farm')")
    conn.execute("INSERT INTO agents (id, name, current_location) VALUES ('carol','Carol','tavern')")
    conn.execute("INSERT INTO agents (id, name, current_location) VALUES ('dmitri','Dmitri','bakery')")
    conn.commit()
    yield conn
    conn.close()


def test_locations_dict_non_empty():
    assert len(LOCATIONS) >= 5


def test_next_location_returns_valid(db):
    for loc in LOCATIONS:
        new = next_location(loc)
        assert new in LOCATIONS, f"next_location({loc!r}) returned unknown {new!r}"


def test_next_location_unknown_falls_back():
    result = next_location("nonexistent_place")
    assert result in LOCATIONS


def test_move_agents_updates_db(db):
    original = {r["id"]: r["current_location"]
                for r in db.execute("SELECT id, current_location FROM agents").fetchall()}
    move_agents(db)
    after = {r["id"]: r["current_location"]
             for r in db.execute("SELECT id, current_location FROM agents").fetchall()}
    # All agents should now have valid locations
    for aid, loc in after.items():
        assert loc in LOCATIONS, f"Agent {aid} moved to invalid location {loc!r}"


def test_move_agents_returns_mapping(db):
    moves = move_agents(db)
    assert set(moves.keys()) == {"alice", "bob", "carol", "dmitri"}


def test_agents_at_correct(db):
    at_bakery = agents_at(db, "bakery")
    assert "alice" in at_bakery
    assert "dmitri" in at_bakery
    assert "bob" not in at_bakery


def test_agents_at_empty_location(db):
    assert agents_at(db, "church") == []


def test_shared_locations_detects_pairs(db):
    # alice and dmitri are both in bakery
    coloc = shared_locations(db)
    assert "bakery" in coloc
    assert "alice" in coloc["bakery"]
    assert "dmitri" in coloc["bakery"]


def test_shared_locations_excludes_singles(db):
    coloc = shared_locations(db)
    # farm only has bob → should not appear
    assert "farm" not in coloc
    assert "tavern" not in coloc


def test_shared_locations_empty_when_all_alone(db):
    # Move everyone to unique locations
    db.execute("UPDATE agents SET current_location='bakery' WHERE id='alice'")
    db.execute("UPDATE agents SET current_location='farm' WHERE id='bob'")
    db.execute("UPDATE agents SET current_location='tavern' WHERE id='carol'")
    db.execute("UPDATE agents SET current_location='church' WHERE id='dmitri'")
    db.commit()
    coloc = shared_locations(db)
    assert coloc == {}


# ---------------------------------------------------------------------------
# Spatial data (COORDS + NEIGHBORS) — Phase A1
# ---------------------------------------------------------------------------

from lethe.world.locations import COORDS, NEIGHBORS, set_intended_location, next_location


def test_coords_cover_all_locations():
    """Every location has a coordinate entry."""
    for name in LOCATIONS:
        assert name in COORDS, f"Missing COORDS entry for {name!r}"


def test_coords_normalized():
    """All coordinates are in [0, 1] range."""
    for name, (x, y) in COORDS.items():
        assert 0.0 <= x <= 1.0, f"{name} x={x} out of range"
        assert 0.0 <= y <= 1.0, f"{name} y={y} out of range"


def test_neighbors_cover_all_locations():
    """Every location appears as a key in NEIGHBORS."""
    for name in LOCATIONS:
        assert name in NEIGHBORS, f"Missing NEIGHBORS entry for {name!r}"


def test_neighbors_symmetric():
    """If A→B then B→A in the adjacency (undirected graph)."""
    for loc, nbrs in NEIGHBORS.items():
        for nbr in nbrs:
            assert loc in NEIGHBORS.get(nbr, []), (
                f"Asymmetric: {loc}→{nbr} exists but {nbr}→{loc} does not"
            )


def test_neighbors_reference_valid_locations():
    """All neighbor names are known locations."""
    for loc, nbrs in NEIGHBORS.items():
        for nbr in nbrs:
            assert nbr in LOCATIONS, f"Neighbor {nbr!r} of {loc!r} is not a known location"


def test_coords_spread_across_canvas():
    """Town-square should be roughly central; forest_edge should be far from bakery."""
    ts_x, ts_y = COORDS["town_square"]
    assert 0.35 <= ts_x <= 0.65, "town_square should be roughly central on x"
    assert 0.35 <= ts_y <= 0.65, "town_square should be roughly central on y"
    fe_x, fe_y = COORDS["forest_edge"]
    bk_x, bk_y = COORDS["bakery"]
    dist = ((fe_x - bk_x) ** 2 + (fe_y - bk_y) ** 2) ** 0.5
    assert dist > 0.3, "forest_edge should be far from bakery"


# ---------------------------------------------------------------------------
# Directed visits — Phase B1
# ---------------------------------------------------------------------------

def test_set_intended_location(db):
    """set_intended_location persists in DB."""
    set_intended_location(db, "alice", "farm")
    row = db.execute("SELECT intended_location FROM agents WHERE id='alice'").fetchone()
    assert row["intended_location"] == "farm"


def test_set_intended_location_invalid_raises(db):
    """set_intended_location rejects unknown locations."""
    import pytest
    with pytest.raises(ValueError, match="Unknown location"):
        set_intended_location(db, "alice", "nonexistent_place")


def test_next_location_intended_biases_toward_target(db):
    """With an intent set, next_location should more often pick toward the target."""
    # Alice is at bakery; set intent to farm. Expected path: bakery→market→farm
    # or bakery→town_square→... town_square is a neighbor of bakery.
    # We run 100 trials and check that bakery→market (toward farm) fires more
    # often than if there were no intent.
    from lethe.world.locations import next_location
    random.seed(42)
    intended_counts = {"town_square": 0, "market": 0, "bakery": 0}
    for _ in range(100):
        loc = next_location("bakery", intended="farm")
        intended_counts[loc] = intended_counts.get(loc, 0) + 1
    # With intent=farm, market (one step toward farm) should be most common next step
    # (bakery→market→farm is the shortest path)
    assert intended_counts.get("market", 0) > 30, (
        f"Expected market to dominate with farm intent, got: {intended_counts}"
    )


def test_move_agents_clears_intent_on_arrival(db):
    """move_agents clears intended_location when the agent arrives."""
    db.execute("UPDATE agents SET current_location='market', intended_location='farm' WHERE id='bob'")
    db.commit()
    # With intent=farm and at market, next step should often be farm
    # Run move_agents and check that intent is cleared when bob lands on farm.
    # (Probabilistic; seed to guarantee arrival for test reliability)
    import unittest.mock as mock
    with mock.patch("lethe.world.locations.random.choices", return_value=["farm"]):
        from lethe.world.locations import move_agents
        moves = move_agents(db)
    assert moves["bob"] == "farm"
    row = db.execute("SELECT intended_location FROM agents WHERE id='bob'").fetchone()
    assert row["intended_location"] is None, "Intent should be cleared on arrival"
