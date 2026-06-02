"""Location system — named places agents occupy and move between."""
from __future__ import annotations

import random
import sqlite3

# The village map — name → description used in agent system prompts
LOCATIONS: dict[str, str] = {
    "town_square":  "the central square, busy and open, where most villagers pass through",
    "bakery":       "Alice's warm bakery, smelling of fresh bread",
    "farm":         "Bob's farmland, muddy and expansive, on the edge of the village",
    "tavern":       "Carol's tavern, dimly lit and full of whispered conversations",
    "church":       "the old stone church, quiet and reverent",
    "market":       "the weekly market stalls, noisy with haggling",
    "mill":         "the grain mill by the stream, always running",
    "forest_edge":  "the edge of the dark forest, solitary and eerie",
}

# Authoritative spatial coordinates for the village map (normalized 0..1).
# Origin (0,0) = top-left. These are the fixed positions for the cartographer
# sketch — agents are placed at these coords and movement is animated between them.
COORDS: dict[str, tuple[float, float]] = {
    "town_square":  (0.50, 0.45),   # central hub
    "bakery":       (0.30, 0.30),   # northwest, warm corner
    "farm":         (0.75, 0.72),   # southeast, edge of village
    "tavern":       (0.20, 0.58),   # southwest, social
    "church":       (0.62, 0.22),   # northeast, elevated
    "market":       (0.48, 0.65),   # south of centre, busy
    "mill":         (0.80, 0.38),   # east, by the stream
    "forest_edge":  (0.88, 0.80),   # far southeast, solitary
}

# Path adjacency — edges drawn between neighboring locations on the map.
# Undirected; listed once per pair.  Determines which path an agent visually
# travels when moving (shortest-hop through this graph).
NEIGHBORS: dict[str, list[str]] = {
    "town_square":  ["bakery", "tavern", "church", "market", "mill"],
    "bakery":       ["town_square", "market"],
    "tavern":       ["town_square", "market"],
    "church":       ["town_square", "mill"],
    "market":       ["town_square", "bakery", "tavern", "farm"],
    "mill":         ["town_square", "church", "farm", "forest_edge"],
    "farm":         ["market", "mill", "forest_edge"],
    "forest_edge":  ["mill", "farm"],
}

# Transition weights: from_location → {to_location: weight}
# Tuned so agents spend most time at their "home" location and only occasionally
# venture out — this prevents the same pair from meeting every tick.
_MOVE_WEIGHTS: dict[str, dict[str, float]] = {
    "town_square":  {"town_square": 2, "bakery": 2, "tavern": 2, "market": 2, "church": 1, "mill": 1},
    "bakery":       {"bakery": 5, "town_square": 2, "market": 1},        # Alice stays in her bakery
    "farm":         {"farm": 6, "town_square": 1, "market": 1, "forest_edge": 1},  # Bob rarely leaves
    "tavern":       {"tavern": 5, "town_square": 2, "market": 1},        # Carol runs the tavern
    "church":       {"church": 4, "town_square": 2, "market": 1},        # Dmitri mostly at church
    "market":       {"market": 3, "town_square": 2, "bakery": 1, "tavern": 1},
    "mill":         {"mill": 4, "town_square": 1, "farm": 1, "forest_edge": 1},
    "forest_edge":  {"forest_edge": 3, "town_square": 1, "farm": 2, "mill": 1},
}


def next_location(current: str, intended: str | None = None) -> str:
    """Stochastically choose next location based on movement weights.

    If `intended` is set, the agent strongly biases toward it via the neighbor
    graph.  One step toward intended_location gets a 6x weight boost so the
    agent converges within a few ticks even from a distant location.
    """
    weights = dict(_MOVE_WEIGHTS.get(current, {"town_square": 1}))

    if intended and intended in LOCATIONS and intended != current:
        # Find which neighbor is closest to intended on the adjacency graph.
        # Simple BFS to find the first step of the shortest path.
        from collections import deque
        visited = {current}
        queue: deque[tuple[str, str]] = deque()
        for nbr in NEIGHBORS.get(current, []):
            queue.append((nbr, nbr))
            visited.add(nbr)
        first_step = None
        while queue:
            loc, first = queue.popleft()
            if loc == intended:
                first_step = first
                break
            for nbr in NEIGHBORS.get(loc, []):
                if nbr not in visited:
                    visited.add(nbr)
                    queue.append((nbr, first))
        if first_step and first_step in weights:
            weights[first_step] = weights[first_step] * 6
        elif first_step:
            weights[first_step] = 6  # neighbor not normally reachable in weights

    locs = list(weights.keys())
    wts = [weights[l] for l in locs]
    return random.choices(locs, weights=wts, k=1)[0]


def move_agents(conn: sqlite3.Connection) -> dict[str, str]:
    """Advance all agents one movement step. Returns {agent_id: new_location}.

    Agents with an intended_location bias their movement toward it; once
    they arrive, the intent is cleared.
    """
    rows = conn.execute("SELECT id, current_location, intended_location FROM agents").fetchall()
    moves: dict[str, str] = {}
    for row in rows:
        agent_id = row["id"]
        current  = row["current_location"] or "town_square"
        intended = row["intended_location"]
        new_loc  = next_location(current, intended)
        conn.execute(
            "UPDATE agents SET current_location=? WHERE id=?", (new_loc, agent_id)
        )
        # Clear intent once arrived
        if intended and new_loc == intended:
            conn.execute(
                "UPDATE agents SET intended_location=NULL WHERE id=?", (agent_id,)
            )
        moves[agent_id] = new_loc
    conn.commit()
    return moves


def set_intended_location(conn: sqlite3.Connection, agent_id: str, location: str) -> None:
    """Set an agent's travel intent. Cleared automatically by move_agents on arrival."""
    if location not in LOCATIONS:
        raise ValueError(f"Unknown location: {location!r}")
    conn.execute(
        "UPDATE agents SET intended_location=? WHERE id=?", (location, agent_id)
    )
    conn.commit()


def agents_at(conn: sqlite3.Connection, location: str) -> list[str]:
    """Return agent IDs currently in the given location."""
    rows = conn.execute(
        "SELECT id FROM agents WHERE current_location=?", (location,)
    ).fetchall()
    return [r["id"] for r in rows]


def shared_locations(conn: sqlite3.Connection) -> dict[str, list[str]]:
    """Return {location: [agent_ids]} for all locations with ≥2 agents."""
    rows = conn.execute("SELECT id, current_location FROM agents").fetchall()
    loc_map: dict[str, list[str]] = {}
    for row in rows:
        loc = row["current_location"] or "town_square"
        loc_map.setdefault(loc, []).append(row["id"])
    return {loc: ids for loc, ids in loc_map.items() if len(ids) >= 2}
