"""E2E fixtures — boot a real uvicorn server against a seeded temp DB.

These tests reproduce the exact bug the project hit: daemon/background ticks
not showing up in the live UI. We seed world_events directly (as a daemon
running in another process would) and assert the frontend surfaces them via
its poll — no LLM calls required, so the suite is fast and deterministic.

Run:  .venv/Scripts/python.exe -m pytest e2e/ --no-cov -p no:cacheprovider
"""
from __future__ import annotations

import json
import os
import socket
import subprocess
import sys
import time
import urllib.request
import uuid
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
PYTHON = sys.executable


def _free_port() -> int:
    s = socket.socket()
    s.bind(("127.0.0.1", 0))
    port = s.getsockname()[1]
    s.close()
    return port


AGENTS = [
    ("alice", "Alice", "bakery", {"openness": 0.7, "extraversion": 0.6, "neuroticism": 0.5}),
    ("bob", "Bob", "farm", {"openness": 0.3, "extraversion": 0.3, "neuroticism": 0.8}),
    ("carol", "Carol", "tavern", {"openness": 0.6, "extraversion": 0.9, "neuroticism": 0.4}),
    ("dmitri", "Dmitri", "church", {"openness": 0.5, "extraversion": 0.4, "neuroticism": 0.2}),
    ("mira", "Mira", "town_square", {"openness": 0.8, "extraversion": 0.5, "neuroticism": 0.5}),
]


def _seed(db_path: str) -> None:
    """Seed agents, memories, a rumour, and prior world_events without any LLM."""
    sys.path.insert(0, str(ROOT))
    from lethe.persistence.db import init_db

    conn = init_db(db_path)
    for aid, name, loc, pers in AGENTS:
        conn.execute(
            "INSERT INTO agents (id, name, personality, current_location) VALUES (?,?,?,?)",
            (aid, name, json.dumps(pers), loc),
        )
    # Give Alice a distinct mood + coping style + resilience so the agent card
    # has real (non-default) values for the inner-life E2E checks.
    conn.execute(
        "UPDATE agents SET valence=-0.35, arousal=0.65, base_valence=-0.1, "
        "resilience=0.45, coping_style='sublimation', birth_tick=0 WHERE id='alice'"
    )
    conn.execute("INSERT INTO world_state (key, value) VALUES ('current_tick', '8')")

    # Memories across the fidelity spectrum so decay rendering has something to show.
    fidelities = [1.0, 0.85, 0.55, 0.30, 0.12]
    distorts = ["none", "none", "drift", "misattribute", "conflate"]
    for i, (fid, dist) in enumerate(zip(fidelities, distorts)):
        conn.execute(
            "INSERT INTO memories (id, agent_id, content, created_tick, last_accessed_tick, "
            "importance, fidelity, distortion_level, source) VALUES (?,?,?,?,?,?,?,?,?)",
            (str(uuid.uuid4()), "alice", f"A memory at fidelity {fid}", i + 1, i + 1,
             6.0, fid, dist, "witnessed"),
        )
    conn.execute(
        "INSERT INTO memories (id, agent_id, content, created_tick, last_accessed_tick, "
        "importance, fidelity, source) VALUES (?,?,?,?,?,?,?,?)",
        (str(uuid.uuid4()), "alice", "A whisper from beyond", 2, 2, 9.0, 1.0, "god"),
    )

    # A rumour with a couple of hops so the lineage tree renders.
    rid = str(uuid.uuid4())
    mutations = [
        {"from": None, "to": "carol", "tick": 0, "content": "Bob stole grain at night"},
        {"from": "carol", "to": "mira", "tick": 6, "content": "Bob took grain from the store"},
    ]
    conn.execute(
        "INSERT INTO rumors (id, origin_agent, origin_tick, original_content, mutations, believers) "
        "VALUES (?,?,?,?,?,?)",
        (rid, "carol", 0, "Bob stole grain at night", json.dumps(mutations),
         json.dumps(["carol", "mira"])),
    )

    # Relationship so the graph draws an edge.
    conn.execute("INSERT INTO relationships (agent_a, agent_b, trust, familiarity, "
                 "interaction_count, last_interaction_tick) "
                 "VALUES ('bob', 'carol', 0.35, 0.6, 4, 6)")

    # Beliefs for the Worldview strip (Phase 3) — Alice holds a few, two shared
    # with others so a proto-myth / doctrine context exists.
    shared_prop = "I believe someone has been taking from the grain store"
    beliefs = [
        ("bel_a1", "alice", "I believe the village is turning against itself", 0.72, "inferred"),
        ("bel_a2", "alice", shared_prop, 0.65, "told_by:carol"),
        ("bel_b1", "bob", shared_prop, 0.58, "told_by:carol"),
        ("bel_m1", "mira", shared_prop, 0.51, "told_by:carol"),
    ]
    for bid, aid, prop, conf, source in beliefs:
        conn.execute(
            "INSERT INTO beliefs (id, agent_id, proposition, confidence, formed_tick, "
            "last_reinforced_tick, source) VALUES (?,?,?,?,?,?,?)",
            (bid, aid, prop, conf, 4, 7, source),
        )

    # A crystallised doctrine (emergent religion) — god-attributed, with a ritual.
    conn.execute(
        "INSERT INTO doctrines (id, name, proposition, believers, formed_tick, "
        "is_god_attributed, ritual_count) VALUES (?,?,?,?,?,?,?)",
        ("doc1", "The Watching Hand",
         "An unseen presence judges the village and takes what it is owed",
         json.dumps(["alice", "bob", "mira"]), 6, 1, 2),
    )

    # An async message in flight (Phase: letters).
    conn.execute(
        "INSERT INTO messages (id, sender_id, recipient_id, content, sent_tick, "
        "delivered_tick, fidelity_at_send, fidelity_at_deliver) "
        "VALUES (?,?,?,?,?,?,?,?)",
        ("msg1", "dmitri", "alice", "I do not believe the rumours. Stay calm.",
         5, 6, 1.0, 0.93),
    )

    # Prior world_events — as if a daemon had been ticking while you were away.
    # Includes a god whisper, a distortion, dialogue, a message, and a doctrine
    # event so the consequence graph has a real causal chain to render.
    events = [
        (1, "god", ["alice"], "[GOD] Whispered to alice", {"type": "whisper"}),
        (2, "dialogue", ["carol", "mira"], "Have you heard about Bob?",
         {"speaker": "carol", "listener": "mira", "location": "town_square"}),
        (3, "dialogue", ["mira", "carol"], "That cannot be true.",
         {"speaker": "mira", "listener": "carol", "location": "town_square"}),
        (4, "distortion", ["alice"], "alice's memory distorted (drift): the flour ran low…",
         {"memory_id": "x", "stage": "drift"}),
        (5, "message_sent", ["dmitri", "alice"], "Dmitri sent a message to Alice",
         {"sender": "dmitri", "recipient": "alice"}),
        (6, "doctrine", ["alice", "bob", "mira"],
         "[Doctrine formed] \"The Watching Hand\": An unseen presence judges the village",
         {"doctrine_id": "doc1", "name": "The Watching Hand", "is_god_attributed": True}),
        (7, "journal", ["alice"], "I feel uneasy about the whispers.", {"agent": "alice"}),
    ]
    for tick, etype, parts, content, meta in events:
        conn.execute(
            "INSERT INTO world_events (id, tick, event_type, participants, content, metadata) "
            "VALUES (?,?,?,?,?,?)",
            (str(uuid.uuid4()), tick, etype, json.dumps(parts), content, json.dumps(meta)),
        )
    conn.commit()

    # World snapshots so the replay scrubber (needs >=2) + what-if have history.
    from lethe.world.snapshots import write_snapshot
    for snap_tick in (3, 6):
        write_snapshot(conn, snap_tick)

    conn.close()


@pytest.fixture(scope="session")
def live_server(tmp_path_factory):
    db_path = str(tmp_path_factory.mktemp("world") / "e2e.db")
    _seed(db_path)
    port = _free_port()
    base_url = f"http://127.0.0.1:{port}"

    env = dict(os.environ)
    env.update({
        "LETHE_DB_PATH": db_path,
        "LETHE_AUTORUN": "0",   # we inject events ourselves — no LLM in E2E
        "PYTHONPATH": str(ROOT),
        "PYTHONIOENCODING": "utf-8",
    })
    proc = subprocess.Popen(
        [PYTHON, "-m", "uvicorn", "lethe.api.server:app",
         "--host", "127.0.0.1", "--port", str(port), "--log-level", "warning"],
        cwd=str(ROOT), env=env,
        stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
    )

    # Wait for /health
    deadline = time.time() + 40
    ok = False
    while time.time() < deadline:
        if proc.poll() is not None:
            out = proc.stdout.read().decode("utf-8", "replace") if proc.stdout else ""
            raise RuntimeError(f"server exited early:\n{out}")
        try:
            with urllib.request.urlopen(f"{base_url}/health", timeout=2) as r:
                if r.status == 200:
                    ok = True
                    break
        except Exception:
            time.sleep(0.4)
    if not ok:
        proc.terminate()
        raise RuntimeError("server did not become healthy in time")

    yield {"url": base_url, "db_path": db_path}

    proc.terminate()
    try:
        proc.wait(timeout=5)
    except subprocess.TimeoutExpired:
        proc.kill()


def inject_event(db_path: str, event_type: str, content: str, tick: int, meta: dict) -> None:
    """Write a world_event directly to the DB (simulates a daemon tick)."""
    import sqlite3
    conn = sqlite3.connect(db_path)
    conn.execute("PRAGMA journal_mode=WAL")
    conn.execute(
        "INSERT INTO world_events (id, tick, event_type, participants, content, metadata) "
        "VALUES (?,?,?,?,?,?)",
        (str(uuid.uuid4()), tick, event_type, json.dumps(meta.get("participants", [])),
         content, json.dumps(meta)),
    )
    conn.execute("UPDATE world_state SET value=? WHERE key='current_tick'", (str(tick),))
    conn.commit()
    conn.close()
