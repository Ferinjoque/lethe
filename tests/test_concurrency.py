"""Regression: concurrent endpoint access must not corrupt a shared SQLite
connection.

Before thread-local connections, FastAPI's threadpool workers shared one
sqlite3.Connection and concurrent reads raised "bad parameter or other API
misuse" / returned None rows (500s on /world/state, /health). This hammers the
read endpoints from many threads and asserts they all succeed and that each
thread gets its own connection.
"""
from __future__ import annotations

import threading

import pytest

import lethe.api.server as server_module
from lethe.persistence.db import init_db


@pytest.fixture
def file_db(tmp_path, monkeypatch):
    db = str(tmp_path / "concurrency.db")
    conn = init_db(db)
    conn.execute("INSERT INTO agents (id, name, current_location) VALUES ('alice','Alice','bakery')")
    conn.execute("INSERT INTO agents (id, name, current_location) VALUES ('bob','Bob','farm')")
    # Seed the clock row up front (production serves a seeded DB) so the parallel
    # read test exercises pure reads, not the cold-start init write.
    conn.execute("INSERT OR IGNORE INTO world_state VALUES ('current_tick','0')")
    conn.commit()
    conn.close()

    # Use the REAL thread-local _get_conn against a temp file DB.
    monkeypatch.setattr(server_module.settings, "db_path", db)
    monkeypatch.setattr(server_module, "_conn", None)
    monkeypatch.setattr(server_module, "_schema_ready", False)
    monkeypatch.setattr(server_module, "_local", threading.local())
    monkeypatch.setattr(server_module, "_runner", None)
    yield db


def test_distinct_connection_per_thread(file_db):
    ids: dict[int, int] = {}
    errors: list[str] = []

    def worker():
        try:
            conn = server_module._get_conn()
            conn.execute("SELECT COUNT(*) FROM agents").fetchone()
            ids[threading.get_ident()] = id(conn)
        except Exception as exc:  # pragma: no cover
            errors.append(repr(exc))

    threads = [threading.Thread(target=worker) for _ in range(12)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()

    assert not errors
    # Each thread got its own connection object (no sharing).
    assert len(set(ids.values())) == len(ids)


def test_parallel_read_endpoints_no_500(file_db):
    results: list = []
    errors: list[str] = []

    def worker(i: int):
        try:
            for _ in range(8):
                server_module.world_state()
                server_module.health()
                server_module.world_arc()
                server_module.list_rumors()
                server_module.agent_relationships("alice")
            results.append(i)
        except Exception as exc:
            errors.append(f"{type(exc).__name__}: {exc}")

    threads = [threading.Thread(target=worker, args=(i,)) for i in range(16)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()

    assert not errors, errors[:3]
    assert len(results) == 16


def test_world_state_shape_under_thread(file_db):
    state = server_module.world_state()
    assert state["tick"] == 0
    assert {a["name"] for a in state["agents"]} == {"Alice", "Bob"}
