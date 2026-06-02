"""Tests for the world-runner control endpoints and /health world block.

Uses a stub runner so no real asyncio task or LLM call is created — the HTTP
wiring is what's under test here; runtime behavior is covered by test_runner.py.
"""
from __future__ import annotations

import asyncio

import pytest
from fastapi.testclient import TestClient

import lethe.api.server as server_module
from lethe.llm.embeddings import MockEmbedder
from lethe.persistence.db import init_db


class StubRunner:
    """Records control calls and returns a canned status dict."""

    def __init__(self):
        self.calls = []
        self._status = {
            "running": False, "paused": False, "tick": 0, "ticks_this_run": 0,
            "interval_seconds": 8.0, "adaptive": True, "tokens_today": 0,
            "ticks_today": 0, "tokens_per_tick": 0.0, "daily_token_budget": 2_000_000,
            "cost_usd": 0.0, "error_streak": 0, "last_error": None,
        }

    def start(self):
        self.calls.append("start")
        self._status["running"] = True

    def resume(self):
        self.calls.append("resume")
        self._status["paused"] = False

    def pause(self):
        self.calls.append("pause")
        self._status["paused"] = True

    def set_interval(self, seconds):
        self.calls.append(("set_interval", seconds))
        self._status["interval_seconds"] = seconds if seconds is not None else 8.0
        self._status["adaptive"] = seconds is None

    def status(self):
        return dict(self._status)


@pytest.fixture
def stub_runner():
    return StubRunner()


@pytest.fixture(autouse=True)
def reset_state():
    server_module._conn = None
    server_module._engine = None
    server_module._god = None
    server_module._runner = None
    server_module._event_queue = asyncio.Queue(maxsize=256)
    yield
    if server_module._conn:
        server_module._conn.close()
        server_module._conn = None
    server_module._runner = None


@pytest.fixture
def client(monkeypatch, stub_runner):
    conn = init_db(":memory:")
    conn.execute("INSERT INTO agents (id, name) VALUES ('alice', 'Alice')")
    conn.commit()
    monkeypatch.setattr(server_module, "_get_conn", lambda: conn)
    monkeypatch.setattr(server_module, "_get_runner", lambda: stub_runner)
    return TestClient(server_module.app)


def test_world_status(client, stub_runner):
    resp = client.get("/world/status")
    assert resp.status_code == 200
    assert resp.json()["daily_token_budget"] == 2_000_000


def test_world_run_starts_when_stopped(client, stub_runner):
    resp = client.post("/world/run")
    assert resp.status_code == 200
    assert "start" in stub_runner.calls
    assert resp.json()["running"] is True


def test_world_run_resumes_when_running(client, stub_runner):
    stub_runner.start()
    stub_runner.calls.clear()
    resp = client.post("/world/run")
    assert resp.status_code == 200
    assert "resume" in stub_runner.calls
    assert "start" not in stub_runner.calls


def test_world_pause(client, stub_runner):
    resp = client.post("/world/pause")
    assert resp.status_code == 200
    assert "pause" in stub_runner.calls
    assert resp.json()["paused"] is True


def test_world_interval_set(client, stub_runner):
    resp = client.post("/world/interval", json={"seconds": 45.0})
    assert resp.status_code == 200
    assert ("set_interval", 45.0) in stub_runner.calls
    assert resp.json()["interval_seconds"] == 45.0
    assert resp.json()["adaptive"] is False


def test_world_interval_clear_restores_adaptive(client, stub_runner):
    resp = client.post("/world/interval", json={"seconds": None})
    assert resp.status_code == 200
    assert ("set_interval", None) in stub_runner.calls
    assert resp.json()["adaptive"] is True


def test_health_includes_world_block(client):
    resp = client.get("/health")
    assert resp.status_code == 200
    body = resp.json()
    assert "world" in body
    for key in ("running", "paused", "interval_seconds", "adaptive",
                "tokens_today", "daily_token_budget"):
        assert key in body["world"]
