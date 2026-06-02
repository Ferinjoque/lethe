import sqlite3
from contextlib import contextmanager
from typing import Generator

from ..config import settings

_DDL = """
CREATE TABLE IF NOT EXISTS agents (
    id   TEXT PRIMARY KEY,
    name TEXT NOT NULL,
    personality TEXT NOT NULL DEFAULT '{}',
    goals TEXT NOT NULL DEFAULT '[]',
    current_location TEXT DEFAULT 'town_square',
    intended_location TEXT DEFAULT NULL,
    state TEXT DEFAULT 'idle',
    valence       REAL DEFAULT 0.0,
    arousal       REAL DEFAULT 0.5,
    base_valence  REAL DEFAULT 0.0,
    resilience    REAL DEFAULT 0.2,
    coping_style  TEXT DEFAULT 'none',
    birth_tick    INTEGER DEFAULT 0
);

CREATE TABLE IF NOT EXISTS messages (
    id              TEXT PRIMARY KEY,
    sender_id       TEXT NOT NULL,
    recipient_id    TEXT NOT NULL,
    content         TEXT NOT NULL,
    sent_tick       INTEGER NOT NULL,
    delivered_tick  INTEGER,
    fidelity_at_send    REAL DEFAULT 1.0,
    fidelity_at_deliver REAL DEFAULT 1.0,
    FOREIGN KEY (sender_id)    REFERENCES agents(id),
    FOREIGN KEY (recipient_id) REFERENCES agents(id)
);

CREATE TABLE IF NOT EXISTS memories (
    id                TEXT PRIMARY KEY,
    agent_id          TEXT NOT NULL,
    content           TEXT NOT NULL,
    embedding         BLOB,
    created_tick      INTEGER NOT NULL,
    last_accessed_tick INTEGER NOT NULL,
    importance        REAL NOT NULL DEFAULT 5.0,
    access_count      INTEGER DEFAULT 0,
    fidelity          REAL DEFAULT 1.0,
    emotional_valence REAL DEFAULT 0.0,
    source            TEXT NOT NULL DEFAULT 'witnessed',
    distortion_level  TEXT DEFAULT 'none',
    provenance_chain  TEXT DEFAULT '[]',
    participants      TEXT DEFAULT '[]',
    is_core           INTEGER DEFAULT 0,
    FOREIGN KEY (agent_id) REFERENCES agents(id)
);

CREATE TABLE IF NOT EXISTS relationships (
    agent_a           TEXT NOT NULL,
    agent_b           TEXT NOT NULL,
    trust             REAL DEFAULT 0.5,
    familiarity       REAL DEFAULT 0.0,
    affection         REAL DEFAULT 0.0,
    interaction_count INTEGER DEFAULT 0,
    last_interaction_tick INTEGER,
    PRIMARY KEY (agent_a, agent_b),
    FOREIGN KEY (agent_a) REFERENCES agents(id),
    FOREIGN KEY (agent_b) REFERENCES agents(id)
);

CREATE TABLE IF NOT EXISTS world_events (
    id           TEXT PRIMARY KEY,
    tick         INTEGER NOT NULL,
    event_type   TEXT NOT NULL,
    participants TEXT DEFAULT '[]',
    content      TEXT NOT NULL,
    metadata     TEXT DEFAULT '{}'
);

CREATE TABLE IF NOT EXISTS world_state (
    key   TEXT PRIMARY KEY,
    value TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS rumors (
    id               TEXT PRIMARY KEY,
    origin_agent     TEXT NOT NULL,
    origin_tick      INTEGER NOT NULL,
    original_content TEXT NOT NULL,
    mutations        TEXT DEFAULT '[]',
    believers        TEXT DEFAULT '[]'
);

-- Named doctrines: crystallised shared beliefs that became religion
CREATE TABLE IF NOT EXISTS doctrines (
    id              TEXT PRIMARY KEY,
    name            TEXT NOT NULL,         -- LLM-generated sacred name
    proposition     TEXT NOT NULL,         -- the core belief
    believers       TEXT DEFAULT '[]',     -- JSON list of agent_ids
    formed_tick     INTEGER NOT NULL,
    is_god_attributed INTEGER DEFAULT 0,   -- 1 if the belief traces back to a god intervention
    ritual_count    INTEGER DEFAULT 0      -- how many town meetings were "rituals" for this
);

-- World snapshots for replay scrubber (written every N ticks by the tick engine)
CREATE TABLE IF NOT EXISTS world_snapshots (
    tick        INTEGER PRIMARY KEY,
    snapshot    TEXT NOT NULL    -- JSON: {agents:[{id,name,location,valence,arousal,memory_count,avg_fidelity}],
                                --               relationships:[{a,b,trust,familiarity}],
                                --               beliefs:[{agent_id,proposition,confidence}],
                                --               top_rumors:[{id,hop_count,content_preview}]}
);

-- Agent beliefs — propositions with confidence, updated by dialogue and consolidation
CREATE TABLE IF NOT EXISTS beliefs (
    id                  TEXT PRIMARY KEY,
    agent_id            TEXT NOT NULL,
    proposition         TEXT NOT NULL,
    confidence          REAL NOT NULL DEFAULT 0.5,
    formed_tick         INTEGER NOT NULL,
    last_reinforced_tick INTEGER NOT NULL,
    source              TEXT DEFAULT 'inferred',
    FOREIGN KEY (agent_id) REFERENCES agents(id)
);
CREATE INDEX IF NOT EXISTS idx_beliefs_agent ON beliefs(agent_id);

-- Memory revision history for autopsy (B3)
-- Each row is one distortion event: before → after, with the stage and tick.
CREATE TABLE IF NOT EXISTS memory_revisions (
    id          TEXT PRIMARY KEY,
    memory_id   TEXT NOT NULL,
    agent_id    TEXT NOT NULL,
    tick        INTEGER NOT NULL,
    stage       TEXT NOT NULL,
    fidelity_before REAL NOT NULL,
    fidelity_after  REAL NOT NULL,
    content_before  TEXT NOT NULL,
    content_after   TEXT NOT NULL,
    FOREIGN KEY (memory_id) REFERENCES memories(id),
    FOREIGN KEY (agent_id)  REFERENCES agents(id)
);

CREATE INDEX IF NOT EXISTS idx_memories_agent ON memories(agent_id);
CREATE INDEX IF NOT EXISTS idx_memories_tick  ON memories(created_tick);
CREATE INDEX IF NOT EXISTS idx_events_tick    ON world_events(tick);
CREATE INDEX IF NOT EXISTS idx_revisions_mem  ON memory_revisions(memory_id);
"""


def get_connection(db_path: str | None = None) -> sqlite3.Connection:
    path = db_path or settings.db_path
    conn = sqlite3.connect(path, check_same_thread=False)
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA journal_mode=WAL")
    conn.execute("PRAGMA foreign_keys=ON")
    # Wait up to 5s for a write lock instead of raising SQLITE_BUSY immediately.
    # The API (per-thread connections) and the in-process runner may both write.
    conn.execute("PRAGMA busy_timeout=5000")
    return conn


def init_db(db_path: str | None = None) -> sqlite3.Connection:
    """Create schema and return open connection. Caller owns the connection."""
    conn = get_connection(db_path)
    conn.executescript(_DDL)
    # Additive migrations for existing DBs (SQLite ALTER TABLE has no IF NOT EXISTS).
    for stmt in [
        "ALTER TABLE agents ADD COLUMN intended_location TEXT DEFAULT NULL",
        "ALTER TABLE agents ADD COLUMN valence REAL DEFAULT 0.0",
        "ALTER TABLE agents ADD COLUMN arousal REAL DEFAULT 0.5",
        "ALTER TABLE agents ADD COLUMN base_valence REAL DEFAULT 0.0",
        "ALTER TABLE agents ADD COLUMN resilience REAL DEFAULT 0.2",
        "ALTER TABLE agents ADD COLUMN coping_style TEXT DEFAULT 'none'",
        "ALTER TABLE agents ADD COLUMN birth_tick INTEGER DEFAULT 0",
        "ALTER TABLE memories ADD COLUMN is_core INTEGER DEFAULT 0",
    ]:
        try:
            conn.execute(stmt)
        except Exception:
            pass  # column already exists
    conn.commit()
    return conn


@contextmanager
def db_session(db_path: str | None = None) -> Generator[sqlite3.Connection, None, None]:
    """Context manager: auto-commit on exit, rollback on exception."""
    conn = get_connection(db_path)
    try:
        yield conn
        conn.commit()
    except Exception:
        conn.rollback()
        raise
    finally:
        conn.close()
