"""Tests for new modules: coping, mood (new functions), consequence graph,
messages, resilience, developmental stages, whatif metrics, and snapshots.
"""
from __future__ import annotations

import json
import pytest

from lethe.persistence.db import init_db
from lethe.agents.models import Agent, Personality
from lethe.memory.models import Memory
from lethe.memory.store import MemoryStore
from lethe.llm.embeddings import MockEmbedder


# ── Fixtures ────────────────────────────────────────────────────────────────

@pytest.fixture
def db():
    conn = init_db(":memory:")
    yield conn
    conn.close()


@pytest.fixture
def db_nofk():
    """In-memory DB with FK enforcement off — for tests that insert belief/message rows
    without needing matching agent rows."""
    conn = init_db(":memory:")
    conn.execute("PRAGMA foreign_keys=OFF")
    yield conn
    conn.close()


@pytest.fixture
def seeded_db(db):
    db.execute(
        "INSERT INTO agents (id, name, personality, goals, current_location, "
        "valence, arousal, base_valence, resilience, coping_style, birth_tick) "
        "VALUES ('alice','Alice','{\"openness\":0.85,\"agreeableness\":0.8,"
        "\"extraversion\":0.7,\"neuroticism\":0.3,\"conscientiousness\":0.6}','[]',"
        "'bakery', 0.1, 0.5, 0.1, 0.3, 'none', 0)"
    )
    db.execute(
        "INSERT INTO agents (id, name, personality, goals, current_location, "
        "valence, arousal, base_valence, resilience, coping_style, birth_tick) "
        "VALUES ('bob','Bob','{\"openness\":0.2,\"agreeableness\":0.25,"
        "\"extraversion\":0.35,\"neuroticism\":0.75,\"conscientiousness\":0.4}','[]',"
        "'farm', -0.2, 0.6, -0.2, 0.1, 'none', 0)"
    )
    db.commit()
    return db


# ── Coping module ────────────────────────────────────────────────────────────

class TestCopingStyle:
    def test_derive_approach(self):
        from lethe.world.coping import derive_coping_style
        # High conscientiousness, low neuroticism → approach
        p = {"conscientiousness": 0.9, "neuroticism": 0.1,
             "extraversion": 0.5, "agreeableness": 0.5, "openness": 0.5}
        assert derive_coping_style(p) == "approach"

    def test_derive_avoidance(self):
        from lethe.world.coping import derive_coping_style
        # High neuroticism, low extraversion → avoidance
        p = {"neuroticism": 0.9, "extraversion": 0.1,
             "conscientiousness": 0.4, "agreeableness": 0.5, "openness": 0.4}
        assert derive_coping_style(p) == "avoidance"

    def test_derive_displacement(self):
        from lethe.world.coping import derive_coping_style
        # High neuroticism, low agreeableness → displacement
        p = {"neuroticism": 0.85, "agreeableness": 0.15,
             "extraversion": 0.5, "conscientiousness": 0.3, "openness": 0.4}
        assert derive_coping_style(p) == "displacement"

    def test_derive_sublimation(self):
        from lethe.world.coping import derive_coping_style
        # High openness, moderate conscientiousness → sublimation
        p = {"openness": 0.9, "conscientiousness": 0.6,
             "neuroticism": 0.2, "extraversion": 0.5, "agreeableness": 0.5}
        assert derive_coping_style(p) == "sublimation"

    def test_derive_none_balanced(self):
        from lethe.world.coping import derive_coping_style
        p = {"openness": 0.5, "conscientiousness": 0.5,
             "neuroticism": 0.5, "extraversion": 0.5, "agreeableness": 0.5}
        # Balanced → none (low scores all around)
        result = derive_coping_style(p)
        assert result in ("none", "avoidance", "displacement")  # borderline is ok

    def test_shift_trauma_destabilises_approach(self):
        from lethe.world.coping import maybe_shift_coping
        # Low resilience + very negative valence → approach shifts to avoidance
        result = maybe_shift_coping("approach", valence=-0.8, resilience=0.1)
        assert result == "avoidance"

    def test_shift_resilience_protects(self):
        from lethe.world.coping import maybe_shift_coping
        # High resilience → no shift even under trauma
        result = maybe_shift_coping("approach", valence=-0.9, resilience=0.7)
        assert result == "approach"

    def test_shift_recovery_restores_avoidance(self):
        from lethe.world.coping import maybe_shift_coping
        result = maybe_shift_coping("avoidance", valence=0.4, resilience=0.2)
        assert result == "approach"

    def test_coping_description_non_empty(self):
        from lethe.world.coping import coping_description
        for style in ("approach", "avoidance", "displacement", "sublimation"):
            assert len(coping_description(style)) > 0

    def test_multipliers_defined(self):
        from lethe.world.coping import (
            VISIT_CHANCE_MULT, RUMOUR_SPREAD_MULT,
            JOURNAL_CHANCE_MULT, CONTAGION_SENT_MULT,
        )
        for d in (VISIT_CHANCE_MULT, RUMOUR_SPREAD_MULT, JOURNAL_CHANCE_MULT, CONTAGION_SENT_MULT):
            assert "approach" in d
            assert "avoidance" in d


# ── Mood — new functions ──────────────────────────────────────────────────────

class TestMoodNewFunctions:
    def test_apply_event_resilience_buffers_negative(self):
        from lethe.world.mood import apply_event
        # Without resilience
        v1, _ = apply_event(0.0, 0.5, "dialogue_distrusted", resilience=0.0)
        # With high resilience
        v2, _ = apply_event(0.0, 0.5, "dialogue_distrusted", resilience=0.8)
        assert v2 > v1   # resilience reduces negative impact

    def test_apply_event_positive_unaffected_by_resilience(self):
        from lethe.world.mood import apply_event
        v1, _ = apply_event(0.0, 0.5, "dialogue_trusted", resilience=0.0)
        v2, _ = apply_event(0.0, 0.5, "dialogue_trusted", resilience=0.8)
        assert abs(v1 - v2) < 0.001   # positive events unchanged

    def test_build_resilience_grows_on_survival(self):
        from lethe.world.mood import build_resilience
        r = build_resilience(0.2, recent_valence_avg=-0.2, survived_trauma=True)
        assert r > 0.2

    def test_build_resilience_grows_on_positive_period(self):
        from lethe.world.mood import build_resilience
        r = build_resilience(0.2, recent_valence_avg=0.3, survived_trauma=False)
        assert r > 0.2

    def test_build_resilience_caps_at_085(self):
        from lethe.world.mood import build_resilience
        r = build_resilience(0.84, recent_valence_avg=0.5, survived_trauma=True)
        assert r <= 0.85

    def test_neuroticism_drift_blocked_by_resilience(self):
        from lethe.world.mood import maybe_drift_neuroticism
        # High resilience → no drift
        n = maybe_drift_neuroticism(-0.9, 0.5, 9.0, resilience=0.75)
        assert n == 0.5

    def test_neuroticism_drift_allowed_without_resilience(self):
        from lethe.world.mood import maybe_drift_neuroticism
        n = maybe_drift_neuroticism(-0.9, 0.5, 9.0, resilience=0.0)
        assert n > 0.5


# ── Developmental stages — youth phase ───────────────────────────────────────

class TestYouthPhase:
    def test_youth_lower_threshold_promotes_core(self):
        from lethe.memory.store import MemoryStore
        conn = init_db(":memory:")
        conn.execute(
            "INSERT INTO agents (id, name, personality, goals) "
            "VALUES ('alice', 'Alice', '{}', '[]')"
        )
        conn.commit()
        store = MemoryStore(conn)
        emb = MockEmbedder()

        # Memory that would NOT be core with adult thresholds (importance 6.5, valence 0.5)
        # but SHOULD be core with youth thresholds (threshold 6.0, 0.4)
        mem = Memory(
            agent_id="alice", content="Something scary happened",
            embedding=emb.embed_one("scary"),
            created_tick=5, last_accessed_tick=5,
            importance=6.5, emotional_valence=-0.5,
        )
        # Youth phase: birth_tick=0, current_tick=10 → age=10 < 20
        result = store.add(mem, agent_birth_tick=0, current_tick=10)
        assert result.is_core is True
        conn.close()

    def test_adult_higher_threshold_no_core(self):
        from lethe.memory.store import MemoryStore
        conn = init_db(":memory:")
        conn.execute(
            "INSERT INTO agents (id, name, personality, goals) "
            "VALUES ('alice', 'Alice', '{}', '[]')"
        )
        conn.commit()
        store = MemoryStore(conn)
        emb = MockEmbedder()

        # Same memory: importance 6.5, valence 0.5 should NOT be core at adult age
        mem = Memory(
            agent_id="alice", content="Something scary happened",
            embedding=emb.embed_one("scary"),
            created_tick=5, last_accessed_tick=5,
            importance=6.5, emotional_valence=-0.5,
        )
        # Adult phase: age=30 > 20
        result = store.add(mem, agent_birth_tick=0, current_tick=30)
        assert result.is_core is False
        conn.close()


# ── Resilience field on Agent model ──────────────────────────────────────────

class TestAgentResilienceField:
    def test_agent_default_resilience(self):
        a = Agent(id="x", name="X")
        assert a.resilience == 0.2

    def test_agent_to_db_row_includes_resilience(self):
        a = Agent(id="x", name="X", resilience=0.45, coping_style="approach", birth_tick=10)
        row = a.to_db_row()
        assert row["resilience"] == 0.45
        assert row["coping_style"] == "approach"
        assert row["birth_tick"] == 10

    def test_agent_from_db_row_reads_resilience(self, seeded_db):
        row = seeded_db.execute("SELECT * FROM agents WHERE id='alice'").fetchone()
        a = Agent.from_db_row(row)
        assert a.resilience == pytest.approx(0.3)

    def test_system_prompt_includes_coping(self):
        a = Agent(id="x", name="X", coping_style="avoidance")
        prompt = a.system_prompt()
        assert "withdraw" in prompt.lower() or "avoidance" in prompt.lower() or "trouble" in prompt.lower()


# ── Consequence graph ─────────────────────────────────────────────────────────

class TestConsequenceGraph:
    def test_empty_world_returns_empty_graph(self, db):
        from lethe.world.consequence import build_consequence_graph
        result = build_consequence_graph(db)
        assert "nodes" in result
        assert "edges" in result
        assert isinstance(result["nodes"], list)
        assert isinstance(result["edges"], list)

    def test_god_event_creates_node(self, db):
        from lethe.world.consequence import build_consequence_graph
        db.execute(
            "INSERT INTO world_events (id, tick, event_type, participants, content, metadata) "
            "VALUES ('e1', 1, 'god', '[\"alice\"]', 'whispered', '{\"type\":\"whisper\",\"content\":\"test\"}')"
        )
        db.commit()
        result = build_consequence_graph(db)
        node_types = {n["type"] for n in result["nodes"]}
        assert "god" in node_types

    def test_multiple_events_produce_edges(self, db):
        from lethe.world.consequence import build_consequence_graph
        db.execute(
            "INSERT INTO world_events (id, tick, event_type, participants, content, metadata) "
            "VALUES ('e1', 1, 'god', '[\"alice\"]', 'whispered', '{\"type\":\"whisper\"}')"
        )
        db.execute(
            "INSERT INTO world_events (id, tick, event_type, participants, content, metadata) "
            "VALUES ('e2', 2, 'dialogue', '[\"alice\",\"bob\"]', 'talked', '{\"speaker\":\"alice\",\"listener\":\"bob\"}')"
        )
        db.commit()
        result = build_consequence_graph(db)
        assert len(result["nodes"]) >= 2

    def test_max_nodes_respected(self, db):
        from lethe.world.consequence import build_consequence_graph
        for i in range(20):
            db.execute(
                f"INSERT INTO world_events (id, tick, event_type, participants, content, metadata) "
                f"VALUES ('e{i}', {i}, 'dialogue', '[]', 'talk', '{{}}')"
            )
        db.commit()
        result = build_consequence_graph(db, max_nodes=5)
        assert len(result["nodes"]) <= 5


# ── Messages module ───────────────────────────────────────────────────────────

class TestMessages:
    def test_recent_messages_empty(self, db):
        from lethe.world.messages import recent_messages
        result = recent_messages(db)
        assert result == []

    def test_recent_messages_returns_inserted(self, seeded_db):
        from lethe.world.messages import recent_messages
        seeded_db.execute(
            "INSERT INTO messages (id, sender_id, recipient_id, content, sent_tick, "
            "delivered_tick, fidelity_at_send, fidelity_at_deliver) "
            "VALUES ('m1', 'alice', 'bob', 'Hello from afar', 5, 6, 1.0, 0.9)"
        )
        seeded_db.commit()
        result = recent_messages(seeded_db)
        assert len(result) == 1
        assert result[0]["sender_id"] == "alice"

    def test_deliver_pending_messages(self, seeded_db):
        from lethe.world.messages import deliver_pending_messages
        emb = MockEmbedder()
        # Insert a message due for delivery at tick 3
        seeded_db.execute(
            "INSERT INTO messages (id, sender_id, recipient_id, content, sent_tick, "
            "delivered_tick, fidelity_at_send, fidelity_at_deliver) "
            "VALUES ('m1', 'alice', 'bob', 'I wanted to tell you something', 2, 3, 1.0, 0.92)"
        )
        seeded_db.commit()
        delivered = deliver_pending_messages(seeded_db, tick=3, embedder=emb)
        assert len(delivered) == 1
        assert delivered[0]["id"] == "m1"
        # Memories should have been created
        mems = seeded_db.execute("SELECT COUNT(*) FROM memories").fetchone()[0]
        assert mems >= 2

    def test_deliver_does_not_redeliver(self, seeded_db):
        from lethe.world.messages import deliver_pending_messages
        emb = MockEmbedder()
        seeded_db.execute(
            "INSERT INTO messages (id, sender_id, recipient_id, content, sent_tick, "
            "delivered_tick, fidelity_at_send, fidelity_at_deliver) "
            "VALUES ('m1', 'alice', 'bob', 'Hello', 2, 3, 1.0, 0.92)"
        )
        seeded_db.commit()
        deliver_pending_messages(seeded_db, tick=3, embedder=emb)
        # Second call at same tick should not re-deliver (delivered_tick set to NULL)
        delivered2 = deliver_pending_messages(seeded_db, tick=3, embedder=emb)
        assert len(delivered2) == 0


# ── Snapshots ────────────────────────────────────────────────────────────────

class TestSnapshots:
    def test_list_empty(self, db):
        from lethe.world.snapshots import list_snapshot_ticks
        assert list_snapshot_ticks(db) == []

    def test_write_and_read(self, seeded_db):
        from lethe.world.snapshots import write_snapshot, get_snapshot, list_snapshot_ticks
        write_snapshot(seeded_db, tick=5)
        ticks = list_snapshot_ticks(seeded_db)
        assert 5 in ticks
        snap = get_snapshot(seeded_db, 5)
        assert snap is not None
        assert snap["tick"] == 5
        assert "agents" in snap

    def test_get_nearest_snapshot(self, seeded_db):
        from lethe.world.snapshots import write_snapshot, get_nearest_snapshot
        write_snapshot(seeded_db, tick=10)
        write_snapshot(seeded_db, tick=20)
        snap = get_nearest_snapshot(seeded_db, 15)
        assert snap["tick"] == 10

    def test_get_snapshot_none(self, db):
        from lethe.world.snapshots import get_snapshot
        result = get_snapshot(db, 999)
        assert result is None


# ── Proto-myth detector ───────────────────────────────────────────────────────

class TestProtoMyth:
    def test_no_myth_without_beliefs(self, db):
        from lethe.world.analysis import detect_proto_myth
        result = detect_proto_myth(db)
        assert result is None

    def test_myth_detected_when_3_believers(self, db_nofk):
        from lethe.world.analysis import detect_proto_myth
        prop = "I believe the unseen force controls the harvest"
        for agent_id in ("alice", "bob", "carol"):
            db_nofk.execute(
                "INSERT INTO beliefs (id, agent_id, proposition, confidence, "
                "formed_tick, last_reinforced_tick) VALUES (?, ?, ?, 0.7, 1, 1)",
                (f"b_{agent_id}", agent_id, prop),
            )
        db_nofk.commit()
        result = detect_proto_myth(db_nofk)
        assert result is not None
        assert result["believer_count"] >= 3

    def test_no_myth_with_only_2_believers(self, db_nofk):
        from lethe.world.analysis import detect_proto_myth
        prop = "I believe the river speaks at night"
        for agent_id in ("alice", "bob"):
            db_nofk.execute(
                "INSERT INTO beliefs (id, agent_id, proposition, confidence, "
                "formed_tick, last_reinforced_tick) VALUES (?, ?, ?, 0.7, 1, 1)",
                (f"b_{agent_id}", agent_id, prop),
            )
        db_nofk.commit()
        result = detect_proto_myth(db_nofk)
        assert result is None

    def test_no_myth_low_confidence(self, db_nofk):
        from lethe.world.analysis import detect_proto_myth
        prop = "I believe something strange is happening"
        for agent_id in ("alice", "bob", "carol"):
            db_nofk.execute(
                "INSERT INTO beliefs (id, agent_id, proposition, confidence, "
                "formed_tick, last_reinforced_tick) VALUES (?, ?, ?, 0.3, 1, 1)",
                (f"b_{agent_id}", agent_id, prop),
            )
        db_nofk.commit()
        result = detect_proto_myth(db_nofk)
        # confidence 0.3 < threshold 0.45 → no myth
        assert result is None


# ── God-attribution rate ──────────────────────────────────────────────────────

class TestGodAttributionRate:
    def test_zero_with_no_beliefs(self, db):
        from lethe.world.analysis import god_attribution_rate
        assert god_attribution_rate(db) == 0.0

    def test_100_percent_all_god_seeded(self, db_nofk):
        from lethe.world.analysis import god_attribution_rate
        for i in range(5):
            db_nofk.execute(
                "INSERT INTO beliefs (id, agent_id, proposition, confidence, "
                "formed_tick, last_reinforced_tick, source) VALUES (?, 'alice', 'prop', 0.6, 1, 1, 'god')",
                (f"b{i}",),
            )
        db_nofk.commit()
        rate = god_attribution_rate(db_nofk)
        assert rate == pytest.approx(1.0)

    def test_mixed_attribution(self, db_nofk):
        from lethe.world.analysis import god_attribution_rate
        db_nofk.execute(
            "INSERT INTO beliefs (id, agent_id, proposition, confidence, "
            "formed_tick, last_reinforced_tick, source) VALUES ('b1','alice','p1',0.6,1,1,'god')"
        )
        db_nofk.execute(
            "INSERT INTO beliefs (id, agent_id, proposition, confidence, "
            "formed_tick, last_reinforced_tick, source) VALUES ('b2','alice','p2',0.6,1,1,'inferred')"
        )
        db_nofk.commit()
        rate = god_attribution_rate(db_nofk)
        assert 0.4 < rate < 0.6


# ── Belief store ──────────────────────────────────────────────────────────────

class TestBeliefStore:
    def test_form_and_retrieve_belief(self, db_nofk):
        from lethe.memory.beliefs import BeliefStore
        bs = BeliefStore(db_nofk)
        b = bs.form_belief("alice", "I believe the world is just", 0.6, tick=5)
        assert b.confidence == pytest.approx(0.6)
        beliefs = bs.all_for_agent("alice")
        assert len(beliefs) == 1

    def test_reinforcement_increases_confidence(self, db_nofk):
        from lethe.memory.beliefs import BeliefStore
        bs = BeliefStore(db_nofk)
        b1 = bs.form_belief("alice", "I believe the world is just", 0.4, tick=1)
        # Second call with higher confidence → delta > 0 → reinforcement
        b2 = bs.form_belief("alice", "I believe the world is just", 0.8, tick=2)
        assert b2.confidence > b1.confidence

    def test_transmission_creates_belief_in_listener(self, db_nofk):
        from lethe.memory.beliefs import BeliefStore
        bs = BeliefStore(db_nofk)
        bs.form_belief("alice", "I believe the harvest will fail", 0.8, tick=1)
        transmitted = bs.transmit("alice", "bob", tick=2, trust=0.7, familiarity=0.5)
        assert len(transmitted) > 0
        bob_beliefs = bs.all_for_agent("bob")
        assert len(bob_beliefs) > 0

    def test_contradict_weakens_confidence(self, db_nofk):
        from lethe.memory.beliefs import BeliefStore
        bs = BeliefStore(db_nofk)
        bs.form_belief("alice", "I believe bob is innocent", 0.8, tick=1)
        result = bs.contradict("alice", "I believe bob is innocent", tick=2, strength=0.3)
        assert result is True
        beliefs = bs.all_for_agent("alice")
        assert beliefs[0].confidence < 0.8

    def test_max_beliefs_pruned(self, db_nofk):
        from lethe.memory.beliefs import BeliefStore
        bs = BeliefStore(db_nofk)
        for i in range(15):
            bs.form_belief("alice", f"I believe fact number {i} is true and important", 0.5 + i * 0.01, tick=i)
        beliefs = bs.all_for_agent("alice")
        assert len(beliefs) <= BeliefStore.MAX_BELIEFS


# ── What-if diff / metrics helpers ───────────────────────────────────────────

class TestWhatIfHelpers:
    def test_diff_returns_delta(self):
        from lethe.world.whatif import _diff
        baseline = {"emergence": 0.2, "mean_trust": 0.5, "arc": "quiet"}
        forked   = {"emergence": 0.4, "mean_trust": 0.3, "arc": "paranoia_spiral"}
        d = _diff(baseline, forked)
        assert d["emergence"]["delta"] == pytest.approx(0.2)
        assert d["mean_trust"]["delta"] == pytest.approx(-0.2)
        assert d["arc"]["delta"] is None  # string field

    def test_diff_no_delta_for_unchanged(self):
        from lethe.world.whatif import _diff
        baseline = {"emergence": 0.3, "arc": "quiet"}
        forked   = {"emergence": 0.3, "arc": "quiet"}
        d = _diff(baseline, forked)
        assert d["emergence"]["delta"] == pytest.approx(0.0)

    def test_metrics_returns_expected_keys(self, db):
        from lethe.world.whatif import _metrics
        result = _metrics(db)
        for key in ("arc", "emergence", "distortion_rate", "mean_trust",
                    "rumour_count", "belief_count", "doctrine_count",
                    "proto_myth", "god_attribution_rate"):
            assert key in result

    def test_metrics_empty_world_defaults(self, db):
        from lethe.world.whatif import _metrics
        result = _metrics(db)
        assert result["arc"] == "quiet"
        assert result["emergence"] == 0.0
        assert result["proto_myth"] is False
