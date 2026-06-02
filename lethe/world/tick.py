"""Tick engine — drives one simulation step."""
from __future__ import annotations

import itertools
import json
import random
import sqlite3
import uuid
from dataclasses import dataclass, field

from ..agents.models import Agent
from ..config import settings
from ..llm.embeddings import MockEmbedder
from ..llm.router import LLMRouter
from ..memory.beliefs import BeliefStore
from ..memory.consolidation import CONSOLIDATION_INTERVAL as _CI, maybe_consolidate
from ..memory.distortion import apply_distortion
from ..memory.models import Memory
from ..memory.store import MemoryStore
from ..social.graph import SocialGraph
from ..social.rumor import RumorTracker
from .clock import SimClock
from .locations import LOCATIONS, move_agents, set_intended_location, shared_locations
from .mood import (
    apply_event, compute_base_valence, contagion as mood_contagion,
    decay_mood, maybe_drift_neuroticism,
)
from .analysis import detect_proto_myth
from .coping import (
    JOURNAL_CHANCE_MULT, RUMOUR_SPREAD_MULT, VISIT_CHANCE_MULT,
    CONTAGION_SENT_MULT, derive_coping_style, maybe_shift_coping,
)
from .generation import check_retirements
from .messages import deliver_pending_messages, maybe_send_message
from .religion import maybe_crystallise_doctrine
from .snapshots import SNAPSHOT_INTERVAL, write_snapshot

# Youth phase: higher is_core threshold for the first N ticks of an agent's life
YOUTH_TICKS = 20


@dataclass
class TickResult:
    tick: int
    events: list[dict] = field(default_factory=list)
    distortions: list[dict] = field(default_factory=list)
    consolidations: list[str] = field(default_factory=list)   # agent IDs that consolidated


class TickEngine:
    """Drives one world tick: agents act, talk, memories stored, decay & distortion applied."""

    def __init__(
        self,
        conn: sqlite3.Connection,
        router: LLMRouter,
        embedder=None,
    ) -> None:
        self._conn = conn
        self._router = router
        self._embedder = embedder or MockEmbedder()
        self._clock = SimClock(conn)
        self._memory = MemoryStore(conn)
        self._social = SocialGraph(conn)
        self._rumors = RumorTracker(conn)

    def _save_mood(self, agent: Agent) -> None:
        """Persist mood + resilience + coping_style to the DB."""
        self._conn.execute(
            "UPDATE agents SET valence=?, arousal=?, base_valence=?, "
            "resilience=?, coping_style=? WHERE id=?",
            (agent.valence, agent.arousal, agent.base_valence,
             agent.resilience, agent.coping_style, agent.id),
        )

    def _pick_pair(self, agent_ids: list[str]) -> tuple[str, str]:
        """From co-located agents, pick the pair that met longest ago (or never).
        Breaks repetitive same-pair dialogue when 3+ agents share a location.
        """
        if len(agent_ids) == 2:
            return agent_ids[0], agent_ids[1]
        pairs = list(itertools.combinations(agent_ids, 2))
        # Score each pair: lower last_interaction_tick = higher priority
        def _age(pair: tuple) -> int:
            rel = self._social.get(pair[0], pair[1])
            return rel.last_interaction_tick if rel.last_interaction_tick is not None else -1
        pairs.sort(key=_age)
        # Pick from the 3 oldest pairs with some randomness to avoid lock-in
        candidates = pairs[:max(1, len(pairs) // 2)]
        return random.choice(candidates)

    def _load_agents(self) -> list[Agent]:
        rows = self._conn.execute("SELECT * FROM agents").fetchall()
        return [Agent.from_db_row(r) for r in rows]

    def _log_event(
        self,
        tick: int,
        event_type: str,
        participants: list[str],
        content: str,
        metadata: dict | None = None,
    ) -> None:
        self._conn.execute(
            "INSERT INTO world_events (id, tick, event_type, participants, content, metadata) "
            "VALUES (?,?,?,?,?,?)",
            (
                str(uuid.uuid4()),
                tick,
                event_type,
                json.dumps(participants),
                content,
                json.dumps(metadata or {}),
            ),
        )
        self._conn.commit()

    async def _do_dialogue(
        self,
        speaker: Agent,
        listener: Agent,
        tick: int,
        rumor_seed: str | None = None,
        location: str | None = None,
    ) -> str:
        """Generate one dialogue turn; optionally inject rumor and location context."""
        query_text = f"talking to {listener.name}"
        query_emb = self._embedder.embed_one(query_text)
        speaker_memories = self._memory.retrieve(
            speaker.id, tick, query_embedding=query_emb, top_k=5,
            agent_valence=speaker.valence,
        )
        mem_text = "\n".join(f"- {m.content}" for m in speaker_memories) if speaker_memories else ""

        loc_ctx = f"\nYou are currently at: {location}." if location else ""
        rumor_ctx = f"\nYou have heard: {rumor_seed}" if rumor_seed else ""
        utterance = await self._router.system_complete(
            system=speaker.system_prompt(mem_text) + loc_ctx + rumor_ctx,
            user=f"You are talking to {listener.name}. What do you say?",
            max_tokens=1024,
        )

        # Importance: slightly elevated if this includes a rumor being passed on
        base_importance = 5.0 if rumor_seed else 4.0

        self._memory.add(Memory(
            agent_id=speaker.id,
            content=f"I said to {listener.name}: \"{utterance}\"",
            embedding=self._embedder.embed_one(utterance),
            created_tick=tick,
            last_accessed_tick=tick,
            importance=base_importance,
            source="witnessed",
            participants=[listener.id],
        ), agent_birth_tick=speaker.birth_tick, current_tick=tick)
        self._memory.add(Memory(
            agent_id=listener.id,
            content=f"{speaker.name} said to me: \"{utterance}\"",
            embedding=self._embedder.embed_one(utterance),
            created_tick=tick,
            last_accessed_tick=tick,
            importance=base_importance,
            source=f"told_by:{speaker.id}",
            participants=[speaker.id],
            provenance_chain=[speaker.id],
        ), agent_birth_tick=listener.birth_tick, current_tick=tick)

        self._social.record_interaction(speaker.id, listener.id, tick, trust_delta=0.01)

        # Mood: perturb based on trust level, buffered by resilience
        rel = self._social.get(speaker.id, listener.id)
        event_key = (
            "dialogue_trusted"    if rel.trust >= 0.6
            else "dialogue_distrusted" if rel.trust < 0.35
            else "dialogue_neutral"
        )
        speaker.valence, speaker.arousal = apply_event(
            speaker.valence, speaker.arousal, event_key,
            resilience=speaker.resilience,
        )
        # Rumour hearing spikes negative mood (buffered by listener resilience)
        if rumor_seed:
            listener.valence, listener.arousal = apply_event(
                listener.valence, listener.arousal, "heard_rumour",
                resilience=listener.resilience,
            )
        # Emotional contagion: scaled by speaker's coping style
        contagion_mult = CONTAGION_SENT_MULT.get(speaker.coping_style, 1.0)
        listener.valence, listener.arousal = mood_contagion(
            listener.valence, listener.arousal,
            speaker.valence, speaker.arousal,
            familiarity=rel.familiarity * contagion_mult,
        )
        self._save_mood(speaker)
        self._save_mood(listener)

        # Belief transmission — speaker's high-confidence beliefs may influence listener
        # Probability gated by familiarity so strangers don't instantly adopt beliefs
        if random.random() < 0.3 + rel.familiarity * 0.4:
            p = listener.personality.to_dict()
            BeliefStore(self._conn).transmit(
                from_agent_id=speaker.id,
                to_agent_id=listener.id,
                tick=tick,
                openness=p.get("openness", 0.5),
                familiarity=rel.familiarity,
                trust=rel.trust,
            )

        return utterance

    async def _run_town_meeting(
        self,
        meeting_agents: list[Agent],
        location: str,
        tick: int,
    ) -> list[dict]:
        """Structured multi-speaker exchange when 3+ agents co-locate around high-stakes info.

        Each agent speaks once in turn; all others hear every utterance and form memories
        from it.  Returns events list (same shape as normal dialogue events).  Budget-aware:
        degrades to normal dialogue if the LLM call count would exceed a simple ceiling.
        """
        events: list[dict] = []
        loc_desc = LOCATIONS.get(location, location)

        transcript: list[tuple[str, str]] = []  # (speaker_name, utterance)

        for speaker in meeting_agents:
            listeners = [a for a in meeting_agents if a.id != speaker.id]
            query_emb = self._embedder.embed_one("important news conflict village")
            speaker_memories = self._memory.retrieve(
                speaker.id, tick, query_embedding=query_emb, top_k=4
            )
            mem_text = "\n".join(f"- {m.content}" for m in speaker_memories)

            prior = "\n".join(f"  {n}: \"{u}\"" for n, u in transcript[-3:]) if transcript else ""
            prior_ctx = f"\n\nWhat has been said so far:\n{prior}" if prior else ""

            try:
                utterance = await self._router.system_complete(
                    system=(
                        speaker.system_prompt(mem_text)
                        + f"\nYou are at {loc_desc}, attending a village gathering."
                    ),
                    user=(
                        f"You are speaking at a gathering with {', '.join(a.name for a in listeners)}."
                        f"{prior_ctx}\nWhat do you say to the group? (2–3 sentences)"
                    ),
                    max_tokens=1024,
                )
            except Exception:
                continue

            transcript.append((speaker.name, utterance))
            events.append({
                "tick": tick, "type": "town_meeting",
                "speaker": speaker.name,
                "listeners": [a.name for a in listeners],
                "location": location, "content": utterance,
            })

            # Speaker forms a "said" memory; each listener forms a "heard" memory
            self._memory.add(Memory(
                agent_id=speaker.id,
                content=f"[Town meeting at {loc_desc}] I said: \"{utterance}\"",
                embedding=self._embedder.embed_one(utterance),
                created_tick=tick, last_accessed_tick=tick,
                importance=6.5, source="witnessed",
                participants=[a.id for a in listeners],
            ))
            for listener in listeners:
                self._memory.add(Memory(
                    agent_id=listener.id,
                    content=f"[Town meeting at {loc_desc}] {speaker.name} said: \"{utterance}\"",
                    embedding=self._embedder.embed_one(utterance),
                    created_tick=tick, last_accessed_tick=tick,
                    importance=6.0, source=f"told_by:{speaker.id}",
                    participants=[speaker.id] + [a.id for a in listeners if a.id != listener.id],
                    provenance_chain=[speaker.id],
                ))
                self._social.record_interaction(speaker.id, listener.id, tick, trust_delta=0.005)

        if transcript:
            full_transcript = "\n".join(f"{n}: \"{u}\"" for n, u in transcript)
            self._log_event(
                tick=tick, event_type="town_meeting",
                participants=[a.id for a in meeting_agents],
                content=f"Town meeting at {loc_desc}:\n{full_transcript}",
                metadata={
                    "location": location,
                    "participants": [a.id for a in meeting_agents],
                    "turn_count": len(transcript),
                },
            )

        return events

    async def _maybe_set_visit_intent(self, agent: Agent, all_agents: list[Agent], tick: int) -> None:
        """Occasionally let an agent decide to travel toward a specific person.

        Fires with probability `directed_visit_chance`. The LLM picks who the
        agent most wants to see right now (based on recent memories), and we
        set their `intended_location` to that agent's home.  The movement
        system then biases movement toward it over the next few ticks.
        """
        effective_visit_chance = settings.directed_visit_chance * VISIT_CHANCE_MULT.get(agent.coping_style, 1.0)
        if random.random() >= effective_visit_chance:
            return
        # Check if agent already has an intent set
        row = self._conn.execute(
            "SELECT intended_location FROM agents WHERE id=?", (agent.id,)
        ).fetchone()
        if row and row["intended_location"]:
            return  # don't override an existing intent

        query_emb = self._embedder.embed_one("who do I want to see")
        memories = self._memory.retrieve(agent.id, tick, query_embedding=query_emb, top_k=4)
        if not memories:
            return

        mem_text = "\n".join(f"- {m.content}" for m in memories)
        other_agents = [a for a in all_agents if a.id != agent.id]
        if not other_agents:
            return

        names_list = ", ".join(a.name for a in other_agents)
        prompt = (
            f"You are {agent.name}. {agent.backstory}\n\n"
            f"Recent memories:\n{mem_text}\n\n"
            f"Other villagers: {names_list}\n\n"
            "Who do you most want to find and talk to right now? "
            "Reply with ONLY their name, nothing else. "
            "If no one in particular, reply NONE."
        )
        try:
            name = (await self._router.system_complete(
                "Reply with only one name from the list given, or NONE.",
                prompt, max_tokens=16,
            )).strip().rstrip(".")
        except Exception:
            return

        target = next((a for a in other_agents if a.name.lower() == name.lower()), None)
        if not target:
            return

        # Set intent to the target's current location (their "home area")
        home = self._conn.execute(
            "SELECT current_location FROM agents WHERE id=?", (target.id,)
        ).fetchone()
        if not home or not home["current_location"]:
            return
        dest = home["current_location"]
        try:
            set_intended_location(self._conn, agent.id, dest)
        except ValueError:
            return

        self._log_event(
            tick=tick,
            event_type="movement_intent",
            participants=[agent.id, target.id],
            content=f"{agent.name} decides to seek out {target.name} at the {dest.replace('_', ' ')}.",
            metadata={"agent": agent.id, "target": target.id, "destination": dest},
        )

    async def _run_distortion_pass(self, agents: list[Agent], tick: int) -> list[dict]:
        """Apply LLM distortion to any memories that crossed a fidelity threshold."""
        distortion_log: list[dict] = []
        for agent in agents:
            memories = self._memory.all_for_agent(agent.id)
            known_others = [
                a.name for a in agents if a.id != agent.id
            ]
            for mem in memories:
                stage = mem.distortion_stage()
                if stage != "none" and stage != mem.distortion_level:
                    all_mems = memories  # pass for conflation candidates
                    distorted = await apply_distortion(
                        mem,
                        self._router,
                        all_agent_memories=all_mems,
                        agent_name=agent.name,
                        known_people=known_others,
                        conn=self._conn,
                        tick=tick,
                    )
                    self._memory.update(distorted)
                    distortion_log.append({
                        "agent": agent.name,
                        "memory_id": mem.id,
                        "stage": stage,
                        "original_snippet": mem.content[:60],
                    })
                    # Distortion spikes negative mood slightly
                    agent.valence, agent.arousal = apply_event(
                        agent.valence, agent.arousal, "distortion"
                    )
                    # Core memories distorting are especially distressing
                    if mem.is_core:
                        agent.valence, agent.arousal = apply_event(
                            agent.valence, agent.arousal, "trauma",
                            intensity=0.3,
                        )
                        # Sustained trauma can permanently raise neuroticism
                        p = agent.personality.to_dict()
                        new_n = maybe_drift_neuroticism(
                            agent.valence, p.get("neuroticism", 0.5),
                            mem.importance, resilience=agent.resilience,
                        )
                        if new_n != p.get("neuroticism", 0.5):
                            p["neuroticism"] = new_n
                            self._conn.execute(
                                "UPDATE agents SET personality=? WHERE id=?",
                                (__import__("json").dumps(p), agent.id),
                            )
                    self._save_mood(agent)
                    self._log_event(
                        tick=tick,
                        event_type="distortion",
                        participants=[agent.id],
                        content=f"{agent.name}'s memory distorted ({stage}): {distorted.content[:80]}…",
                        metadata={"memory_id": mem.id, "stage": stage},
                    )
                    # Badly garbled memories can become rumours — bad memory
                    # breeds gossip. New lineages emerge on their own this way.
                    self._maybe_spawn_rumor(agent, stage, distorted.content, tick)
        return distortion_log

    def _maybe_spawn_rumor(self, agent: Agent, stage: str, content: str, tick: int) -> None:
        """A misattributed/conflated memory may seed a fresh rumour from its garbled text."""
        if stage not in ("misattribute", "conflate"):
            return
        # Displacement coping style amplifies rumour-spreading
        effective_chance = settings.distortion_rumor_chance * RUMOUR_SPREAD_MULT.get(agent.coping_style, 1.0)
        if random.random() >= effective_chance:
            return
        existing = self._rumors.all()
        if len(existing) >= settings.max_active_rumors:
            return
        # Light dedupe: don't seed a near-identical rumour
        prefix = content[:40]
        if any(r.original_content.startswith(prefix) for r in existing):
            return
        rumor = self._rumors.plant(origin_agent=agent.id, tick=tick, content=content[:200])
        self._log_event(
            tick=tick,
            event_type="rumor",
            participants=[agent.id],
            content=f"A garbled memory of {agent.name}'s took on a life of its own: {content[:80]}…",
            metadata={"agent": agent.id, "rumor_id": rumor.id, "source": "distortion", "stage": stage},
        )

    async def tick(self) -> TickResult:
        """Advance the world by one tick."""
        new_tick = self._clock.advance()
        agents = self._load_agents()
        agent_map = {a.id: a for a in agents}
        result = TickResult(tick=new_tick)

        # Mood decay, coping init, and resilience update each tick.
        for agent in agents:
            p = agent.personality.to_dict()
            # One-time initialisation for agents that lack these fields (or fresh birth)
            if agent.base_valence == 0.0:
                agent.base_valence = compute_base_valence(p)
            if agent.coping_style == "none":
                agent.coping_style = derive_coping_style(p)

            # Mood decay toward baseline
            agent.valence, agent.arousal = decay_mood(
                agent.valence, agent.arousal,
                agent.base_valence,
                neuroticism=p.get("neuroticism", 0.5),
            )

            # Coping style may shift after sustained distress or recovery
            agent.coping_style = maybe_shift_coping(
                agent.coping_style, agent.valence, agent.resilience
            )
            self._save_mood(agent)
        self._conn.commit()

        # Directed visits: agents may decide to seek out a specific person.
        # This sets intended_location which biases movement_weights.
        for agent in agents:
            await self._maybe_set_visit_intent(agent, agents, new_tick)

        # Move agents before dialogue
        moves = move_agents(self._conn)
        for aid, loc in moves.items():
            a = agent_map.get(aid)
            if a:
                a.current_location = loc
                self._log_event(new_tick, "movement", [aid],
                                f"{a.name} moved to {loc} ({LOCATIONS.get(loc, loc)})",
                                {"agent": aid, "location": loc})

        # Async messages: deliver pending + maybe send new ones
        delivered = deliver_pending_messages(self._conn, new_tick, self._embedder)
        for msg in delivered:
            self._log_event(
                new_tick, "message_delivered",
                [msg["sender_id"], msg["recipient_id"]],
                f"Message from {msg.get('sender_id','?')} to {msg.get('recipient_id','?')} delivered",
                {"sender": msg.get("sender_id"), "recipient": msg.get("recipient_id"),
                 "fidelity": msg.get("fidelity_at_deliver", 1.0)},
            )
        for agent in agents:
            sent = await maybe_send_message(
                agent, agents, new_tick, self._conn, self._router, self._embedder,
                coping_style=agent.coping_style,
            )
            if sent:
                self._log_event(
                    new_tick, "message_sent",
                    [sent["sender_id"], sent["recipient_id"]],
                    f"{sent['sender']} sent a message to {sent['recipient']}: \"{sent['content'][:60]}…\"",
                    {"sender": sent["sender_id"], "recipient": sent["recipient_id"]},
                )
                result.events.append({
                    "tick": new_tick, "type": "message_sent",
                    "sender": sent["sender"], "recipient": sent["recipient"],
                    "content": sent["content"],
                })

        # Dialogue: one exchange per co-located pair (pick one per location)
        coloc = shared_locations(self._conn)
        if not coloc and len(agents) >= 2:
            # Fallback: random pair if no co-location (e.g. every agent alone)
            pair_ids = random.sample([a.id for a in agents], 2)
            coloc = {"town_square": pair_ids}

        for location, agent_ids in coloc.items():
            if len(agent_ids) < 2:
                continue

            # Town meeting: 3+ agents + high-importance memory + chance
            if (
                len(agent_ids) >= 3
                and random.random() < settings.town_meeting_chance
            ):
                meeting_agents = [agent_map[aid] for aid in agent_ids if aid in agent_map]
                # Check if any has a high-importance memory
                has_hot_memory = False
                for ma in meeting_agents:
                    top = self._memory.retrieve(
                        ma.id, new_tick,
                        query_embedding=self._embedder.embed_one("important urgent news"),
                        top_k=1,
                    )
                    if top and top[0].importance >= settings.town_meeting_min_importance:
                        has_hot_memory = True
                        break
                if has_hot_memory:
                    meeting_events = await self._run_town_meeting(meeting_agents, location, new_tick)
                    result.events.extend(meeting_events)
                    continue  # skip normal pairwise dialogue for this location this tick

            # Normal pairwise dialogue
            a_id, b_id = self._pick_pair(agent_ids)
            a, b = agent_map[a_id], agent_map[b_id]
            loc_desc = LOCATIONS.get(location, location)

            rumor_content = self._rumors.next_spread_content(a.id, new_tick)

            utterance = await self._do_dialogue(a, b, new_tick, rumor_seed=rumor_content,
                                                location=loc_desc)
            result.events.append({
                "tick": new_tick,
                "type": "dialogue",
                "speaker": a.name,
                "listener": b.name,
                "location": location,
                "content": utterance,
            })
            self._log_event(new_tick, "dialogue", [a.id, b.id], utterance,
                            {"speaker": a.id, "listener": b.id, "location": location})

            if rumor_content:
                self._rumors.record_hop(rumor_content, from_agent=a.id, to_agent=b.id,
                                        tick=new_tick, mutation=utterance[:300])

            response = await self._do_dialogue(b, a, new_tick, location=loc_desc)
            result.events.append({
                "tick": new_tick,
                "type": "dialogue",
                "speaker": b.name,
                "listener": a.name,
                "location": location,
                "content": response,
            })
            self._log_event(new_tick, "dialogue", [b.id, a.id], response,
                            {"speaker": b.id, "listener": a.id, "location": location})

        # Decay
        self._memory.apply_decay(new_tick)

        # Distortion pass — rewrites memories that crossed a fidelity threshold
        result.distortions = await self._run_distortion_pass(agents, new_tick)

        # Consolidation — agents "sleep" every N ticks (also extracts beliefs)
        for agent in agents:
            reflection = await maybe_consolidate(
                agent.id, agent.name, new_tick, self._memory, self._router,
                conn=self._conn,
            )
            if reflection:
                result.consolidations.append(agent.id)
                self._log_event(new_tick, "consolidation", [agent.id],
                                reflection.content, {"agent": agent.id})

        # Journal entries — coping style modulates chance
        for agent in agents:
            journal_chance = 0.20 * JOURNAL_CHANCE_MULT.get(agent.coping_style, 1.0)
            if random.random() < journal_chance:
                journal = await self._write_journal(agent, new_tick)
                if journal:
                    result.events.append({
                        "tick": new_tick,
                        "type": "journal",
                        "agent": agent.name,
                        "content": journal,
                    })
                    self._log_event(new_tick, "journal", [agent.id], journal,
                                    {"agent": agent.id})

        # Snapshot every SNAPSHOT_INTERVAL ticks for the replay scrubber
        if new_tick % SNAPSHOT_INTERVAL == 0:
            try:
                write_snapshot(self._conn, new_tick)
            except Exception:
                pass  # never let snapshot failure break a tick

        # Agent aging / generational turnover — check every consolidation cycle
        if new_tick % _CI == 0:
            try:
                retirements = check_retirements(self._conn, new_tick)
                for elder_id, successor_id in retirements:
                    elder_name = next((a.name for a in agents if a.id == elder_id), elder_id)
                    self._log_event(
                        tick=new_tick,
                        event_type="generation",
                        participants=[elder_id, successor_id],
                        content=(
                            f"{elder_name} has lived a full life and fades from the village. "
                            f"A newcomer arrives, carrying echoes of the old stories."
                        ),
                        metadata={"elder": elder_id, "successor": successor_id},
                    )
            except Exception as exc:
                import logging as _log
                _log.getLogger(__name__).debug("Generation check failed: %s", exc)

        # Doctrine crystallisation — check every consolidation cycle for proto-myths
        if new_tick % _CI == 0:
            try:
                proto = detect_proto_myth(self._conn)
                if proto:
                    doctrine = await maybe_crystallise_doctrine(
                        self._conn, proto, self._router, new_tick
                    )
                    if doctrine:
                        self._log_event(
                            tick=new_tick,
                            event_type="doctrine",
                            participants=doctrine.get("believers", []),
                            content=(
                                f"[Doctrine formed] \"{doctrine['name']}\": "
                                f"{doctrine['proposition'][:100]}"
                            ),
                            metadata={
                                "doctrine_id": doctrine["id"],
                                "name": doctrine["name"],
                                "is_god_attributed": doctrine["is_god_attributed"],
                            },
                        )
            except Exception as exc:
                import logging as _log
                _log.getLogger(__name__).debug("Doctrine check failed: %s", exc)

        return result

    async def _write_journal(self, agent: Agent, tick: int) -> str | None:
        """Agent writes a private journal entry reflecting on recent events."""
        query_emb = self._embedder.embed_one("recent events feelings thoughts")
        recent = self._memory.retrieve(agent.id, tick, query_embedding=query_emb, top_k=4)
        if not recent:
            return None
        mem_text = "\n".join(f"- {m.content}" for m in recent)
        try:
            entry = await self._router.system_complete(
                system=(
                    f"You are {agent.name}. {agent.backstory}\n\n"
                    f"Recent memories:\n{mem_text}\n\n"
                    "Write a short, private journal entry (2–4 sentences) in first person "
                    "reflecting on how you feel right now. Be honest — this is private."
                ),
                user="Write your journal entry.",
                max_tokens=1024,
            )
        except Exception:
            return None
        self._memory.add(Memory(
            agent_id=agent.id,
            content=f"[Journal] {entry}",
            embedding=self._embedder.embed_one(entry),
            created_tick=tick,
            last_accessed_tick=tick,
            importance=5.0,
            fidelity=1.0,
            source="journal",
            participants=[],
        ))
        return entry
