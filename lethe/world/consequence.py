"""Consequence graph — derives a causal DAG from the world_events log.

Every event in world_events already carries participants and metadata that
implicitly links causes to effects. This module makes those links explicit:

  god intervention → memories planted
  memory → dialogue (agent used it)
  dialogue → rumour hop
  rumour hop → distortion
  distortion → new rumour (spawned from garbled memory)
  distortion → doctrine (if proto-myth crystallises)
  doctrine → generation (passed as hearsay to successor)

The resulting graph is returned as {nodes, edges} suitable for D3 DAG rendering.

Node types:  god | memory | dialogue | rumour | distortion | doctrine | generation | message
Edge types:  caused | influenced | spawned | transmitted

This is a best-effort approximation from the event log metadata — not every
link can be reconstructed, but the high-level causal chains are visible.
"""
from __future__ import annotations

import json
import sqlite3
from collections import defaultdict


_NODE_TYPES = frozenset(
    ["god", "memory", "dialogue", "town_meeting", "rumour", "distortion",
     "doctrine", "generation", "journal", "message_sent", "consolidation"]
)


def build_consequence_graph(
    conn: sqlite3.Connection,
    max_nodes: int = 120,
) -> dict:
    """Return {nodes: [...], edges: [...]} for D3 DAG rendering."""

    rows = conn.execute(
        "SELECT id, tick, event_type, participants, content, metadata "
        "FROM world_events ORDER BY tick ASC LIMIT ?",
        (max_nodes * 3,),
    ).fetchall()

    nodes: dict[str, dict] = {}
    edges: list[dict] = []
    rumour_origin: dict[str, str] = {}   # rumour_id → event node_id that created it
    agent_last_dialogue: dict[str, str] = {}   # agent_id → last dialogue node_id

    def add_node(nid: str, ntype: str, label: str, tick: int, meta: dict | None = None) -> None:
        if nid not in nodes:
            nodes[nid] = {"id": nid, "type": ntype, "label": label[:60], "tick": tick, **(meta or {})}

    def add_edge(src: str, dst: str, etype: str) -> None:
        if src and dst and src != dst and src in nodes and dst in nodes:
            edges.append({"source": src, "target": dst, "type": etype})

    for row in rows:
        eid = str(row["id"])
        etype = row["event_type"] or ""
        tick = int(row["tick"] or 0)
        content = (row["content"] or "")[:60]
        try:
            meta = json.loads(row["metadata"] or "{}")
        except Exception:
            meta = {}
        try:
            participants = json.loads(row["participants"] or "[]")
        except Exception:
            participants = []

        # ── God events ──────────────────────────────────────────────────
        if etype == "god":
            gtype = meta.get("type", "god")
            add_node(eid, "god", f"[GOD] {gtype}", tick)
            # Whisper creates a memory for the target agent — link forward
            if gtype == "whisper" and participants:
                agent_last_dialogue[participants[0]] = eid  # god event seeds dialogue context

        # ── Dialogue ────────────────────────────────────────────────────
        elif etype in ("dialogue", "town_meeting"):
            add_node(eid, "dialogue", content, tick)
            for pid in participants:
                prev = agent_last_dialogue.get(pid)
                if prev:
                    add_edge(prev, eid, "influenced")
                agent_last_dialogue[pid] = eid

        # ── Rumour events ────────────────────────────────────────────────
        elif etype == "rumor":
            rid = meta.get("rumor_id", eid)
            add_node(eid, "rumour", content, tick)
            source_type = meta.get("source", "")
            if source_type == "distortion":
                # Rumour spawned from distorted memory — link to most recent distortion
                for pid in participants:
                    prev = agent_last_dialogue.get(pid)
                    if prev:
                        add_edge(prev, eid, "spawned")
            else:
                # God planted rumour
                for pid in participants:
                    prev = agent_last_dialogue.get(pid)
                    if prev:
                        add_edge(prev, eid, "caused")
            rumour_origin[rid] = eid
            for pid in participants:
                agent_last_dialogue[pid] = eid

        # ── Distortion ────────────────────────────────────────────────────
        elif etype == "distortion":
            add_node(eid, "distortion", content, tick, {"stage": meta.get("stage", "")})
            for pid in participants:
                prev = agent_last_dialogue.get(pid)
                if prev:
                    add_edge(prev, eid, "caused")
                agent_last_dialogue[pid] = eid

        # ── Consolidation / journal ────────────────────────────────────────
        elif etype in ("consolidation", "journal"):
            add_node(eid, etype, content, tick)
            for pid in participants:
                prev = agent_last_dialogue.get(pid)
                if prev:
                    add_edge(prev, eid, "influenced")
                agent_last_dialogue[pid] = eid

        # ── Doctrine formation ─────────────────────────────────────────────
        elif etype == "doctrine":
            add_node(eid, "doctrine", meta.get("name", content), tick,
                     {"is_god_attributed": meta.get("is_god_attributed", False)})
            for pid in participants:
                prev = agent_last_dialogue.get(pid)
                if prev:
                    add_edge(prev, eid, "caused")

        # ── Generational transmission ──────────────────────────────────────
        elif etype == "generation":
            add_node(eid, "generation", content, tick,
                     {"elder": meta.get("elder", ""), "successor": meta.get("successor", "")})
            elder = meta.get("elder")
            if elder:
                prev = agent_last_dialogue.get(elder)
                if prev:
                    add_edge(prev, eid, "transmitted")

        # ── Messages ──────────────────────────────────────────────────────
        elif etype == "message_sent":
            add_node(eid, "message", content, tick)
            sender = meta.get("sender") or (participants[0] if participants else None)
            if sender:
                prev = agent_last_dialogue.get(sender)
                if prev:
                    add_edge(prev, eid, "influenced")
                agent_last_dialogue[sender] = eid

    # Trim to max_nodes (keep the most recent)
    sorted_nodes = sorted(nodes.values(), key=lambda n: n["tick"], reverse=True)[:max_nodes]
    kept_ids = {n["id"] for n in sorted_nodes}
    trimmed_edges = [e for e in edges if e["source"] in kept_ids and e["target"] in kept_ids]

    return {"nodes": sorted_nodes, "edges": trimmed_edges}
