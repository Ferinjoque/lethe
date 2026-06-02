"""
Lethe autonomous monitor — runs until proto_myth forms or tick 100,
then captures data, updates SUMMARY.md, restores .env, and commits.

Run: .venv/Scripts/python.exe scripts/autonomous_monitor.py
"""
import sys, time, urllib.request, json, subprocess
from collections import defaultdict
from pathlib import Path

BASE = "http://localhost:8090"
REPO = Path(__file__).parent.parent


def get(path):
    try:
        with urllib.request.urlopen(f"{BASE}{path}", timeout=10) as r:
            return json.load(r)
    except Exception as e:
        print(f"  [get {path}]: {e}", flush=True)
        return {}


def log(msg):
    ts = time.strftime("%H:%M:%S")
    print(f"[{ts}] {msg}", flush=True)


def capture_world_state():
    h = get("/health")
    arc = get("/world/arc")
    docs = get("/world/doctrines")

    beliefs_by_agent = {}
    for agent in ["alice", "bob", "carol", "dmitri", "mira"]:
        beliefs_by_agent[agent] = get(f"/agents/{agent}/beliefs")

    groups = defaultdict(list)
    for agent, bs in beliefs_by_agent.items():
        for b in bs:
            if b.get("confidence", 0) >= 0.45:
                key = b["proposition"][:60].lower()
                groups[key].append({
                    "agent": agent,
                    "conf": b["confidence"],
                    "prop": b["proposition"],
                    "source": b.get("source", ""),
                })
    shared = {k: v for k, v in groups.items() if len(v) >= 3}

    providers = h.get("providers") or [{}]
    openai_p = next((p for p in providers if p.get("name") == "openai"), providers[0] if providers else {})

    return {
        "tick": h.get("tick", 0),
        "cost_usd": openai_p.get("cost_usd", 0),
        "requests": openai_p.get("requests_today", 0),
        "tokens": openai_p.get("tokens_today", 0),
        "arc": arc.get("arc", "?"),
        "god_attr": arc.get("god_attribution_rate", 0),
        "emergence": arc.get("emergence", {}).get("score", 0),
        "proto_myth": arc.get("proto_myth"),
        "doctrines": docs,
        "shared_beliefs": shared,
        "beliefs_by_agent": beliefs_by_agent,
    }


def restore_env():
    env_path = REPO / ".env"
    content = env_path.read_text()
    content = content.replace("LETHE_FIDELITY_BASE_DECAY_RATE=0.015\n", "")
    content = content.replace("LETHE_OPENAI_MAX_DAILY_COST_USD=10.0\n", "LETHE_OPENAI_MAX_DAILY_COST_USD=1.0\n")
    content = content.replace("LETHE_TOWN_MEETING_CHANCE=0.30\n", "")
    content = content.replace("LETHE_TOWN_MEETING_MIN_IMPORTANCE=5.0\n", "")
    content = content.replace("# Phase 4 showcase settings — restore after phase 4\n", "")
    env_path.write_text(content)
    log("Restored .env to safe defaults")


def update_summary(state):
    summary_path = REPO / "findings" / "SUMMARY.md"
    content = summary_path.read_text()

    if "**Phase 4 complete.**" in content:
        log("SUMMARY.md already updated — skipping")
        return

    pm = state.get("proto_myth")
    docs = state.get("doctrines", [])
    tick = state.get("tick")
    cost = round(state.get("cost_usd", 0), 4)
    god_attr = round(state.get("god_attr", 0), 3)
    shared = state.get("shared_beliefs", {})

    if pm:
        proto_section = (
            f"**Proto-myth formed at tick {tick}:**\n"
            f"- Proposition: {pm.get('proposition', '')}\n"
            f"- Believers: {pm.get('believers', [])}\n"
            f"- Avg confidence: {round(pm.get('avg_confidence', 0), 3)}\n"
            f"- God attributed: {pm.get('is_god_attribution', False)}\n"
        )
    else:
        proto_section = f"**Proto-myth: did not form by tick {tick}** (god_attribution_rate={god_attr})\n"

    doctrine_lines = []
    for d in docs:
        doctrine_lines.append(
            f"**[{d['name']}]** god={d.get('is_god_attributed', False)} "
            f"believers={d.get('believers', [])} ritual_count={d.get('ritual_count', 0)}\n"
            f"  {d['proposition']}"
        )
    doctrine_section = "\n".join(doctrine_lines) if doctrine_lines else "No doctrines formed."

    if shared:
        shared_lines = []
        for key, entries in shared.items():
            agents = [e["agent"] for e in entries]
            prop = entries[0]["prop"][:100]
            shared_lines.append(f"- [{len(agents)} agents: {agents}]: {prop}")
        shared_section = "**Shared high-confidence beliefs (>=3 agents, conf>=0.45):**\n" + "\n".join(shared_lines)
    else:
        shared_section = "No shared high-confidence beliefs reached the 3-agent threshold."

    final_entry = (
        f"\n### Phase 4 final state (tick {tick})\n\n"
        f"**API usage:** {state.get('requests', 0):,} requests | "
        f"{state.get('tokens', 0):,} tokens | ${cost}\n\n"
        f"{proto_section}\n"
        f"**Doctrines:**\n{doctrine_section}\n\n"
        f"{shared_section}\n\n"
        f"**Final god_attribution_rate:** {god_attr} | "
        f"**arc:** {state.get('arc')} | "
        f"**emergence:** {round(state.get('emergence', 0), 4)}\n\n"
        f"**Phase 4 complete.**\n"
    )

    insert_at = content.find("---\n\n## Headline result")
    if insert_at > 0:
        content = (
            content[:insert_at]
            + final_entry
            + "---\n\n## Headline result"
            + content[insert_at + len("---\n\n## Headline result"):]
        )
    else:
        content += final_entry
    summary_path.write_text(content)
    log(f"Updated SUMMARY.md with Phase 4 final state at tick {tick}")


def do_commit(state):
    tick = state.get("tick")
    pm = state.get("proto_myth")
    docs = state.get("doctrines", [])
    cost = round(state.get("cost_usd", 0), 4)

    if pm:
        headline = f"proto_myth formed: {pm.get('proposition', '')[:55]}"
    elif docs:
        headline = f"doctrine formed without proto_myth: {docs[0]['name']}"
    else:
        headline = f"no proto_myth by tick {tick} — run concluded"

    msg = (
        f"research: Phase 4 complete — real-LLM run at tick {tick}\n\n"
        f"{headline}\n\n"
        f"god_attribution_rate: {round(state.get('god_attr', 0), 3)} | cost: ${cost}\n"
        f"arc: {state.get('arc')} | emergence: {round(state.get('emergence', 0), 4)}\n"
        f"doctrines: {len(docs)}\n\n"
        f"SUMMARY.md updated with final Phase 4 results.\n"
        f".env restored to safe defaults.\n"
    )

    subprocess.run(
        ["git", "-C", str(REPO), "add", "findings/SUMMARY.md", ".env",
         "scripts/autonomous_monitor.py"],
        capture_output=True, text=True
    )
    r = subprocess.run(
        ["git", "-C", str(REPO), "commit", "-m", msg],
        capture_output=True, text=True
    )
    if r.returncode == 0:
        log("Git commit: " + r.stdout.strip().splitlines()[0])
    else:
        log(f"Git commit: {r.stdout.strip()} {r.stderr.strip()}")


def main():
    log("=== Lethe autonomous monitor started ===")
    log("Polling every 2 min. Terminates on proto_myth or tick >= 100.")
    last_log_tick = 0
    done = False

    while not done:
        try:
            state = capture_world_state()
            tick = state.get("tick", 0)
            pm = state.get("proto_myth")
            god_attr = round(state.get("god_attr", 0), 3)
            arc = state.get("arc", "?")
            docs = state.get("doctrines", [])

            if tick >= last_log_tick + 5 or pm or (docs and tick > last_log_tick):
                log(
                    f"tick={tick} | god_attr={god_attr} | arc={arc} | "
                    f"proto_myth={'YES' if pm else 'none'} | "
                    f"doctrines={len(docs)}"
                )
                last_log_tick = tick

            if pm:
                log(f"!!! PROTO_MYTH at tick {tick}: {pm.get('proposition','')[:80]}")
                log(f"    believers: {pm.get('believers', [])}")
                update_summary(state)
                restore_env()
                do_commit(state)
                done = True

            elif tick >= 100:
                log(f"Tick {tick} reached without proto_myth. Final capture.")
                update_summary(state)
                restore_env()
                do_commit(state)
                done = True

        except Exception as e:
            log(f"Loop error: {e}")

        if not done:
            time.sleep(120)

    log("=== Monitor complete ===")


if __name__ == "__main__":
    main()
