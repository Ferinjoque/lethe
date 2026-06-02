"""End-to-end browser tests — the integration the daemon bug slipped through.

Boots a real server against a seeded DB and drives Chromium. Asserts the full
chain works: graph renders, the event stream populates from the DB, a freshly
injected event (a daemon tick) shows up live, memory decay renders, rumour
lineage opens, the god console responds, and the world control reflects status.
"""
from __future__ import annotations

import pytest

from playwright.sync_api import expect

from conftest import inject_event

pytestmark = pytest.mark.e2e


def _boot(page, server):
    # domcontentloaded (not "load") so we don't block on the Google Fonts fetch
    page.goto(server["url"], wait_until="domcontentloaded")
    page.wait_for_function("window.__lethe !== undefined", timeout=30000)
    # The "while you were away" digest opens on load (seeded tick > 0) and covers
    # the page; dismiss it so interactions aren't intercepted.
    page.evaluate("document.getElementById('digest-overlay')?.classList.add('hidden')")


def test_page_loads_and_graph_renders(page, live_server):
    _boot(page, live_server)
    assert "Lethe" in page.title()
    # Village map is now the default Observe view.
    # Five seeded agents → five agent seals on the map
    page.wait_for_selector("#village-map .map-agent", timeout=10000)
    nodes = page.locator("#village-map .map-agent")
    assert nodes.count() == 5
    # Each seal has halo and portrait circles
    assert page.locator("#village-map .map-agent .map-halo").count() == 5
    assert page.locator("#village-map .map-agent .map-seal").count() == 5


def test_map_graph_lens_toggle(page, live_server):
    """The Map/Graph lens toggle must actually flip which SVG is displayed.

    Regression: setting `.hidden` on an <svg> is a no-op (SVGElement has no hidden
    reflection), so the toggle silently did nothing. Verify computed display flips.
    """
    _boot(page, live_server)
    page.wait_for_selector("#village-map .map-agent", timeout=10000)

    def display(sel):
        return page.evaluate(f"getComputedStyle(document.querySelector('{sel}')).display")

    # Default: village shown, graph hidden
    assert display("#village-map") == "block"
    assert display("#social-graph") == "none"

    # Click Graph → graph shown, village hidden, graph renders nodes
    page.locator("#btn-graph-lens").click()
    page.wait_for_function(
        "() => getComputedStyle(document.getElementById('social-graph')).display === 'block'",
        timeout=8000,
    )
    assert display("#village-map") == "none"
    assert display("#social-graph") == "block"
    page.wait_for_selector("#social-graph g.node", timeout=8000)
    assert page.locator("#social-graph g.node").count() == 5

    # Click Map → back to village
    page.locator("#btn-map-lens").click()
    page.wait_for_function(
        "() => getComputedStyle(document.getElementById('village-map')).display === 'block'",
        timeout=8000,
    )
    assert display("#village-map") == "block"
    assert display("#social-graph") == "none"


def test_event_stream_organized_and_named(page, live_server):
    """Event stream must: resolve agent names (no 'undefined'), group by tick,
    and not duplicate events between the SSE and poll paths."""
    _boot(page, live_server)
    page.wait_for_selector(".event-item", timeout=15000)
    # Tick dividers organize the stream
    assert page.locator(".ev-tick-divider").count() >= 1
    text = page.locator("#event-list").inner_text()
    # The 'undefined writes:' bug must be gone
    assert "undefined" not in text.lower()
    # Force several extra polls — must not duplicate already-shown events
    before = page.locator(".event-item").count()
    for _ in range(3):
        page.evaluate("window.__lethe.loadNewEvents()")
        page.wait_for_timeout(150)
    after = page.locator(".event-item").count()
    assert after == before, f"event count changed on repeat poll ({before} → {after}) — duplication"


def test_timeline_dot_jumps_to_thought(page, live_server):
    """Clicking a timeline dot returns to Thoughts and flashes that memory card."""
    _boot(page, live_server)
    page.evaluate("window.__lethe.showView('inspect')")
    page.wait_for_selector(".agent-pill", timeout=10000)
    page.locator(".agent-pill", has_text="Alice").first.click()
    page.wait_for_selector(".memory-card", timeout=10000)
    page.locator("#btn-timeline-mode").click()
    page.wait_for_selector("#memory-timeline svg .tl-dots circle", timeout=8000)
    # Click a dot via dispatch (dots overlap; dispatch avoids hit-target flakiness)
    page.evaluate("""() => {
        const g = document.querySelector('#memory-timeline svg .tl-dots g');
        g.dispatchEvent(new MouseEvent('click', {bubbles: true}));
    }""")
    page.wait_for_function(
        "() => !document.getElementById('memory-list').hidden",
        timeout=8000,
    )
    # A card should be flashed (the jumped-to thought)
    page.wait_for_selector(".memory-card.mem-flash", timeout=4000)


def test_thoughts_pagination(page, live_server):
    """Thoughts view paginates and 'Show more' reveals additional memories."""
    _boot(page, live_server)
    page.evaluate("window.__lethe.showView('inspect')")
    page.wait_for_selector(".agent-pill", timeout=10000)
    page.locator(".agent-pill", has_text="Alice").first.click()
    page.wait_for_selector(".memory-card", timeout=10000)
    first = page.locator(".memory-card").count()
    more = page.locator(".thoughts-more")
    if more.count():   # only if the agent has more than one page of memories
        more.click()
        page.wait_for_function(
            f"() => document.querySelectorAll('.memory-card').length > {first}",
            timeout=5000,
        )
        assert page.locator(".memory-card").count() > first


def test_memory_mode_toggle_and_timeline(page, live_server):
    """Thoughts/Timeline toggle must swap the memory view, and the timeline must
    render decay curves with terminal dots that spread vertically (proving curves
    descend to real fidelity, not flat near 100%)."""
    _boot(page, live_server)
    page.evaluate("window.__lethe.showView('inspect')")
    page.wait_for_selector(".agent-pill", timeout=10000)
    page.locator(".agent-pill", has_text="Alice").first.click()
    page.wait_for_selector(".memory-card", timeout=10000)

    # Mode bar appears once an agent is selected; Thoughts is default
    page.wait_for_selector("#mem-mode-bar:not([hidden])", timeout=8000)
    assert page.evaluate("getComputedStyle(document.getElementById('memory-list')).display") != "none"

    # Switch to Timeline → cards hide, timeline view shows and renders
    page.locator("#btn-timeline-mode").click()
    page.wait_for_function(
        "() => !document.getElementById('memory-timeline-view').hidden",
        timeout=8000,
    )
    page.wait_for_selector("#memory-timeline svg path", timeout=8000)
    assert page.locator("#memory-timeline svg path").count() >= 3
    assert page.locator("#memory-timeline svg .tl-dots circle").count() >= 3
    # Memory list is hidden in timeline mode
    assert page.evaluate("getComputedStyle(document.getElementById('memory-list')).display") == "none"
    # Terminal dots spread vertically (real fidelity range, not a flat band)
    spread = page.evaluate("""() => {
        const cs = [...document.querySelectorAll('#memory-timeline svg .tl-dots circle')];
        if (cs.length < 2) return 0;
        const ys = cs.map(c => c.getBoundingClientRect().top);
        return Math.max(...ys) - Math.min(...ys);
    }""")
    assert spread > 25, f"terminal dots barely spread ({spread}px) — curves may be flat"

    # Switch back to Thoughts → cards return
    page.locator("#btn-thoughts-mode").click()
    page.wait_for_function(
        "() => !document.getElementById('memory-list').hidden",
        timeout=8000,
    )
    assert page.locator(".memory-card").count() >= 1


def test_event_stream_populates_from_seed(page, live_server):
    _boot(page, live_server)
    page.wait_for_selector(".event-item", timeout=10000)
    # Seeded dialogue should be visible
    assert page.locator(".event-list").inner_text() != ""
    assert page.locator(".event-item").count() >= 1


def test_daemon_event_appears_live(page, live_server):
    """The regression: an event written by another process must surface in the UI."""
    _boot(page, live_server)
    page.wait_for_selector(".event-item", timeout=10000)
    before = page.locator(".event-item").count()

    marker = "GRAIN_THIEF_LIVE_MARKER"
    inject_event(live_server["db_path"], "dialogue", marker, tick=9,
                 meta={"speaker": "bob", "listener": "dmitri", "participants": ["bob", "dmitri"]})

    # Re-poll (as the 15s interval would) on each check until the injected event
    # surfaces — deterministic regardless of fetch timing under load.
    page.wait_for_function(
        """async (m) => {
            await window.__lethe.loadNewEvents();
            return document.querySelector('.event-list')?.innerText.includes(m);
        }""",
        arg=marker,
        timeout=20000,
        polling=500,
    )
    assert page.locator(".event-item").count() > before


def test_inspect_memories_render_fidelity(page, live_server):
    _boot(page, live_server)
    page.evaluate("window.__lethe.showView('inspect')")
    # Select Alice (she has the seeded memory spread)
    page.wait_for_selector(".agent-pill", timeout=10000)
    page.locator(".agent-pill", has_text="Alice").first.click()
    page.wait_for_selector(".memory-card", timeout=10000)
    cards = page.locator(".memory-card")
    assert cards.count() >= 5
    # Decay is rendered physically — both vivid and ghost memories present
    fidelities = [cards.nth(i).get_attribute("data-fidelity") for i in range(cards.count())]
    assert "high" in fidelities
    assert any(f in ("low", "ghost") for f in fidelities)


def test_rumour_detail_modal(page, live_server):
    """Clicking a rumour opens the detail modal with a clean HTML lineage, and the
    Beliefs tab swaps panels. (Regression: the old D3 lineage rendered garbled,
    overlapping text via textLength/lengthAdjust.)"""
    _boot(page, live_server)
    page.evaluate("window.__lethe.showView('inspect')")
    page.wait_for_selector(".rumour-card", timeout=10000)
    page.locator(".rumour-card").first.click()

    # Modal opens; lineage tab active by default with HTML hop rows (no SVG)
    page.wait_for_function(
        "() => !document.getElementById('rumour-overlay').classList.contains('hidden')",
        timeout=8000,
    )
    page.wait_for_selector("#rd-panel-lineage .ln-hop", timeout=8000)
    assert page.locator("#rd-panel-lineage .ln-hop").count() >= 1
    # No leftover SVG-text garble
    assert page.locator("#rd-panel-lineage svg").count() == 0

    # Switch to Beliefs tab
    page.locator("#rd-tab-beliefs").click()
    page.wait_for_function(
        "() => !document.getElementById('rd-panel-beliefs').hidden",
        timeout=5000,
    )
    assert page.evaluate("document.getElementById('rd-panel-lineage').hidden") is True

    # Close
    page.locator("#rumour-detail-close").click()
    page.wait_for_function(
        "() => document.getElementById('rumour-overlay').classList.contains('hidden')",
        timeout=5000,
    )


def test_god_whisper_gives_feedback(page, live_server):
    _boot(page, live_server)
    page.evaluate("window.__lethe.showView('intervene')")
    page.wait_for_selector("#w-content", timeout=10000)
    page.fill("#w-content", "You saw Bob near the granary.")
    page.click("#btn-whisper")
    # The console echoes a god event into the stream (no LLM involved)
    page.wait_for_function(
        "document.querySelector('.event-list')?.innerText.toLowerCase().includes('whisper')",
        timeout=10000,
    )


def test_scarcity_banner_shows(page, live_server):
    _boot(page, live_server)
    page.evaluate("window.__lethe.showView('intervene')")
    page.wait_for_selector("#sc-resource", timeout=10000)
    page.fill("#sc-resource", "grain")
    page.click("#btn-scarcity")
    page.evaluate("window.__lethe.showView('observe')")
    page.wait_for_selector("#scarcity-banner:not([hidden])", timeout=10000)
    assert "grain" in page.locator("#scarcity-banner").inner_text().lower()


def test_world_control_and_arc_present(page, live_server):
    _boot(page, live_server)
    # Autorun is off in E2E → control shows "Run world", not running
    run = page.locator("#btn-run")
    assert run.count() == 1
    assert "run world" in run.inner_text().lower()
    # Arc indicator becomes visible after its fetch
    page.evaluate("window.__lethe.refreshArc()")
    page.wait_for_selector("#arc-indicator:not([hidden])", timeout=10000)
    arc_class = page.locator("#arc-indicator").get_attribute("class")
    assert any(a in arc_class for a in
               ("quiet", "conflict_building", "paranoia_spiral",
                "information_cascade", "resolution", "isolation"))


def test_event_click_jumps_to_inspect(page, live_server):
    _boot(page, live_server)
    # Wait for world state to be fully loaded (pills in hidden DOM confirm agents[] set)
    page.wait_for_function(
        "() => document.querySelectorAll('.agent-pill').length > 0",
        timeout=15000,
    )
    page.wait_for_selector(".event-item.clickable", timeout=10000)
    page.locator(".event-item.clickable").first.click()
    # Navigated to Inspect with an agent selected
    expect(page.locator("#view-inspect")).to_be_visible(timeout=8000)
    expect(page.locator("#view-observe")).to_be_hidden()
    expect(page.locator(".agent-pill.active")).to_have_count(1)


def test_agent_card_opens_and_click_away_closes(page, live_server):
    _boot(page, live_server)
    # Village map is now the default; agent seals on the map
    page.wait_for_selector("#village-map .map-agent", timeout=10000)
    card = page.locator("#agent-card")
    expect(card).to_be_hidden()
    page.locator("#village-map .map-agent").first.click()
    expect(card).to_be_visible()
    # Click empty canvas (top-left corner, away from any seal) → card closes
    page.locator("#village-map").click(position={"x": 4, "y": 4})
    expect(card).to_be_hidden(timeout=5000)


def test_tick_value_matches_world(page, live_server):
    _boot(page, live_server)
    page.wait_for_function("document.getElementById('tick-display').textContent !== '\\u2014'",
                           timeout=10000)
    tick = page.locator("#tick-display").inner_text()
    assert tick.isdigit()
    assert int(tick) >= 8   # seeded current_tick


# ══════════════════════════════════════════════════════════════════════════
#  New surfaces (inner-life + structural features)
# ══════════════════════════════════════════════════════════════════════════

def test_beliefs_worldview_strip(page, live_server):
    """Selecting an agent in Inspect shows the Worldview strip with belief items."""
    _boot(page, live_server)
    page.evaluate("window.__lethe.showView('inspect')")
    page.wait_for_selector(".agent-pill", timeout=10000)
    page.locator(".agent-pill", has_text="Alice").first.click()
    # Beliefs pane un-hides and lists Alice's seeded beliefs
    page.wait_for_function(
        "() => !document.getElementById('beliefs-pane').hidden",
        timeout=8000,
    )
    items = page.locator(".belief-item")
    assert items.count() >= 1
    # Each belief shows a confidence bar and a proposition
    assert page.locator(".belief-item .belief-bar").count() >= 1
    text = page.locator("#belief-list").inner_text().lower()
    assert "believe" in text


def test_doctrine_pane_renders(page, live_server):
    """The crystallised doctrine (emergent religion) appears in Inspect."""
    _boot(page, live_server)
    page.evaluate("window.__lethe.showView('inspect')")
    page.wait_for_function(
        "() => !document.getElementById('doctrine-pane').hidden",
        timeout=10000,
    )
    items = page.locator(".doctrine-item")
    assert items.count() >= 1
    text = page.locator("#doctrine-list").inner_text()
    assert "Watching Hand" in text
    # The seeded doctrine is god-attributed → divine-origin badge present
    assert page.locator(".doctrine-god-badge").count() >= 1


def test_agent_card_shows_mood_and_coping(page, live_server):
    """Clicking an agent seal shows mood, coping style, and resilience on the card."""
    _boot(page, live_server)
    page.wait_for_selector("#village-map .map-agent", timeout=10000)
    # Click Alice's seal (she has seeded mood + coping + resilience)
    page.evaluate("""() => {
        const seals = [...document.querySelectorAll('#village-map .map-agent')];
        const alice = seals.find(s => (s.__data__ && s.__data__.name === 'Alice'));
        (alice || seals[0]).dispatchEvent(new MouseEvent('click', {bubbles: true}));
    }""")
    card = page.locator("#agent-card")
    expect(card).to_be_visible(timeout=8000)
    # Mood, coping, and resilience rows are populated (not the em-dash placeholder)
    page.wait_for_function(
        "() => document.getElementById('ac-coping').textContent.trim() !== '\\u2014'",
        timeout=8000,
    )
    coping = page.locator("#ac-coping").inner_text().lower()
    assert coping in ("sublimation", "approach", "avoidance", "displacement", "none")
    res = page.locator("#ac-resilience").inner_text().lower()
    assert any(w in res for w in ("low", "moderate", "high"))


def test_consequence_graph_opens_and_renders(page, live_server):
    """The 'Causes' button opens the consequence-graph overlay with DAG nodes."""
    _boot(page, live_server)
    page.wait_for_selector("#btn-causal", timeout=10000)
    page.locator("#btn-causal").click()
    page.wait_for_function(
        "() => !document.getElementById('causal-overlay').classList.contains('hidden')",
        timeout=8000,
    )
    # Nodes render from the seeded event chain (god → dialogue → distortion → doctrine …)
    page.wait_for_selector("#causal-graph g circle", timeout=8000)
    assert page.locator("#causal-graph g circle").count() >= 3
    # Close it
    page.locator("#causal-close").click()
    page.wait_for_function(
        "() => document.getElementById('causal-overlay').classList.contains('hidden')",
        timeout=5000,
    )


def test_graph_overlay_bar_appears_on_graph_lens(page, live_server):
    """Switching to the Graph lens reveals the overlay-metric bar; clicking a
    metric re-renders without error."""
    _boot(page, live_server)
    page.wait_for_selector("#village-map .map-agent", timeout=10000)
    # Overlay bar is hidden on the map lens
    assert page.locator("#graph-overlay-bar").get_attribute("hidden") is not None
    page.locator("#btn-graph-lens").click()
    page.wait_for_function(
        "() => getComputedStyle(document.getElementById('social-graph')).display === 'block'",
        timeout=8000,
    )
    # Overlay bar now visible
    page.wait_for_function(
        "() => document.getElementById('graph-overlay-bar').getAttribute('hidden') === null",
        timeout=5000,
    )
    # Click the rumour-exposure overlay — must re-render the graph, no crash
    page.locator('.graph-overlay-btn[data-overlay="rumour"]').click()
    page.wait_for_timeout(300)
    assert page.locator("#social-graph g.node").count() == 5


def test_whatif_form_toggles_params(page, live_server):
    """The What-if form shows the right param block for the selected change type."""
    _boot(page, live_server)
    page.evaluate("window.__lethe.showView('intervene')")
    page.wait_for_selector("#wi-change", timeout=10000)
    # Default 'none' → no param blocks visible
    page.select_option("#wi-change", "whisper")
    page.wait_for_function(
        "() => !document.getElementById('wi-params-whisper').hidden",
        timeout=5000,
    )
    page.select_option("#wi-change", "nudge")
    page.wait_for_function(
        "() => !document.getElementById('wi-params-nudge').hidden "
        "&& document.getElementById('wi-params-whisper').hidden",
        timeout=5000,
    )


def test_whatif_run_returns_diff(page, live_server):
    """Running a what-if forks the world, simulates, and renders a metrics diff
    table comparing the real and hypothetical timelines."""
    _boot(page, live_server)
    page.evaluate("window.__lethe.showView('intervene')")
    page.wait_for_selector("#btn-whatif", timeout=10000)
    # Fork from the seeded snapshot tick, no change, short sim — fast + deterministic
    page.fill("#wi-tick", "3")
    page.fill("#wi-ticks", "3")
    page.select_option("#wi-change", "none")
    page.locator("#btn-whatif").click()
    # Result table appears with baseline vs what-if columns
    page.wait_for_function(
        "() => !document.getElementById('whatif-result').hidden",
        timeout=30000,
    )
    page.wait_for_selector(".wi-table", timeout=5000)
    txt = page.locator("#whatif-result").inner_text().lower()
    assert "emergence" in txt
    assert "what-if" in txt or "real world" in txt
