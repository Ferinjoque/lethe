/* Lethe frontend — Faded Archive edition
   Three views: Observe | Inspect | Intervene
   New: rumour lineage tree, agent pills, cross-view navigation
*/

// ── Constants ──────────────────────────────────────────────────
const API = "";
const LAST_TICK_KEY = "lethe_last_tick";
const POLL_INTERVAL = 15_000;

// Motion — honour the OS reduced-motion preference. TWEEN is the duration for
// "decay made visible" graph transitions (fidelity/halo/opacity easing).
const REDUCED = window.matchMedia
  ? window.matchMedia("(prefers-reduced-motion: reduce)").matches
  : false;
const TWEEN = REDUCED ? 0 : 700;
const gtrans = (sel) => sel.transition().duration(TWEEN).ease(d3.easeExpOut);

// Movement across the map should read as a slow, deliberate walk — not a snap.
// Longer duration + symmetric ease (slow start AND slow stop).
const MOVE_TWEEN = REDUCED ? 0 : 1500;
const gmove = (sel) => sel.transition("move").duration(MOVE_TWEEN).ease(d3.easeCubicInOut);

// ── Event stream state ─────────────────────────────────────────
let lastEventTick = 0;

const LABEL_FILL = "#1b1b32";   // ink — name labels

// ── State ──────────────────────────────────────────────────────
let agents         = [];
let selectedAgent  = null;
let selectedRumour = null;

// Village map state
let _locationMap   = [];          // [{name,x,y,neighbors,agents}] from API
let _mapMode       = "village";   // "village" | "graph"
let _mapRefs       = null;        // {svg, g, W, H, defs}
let _agentJitter   = {};          // agent_id → {dx,dy} stable jitter per cluster position
let _agentPrevLoc  = {};          // agent_id → location name — for move tweens
let _mapScaleX     = 1;           // viewport scale helpers, set in initVillageMap
let _mapScaleY     = 1;
let _mapPad        = 70;          // padding in pixels around the map canvas

// Graph: persistent node objects (preserve x/y across refreshes → no jump)
let nodeById       = new Map();
let d3Refs         = null;       // { svg, g, defs, linkSel, nodeSel, sim, W, H }
let graphSignature = "";         // node-set fingerprint; full restart only on change
let _graphOverlay  = "trust";   // "trust" | "interaction" | "lastseen" | "rumour"

// ── API helpers ────────────────────────────────────────────────
async function apiFetch(path, opts = {}) {
  const r = await fetch(API + path, {
    headers: { "Content-Type": "application/json" },
    ...opts,
  });
  if (!r.ok) throw new Error(`${r.status} ${r.statusText}`);
  return r.json();
}

function post(path, body) {
  return apiFetch(path, { method: "POST", body: JSON.stringify(body) });
}

function esc(s) {
  return String(s)
    .replace(/&/g, "&amp;")
    .replace(/</g, "&lt;")
    .replace(/>/g, "&gt;")
    .replace(/"/g, "&quot;");
}

// Truncate with an ellipsis (event-stream bodies, etc.)
function clip(s, n) {
  s = String(s || "");
  return s.length > n ? s.slice(0, n).trimEnd() + "…" : s;
}

// Animated reveal / dismiss for collapsible panels (timeline, lineage, card).
function reveal(el) {
  if (!el) return;
  el.hidden = false;
  if (REDUCED) return;
  el.classList.remove("panel-out", "panel-in");
  void el.offsetWidth;          // restart animation
  el.classList.add("panel-in");
}

function dismiss(el, after, outClass = "panel-out") {
  if (!el) { after && after(); return; }
  if (REDUCED || el.hidden) {
    el.hidden = true;
    el.classList.remove("panel-in", "panel-out", "card-out");
    after && after();
    return;
  }
  let done = false;
  const finish = () => {
    if (done) return;
    done = true;
    el.hidden = true;
    el.classList.remove(outClass);
    after && after();
  };
  el.classList.remove("panel-in");
  el.classList.add(outClass);
  el.addEventListener("animationend", finish, { once: true });
  setTimeout(finish, 280);       // fallback if animationend doesn't fire
}

function hideAgentCard() {
  const card = document.getElementById("agent-card");
  if (card && !card.hidden) dismiss(card, null, "card-out");  // close downward, mirroring open
}

// ── View switching ─────────────────────────────────────────────
function showView(name) {
  document.querySelectorAll(".view").forEach(v => { v.hidden = true; });
  document.querySelectorAll(".nav-tab").forEach(t => {
    const active = t.dataset.view === name;
    t.classList.toggle("active", active);
    t.setAttribute("aria-selected", active);
  });
  const view = document.getElementById(`view-${name}`);
  if (view) view.hidden = false;

  // Refresh data when switching to inspect
  if (name === "inspect") {
    refreshRumours();
    refreshDoctrines();
    if (selectedAgent) {
      loadAgentMemories(selectedAgent);
      loadAgentBeliefs(selectedAgent);
    }
  }
}

// ── Tick display ───────────────────────────────────────────────
let _lastTickShown = null;
function setTick(n) {
  const el = document.getElementById("tick-display");
  if (!el) return;
  const changed = _lastTickShown !== null && n !== _lastTickShown && n !== "—";
  el.textContent = n;
  if (changed && !REDUCED) {
    el.classList.remove("bump");
    void el.offsetWidth;          // restart the animation
    el.classList.add("bump");
  }
  _lastTickShown = n;
}

// ── World runner control (the autonomous loop, made visible) ───
let _worldRunning = false;

async function refreshWorldStatus() {
  let s;
  try { s = await apiFetch("/world/status"); }
  catch (_) { return; }   // runner endpoints optional (older server)

  _worldRunning = !!s.running && !s.paused;

  const btn = document.getElementById("btn-run");
  const label = document.getElementById("run-label");
  if (btn && label) {
    btn.classList.toggle("is-running", _worldRunning);
    btn.classList.toggle("is-paused", s.running && s.paused);
    btn.setAttribute("aria-pressed", String(_worldRunning));
    label.textContent = _worldRunning ? "Pause" : (s.running ? "Resume" : "Run world");
  }

  // Cadence readout: interval + day/night/manual mode
  const cad = document.getElementById("cadence");
  if (cad) {
    const rate = document.getElementById("cadence-rate");
    const mode = document.getElementById("cadence-mode");
    if (s.running) {
      cad.hidden = false;
      const secs = s.interval_seconds;
      if (rate) rate.textContent = secs >= 60 ? `${(secs / 60).toFixed(1)}m / tick` : `${Math.round(secs)}s / tick`;
      if (mode) mode.textContent = s.adaptive ? "adaptive" : "fixed";
    } else {
      cad.hidden = true;
    }
  }

  // Day/night atmosphere: dim the village map to lamplight during night hours.
  // Uses client-side time (matches server default: day=8h, night=22h).
  const hour = new Date().getHours();
  const isNight = hour < 8 || hour >= 22;
  const mapEl = document.getElementById("village-map");
  if (mapEl) {
    mapEl.classList.toggle("map-night", isNight);
    mapEl.classList.toggle("map-day",   !isNight);
  }

  // Daily token budget meter
  const meter = document.getElementById("budget-meter");
  const fill = document.getElementById("budget-fill");
  if (meter && fill && s.daily_token_budget) {
    meter.hidden = false;
    const frac = Math.max(0, Math.min(1, (s.tokens_today || 0) / s.daily_token_budget));
    fill.style.width = `${(frac * 100).toFixed(1)}%`;
    fill.classList.toggle("warn", frac >= 0.6 && frac < 0.85);
    fill.classList.toggle("high", frac >= 0.85);
    const spend = s.cost_usd ? ` · $${Number(s.cost_usd).toFixed(4)} spent` : "";
    meter.title = `${(s.tokens_today || 0).toLocaleString()} / ${s.daily_token_budget.toLocaleString()} tokens today${spend}`;
  }
}

function initWorldControl() {
  const btn = document.getElementById("btn-run");
  btn?.addEventListener("click", async () => {
    btn.disabled = true;
    try {
      await post(_worldRunning ? "/world/pause" : "/world/run", {});
      await refreshWorldStatus();
    } catch (e) {
      console.warn("World control failed:", e);
    } finally {
      btn.disabled = false;
    }
  });
}

// ── Narrative arc indicator (Phase 6 endpoint; degrades silently) ─
async function refreshArc() {
  const el = document.getElementById("arc-indicator");
  if (!el) return;
  let a;
  try { a = await apiFetch("/world/arc"); }
  catch (_) { el.hidden = true; return; }
  if (!a || !a.arc) { el.hidden = true; return; }
  el.hidden = false;
  el.className = `arc-indicator ${a.arc}`;
  const label = document.getElementById("arc-label");
  if (label) label.textContent = (a.label || a.arc.replace(/_/g, " "));
  const score = a.emergence && typeof a.emergence.score === "number"
    ? ` · emergence ${a.emergence.score.toFixed(2)}` : "";
  const godAttr = typeof a.god_attribution_rate === "number" && a.god_attribution_rate > 0.05
    ? ` · god-attr ${Math.round(a.god_attribution_rate * 100)}%` : "";
  const myth = a.proto_myth
    ? ` · proto-myth: "${a.proto_myth.proposition?.slice(0, 40)}…"` : "";
  el.title = `${a.detail || a.arc}${score}${godAttr}${myth}`;
}

// ── Scarcity banner (Observe) ──────────────────────────────────
let _scarcityTimer = null;
function showScarcity(text) {
  const banner = document.getElementById("scarcity-banner");
  const txt = document.getElementById("scarcity-text");
  if (!banner || !txt) return;
  txt.textContent = text;
  banner.hidden = false;
  banner.style.animation = "none";
  void banner.offsetWidth;
  banner.style.animation = "";
  clearTimeout(_scarcityTimer);
  _scarcityTimer = setTimeout(() => { banner.hidden = true; }, 12_000);
}

// ── World state polling ────────────────────────────────────────
async function refreshWorldState() {
  try {
    const state = await apiFetch("/world/state");
    setTick(state.tick);
    agents = state.agents || [];
    _locationMap = state.location_map || [];
    populateAgentSelects();
    buildAgentPills();
    // Render whichever map mode is active
    if (_mapMode === "village") {
      await refreshMap();
    } else {
      await refreshGraph();
    }
    await refreshRumours();
    await refreshDoctrines();
    await loadNewEvents();
    if (selectedAgent) {
      const a = agents.find(x => x.id === selectedAgent);
      if (a) updateAgentCard(a);
      await loadAgentBeliefs(selectedAgent);
    }
    // Keep scrubber tick list fresh (no-op if not enough snapshots yet)
    await refreshReplayScrubber();
  } catch (e) {
    console.warn("World state fetch failed:", e);
  }
}

// ── Agent pills (Inspect view) ─────────────────────────────────
function buildAgentPills() {
  const container = document.getElementById("agent-pills");
  if (!container) return;

  // Preserve which agent is selected
  const was = selectedAgent;
  container.innerHTML = agents.map(a => `
    <button
      class="agent-pill${a.id === was ? " active" : ""}"
      data-agent="${esc(a.id)}"
      aria-pressed="${a.id === was}"
    >${esc(a.name)}</button>
  `).join("");

  container.querySelectorAll(".agent-pill").forEach(btn => {
    btn.addEventListener("click", () => {
      const id = btn.dataset.agent;
      selectAgent(id);
    });
  });
}

function selectAgent(agentId) {
  selectedAgent = agentId;
  // Update pills
  document.querySelectorAll(".agent-pill").forEach(btn => {
    const active = btn.dataset.agent === agentId;
    btn.classList.toggle("active", active);
    btn.setAttribute("aria-pressed", active);
  });
  loadAgentMemories(agentId);
  loadAgentBeliefs(agentId);
}

// Resolve a token that may be an agent id OR a display name → agent id.
function resolveAgentId(token) {
  if (!token) return null;
  const a = agents.find(x => x.id === token || x.name === token);
  return a ? a.id : null;
}

// Navigate from Observe → Inspect for an agent, optionally highlighting a memory.
function inspectAgent(agentId, highlightText) {
  if (!agentId) return;
  selectedAgent = agentId;
  showView("inspect");
  buildAgentPills();
  loadAgentMemories(agentId, highlightText);
  loadAgentBeliefs(agentId);
}

// ── Agent card (Observe graph overlay) ────────────────────────
function updateAgentCard(agent) {
  const loc = agent.current_location ?? agent.location ?? "";
  document.getElementById("ac-name").textContent = agent.name;
  document.getElementById("ac-location").textContent = loc ? loc.replace(/_/g, " ") : "—";
  if (agent.memory_count != null) {
    document.getElementById("ac-mems").textContent = agent.memory_count;
  }
  const moodEl = document.getElementById("ac-mood");
  if (moodEl && agent.valence != null) {
    const v = agent.valence;
    const label = v >= 0.4 ? "content"
      : v >= 0.15 ? "calm"
      : v >= -0.15 ? "neutral"
      : v >= -0.4 ? "uneasy"
      : "dark";
    moodEl.textContent = `${label} (${v >= 0 ? "+" : ""}${v.toFixed(2)})`;
    moodEl.style.color = v < -0.15 ? "#7a8fa8" : "var(--ink-muted)";
  }
  const copingEl = document.getElementById("ac-coping");
  if (copingEl && agent.coping_style) {
    copingEl.textContent = agent.coping_style === "none" ? "—" : agent.coping_style;
  }
  const resEl = document.getElementById("ac-resilience");
  if (resEl && agent.resilience != null) {
    const r = agent.resilience;
    const rlabel = r >= 0.65 ? "high" : r >= 0.35 ? "moderate" : "low";
    resEl.textContent = `${rlabel} (${r.toFixed(2)})`;
  }
}

// ════════════════════════════════════════════════════════════════
//  VILLAGE MAP — cartographer sketch, agents inhabit locations
// ════════════════════════════════════════════════════════════════

// Location → archival glyph (unicode, rendered in Cormorant Garamond)
const LOC_GLYPH = {
  town_square: "⊕",
  bakery:      "⌂",
  farm:        "⊞",
  tavern:      "⚐",
  church:      "✝",
  market:      "⊛",
  mill:        "◈",
  forest_edge: "◉",
};

// Location → label position relative to its node (dy offsets, serif labels)
const LOC_LABEL_DY = {
  town_square: -32, bakery: -32, farm: -32, tavern: 38,
  church: -32, market: 38, mill: -32, forest_edge: 38,
};

// SVG map coordinate helpers
function mapX(nx) { return _mapPad + nx * _mapScaleX; }
function mapY(ny) { return _mapPad + ny * _mapScaleY; }

// Stable jitter offset for an agent at a crowded location.
// Derived from agent index in location list so it never jumps.
function agentJitter(agentId, indexInLoc, totalAtLoc) {
  if (!_agentJitter[agentId]) {
    // Stable: use a deterministic hash of agentId as seed
    const h = agentId.split("").reduce((a, c) => (a * 31 + c.charCodeAt(0)) | 0, 0);
    const angle = ((h & 0xff) / 255) * Math.PI * 2;
    const radius = 14 + (totalAtLoc > 1 ? 10 : 0);
    _agentJitter[agentId] = { dx: Math.cos(angle) * radius, dy: Math.sin(angle) * radius };
  }
  return _agentJitter[agentId];
}

function initVillageMap(svgEl) {
  const W = svgEl.clientWidth, H = svgEl.clientHeight;
  if (!W || !H) return;

  const svg = d3.select(svgEl);
  svg.selectAll("*").remove();
  svg.attr("viewBox", `0 0 ${W} ${H}`);

  // Scale normalized [0,1] coords to SVG pixels with padding
  _mapScaleX = W - _mapPad * 2;
  _mapScaleY = H - _mapPad * 2;

  const defs = svg.append("defs");

  // Soft paper shadow for agent seals
  const f = defs.append("filter").attr("id", "map-agent-shadow")
    .attr("x", "-60%").attr("y", "-60%").attr("width", "220%").attr("height", "220%");
  f.append("feDropShadow")
    .attr("dx", 0).attr("dy", 1.5).attr("stdDeviation", 2.5)
    .attr("flood-color", "#3a2c18").attr("flood-opacity", 0.20);

  // Paper texture filter for locations (subtle grain)
  const grain = defs.append("filter").attr("id", "map-grain");
  grain.append("feTurbulence").attr("type", "fractalNoise")
    .attr("baseFrequency", "0.65").attr("numOctaves", "3").attr("stitchTiles", "stitch");
  grain.append("feColorMatrix").attr("type", "saturate").attr("values", "0");
  grain.append("feBlend").attr("in", "SourceGraphic").attr("mode", "multiply");

  const g = svg.append("g").attr("class", "map-root");

  // Zoom + pan
  const zoom = d3.zoom().scaleExtent([0.5, 4]).on("zoom", e => g.attr("transform", e.transform));
  svg.call(zoom);
  svg.on("click.canvas", () => hideAgentCard());

  // Layer order: paths → location nodes → agent seals → wisps (on top)
  g.append("g").attr("class", "map-layer-paths");
  g.append("g").attr("class", "map-layer-locs");
  g.append("g").attr("class", "map-layer-agents");
  g.append("g").attr("class", "map-layer-wisps");

  _mapRefs = { svg, g, defs, W, H };
  return _mapRefs;
}

function renderVillageLocations() {
  if (!_mapRefs || !_locationMap.length) return;
  const { g, defs } = _mapRefs;

  // ── Ink paths between neighbors (draw once per undirected pair) ──
  const drawnPairs = new Set();
  const pathData = [];
  for (const loc of _locationMap) {
    for (const nbr of (loc.neighbors || [])) {
      const key = [loc.name, nbr].sort().join("→");
      if (drawnPairs.has(key)) continue;
      drawnPairs.add(key);
      const target = _locationMap.find(l => l.name === nbr);
      if (!target) continue;
      const x1 = mapX(loc.x), y1 = mapY(loc.y);
      const x2 = mapX(target.x), y2 = mapY(target.y);
      // Gentle quadratic curve offset for organic feel
      const mx = (x1 + x2) / 2 + (y2 - y1) * 0.08;
      const my = (y1 + y2) / 2 - (x2 - x1) * 0.08;
      pathData.push({ key, x1, y1, x2, y2, mx, my });
    }
  }

  g.select(".map-layer-paths").selectAll("path.map-road")
    .data(pathData, d => d.key)
    .join("path")
    .attr("class", "map-road")
    .attr("fill", "none")
    .attr("stroke", "oklch(60% 0.02 75)")
    .attr("stroke-width", 1.2)
    .attr("stroke-linecap", "round")
    .attr("stroke-dasharray", "none")
    .attr("opacity", 0.45)
    .attr("d", d => `M${d.x1},${d.y1} Q${d.mx},${d.my} ${d.x2},${d.y2}`);

  // ── Location nodes (glyph + serif label) ──
  const locs = g.select(".map-layer-locs").selectAll("g.map-loc")
    .data(_locationMap, d => d.name)
    .join(enter => {
      const loc = enter.append("g")
        .attr("class", "map-loc")
        .attr("transform", d => `translate(${mapX(d.x)},${mapY(d.y)})`);

      // Backing circle (parchment disk, faint)
      loc.append("circle")
        .attr("class", "loc-disk")
        .attr("r", 18)
        .attr("fill", "oklch(96% 0.006 75)")
        .attr("stroke", "oklch(72% 0.018 75)")
        .attr("stroke-width", 0.8)
        .attr("opacity", 0.75);

      // Archival glyph
      loc.append("text")
        .attr("class", "loc-glyph")
        .attr("text-anchor", "middle")
        .attr("dominant-baseline", "central")
        .attr("font-family", "'Cormorant Garamond', Georgia, serif")
        .attr("font-size", "14px")
        .attr("fill", "oklch(42% 0.014 258)")
        .attr("pointer-events", "none")
        .text(d => LOC_GLYPH[d.name] || "·");

      // Location label
      loc.append("text")
        .attr("class", "loc-label")
        .attr("text-anchor", "middle")
        .attr("font-family", "'Cormorant Garamond', Georgia, serif")
        .attr("font-size", "11px")
        .attr("font-weight", "500")
        .attr("fill", "oklch(32% 0.016 258)")
        .attr("pointer-events", "none")
        .attr("dy", d => LOC_LABEL_DY[d.name] ?? -30)
        .text(d => d.name.replace(/_/g, " "));

      return loc;
    });

  // Highlight hub (town_square) differently
  locs.select(".loc-disk")
    .attr("r", d => d.name === "town_square" ? 22 : 16)
    .attr("stroke-width", d => d.name === "town_square" ? 1.2 : 0.8);
}

// Agent mind peek — shows top memory on hover
let _mindPeekTimer = null;
function showMindPeek(agentId, x, y, agentName) {
  const peek = document.getElementById("map-mind-peek");
  const text = document.getElementById("map-mind-text");
  if (!peek || !text) return;
  clearTimeout(_mindPeekTimer);
  const agent = agents.find(a => a.id === agentId);
  if (!agent) return;

  _mindPeekTimer = setTimeout(async () => {
    try {
      const mems = await apiFetch(`/agents/${agentId}/memories?limit=1`);
      if (!mems.length) return;
      const m = mems[0];
      const fid = m.fidelity ?? 1;
      text.textContent = m.content;
      text.style.opacity = 0.3 + fid * 0.5;
      text.style.filter = fid < 0.4 ? `blur(${(1 - fid * 2).toFixed(1)}px)` : "none";
      peek.style.left = `${x + 20}px`;
      peek.style.top  = `${y - 40}px`;
      peek.hidden = false;
    } catch (_) {}
  }, 350);  // debounce — only fetches if hover persists
}

function hideMindPeek() {
  clearTimeout(_mindPeekTimer);
  const peek = document.getElementById("map-mind-peek");
  if (peek) peek.hidden = true;
}

function renderVillageAgents() {
  if (!_mapRefs || !_locationMap.length) return;
  const { g, defs } = _mapRefs;

  // Build flat list of {agent, loc} with jitter position
  const placed = [];
  for (const loc of _locationMap) {
    const agentsHere = (loc.agents || [])
      .map(id => agents.find(a => a.id === id))
      .filter(Boolean);
    agentsHere.forEach((agent, i) => {
      const j = agentJitter(agent.id, i, agentsHere.length);
      placed.push({
        id:          agent.id,
        name:        agent.name,
        location:    loc.name,
        tx:          mapX(loc.x) + (agentsHere.length > 1 ? j.dx : 0),
        ty:          mapY(loc.y) + (agentsHere.length > 1 ? j.dy : 0),
        personality: agent.personality || {},
        memory_count:agent.memory_count || 0,
        avg_fidelity:agent.avg_fidelity ?? 1,
        valence:     agent.valence ?? 0,
        arousal:     agent.arousal ?? 0.5,
        coping_style:agent.coping_style || "none",
        resilience:  agent.resilience ?? 0.2,
        color:       personalityColor(agent.personality || {}),
      });
    });
  }

  // Ensure per-agent gradients exist in defs
  defs.selectAll("radialGradient.map-grad")
    .data(placed, d => d.id)
    .join(enter => {
      const grad = enter.append("radialGradient")
        .attr("class", "map-grad")
        .attr("id", d => `map-grad-${d.id}`)
        .attr("cx", "38%").attr("cy", "32%").attr("r", "75%");
      grad.append("stop").attr("class", "ms0").attr("offset", "0%");
      grad.append("stop").attr("class", "ms1").attr("offset", "55%");
      grad.append("stop").attr("class", "ms2").attr("offset", "100%");
      return grad;
    })
    .each(function(d) {
      const s = d3.select(this);
      s.select(".ms0").attr("stop-color", d.color.light);
      s.select(".ms1").attr("stop-color", d.color.base);
      s.select(".ms2").attr("stop-color", d.color.dark);
    });

  const r = 14;  // map seal radius (slightly smaller than graph)

  const sealSel = g.select(".map-layer-agents").selectAll("g.map-agent")
    .data(placed, d => d.id)
    .join(enter => {
      const node = enter.append("g")
        .attr("class", "map-agent")
        .attr("transform", d => `translate(${d.tx},${d.ty})`)
        .style("cursor", "pointer")
        .on("click", (e, d) => { e.stopPropagation(); onMapAgentClick(d, e); })
        .on("mouseenter", (e, d) => {
          const rect = _mapRefs.svg.node().getBoundingClientRect();
          showMindPeek(d.id, e.clientX - rect.left, e.clientY - rect.top, d.name);
        })
        .on("mouseleave", hideMindPeek);

      node.append("circle").attr("class", "map-halo");
      node.append("circle").attr("class", "map-seal").attr("filter", "url(#map-agent-shadow)");
      node.append("circle").attr("class", "map-sel-ring").attr("fill", "none").attr("stroke-width", 1.5).attr("opacity", 0);
      node.append("text").attr("class", "map-initial")
        .attr("text-anchor", "middle").attr("dominant-baseline", "central")
        .attr("font-family", "'Cormorant Garamond', Georgia, serif")
        .attr("pointer-events", "none");
      node.append("text").attr("class", "map-name")
        .attr("text-anchor", "middle")
        .attr("fill", LABEL_FILL)
        .attr("font-family", "'DM Sans', system-ui, sans-serif")
        .attr("font-size", "10px").attr("font-weight", "500")
        .attr("pointer-events", "none").attr("dy", `${r + 14}px`);
      return node;
    });

  // Tween positions for movement + update visual attributes
  sealSel.each(function(d) {
    const sel = d3.select(this);
    const fid = d.avg_fidelity ?? 1;
    const fade = 0.5 + 0.5 * fid;
    const prevLoc = _agentPrevLoc[d.id];

    // If agent moved, tween position from previous location coords to new
    if (prevLoc && prevLoc !== d.location) {
      const fromLoc = _locationMap.find(l => l.name === prevLoc);
      if (fromLoc) {
        const fx = mapX(fromLoc.x);
        const fy = mapY(fromLoc.y);
        sel.attr("transform", `translate(${fx},${fy})`);
      }
    }
    const moved = prevLoc && prevLoc !== d.location;
    _agentPrevLoc[d.id] = d.location;

    // Glide to the current position. A genuine location change uses the slower
    // "walk" tween; in-place jitter settle uses the normal tween.
    (moved ? gmove(sel) : gtrans(sel)).attr("transform", `translate(${d.tx},${d.ty})`);
    gtrans(sel).style("opacity", fade);

    sel.select(".map-halo")
      .attr("fill", "none").attr("stroke-width", 2)
      .call(h => gtrans(h)
        .attr("r", r + 5)
        .attr("stroke", ringColor(fid))
        .attr("stroke-opacity", 0.35 + 0.5 * fid)
        .attr("stroke-dasharray", fid >= 0.5 ? null : `${2 + fid * 8} ${5}`));

    sel.select(".map-seal")
      .attr("fill", `url(#map-grad-${d.id})`)
      .attr("stroke", d.color.dark).attr("stroke-width", 1)
      .call(s => gtrans(s).attr("r", r));

    sel.select(".map-sel-ring")
      .attr("r", r + 9).attr("stroke", d.color.base)
      .attr("opacity", d.id === selectedAgent ? 0.9 : 0);

    sel.select(".map-initial")
      .text((d.name || "?").charAt(0).toUpperCase())
      .attr("font-size", `${r * 0.95}px`)
      .attr("fill", d.color.L > 0.62 ? "#241c10" : "#f7efe0");

    sel.select(".map-name").text(d.name);
    sel.classed("is-selected", d.id === selectedAgent);
  });

  // Remove agents no longer in the world
  sealSel.exit().remove();
}

function pulseAgentOnMap(agentName) {
  if (!_mapRefs) return;
  _mapRefs.g.select(".map-layer-agents").selectAll("g.map-agent")
    .filter(d => d.name === agentName)
    .each(function(d) {
      const col = (d.color && d.color.base) ? d.color.base : "#b0895a";
      d3.select(this).append("circle")
        .attr("class", "map-ripple")
        .attr("r", 14).attr("fill", "none")
        .attr("stroke", col).attr("stroke-width", 2)
        .attr("opacity", 0.7)
        .transition().duration(900).ease(d3.easeQuadOut)
        .attr("r", 36).attr("stroke-width", 0.3).attr("opacity", 0)
        .remove();
    });
}

// Speech wisp: a serif text fragment floats up and fades near the speaking agent
function spawnWisp(agentName, snippet) {
  if (!_mapRefs || REDUCED) return;
  const agentD = _mapRefs.g.select(".map-layer-agents").selectAll("g.map-agent")
    .filter(d => d.name === agentName || d.id === agentName);
  if (agentD.empty()) return;
  // Guard against empty selection returning null from .datum()
  const node = agentD.node() ? agentD.datum() : null;
  if (!node) return;

  const wisp = _mapRefs.g.select(".map-layer-wisps").append("text")
    .attr("class", "map-wisp")
    .attr("x", node.tx)
    .attr("y", node.ty - 22)
    .attr("text-anchor", "middle")
    .attr("font-family", "'Cormorant Garamond', Georgia, serif")
    .attr("font-size", "11px")
    .attr("fill", "oklch(32% 0.016 258)")
    .attr("pointer-events", "none")
    .text(`"${(snippet || "").slice(0, 40).trim()}…"`);

  wisp.transition().duration(2200).ease(d3.easeQuadOut)
    .attr("y", node.ty - 60)
    .attr("opacity", 0)
    .remove();
}

// Distortion ripple: rust-colored ring pulse on the agent's seal
function spawnDistortionRipple(agentName) {
  if (!_mapRefs) return;
  _mapRefs.g.select(".map-layer-agents").selectAll("g.map-agent")
    .filter(d => d.name === agentName)
    .each(function() {
      d3.select(this).append("circle")
        .attr("class", "map-distortion-ring")
        .attr("r", 14).attr("fill", "none")
        .attr("stroke", "oklch(52% 0.13 50)")   // rust = distortion color
        .attr("stroke-width", 2.5)
        .attr("opacity", 0.8)
        .transition().duration(1200).ease(d3.easeQuadOut)
        .attr("r", 40).attr("stroke-width", 0.5).attr("opacity", 0)
        .remove();
    });
}

function onMapAgentClick(d, event) {
  event && event.stopPropagation();
  selectedAgent = d.id;
  const card = document.getElementById("agent-card");

  updateAgentCard(d);
  document.getElementById("ac-mems").textContent = d.memory_count ?? "—";
  reveal(card);

  // Update selection rings on map
  if (_mapRefs) {
    _mapRefs.g.select(".map-layer-agents").selectAll("g.map-agent").each(function(nd) {
      d3.select(this).select(".map-sel-ring").attr("opacity", nd.id === d.id ? 0.9 : 0);
      d3.select(this).classed("is-selected", nd.id === d.id);
    });
  }

  document.getElementById("ac-inspect").onclick = () => inspectAgent(d.id);
}

async function refreshMap() {
  const mapSvg = document.getElementById("village-map");
  if (!mapSvg || mapSvg.hidden) return;
  const W = mapSvg.clientWidth, H = mapSvg.clientHeight;
  if (!W || !H) return;

  if (!_mapRefs || _mapRefs.W !== W || _mapRefs.H !== H) {
    initVillageMap(mapSvg);
  }

  renderVillageLocations();
  renderVillageAgents();
}

// Toggle between village map and social graph
function initMapLensToggle() {
  const mapBtn   = document.getElementById("btn-map-lens");
  const graphBtn = document.getElementById("btn-graph-lens");
  const mapSvg   = document.getElementById("village-map");
  const graphSvg = document.getElementById("social-graph");

  // NOTE: `el.hidden = true` is an HTMLElement IDL property — it does NOTHING on
  // an <svg> element (SVGElement has no `hidden` reflection). We must toggle the
  // attribute explicitly so the CSS `[hidden] { display:none }` rule matches.
  function show(el) { el.removeAttribute("hidden"); }
  function hide(el) { el.setAttribute("hidden", ""); }

  // Cross-fade the incoming SVG: it un-hides, then animates opacity 0 → 1
  // (plus a tiny scale settle). The class is removed on animationend so it can
  // replay next toggle.
  function fadeIn(el) {
    if (REDUCED) return;
    el.classList.remove("lens-in");
    void el.getBoundingClientRect();   // restart the animation
    el.classList.add("lens-in");
    el.addEventListener("animationend", () => el.classList.remove("lens-in"), { once: true });
  }

  const overlayBar = document.getElementById("graph-overlay-bar");

  function setLens(mode) {
    if (mode === _mapMode) return;     // no-op if already on this lens
    _mapMode = mode;
    if (mode === "village") {
      show(mapSvg);
      hide(graphSvg);
      if (overlayBar) overlayBar.setAttribute("hidden", "");
      mapBtn?.classList.add("active");
      graphBtn?.classList.remove("active");
      // rAF lets the browser reflow after un-hiding so clientWidth is non-zero
      requestAnimationFrame(() => { refreshMap(); fadeIn(mapSvg); });
    } else {
      hide(mapSvg);
      show(graphSvg);
      if (overlayBar) overlayBar.removeAttribute("hidden");
      mapBtn?.classList.remove("active");
      graphBtn?.classList.add("active");
      requestAnimationFrame(() => { refreshGraph(); fadeIn(graphSvg); });
    }
  }

  mapBtn?.addEventListener("click",   () => setLens("village"));
  graphBtn?.addEventListener("click", () => setLens("graph"));
}

// ── Graph overlay toggle ──────────────────────────────────────────────────
function initGraphOverlay() {
  const bar = document.getElementById("graph-overlay-bar");
  if (!bar) return;
  bar.querySelectorAll(".graph-overlay-btn").forEach(btn => {
    btn.addEventListener("click", () => {
      const mode = btn.dataset.overlay;
      if (mode === _graphOverlay) return;
      _graphOverlay = mode;
      bar.querySelectorAll(".graph-overlay-btn").forEach(b => {
        b.classList.toggle("active", b.dataset.overlay === mode);
      });
      // Re-render the graph with the new overlay metric
      if (_mapMode === "graph") refreshGraph();
    });
  });
}

// ════════════════════════════════════════════════════════════════
//  SOCIAL GRAPH — personality-driven ink portraits on parchment
// ════════════════════════════════════════════════════════════════

// OKLCH → sRGB hex (L in 0..1, C chroma, H degrees). Lets us derive
// gradient stops and guarantee color support across browsers.
function oklchToHex(L, C, H) {
  const hr = (H * Math.PI) / 180;
  const a = C * Math.cos(hr), b = C * Math.sin(hr);
  const l_ = L + 0.3963377774 * a + 0.2158037573 * b;
  const m_ = L - 0.1055613458 * a - 0.0638541728 * b;
  const s_ = L - 0.0894841775 * a - 1.2914855480 * b;
  const l = l_ ** 3, m = m_ ** 3, s = s_ ** 3;
  const lr =  4.0767416621 * l - 3.3077115913 * m + 0.2309699292 * s;
  const lg = -1.2684380046 * l + 2.6097574011 * m - 0.3413193965 * s;
  const lb = -0.0041960863 * l - 0.7034186147 * m + 1.7076147010 * s;
  const gamma = x => {
    x = Math.max(0, Math.min(1, x));
    return x <= 0.0031308 ? 12.92 * x : 1.055 * Math.pow(x, 1 / 2.4) - 0.055;
  };
  const hx = v => Math.round(gamma(v) * 255).toString(16).padStart(2, "0");
  return `#${hx(lr)}${hx(lg)}${hx(lb)}`;
}

// Personality → color. Deterministic, interpretable:
//   openness     → hue (amber 45° → violet 285°)
//   extraversion → chroma (reserved = muted, outgoing = vivid)
//   neuroticism  → lightness (calm = lighter, anxious = darker/heavier)
function personalityColor(p) {
  const o = p.openness ?? 0.5;
  const e = p.extraversion ?? 0.5;
  const n = p.neuroticism ?? 0.5;
  const hue = 45 + o * 240;
  const chroma = 0.06 + e * 0.10;
  const L = 0.66 - n * 0.16;
  return {
    base:  oklchToHex(L, chroma, hue),
    light: oklchToHex(Math.min(0.92, L + 0.18), chroma * 0.7, hue),
    dark:  oklchToHex(Math.max(0.28, L - 0.14), chroma, hue),
    L,
  };
}

// Memory-health halo: green (vivid) → amber → rust (forgotten)
function ringColor(fid) {
  if (fid >= 0.7) return oklchToHex(0.55, 0.12, 152);
  if (fid >= 0.4) return oklchToHex(0.62, 0.15, 70);
  return oklchToHex(0.55, 0.15, 45);
}

function nodeRadius(d) {
  return 16 + Math.min(d.memory_count || 0, 40) * 0.35;   // 16 → 30
}

// Curved (organic) edge path between two points
function linkPath(d) {
  const sx = d.source.x, sy = d.source.y, tx = d.target.x, ty = d.target.y;
  const dx = tx - sx, dy = ty - sy;
  const dr = Math.sqrt(dx * dx + dy * dy) * 2.4;   // larger = gentler curve
  return `M${sx},${sy}A${dr},${dr} 0 0,1 ${tx},${ty}`;
}

async function refreshGraph() {
  const svg = document.getElementById("social-graph");
  if (!svg) return;
  const W = svg.clientWidth, H = svg.clientHeight;
  // Skip while the Observe view is hidden (clientWidth 0) — prevents rescale jumps
  if (!W || !H) return;

  // Collect unique undirected edges
  const rels = [];
  for (const a of agents) {
    try {
      const r = await apiFetch(`/agents/${a.id}/relationships`);
      r.forEach(rel => {
        const dup = rels.find(
          e => (e.a === a.id && e.b === rel.other) || (e.a === rel.other && e.b === a.id)
        );
        if (!dup) rels.push({
          a: a.id, b: rel.other,
          trust: rel.trust ?? 0.5,
          familiarity: rel.familiarity ?? 0.3,
          interaction_count: rel.interaction_count ?? 0,
          last_interaction_tick: rel.last_interaction_tick ?? null,
        });
      });
    } catch (_) { /* no relationships yet */ }
  }

  // Rumour exposure: count how many active rumours each agent believes.
  // Used by the "rumour" overlay glow.
  const rumourExposure = {};  // agent_id → count
  try {
    const rumors = await apiFetch("/rumors");
    for (const rum of (rumors || [])) {
      for (const believerId of (rum.believers || [])) {
        rumourExposure[believerId] = (rumourExposure[believerId] || 0) + 1;
      }
    }
  } catch (_) { /* rumors endpoint optional */ }

  // Merge agent data into persistent node objects (keeps x/y → no jump)
  agents.forEach((a, i) => {
    let node = nodeById.get(a.id);
    if (!node) {
      const angle = (i / Math.max(agents.length, 1)) * Math.PI * 2;
      node = { id: a.id, x: W / 2 + Math.cos(angle) * 120, y: H / 2 + Math.sin(angle) * 120 };
      nodeById.set(a.id, node);
    }
    node.name           = a.name;
    node.personality    = a.personality || {};
    node.location       = a.current_location;
    node.memory_count   = a.memory_count || 0;
    node.avg_fidelity   = a.avg_fidelity ?? 1;
    node.valence        = a.valence ?? 0;
    node.arousal        = a.arousal ?? 0.5;
    node.color          = personalityColor(node.personality);
    node.rumour_exposure = rumourExposure[a.id] || 0;
  });
  for (const id of [...nodeById.keys()]) {
    if (!agents.find(a => a.id === id)) nodeById.delete(id);
  }

  const nodes = [...nodeById.values()];
  const links = rels.map(r => ({
    source: r.a, target: r.b,
    trust: r.trust,
    familiarity: r.familiarity,
    interaction_count: r.interaction_count,
    last_interaction_tick: r.last_interaction_tick,
  }));

  if (!d3Refs) initGraphScaffold(svg, W, H);
  updateGraphElements(nodes, links);

  const sig = nodes.map(n => n.id).sort().join(",");
  d3Refs.sim.nodes(nodes);
  d3Refs.sim.force("link").links(links);
  if (sig !== graphSignature) {
    graphSignature = sig;
    d3Refs.sim.alpha(0.5).restart();        // node set changed: settle anew (calm)
  } else {
    d3Refs.sim.alpha(0.04).restart();       // same nodes: gentle nudge, no jump
  }
}

function initGraphScaffold(svgEl, W, H) {
  const svg = d3.select(svgEl);
  svg.selectAll("*").remove();
  svg.attr("viewBox", `0 0 ${W} ${H}`);

  const defs = svg.append("defs");
  // Soft paper drop-shadow for nodes
  const f = defs.append("filter").attr("id", "node-shadow")
    .attr("x", "-50%").attr("y", "-50%").attr("width", "200%").attr("height", "200%");
  f.append("feDropShadow")
    .attr("dx", 0).attr("dy", 1.5).attr("stdDeviation", 2.5)
    .attr("flood-color", "#3a2c18").attr("flood-opacity", 0.22);

  const g = svg.append("g");
  svg.call(d3.zoom().scaleExtent([0.4, 3]).on("zoom", e => g.attr("transform", e.transform)));
  // Click empty canvas → close the floating agent card
  svg.on("click", () => hideAgentCard());

  const linkSel = g.append("g").attr("class", "links").selectAll("path");
  const nodeSel = g.append("g").attr("class", "nodes").selectAll("g");

  const sim = d3.forceSimulation()
    .velocityDecay(0.55)   // higher friction → nodes glide to rest, no fast snapping
    .alphaDecay(0.035)     // settle a touch more gradually
    .force("link", d3.forceLink().id(d => d.id).distance(150).strength(0.4))
    .force("charge", d3.forceManyBody().strength(-420))
    .force("center", d3.forceCenter(W / 2, H / 2))
    .force("collision", d3.forceCollide(d => nodeRadius(d) + 26));

  d3Refs = { svg, g, defs, linkSel, nodeSel, sim, W, H };

  sim.on("tick", () => {
    d3Refs.linkSel.attr("d", linkPath);
    d3Refs.nodeSel.attr("transform", d => `translate(${d.x},${d.y})`);
  });

  // Resize handler — keep the world centred without re-randomising layout
  if (!initGraphScaffold._resizeBound) {
    initGraphScaffold._resizeBound = true;
    window.addEventListener("resize", () => {
      const el = document.getElementById("social-graph");
      if (!el || !el.clientWidth || !d3Refs) return;
      d3Refs.W = el.clientWidth; d3Refs.H = el.clientHeight;
      d3Refs.svg.attr("viewBox", `0 0 ${d3Refs.W} ${d3Refs.H}`);
      d3Refs.sim.force("center", d3.forceCenter(d3Refs.W / 2, d3Refs.H / 2));
      d3Refs.sim.alpha(0.1).restart();
    });
  }
}

function updateGraphElements(nodes, links) {
  const { defs, g } = d3Refs;

  // ── Per-node radial gradients (ink-blot / wax-seal fill) ──
  defs.selectAll("radialGradient.node-grad")
    .data(nodes, d => d.id)
    .join(enter => {
      const grad = enter.append("radialGradient")
        .attr("class", "node-grad")
        .attr("id", d => `grad-${d.id}`)
        .attr("cx", "38%").attr("cy", "32%").attr("r", "75%");
      grad.append("stop").attr("class", "s0").attr("offset", "0%");
      grad.append("stop").attr("class", "s1").attr("offset", "55%");
      grad.append("stop").attr("class", "s2").attr("offset", "100%");
      return grad;
    })
    .each(function (d) {
      const sel = d3.select(this);
      sel.select(".s0").attr("stop-color", d.color.light);
      sel.select(".s1").attr("stop-color", d.color.base);
      sel.select(".s2").attr("stop-color", d.color.dark);
    });

  // ── Links (curved ink strokes) — metric driven by active overlay ──
  // Max interaction_count across all links (for normalisation)
  const maxInteractions = Math.max(1, ...links.map(d => d.interaction_count || 0));
  // Current tick (for last-seen fade)
  const currentTick = (typeof agents !== "undefined" && agents.length)
    ? (parseInt(document.getElementById("tick-display")?.textContent) || 0)
    : 0;

  d3Refs.linkSel = g.select(".links").selectAll("path")
    .data(links, d => `${d.source.id ?? d.source}-${d.target.id ?? d.target}`)
    .join("path")
    .attr("fill", "none")
    .attr("stroke-linecap", "round")
    .call(sel => {
      const t = gtrans(sel);
      if (_graphOverlay === "interaction") {
        // Width = normalised interaction count; opacity = familiarity
        t.attr("stroke", "#7d6a4a")
         .attr("stroke-width", d => 0.6 + ((d.interaction_count || 0) / maxInteractions) * 5)
         .attr("stroke-opacity", d => 0.15 + (d.familiarity ?? 0.3) * 0.55);
      } else if (_graphOverlay === "lastseen") {
        // Opacity fades as last interaction recedes; width = trust
        t.attr("stroke", "#7d6a4a")
         .attr("stroke-width", d => 0.8 + d.trust * 4)
         .attr("stroke-opacity", d => {
           if (d.last_interaction_tick == null || currentTick <= 0) return 0.18;
           const age = Math.max(0, currentTick - d.last_interaction_tick);
           return Math.max(0.05, 0.75 - age * 0.06);
         });
      } else if (_graphOverlay === "rumour") {
        // Edges muted; rumour exposure shown as node glow below
        t.attr("stroke", "#7d6a4a")
         .attr("stroke-width", 0.8)
         .attr("stroke-opacity", 0.14);
      } else {
        // Default: trust width, familiarity opacity
        t.attr("stroke", "#7d6a4a")
         .attr("stroke-width", d => 0.8 + d.trust * 4)
         .attr("stroke-opacity", d => 0.18 + (d.familiarity ?? 0.3) * 0.5);
      }
    });

  // ── Nodes ──
  d3Refs.nodeSel = g.select(".nodes").selectAll("g.node")
    .data(nodes, d => d.id)
    .join(enter => {
      const node = enter.append("g")
        .attr("class", "node")
        .style("cursor", "pointer")
        .attr("transform", d => `translate(${d.x},${d.y})`)
        .on("click", (e, d) => { e.stopPropagation(); onNodeClick(d); })
        .call(d3.drag()
          .on("start", (e, d) => { if (!e.active) d3Refs.sim.alphaTarget(0.3).restart(); d.fx = d.x; d.fy = d.y; })
          .on("drag",  (e, d) => { d.fx = e.x; d.fy = e.y; })
          .on("end",   (e, d) => { if (!e.active) d3Refs.sim.alphaTarget(0); d.fx = null; d.fy = null; }));

      node.append("circle").attr("class", "halo");          // memory-health ring
      node.append("circle").attr("class", "seal")           // portrait body
        .attr("filter", "url(#node-shadow)");
      node.append("circle").attr("class", "sel-ring")       // selection indicator
        .attr("fill", "none").attr("stroke-width", 1.5).attr("opacity", 0);
      node.append("text").attr("class", "initial")
        .attr("text-anchor", "middle").attr("dominant-baseline", "central")
        .attr("font-family", "'Cormorant Garamond', Georgia, serif")
        .attr("pointer-events", "none");
      node.append("text").attr("class", "name")
        .attr("text-anchor", "middle")
        .attr("fill", LABEL_FILL)
        .attr("font-family", "'DM Sans', system-ui, sans-serif")
        .attr("font-size", "11px").attr("font-weight", "500")
        .attr("pointer-events", "none");
      return node;
    });

  // Update visual attributes (runs for enter + update).
  // Live-changing props (node fade, halo colour/opacity/dash, seal radius) are
  // *tweened*: when a poll shows fidelity has dropped, the agent visibly fades
  // and its memory-health halo dims over ~700ms. The decay is the thesis, so we
  // animate it rather than snapping.
  d3Refs.nodeSel.each(function (d) {
    const sel = d3.select(this);
    const r = nodeRadius(d);
    const fid = d.avg_fidelity ?? 1;
    const fade = 0.5 + 0.5 * fid;   // forgetful agents fade into the paper
    gtrans(sel).style("opacity", fade);

    // In "rumour" overlay mode: replace the memory-health halo with a
    // rumour-exposure glow — size and colour reflect how many rumours the
    // agent carries. In all other modes: standard fidelity halo.
    if (_graphOverlay === "rumour") {
      const exposure = d.rumour_exposure || 0;
      const glowR    = r + 5 + Math.min(exposure, 6) * 3;
      const glowCol  = exposure === 0 ? "#a09070" : `hsl(${20 - exposure * 4},60%,45%)`;
      sel.select(".halo")
        .attr("fill", "none")
        .attr("stroke-width", exposure === 0 ? 1 : 2.5)
        .call(h => gtrans(h)
          .attr("r", glowR)
          .attr("stroke", glowCol)
          .attr("stroke-opacity", exposure === 0 ? 0.12 : 0.55)
          .attr("stroke-dasharray", null));
    } else {
      sel.select(".halo")
        .attr("fill", "none")
        .attr("stroke-width", 2)
        .call(h => gtrans(h)
          .attr("r", r + 5)
          .attr("stroke", ringColor(fid))
          .attr("stroke-opacity", 0.35 + 0.5 * fid)
          .attr("stroke-dasharray", fid >= 0.5
            ? null
            : `${2 + fid * 8} ${5}`));   // faded memory → dashed halo
    }

    sel.select(".seal")
      .attr("fill", `url(#grad-${d.id})`)
      .attr("stroke", d.color.dark)
      .attr("stroke-width", 1)
      .call(s => gtrans(s).attr("r", r));

    // Mood tint: a faint translucent ring that shifts cool (negative) or warm
    // (positive) with valence. Opacity ~0 when neutral; grows with |valence|.
    // Uses a separate <circle class="mood-ring"> appended once on enter.
    {
      const v = d.valence ?? 0;
      const moodOpacity = Math.abs(v) * 0.30;
      const moodColor = v > 0 ? "#c8a96e" : (v < -0.15 ? "#5a7aaa" : "transparent");
      let moodRing = sel.select(".mood-ring");
      if (moodRing.empty()) {
        moodRing = sel.insert("circle", ".seal").attr("class", "mood-ring")
          .attr("fill", "none").attr("pointer-events", "none");
      }
      gtrans(moodRing)
        .attr("r", r + 8)
        .attr("stroke", moodColor)
        .attr("stroke-width", 3)
        .attr("stroke-opacity", moodOpacity);
    }

    sel.select(".sel-ring").attr("r", r + 10).attr("stroke", d.color.base);

    sel.select(".initial")
      .text((d.name || "?").charAt(0).toUpperCase())
      .attr("font-size", `${r * 0.95}px`)
      .attr("fill", d.color.L > 0.62 ? "#241c10" : "#f7efe0");

    sel.select(".name")
      .text(d.name)
      .attr("dy", `${r + 16}px`);

    sel.classed("is-selected", d.id === selectedAgent);
    sel.select(".sel-ring").attr("opacity", d.id === selectedAgent ? 0.9 : 0);
  });
}

function pulseAgentByName(name) {
  if (!d3Refs || !name) return;
  d3Refs.nodeSel.filter(d => d.name === name).each(function (d) {
    const r = nodeRadius(d);
    d3.select(this).append("circle")
      .attr("class", "ripple")
      .attr("r", r).attr("fill", "none")
      .attr("stroke", d.color.base).attr("stroke-width", 2)
      .attr("opacity", 0.7)
      .transition().duration(900).ease(d3.easeQuadOut)
      .attr("r", r + 22).attr("stroke-width", 0.3).attr("opacity", 0)
      .remove();
  });
}

function onNodeClick(d) {
  selectedAgent = d.id;
  const card = document.getElementById("agent-card");

  updateAgentCard(d);
  document.getElementById("ac-mems").textContent = d.memory_count ?? "—";
  card.hidden = false;

  // Selection ring without recolouring nodes
  if (d3Refs) {
    d3Refs.nodeSel.classed("is-selected", n => n.id === d.id);
    d3Refs.nodeSel.select(".sel-ring").attr("opacity", n => n.id === d.id ? 0.9 : 0);
  }

  document.getElementById("ac-inspect").onclick = () => inspectAgent(d.id);
}

// ── Memory view mode: Thoughts (cards) ⇄ Timeline (decay curves) ──
// Mirrors the Map/Graph lens on Observe. The timeline gets the full section
// so curves have room to breathe instead of being a cramped strip.
let _memMode = "thoughts";        // "thoughts" | "timeline"

function initMemoryMode() {
  const bar       = document.getElementById("mem-mode-bar");
  const thoughtsB = document.getElementById("btn-thoughts-mode");
  const timelineB = document.getElementById("btn-timeline-mode");
  const list      = document.getElementById("memory-list");
  const tlView    = document.getElementById("memory-timeline-view");

  function fadeIn(el) {
    if (REDUCED) return;
    el.classList.remove("lens-in");
    void el.getBoundingClientRect();
    el.classList.add("lens-in");
    el.addEventListener("animationend", () => el.classList.remove("lens-in"), { once: true });
  }

  function setMode(mode) {
    if (mode === _memMode) return;
    _memMode = mode;
    if (mode === "timeline") {
      list.setAttribute("hidden", "");
      tlView.removeAttribute("hidden");
      thoughtsB.classList.remove("active");
      timelineB.classList.add("active");
      // rAF so the container has layout (clientWidth/Height) before we size the SVG
      requestAnimationFrame(() => {
        if (selectedAgent) renderDecayCurveTimeline(selectedAgent);
        fadeIn(tlView);
      });
    } else {
      tlView.setAttribute("hidden", "");
      list.removeAttribute("hidden");
      timelineB.classList.remove("active");
      thoughtsB.classList.add("active");
      fadeIn(list);
    }
  }

  thoughtsB?.addEventListener("click", () => setMode("thoughts"));
  timelineB?.addEventListener("click", () => setMode("timeline"));

  // Re-render the timeline on window resize (it's sized to its container)
  let _rz = null;
  window.addEventListener("resize", () => {
    if (_memMode !== "timeline" || !selectedAgent) return;
    clearTimeout(_rz);
    _rz = setTimeout(() => renderDecayCurveTimeline(selectedAgent), 200);
  });
}

// Full-size, interactive Ebbinghaus decay-curve timeline (D3).
// Each memory is a faint trail from creation (100%) to its real current
// fidelity, with a terminal dot (size = importance, colour = fidelity).
// Hover a dot to highlight its trail and read the memory; click a distorted
// one to open its autopsy.
async function renderDecayCurveTimeline(agentId) {
  const canvas = document.getElementById("memory-timeline");
  const tip    = document.getElementById("timeline-tip");
  const countEl = document.getElementById("timeline-count");
  if (!canvas) return;

  canvas.innerHTML = "";

  let curves;
  try {
    curves = await apiFetch(`/agents/${agentId}/memories/decay_curves`);
  } catch (e) {
    canvas.innerHTML = `<p class="tl-empty">Could not load decay curves.</p>`;
    return;
  }
  if (!curves.length) {
    canvas.innerHTML = `<p class="tl-empty">No memories recorded yet.</p>`;
    if (countEl) countEl.textContent = "";
    return;
  }
  if (countEl) {
    const faded = curves.filter(c => c.current_fidelity < 0.70).length;
    countEl.textContent = `${curves.length} memories · ${faded} below the distortion threshold`;
  }

  const allTicks = curves.flatMap(c => c.curve.map(p => p.tick));
  const minTick  = Math.min(...allTicks);
  const maxTick  = Math.max(...allTicks);

  // Size to the container (full view, not a strip)
  const W   = Math.max(canvas.clientWidth  || 560, 360);
  const H   = Math.max(canvas.clientHeight || 320, 220);
  const PAD = { top: 16, right: 26, bottom: 30, left: 42 };

  const svg = d3.select(canvas).append("svg")
    .attr("width", W).attr("height", H)
    .style("display", "block");

  const xScale = d3.scaleLinear()
    .domain([minTick, Math.max(maxTick, minTick + 1)])
    .range([PAD.left, W - PAD.right]);
  const yScale = d3.scaleLinear().domain([0, 1]).range([H - PAD.bottom, PAD.top]);

  // Horizontal gridlines at 25/50/75/100% — faint, for reading fidelity
  const gridG = svg.append("g").attr("class", "tl-grid");
  [0.25, 0.5, 0.75, 1.0].forEach(v => {
    gridG.append("line")
      .attr("x1", PAD.left).attr("x2", W - PAD.right)
      .attr("y1", yScale(v)).attr("y2", yScale(v))
      .attr("stroke", "oklch(88% 0.008 75)").attr("stroke-width", 0.6);
  });

  // Distortion threshold band at 70% (memories below here are drifting)
  svg.append("line")
    .attr("x1", PAD.left).attr("x2", W - PAD.right)
    .attr("y1", yScale(0.70)).attr("y2", yScale(0.70))
    .attr("stroke", "oklch(60% 0.14 50)")
    .attr("stroke-width", 1).attr("stroke-dasharray", "3 4").attr("opacity", 0.5);

  // Axes
  svg.append("g")
    .attr("transform", `translate(0,${H - PAD.bottom})`)
    .call(d3.axisBottom(xScale)
      .ticks(Math.min(8, Math.max(maxTick - minTick, 1)))
      .tickFormat(d => `t${Math.round(d)}`).tickSize(4))
    .call(g => g.select(".domain").attr("stroke", "oklch(75% 0.012 75)"))
    .call(g => g.selectAll(".tick text")
      .attr("fill", "oklch(52% 0.012 258)").attr("font-size", "9px")
      .attr("font-family", "'JetBrains Mono', monospace").attr("dy", "1.1em"))
    .call(g => g.selectAll(".tick line").attr("stroke", "oklch(78% 0.01 75)"));

  svg.append("g")
    .attr("transform", `translate(${PAD.left},0)`)
    .call(d3.axisLeft(yScale).ticks(4)
      .tickFormat(d => `${Math.round(d * 100)}%`).tickSize(0))
    .call(g => g.select(".domain").remove())
    .call(g => g.selectAll(".tick text")
      .attr("fill", "oklch(52% 0.012 258)").attr("font-size", "9px")
      .attr("font-family", "'JetBrains Mono', monospace").attr("dx", "-0.4em"));

  const lineGen = d3.line()
    .x(p => xScale(p.tick)).y(p => yScale(p.fidelity))
    .curve(d3.curveCatmullRom.alpha(0.5));

  const trailG = svg.append("g").attr("class", "tl-trails");
  const dotG   = svg.append("g").attr("class", "tl-dots");
  const trails = [];   // keep refs so a hovered dot can brighten its trail

  curves.forEach((c, i) => {
    const lastFid = c.curve[c.curve.length - 1]?.fidelity ?? c.current_fidelity;
    const col     = fidelityColor(lastFid);
    const trailW  = 0.6 + (c.importance / 10) * 0.8;
    const trailO  = 0.10 + lastFid * 0.16;

    const path = trailG.append("path")
      .datum(c.curve)
      .attr("fill", "none").attr("stroke", col)
      .attr("stroke-width", trailW).attr("opacity", trailO)
      .attr("stroke-linecap", "round").attr("d", lineGen);
    trails[i] = { sel: path, baseW: trailW, baseO: trailO };

    if (!REDUCED) {
      const len = path.node().getTotalLength();
      path.attr("stroke-dasharray", `${len} ${len}`).attr("stroke-dashoffset", len)
        .transition().duration(550 + (i % 7) * 80).ease(d3.easeQuadOut)
        .attr("stroke-dashoffset", 0);
    }
  });

  curves.forEach((c, i) => {
    const lastPt = c.curve[c.curve.length - 1];
    if (!lastPt) return;
    const lastFid = lastPt.fidelity;
    const col = fidelityColor(lastFid);
    const r   = 3 + (c.importance / 10) * 3;        // 3–6px
    const cx  = xScale(lastPt.tick), cy = yScale(lastFid);
    const distorted = c.distortion_level && c.distortion_level !== "none";

    const dot = dotG.append("g")
      .attr("transform", `translate(${cx},${cy})`)
      .style("cursor", "pointer");   // every dot jumps to its thought

    const circ = dot.append("circle")
      .attr("r", r).attr("fill", col)
      .attr("stroke", "oklch(98% 0.005 75)").attr("stroke-width", 1)
      .attr("opacity", 0.92);

    // Core (traumatic) memories get a distinctive anchor marker:
    // a double ring with a small diamond — the curve that doesn't fall.
    if (c.is_core) {
      dot.insert("circle", "circle")
        .attr("r", r + 5).attr("fill", "none")
        .attr("stroke", "#8a7060").attr("stroke-width", 1.2).attr("opacity", 0.55)
        .attr("stroke-dasharray", "3 2");
      dot.append("path")
        .attr("d", `M0,${-(r+9)} L${r*0.6},0 L0,${r+9} L${-(r*0.6)},0 Z`)
        .attr("fill", "#8a7060").attr("opacity", 0.35);
    }

    // A distorted memory gets a faint outer ring (it has an autopsy to open)
    if (distorted && !c.is_core) {
      dot.insert("circle", "circle")
        .attr("r", r + 3).attr("fill", "none")
        .attr("stroke", col).attr("stroke-width", 0.8).attr("opacity", 0.4);
    }

    // Generous invisible hit area for hovering
    dot.append("circle").attr("r", Math.max(r + 6, 10)).attr("fill", "transparent");

    dot.on("mouseenter", (ev) => {
      // Brighten this memory's trail and dim others
      trails.forEach((t, j) => t.sel.attr("opacity", j === i ? Math.min(0.9, t.baseO + 0.6) : t.baseO * 0.4));
      trails[i] && trails[i].sel.attr("stroke-width", trails[i].baseW + 1.4).raise();
      circ.attr("r", r + 2);
      if (tip) {
        const badge = distorted ? `<span class="tl-tip-badge ${c.distortion_level}">${c.distortion_level}</span>` : "";
        const coreBadge = c.is_core ? `<span class="tl-tip-badge core">core memory</span>` : "";
        tip.innerHTML =
          `<div class="tl-tip-meta">tick ${c.created_tick} · importance ${c.importance} · ` +
          `<b>${Math.round(lastFid * 100)}%</b> fidelity ${badge}${coreBadge}</div>` +
          `<div class="tl-tip-text">${esc(c.content_preview)}…</div>` +
          `<div class="tl-tip-hint">${distorted ? "click → thought + autopsy" : "click → go to this thought"}</div>`;
        positionTip(tip, ev);
        tip.hidden = false;
      }
    });
    dot.on("mousemove", (ev) => { if (tip && !tip.hidden) positionTip(tip, ev); });
    dot.on("mouseleave", () => {
      trails.forEach((t) => t.sel.attr("opacity", t.baseO).attr("stroke-width", t.baseW));
      circ.attr("r", r);
      if (tip) tip.hidden = true;
    });
    dot.on("click", () => {
      // Jump to this memory in the Thoughts view; open its autopsy if distorted.
      if (tip) tip.hidden = true;
      const already = _memMode === "thoughts";
      setMemModeTo("thoughts");
      // Wait for the mode cross-fade to settle before scrolling, so the jump
      // reads as "the page brings that memory to you" rather than a reload.
      setTimeout(() => {
        revealThought(c.id);
        if (distorted) showAutopsy(agentId, c.id, c.distortion_level);
      }, already ? 40 : 300);
    });

    if (!REDUCED) {
      circ.attr("r", 0).transition().delay(350 + (i % 9) * 35)
        .duration(360).ease(d3.easeBackOut.overshoot(1.4)).attr("r", r);
    }
  });
}

// Position the HTML tooltip near the cursor, in coordinates relative to the
// timeline view (the tooltip's offset parent), flipping to stay on-screen.
function positionTip(tip, ev) {
  const view = document.getElementById("memory-timeline-view");
  if (!view) return;
  const rect = view.getBoundingClientRect();
  const x = ev.clientX - rect.left;
  const y = ev.clientY - rect.top;
  const tipW = 230, tipH = tip.offsetHeight || 90;
  let left = x + 16;
  if (left + tipW > rect.width) left = x - tipW - 8;
  let top = y - 10;
  if (top + tipH > rect.height) top = rect.height - tipH - 6;
  tip.style.left = `${Math.max(4, left)}px`;
  tip.style.top  = `${Math.max(4, top)}px`;
}

// Programmatic mode switch used by timeline dot-click → autopsy.
function setMemModeTo(mode) {
  const btn = document.getElementById(mode === "thoughts" ? "btn-thoughts-mode" : "btn-timeline-mode");
  if (btn && mode !== _memMode) btn.click();
}

// Back-compat no-op (older call sites passed memory arrays directly)
function renderTimeline(mems) { window._lastMemories = mems; }

// ── Memory inspector ───────────────────────────────────────────
function fidelityClass(f) {
  if (f >= 0.80) return "high";
  if (f >= 0.60) return "good";
  if (f >= 0.40) return "fading";
  if (f >= 0.20) return "low";
  return "ghost";
}

function fidelityColor(f) {
  if (f >= 0.70) return "oklch(43% 0.11 152)";  // alive green
  if (f >= 0.40) return "oklch(58% 0.155 47)";  // amber
  if (f >= 0.10) return "oklch(52% 0.13 50)";   // rust
  return "oklch(38% 0.09 285)";                  // violet
}

// Thoughts (memory cards) state — paginated so every memory is reachable
// without rendering hundreds of cards at once.
const THOUGHTS_PAGE = 30;
let _thoughts = { agentId: null, mems: [], shown: 0 };

// ── Doctrines (emergent religion surface) ─────────────────────────────────
async function refreshDoctrines() {
  const pane = document.getElementById("doctrine-pane");
  const list = document.getElementById("doctrine-list");
  const countEl = document.getElementById("doctrine-count");
  if (!pane || !list) return;

  let doctrines;
  try { doctrines = await apiFetch("/world/doctrines"); }
  catch (_) { pane.hidden = true; return; }

  if (!doctrines || doctrines.length === 0) {
    pane.hidden = true;
    return;
  }

  pane.hidden = false;
  if (countEl) countEl.textContent = doctrines.length;

  list.innerHTML = doctrines.map(d => {
    const godBadge = d.is_god_attributed
      ? `<span class="doctrine-god-badge" title="Attributed to an unseen force">divine origin</span>`
      : "";
    const ritual = d.ritual_count > 0
      ? `<span class="doctrine-ritual">&#8943; ${d.ritual_count} ritual${d.ritual_count > 1 ? "s" : ""}</span>`
      : "";
    const believers = Array.isArray(d.believers) ? d.believers : [];
    const bCount = believers.length;
    return `<div class="doctrine-item">
      <p class="doctrine-name">${esc(d.name)}${godBadge}</p>
      <p class="doctrine-prop">${esc(d.proposition)}</p>
      <span class="doctrine-meta">tick ${d.formed_tick} · ${bCount} believer${bCount !== 1 ? "s" : ""}${ritual}</span>
    </div>`;
  }).join("");
}

// ── Agent beliefs (Worldview strip) ───────────────────────────────────────
async function loadAgentBeliefs(agentId) {
  const pane = document.getElementById("beliefs-pane");
  const list = document.getElementById("belief-list");
  const countEl = document.getElementById("belief-count");
  if (!pane || !list) return;

  let beliefs;
  try { beliefs = await apiFetch(`/agents/${agentId}/beliefs`); }
  catch (_) { pane.hidden = true; return; }

  if (!beliefs || beliefs.length === 0) {
    pane.hidden = true;
    return;
  }

  pane.hidden = false;
  if (countEl) countEl.textContent = beliefs.length;

  list.innerHTML = beliefs.map(b => {
    const pct = Math.round(b.confidence * 100);
    const barW = Math.max(4, pct);
    const sourceLabel = b.source === "inferred" ? "self"
      : b.source.startsWith("told_by:") ? "heard"
      : b.source;
    return `<div class="belief-item">
      <div class="belief-bar-wrap">
        <div class="belief-bar" style="width:${barW}%"></div>
      </div>
      <p class="belief-prop">${esc(b.proposition)}</p>
      <span class="belief-meta">${pct}% confident · ${sourceLabel}</span>
    </div>`;
  }).join("");
}

async function loadAgentMemories(agentId, highlightText) {
  const list = document.getElementById("memory-list");
  list.innerHTML = `<p class="empty-state" style="font-style:normal">Loading&#8230;</p>`;

  let mems;
  try {
    // Fetch the full set (no 40-cap) so pagination + timeline-jump can reach all.
    mems = await apiFetch(`/agents/${agentId}/memories?limit=1000`);
  } catch (e) {
    list.innerHTML = `<p class="empty-state">Could not load memories.</p>`;
    return;
  }
  if (!mems.length) {
    list.innerHTML = `<p class="empty-state">No memories recorded yet.</p>`;
    return;
  }

  document.getElementById("mem-mode-bar")?.removeAttribute("hidden");
  if (_memMode === "timeline") renderDecayCurveTimeline(agentId);

  list.dataset.agentId = agentId;
  _thoughts = { agentId, mems, shown: 0 };
  list.innerHTML = "";
  renderThoughtsPage();          // first page + "show more"

  if (highlightText) highlightThoughtByText(highlightText);
}

function memoryCardHTML(m, i) {
  const f  = m.fidelity ?? 1;
  const dl = m.distortion_level || "none";
  const fc = fidelityClass(f);
  const isGod     = m.source === "god";
  const isJournal = m.source === "journal";
  const isDist    = dl !== "none";
  const cardClass = isDist ? "is-distorted" : isGod ? "is-god" : "";
  const delay = Math.min(i * 30, 240);
  const distBadge = isDist
    ? `<span class="distortion-tag ${dl}">${dl.toUpperCase()}</span>`
    : isGod ? `<span class="distortion-tag god-planted">GOD</span>`
    : isJournal ? `<span class="distortion-tag journal">journal</span>` : "";
  return `
    <article class="memory-card ${cardClass}${isDist ? " has-autopsy" : ""}"
             id="thought-${esc(m.id)}" data-memory-id="${esc(m.id)}" data-fidelity="${fc}"
             style="animation-delay:${delay}ms"
             ${isDist ? 'role="button" tabindex="0" title="Click to see distortion history"' : ""}>
      <p class="memory-content">${esc(m.content)}</p>
      <footer class="memory-footer">
        <div class="fidelity-bar" title="Fidelity: ${Math.round(f * 100)}%">
          <div class="fidelity-fill" style="width:${f * 100}%;background:${fidelityColor(f)}"></div>
        </div>
        <span class="memory-tick">tick ${m.created_tick}</span>
        ${distBadge}
      </footer>
    </article>`;
}

// Render/append the next page of thought cards + a "show more" control.
// `silent` suppresses the entrance animation — used when expanding pages to
// reach a jumped-to memory, so it doesn't look like the list is reloading.
function renderThoughtsPage(silent = false) {
  const list = document.getElementById("memory-list");
  if (!list || list.dataset.agentId !== _thoughts.agentId) return;

  // Drop any existing "show more" button before appending the next slice
  list.querySelector(".thoughts-more")?.remove();
  list.querySelector(".thoughts-count")?.remove();

  const start = _thoughts.shown;
  const end   = Math.min(start + THOUGHTS_PAGE, _thoughts.mems.length);
  const frag  = document.createElement("div");
  frag.innerHTML = _thoughts.mems.slice(start, end).map((m, i) => memoryCardHTML(m, i)).join("");
  [...frag.children].forEach(c => {
    if (silent) {
      c.style.animation = "none";   // no entrance slide during a jump
    } else if (c.classList && c.classList.contains("memory-card")) {
      // Once the entrance finishes, disable the animation so it does NOT replay
      // when the list is hidden/shown by the Timeline⇄Thoughts toggle (returning
      // from display:none restarts CSS animations — that looked like a reload).
      c.addEventListener("animationend", function onEnter(e) {
        if (e.animationName !== "mem-in") return;
        c.style.animation = "none";
        c.removeEventListener("animationend", onEnter);
      });
    }
    list.appendChild(c);
  });
  _thoughts.shown = end;

  // Wire autopsy on newly-added distorted cards
  list.querySelectorAll(".memory-card.has-autopsy:not([data-wired])").forEach(card => {
    card.setAttribute("data-wired", "1");
    const activate = () => {
      const dl = card.querySelector(".distortion-tag")?.textContent?.toLowerCase() || "distorted";
      showAutopsy(_thoughts.agentId, card.dataset.memoryId, dl);
    };
    card.addEventListener("click", activate);
    card.addEventListener("keydown", e => { if (e.key === "Enter" || e.key === " ") activate(); });
  });

  // Footer: count + show-more
  const count = document.createElement("p");
  count.className = "thoughts-count";
  count.textContent = `Showing ${_thoughts.shown} of ${_thoughts.mems.length} memories`;
  list.appendChild(count);

  if (_thoughts.shown < _thoughts.mems.length) {
    const more = document.createElement("button");
    more.className = "thoughts-more btn-text";
    const remaining = _thoughts.mems.length - _thoughts.shown;
    more.textContent = `Show ${Math.min(THOUGHTS_PAGE, remaining)} more`;
    more.addEventListener("click", () => renderThoughtsPage());
    list.appendChild(more);
  }
}

// Play the highlight glow on a card and remove the class only when the
// animation actually finishes — removing it mid-animation (on a fixed timer)
// snapped the glow off and looked like the card "reloading".
function flashCard(card) {
  if (!card) return;
  card.classList.remove("mem-flash");
  void card.offsetWidth;                 // restart if already flashing
  card.classList.add("mem-flash");
  card.scrollIntoView({ behavior: REDUCED ? "auto" : "smooth", block: "center" });
  const done = (e) => {
    // Only react to the glow's own animation — not the card's entrance (mem-in),
    // which can still be running on a freshly-paginated card.
    if (e && e.animationName && e.animationName !== "mem-flash-glow") return;
    card.classList.remove("mem-flash");
    card.removeEventListener("animationend", done);
  };
  card.addEventListener("animationend", done);
  setTimeout(() => done(), 2200);        // fallback (CSS glow is 2s)
}

// Ensure a memory is rendered (expand pages until it is), then scroll+flash it.
function revealThought(memoryId) {
  const idx = _thoughts.mems.findIndex(m => m.id === memoryId);
  if (idx === -1) return false;
  while (_thoughts.shown <= idx && _thoughts.shown < _thoughts.mems.length) renderThoughtsPage(true);
  const card = document.getElementById(`thought-${memoryId}`);
  if (card) { flashCard(card); return true; }
  return false;
}

function highlightThoughtByText(text) {
  const needle = String(text).slice(0, 40).trim();
  const list = document.getElementById("memory-list");
  // Expand all pages so the match can be found, then scroll to it
  while (_thoughts.shown < _thoughts.mems.length) renderThoughtsPage(true);
  const hit = [...list.querySelectorAll(".memory-card")].find(c =>
    (c.querySelector(".memory-content")?.textContent || "").includes(needle));
  flashCard(hit);
}

// ── Memory autopsy (B3) ───────────────────────────────────────
let _autopsyMemId  = null;   // currently open memory id
let _autopsyAgent  = null;   // agent id it belongs to

async function showAutopsy(agentId, memoryId, distortionLevel) {
  if (_autopsyMemId === memoryId && document.getElementById("autopsy-panel") && !document.getElementById("autopsy-panel").hidden) {
    hideAutopsy();
    return;
  }
  _autopsyMemId = memoryId;
  _autopsyAgent = agentId;

  const panel    = document.getElementById("autopsy-panel");
  const timeline = document.getElementById("autopsy-timeline");
  const sub      = document.getElementById("autopsy-sub");
  if (!panel) return;

  if (sub) sub.textContent = `Tracing distortion history… (${distortionLevel})`;
  timeline.innerHTML = `<p class="empty-state" style="font-style:normal;padding:0.5rem 0">Loading&#8230;</p>`;
  reveal(panel);

  let trace;
  try {
    trace = await apiFetch(`/agents/${agentId}/memories/${memoryId}/trace`);
  } catch (e) {
    timeline.innerHTML = `<p class="empty-state">Could not load trace.</p>`;
    return;
  }

  if (!trace.revisions || !trace.revisions.length) {
    if (sub) sub.textContent = `${distortionLevel} — no revision history recorded yet`;
    timeline.innerHTML = `<p class="empty-state">No distortion revisions stored. (Memory was distorted before autopsy tracking was added.)</p>`;
    return;
  }

  if (sub) sub.textContent = `${trace.revisions.length} distortion step${trace.revisions.length === 1 ? "" : "s"} recorded`;

  timeline.innerHTML = trace.revisions.map((rev, i) => {
    const fidBefore = Math.round((rev.fidelity_before || 1) * 100);
    const fidAfter  = Math.round((rev.fidelity_after  || 1) * 100);
    const stageCol  = {
      drift: "var(--rumour)", misattribute: "var(--decay)", conflate: "var(--god)",
    }[rev.stage] || "var(--ink-muted)";
    return `
      <div class="autopsy-step">
        <div class="autopsy-step-meta">
          <span class="autopsy-tag" style="color:${stageCol}">${esc(rev.stage)}</span>
          <span class="autopsy-tick">tick ${rev.tick}</span>
          <span class="autopsy-fid">${fidBefore}% → ${fidAfter}%</span>
        </div>
        <div class="autopsy-diff">
          <p class="autopsy-before"><span class="autopsy-label">Before:</span> ${esc(rev.content_before)}</p>
          <p class="autopsy-after"><span class="autopsy-label">After:</span> ${esc(rev.content_after)}</p>
        </div>
      </div>`;
  }).join("");
}

function hideAutopsy() {
  _autopsyMemId = null;
  dismiss(document.getElementById("autopsy-panel"));
}

function initAutopsyClose() {
  document.getElementById("autopsy-close")?.addEventListener("click", hideAutopsy);
}

// ── Rumour tracker ─────────────────────────────────────────────
let _rumourSig = "";
let _knownRumourIds = new Set();

async function refreshRumours() {
  let rumours;
  try { rumours = await apiFetch("/rumors"); }
  catch (e) { return; }

  const countEl = document.getElementById("rumour-count");
  if (countEl) {
    countEl.textContent = rumours.length
      ? `${rumours.length} active`
      : "none";
  }

  const list = document.getElementById("rumour-list");
  if (!list) return;

  if (!rumours.length) {
    list.innerHTML = `<p class="empty-state">No rumours circulating yet.</p>`;
    _rumourSig = ""; _knownRumourIds = new Set();
    return;
  }

  // Skip the rebuild when nothing changed (content + hops + selection):
  // avoids destroying selection state and re-animating cards every 15s poll.
  const sig = rumours.map(r => `${r.id}:${r.hops}:${r.current_content}`).join("|")
            + `#${selectedRumour || ""}`;
  if (sig === _rumourSig) return;
  _rumourSig = sig;

  const prevIds = _knownRumourIds;
  _knownRumourIds = new Set(rumours.map(r => r.id));

  list.innerHTML = rumours.map(r => `
    <article
      class="rumour-card${r.id === selectedRumour ? " selected" : ""}${prevIds.has(r.id) ? "" : " is-new"}"
      data-rumour="${esc(r.id)}"
      role="button"
      tabindex="0"
      aria-pressed="${r.id === selectedRumour}"
    >
      <p class="rumour-text">${esc(r.current_content)}</p>
      <p class="rumour-meta">
        <span>via ${esc(r.origin_agent)}</span>
        <span>tick ${r.origin_tick}</span>
        <span>${r.hops} hop${r.hops === 1 ? "" : "s"}</span>
        <span>${r.believers.length} believer${r.believers.length === 1 ? "" : "s"}</span>
      </p>
    </article>
  `).join("");

  list.querySelectorAll(".rumour-card").forEach(card => {
    const activate = () => openRumourDetail(card.dataset.rumour);
    card.addEventListener("click", activate);
    card.addEventListener("keydown", e => { if (e.key === "Enter" || e.key === " ") activate(); });
  });
}

// Drift score → colour for lineage / belief rendering.
// 0 = identical (ink-blue) → 0.5 = amber → 1 = rust (heavily mutated)
function driftColor(score) {
  if (score <= 0.1)  return "oklch(42% 0.11 258)";  // ink-blue (barely changed)
  if (score <= 0.35) return "oklch(58% 0.155 47)";  // amber
  if (score <= 0.65) return "oklch(52% 0.13 50)";   // rust
  return "oklch(38% 0.09 285)";                      // violet (unrecognisable)
}
function driftLabel(score) {
  if (score <= 0.1)  return "unchanged";
  if (score <= 0.35) return "altered";
  if (score <= 0.65) return "warped";
  return "unrecognisable";
}

// Open the rumour-detail modal (Lineage + Beliefs tabs). Clean HTML — no cramped
// aside, no garbled SVG text.
let _rumourDetailData = null;   // { lineage, beliefs, rumour }

async function openRumourDetail(rumourId) {
  selectedRumour = rumourId;
  document.querySelectorAll(".rumour-card").forEach(c => {
    const active = c.dataset.rumour === rumourId;
    c.classList.toggle("selected", active);
    c.setAttribute("aria-pressed", active);
  });

  const overlay  = document.getElementById("rumour-overlay");
  const originEl  = document.getElementById("rumour-detail-origin");
  const lineageEl = document.getElementById("rd-panel-lineage");
  const beliefsEl = document.getElementById("rd-panel-beliefs");
  if (!overlay) return;

  showRumourTab("lineage");
  lineageEl.innerHTML = `<p class="empty-state" style="font-style:normal;padding:1rem 0">Loading lineage&#8230;</p>`;
  beliefsEl.innerHTML = "";
  overlay.classList.remove("hidden");

  let lineage = [], beliefs = null;
  try { lineage = await apiFetch(`/rumors/${rumourId}/lineage`); } catch (_) {}
  try { beliefs = await apiFetch(`/rumors/${rumourId}/beliefs`); } catch (_) {}
  _rumourDetailData = { lineage, beliefs };

  if (originEl && beliefs) {
    originEl.textContent = beliefs.original ? `"${clip(beliefs.original, 140)}"` : "";
  }
  renderLineagePanel(lineageEl, lineage);
  renderBeliefsPanel(beliefsEl, beliefs);
}

// Clean HTML vertical lineage — each hop a row with drift colour + %.
function renderLineagePanel(el, chain) {
  if (!chain || !chain.length) {
    el.innerHTML = `<p class="empty-state">No hops recorded yet.</p>`;
    return;
  }
  const rows = chain.map((hop, i) => {
    const isOrigin = i === 0;
    const score = hop.drift_score ?? 0;
    const col   = isOrigin ? "oklch(38% 0.09 285)" : driftColor(score);
    const meta  = isOrigin
      ? `origin &#8226; ${esc(agentName(hop.to) || hop.to || "?")} &#8226; tick ${hop.tick ?? "?"}`
      : `${esc(agentName(hop.from) || hop.from || "?")} &#8594; ${esc(agentName(hop.to) || hop.to || "?")}`
        + ` &#8226; tick ${hop.tick ?? "?"} &#8226; <span style="color:${col}">${driftLabel(score)} ${Math.round(score * 100)}%</span>`;
    return `
      <div class="ln-hop${isOrigin ? " is-origin" : ""}">
        <div class="ln-rail"><span class="ln-dot" style="background:${col}"></span></div>
        <div class="ln-body">
          <p class="ln-meta">${meta}</p>
          <p class="ln-text">${esc(hop.content || "")}</p>
        </div>
      </div>`;
  }).join("");
  const legend = `
    <div class="ln-legend">
      <span class="tl-key"><i class="ln-swatch" style="background:oklch(42% 0.11 258)"></i>unchanged</span>
      <span class="tl-key"><i class="ln-swatch" style="background:oklch(58% 0.155 47)"></i>altered</span>
      <span class="tl-key"><i class="ln-swatch" style="background:oklch(52% 0.13 50)"></i>warped</span>
      <span class="tl-key"><i class="ln-swatch" style="background:oklch(38% 0.09 285)"></i>unrecognisable</span>
    </div>`;
  el.innerHTML = `<div class="ln-chain">${rows}</div>${chain.length > 1 ? legend : ""}`;
}

function renderBeliefsPanel(el, data) {
  if (!data || !data.believers || !data.believers.length) {
    el.innerHTML = `<p class="empty-state">No believers recorded yet.</p>`;
    return;
  }
  el.innerHTML = `
    <p class="belief-original"><span class="belief-label">Original</span> ${esc(data.original)}</p>
    <div class="belief-cards">
      ${data.believers.map(b => {
        const nm = esc(agentName(b.agent_id) || b.agent_name || b.agent_id);
        if (!b.memory) return `
          <div class="belief-card belief-unknown">
            <p class="belief-name">${nm}</p>
            <p class="belief-content empty-state">No matching memory found.</p>
          </div>`;
        const f  = b.memory.fidelity ?? 1;
        const dl = b.memory.distortion_level || "none";
        const badge = dl !== "none" ? `<span class="distortion-tag ${dl}">${dl.toUpperCase()}</span>` : "";
        return `
          <div class="belief-card" data-fidelity="${fidelityClass(f)}">
            <div class="belief-card-head">
              <p class="belief-name">${nm}</p>
              <div class="fidelity-bar" title="${Math.round(f * 100)}% fidelity">
                <div class="fidelity-fill" style="width:${f * 100}%;background:${fidelityColor(f)}"></div>
              </div>
              ${badge}
            </div>
            <p class="belief-content">${esc(b.memory.content)}</p>
            <p class="belief-tick">tick ${b.memory.created_tick}</p>
          </div>`;
      }).join("")}
    </div>`;
}

function showRumourTab(tab) {
  document.getElementById("rd-tab-lineage")?.classList.toggle("active", tab === "lineage");
  document.getElementById("rd-tab-beliefs")?.classList.toggle("active", tab === "beliefs");
  const lp = document.getElementById("rd-panel-lineage");
  const bp = document.getElementById("rd-panel-beliefs");
  if (lp) lp.hidden = tab !== "lineage";
  if (bp) bp.hidden = tab !== "beliefs";
}

function closeRumourDetail() {
  const overlay = document.getElementById("rumour-overlay");
  if (overlay) overlay.classList.add("hidden");
  selectedRumour = null;
  document.querySelectorAll(".rumour-card").forEach(c => {
    c.classList.remove("selected");
    c.setAttribute("aria-pressed", "false");
  });
}

function initRumourDetail() {
  document.getElementById("rumour-detail-close")?.addEventListener("click", closeRumourDetail);
  document.getElementById("rumour-overlay")?.addEventListener("click", e => {
    if (e.target.id === "rumour-overlay") closeRumourDetail();
  });
  document.getElementById("rd-tab-lineage")?.addEventListener("click", () => showRumourTab("lineage"));
  document.getElementById("rd-tab-beliefs")?.addEventListener("click", () => showRumourTab("beliefs"));
}

// ── Event stream — DB polling (daemon-compatible) ──────────────
// The daemon bypasses the FastAPI server, so SSE queue is never filled
// by daemon ticks. We poll GET /world/events instead.

// Single source of truth: a deduped in-memory log, populated only by the poll
// (which has stable row ids). SSE just nudges the poll, so the same event can
// never render twice. Rendered grouped by tick, newest-first.
let _eventLog          = [];        // normalized events
let _eventIds          = new Set(); // dedup by row id
let _renderedEventIds  = new Set(); // which already animated in
let _evSeq             = 0;
let _eventsEverRendered = false;
const MAX_EVENTS = 200;
const EV_HIDDEN  = new Set(["movement", "heartbeat"]);  // too noisy for the stream

const EV_TYPE_LABELS = {
  dialogue: "talk", town_meeting: "meet", movement_intent: "walk", distortion: "warp",
  consolidation: "memo", god: "god", god_whisper: "god", journal: "journal",
  movement: "move", rumor: "rumour",
  message_sent: "letter", message_delivered: "recv",
  doctrine: "doctrine", generation: "birth",
};

function normalizeDbEvent(row) {
  let meta = {};
  try { meta = JSON.parse(row.metadata || "{}"); } catch (_) {}
  let participants = [];
  try { participants = JSON.parse(row.participants || "[]"); } catch (_) {}
  return {
    id:       row.id,
    type:     row.event_type,
    tick:     row.tick ?? 0,
    speaker:  meta.speaker  || "",
    listener: meta.listener || "",
    agent:    meta.agent    || "",
    participants,
    content:  row.content   || "",
    meta,
    seq:      _evSeq++,
  };
}

// Render a God intervention cleanly from its metadata, with resolved names.
function godEventHTML(ev) {
  const m = ev.meta || {};
  const p = ev.participants || [];
  const sign = (n) => (n > 0 ? `+${n.toFixed(2)}` : n.toFixed(2));
  switch (m.type) {
    case "nudge": {
      const a = agentName(p[0]), b = agentName(p[1]);
      const parts = [];
      if (m.delta_trust)     parts.push(`trust ${sign(m.delta_trust)}`);
      if (m.delta_affection) parts.push(`affection ${sign(m.delta_affection)}`);
      return `nudged <strong>${esc(a)}</strong> &harr; <strong>${esc(b)}</strong>`
           + (parts.length ? ` <span class="ev-godmeta">${parts.join(" · ")}</span>` : "");
    }
    case "scarcity":
      return `decreed scarcity of <strong>${esc(m.resource || "a resource")}</strong>`
           + (m.severity != null ? ` <span class="ev-godmeta">severity ${Math.round(m.severity * 100)}%</span>` : "");
    case "whisper":
      return `whispered to <strong>${esc(agentName(p[0]))}</strong>: ${esc(clip(m.content || "", 100))}`;
    case "plant_rumor":
      return `planted a rumour via <strong>${esc(agentName(p[0]))}</strong>: ${esc(clip(m.content || "", 90))}`;
    case "introduce_stranger":
      return `introduced a stranger: <strong>${esc(agentName(m.agent_id) || agentName(p[0]))}</strong>`;
    default:
      // Fall back to the stored text, stripped of the "[GOD] " prefix
      return esc(clip((ev.content || "").replace(/^\[GOD\]\s*/, ""), 110));
  }
}

// Resolve an agent id OR name → display name. Never returns "undefined".
function agentName(token) {
  if (!token) return "";
  const a = agents.find(x => x.id === token || x.name === token);
  return a ? a.name : String(token);
}

async function loadNewEvents() {
  let rows;
  try {
    // tick_from-1 so same-tick events that arrive across polls aren't missed;
    // dedup by id handles the overlap.
    rows = await apiFetch(`/world/events?tick_from=${Math.max(lastEventTick - 1, 0)}&limit=200`);
  } catch (_) { return; }

  const newOnes = [];
  for (const row of rows) {
    if (!row.id || _eventIds.has(row.id)) continue;
    _eventIds.add(row.id);
    const ev = normalizeDbEvent(row);
    _eventLog.push(ev);
    newOnes.push(ev);
    if (ev.tick > lastEventTick) lastEventTick = ev.tick;
  }
  if (!newOnes.length) return;

  // Live side-effects fire once, only for genuinely new events
  newOnes.forEach(fireEventSideEffects);

  // Keep only the most recent MAX_EVENTS
  _eventLog.sort((a, b) => a.tick - b.tick || a.seq - b.seq);
  if (_eventLog.length > MAX_EVENTS) {
    const dropped = _eventLog.splice(0, _eventLog.length - MAX_EVENTS);
    dropped.forEach(e => { _eventIds.delete(e.id); _renderedEventIds.delete(e.id); });
  }
  renderEventStream();
}

function fireEventSideEffects(ev) {
  if (ev.type === "dialogue") {
    pulseAgentByName(agentName(ev.speaker)); pulseAgentByName(agentName(ev.listener));
    pulseAgentOnMap(agentName(ev.speaker)); pulseAgentOnMap(agentName(ev.listener));
    if (ev.content) spawnWisp(agentName(ev.speaker), ev.content);
  } else if (ev.type === "town_meeting") {
    (ev.meta?.participants || []).forEach(pid => {
      const nm = agentName(pid);
      if (nm) { pulseAgentByName(nm); pulseAgentOnMap(nm); }
    });
  } else if (ev.type === "journal") {
    pulseAgentByName(agentName(ev.agent)); pulseAgentOnMap(agentName(ev.agent));
  } else if (ev.type === "distortion") {
    spawnDistortionRipple(agentName(ev.agent || ev.speaker));
  }
  if (ev.meta && ev.meta.type === "scarcity") {
    const sev = ev.meta.severity ?? 0.5;
    showScarcity(`${ev.meta.resource || "A resource"} is growing scarce` +
      (sev >= 0.7 ? " — crisis" : sev >= 0.4 ? " — worsening" : ""));
  }
}

function eventBodyHTML(ev) {
  switch (ev.type) {
    case "dialogue":
      return `<strong>${esc(agentName(ev.speaker))}</strong> to <strong>${esc(agentName(ev.listener))}</strong>: ${esc(clip(ev.content, 110))}`;
    case "town_meeting":
      return `<strong>Town meeting</strong> at ${esc((ev.meta?.location || "").replace(/_/g, " "))}: ${esc(clip(ev.content, 100))}`;
    case "movement_intent":
      return esc(ev.content || "");
    case "god":
      return godEventHTML(ev);
    case "god_whisper":
      return `whispered to <strong>${esc(agentName(ev.agent))}</strong>: ${esc(clip(ev.content, 110))}`;
    case "journal":
      return `<strong>${esc(agentName(ev.agent) || "Someone")}</strong> writes: ${esc(clip(ev.content, 110))}`;
    case "distortion": {
      const n = ev._count && ev._count > 1 ? ` <span class="ev-count">×${ev._count}</span>` : "";
      return `${esc(clip(ev.content, 110))}${n}`;
    }
    case "message_sent": {
      const s = agentName(ev.meta?.sender || ev.participants?.[0] || "");
      const r = agentName(ev.meta?.recipient || ev.participants?.[1] || "");
      return `<strong>${esc(s)}</strong> &#x2709; <strong>${esc(r)}</strong>: ${esc(clip(ev.content, 90))}`;
    }
    case "message_delivered":
      return esc(clip(ev.content, 110));
    case "doctrine": {
      const name = ev.meta?.name || "a doctrine";
      return `<strong>Doctrine formed:</strong> &ldquo;${esc(name)}&rdquo;`;
    }
    case "generation":
      return esc(clip(ev.content, 110));
    default:
      return esc(clip(ev.content, 110));
  }
}

function buildEventItem(ev, animate) {
  const label = EV_TYPE_LABELS[ev.type] || (ev.type || "").slice(0, 4);
  const item = document.createElement("div");
  item.className = `event-item ${ev.type || ""}`;
  item.dataset.eid = ev.id;
  if (!animate) item.style.animation = "none";   // settled — no flash on boot/re-render
  item.innerHTML =
    `<span class="ev-body"><span class="ev-type">${label}</span>${eventBodyHTML(ev)}</span>`;

  const token = ev.speaker || ev.agent || ev.listener || "";
  const agentId = resolveAgentId(token) || resolveAgentId(agentName(token));
  if (agentId) {
    item.classList.add("clickable");
    item.setAttribute("role", "button");
    item.tabIndex = 0;
    item.title = "Inspect this memory";
    const go = () => {
      if (ev.type === "dialogue" && ev.speaker && ev.listener) {
        showCausalThread(agentName(ev.speaker), agentName(ev.listener), ev.content || "");
      }
      inspectAgent(agentId, ev.content || "");
    };
    item.addEventListener("click", go);
    item.addEventListener("keydown", e => {
      if (e.key === "Enter" || e.key === " ") { e.preventDefault(); go(); }
    });
  }
  return item;
}

// Collapse runs of the same noisy event (distortion) for the same agent within
// a tick into one row with a ×N count — keeps the stream from being a wall of
// near-identical "X's memory distorted" lines.
const EV_COLLAPSIBLE = new Set(["distortion"]);
function collapseEvents(ordered) {
  const out = [];
  const byKey = new Map();   // tick|type|agent → first row in `out`
  for (const ev of ordered) {
    if (EV_COLLAPSIBLE.has(ev.type)) {
      const key = `${ev.tick}|${ev.type}|${ev.agent}`;
      const lead = byKey.get(key);
      if (lead) { lead._count++; continue; }   // fold into the first occurrence
      const row = Object.assign({}, ev, { _count: 1 });
      byKey.set(key, row);
      out.push(row);
    } else {
      out.push(Object.assign({}, ev, { _count: 1 }));
    }
  }
  return out;
}

// Render the stream grouped by tick (newest first). Only genuinely-new items
// animate; everything else renders settled, so polls/boot never flash.
function renderEventStream() {
  const list = document.getElementById("event-list");
  if (!list) return;
  const visible = _eventLog.filter(e => !EV_HIDDEN.has(e.type));
  if (!visible.length) return;

  const ordered = collapseEvents(
    visible.slice().sort((a, b) => b.tick - a.tick || b.seq - a.seq)
  );

  list.innerHTML = "";
  let lastTick = null, animated = 0;
  ordered.forEach(ev => {
    if (ev.tick !== lastTick) {
      lastTick = ev.tick;
      const div = document.createElement("div");
      div.className = "ev-tick-divider";
      div.innerHTML = `<span>tick ${ev.tick}</span>`;
      list.appendChild(div);
    }
    const isNew   = _eventsEverRendered && !_renderedEventIds.has(ev.id);
    const animate = isNew && !REDUCED && animated < 12;   // cap the cascade
    const item = buildEventItem(ev, animate);
    if (animate) item.style.animationDelay = `${Math.min(animated++ * 60, 480)}ms`;
    list.appendChild(item);
    _renderedEventIds.add(ev.id);
  });
  _eventsEverRendered = true;
}

// ── Event stream (SSE) — liveness signal only; it nudges the poll ──
let _evPollTimer = null;
function scheduleEventPoll() {
  clearTimeout(_evPollTimer);
  _evPollTimer = setTimeout(() => loadNewEvents(), 250);
}

// ── Consequence graph ──────────────────────────────────────────────────────
const CAUSAL_NODE_COLORS = {
  god:        { fill: "oklch(88% 0.05 50)",  stroke: "oklch(50% 0.08 50)"  },
  dialogue:   { fill: "oklch(88% 0.03 240)", stroke: "oklch(45% 0.07 240)" },
  distortion: { fill: "oklch(86% 0.07 30)",  stroke: "oklch(45% 0.10 30)"  },
  rumour:     { fill: "oklch(87% 0.06 55)",  stroke: "oklch(45% 0.10 55)"  },
  doctrine:   { fill: "oklch(87% 0.04 90)",  stroke: "oklch(40% 0.07 90)"  },
  generation: { fill: "oklch(88% 0.03 170)", stroke: "oklch(40% 0.06 170)" },
  message:    { fill: "oklch(88% 0.03 280)", stroke: "oklch(40% 0.06 280)" },
  journal:    { fill: "oklch(90% 0.02 75)",  stroke: "oklch(55% 0.03 75)"  },
  consolidation: { fill: "oklch(90% 0.01 75)", stroke: "oklch(55% 0.02 75)" },
};
const CAUSAL_DEFAULT_COLOR = { fill: "oklch(90% 0.01 75)", stroke: "oklch(60% 0.02 75)" };

let _causalData = null;

async function openCausalGraph() {
  const overlay = document.getElementById("causal-overlay");
  if (!overlay) return;
  overlay.classList.remove("hidden");

  try {
    _causalData = await apiFetch("/world/consequence_graph?max_nodes=120");
  } catch (e) {
    console.warn("Consequence graph failed:", e);
    return;
  }
  renderCausalGraph(_causalData);
}

function renderCausalGraph(data) {
  const svg = document.getElementById("causal-graph");
  if (!svg || !data) return;
  const W = svg.clientWidth || 800;
  const H = svg.clientHeight || 420;

  const d3svg = d3.select(svg);
  d3svg.selectAll("*").remove();
  d3svg.attr("viewBox", `0 0 ${W} ${H}`);

  const g = d3svg.append("g");
  d3svg.call(d3.zoom().scaleExtent([0.25, 3]).on("zoom", e => g.attr("transform", e.transform)));

  // Arrow marker
  d3svg.append("defs").append("marker")
    .attr("id", "causal-arrow").attr("viewBox", "0 -4 8 8")
    .attr("refX", 12).attr("refY", 0)
    .attr("markerWidth", 6).attr("markerHeight", 6)
    .attr("orient", "auto")
    .append("path").attr("d", "M0,-4L8,0L0,4").attr("fill", "#a09070").attr("opacity", 0.6);

  const nodes = (data.nodes || []).map(n => ({ ...n }));
  const links = (data.edges || []).map(e => ({ ...e }));
  const nodeById = new Map(nodes.map(n => [n.id, n]));

  // Force simulation — keep it calm (low alpha, gentle forces)
  const sim = d3.forceSimulation(nodes)
    .force("link", d3.forceLink(links).id(d => d.id).distance(80).strength(0.4))
    .force("charge", d3.forceManyBody().strength(-150))
    .force("center", d3.forceCenter(W / 2, H / 2))
    .force("collision", d3.forceCollide(22))
    .velocityDecay(0.5)
    .alphaDecay(0.04);

  const link = g.append("g").selectAll("line")
    .data(links).join("line")
    .attr("stroke", "#a09070").attr("stroke-opacity", 0.45)
    .attr("stroke-width", 1.2)
    .attr("marker-end", "url(#causal-arrow)");

  const node = g.append("g").selectAll("g")
    .data(nodes).join("g")
    .style("cursor", "pointer")
    .call(d3.drag()
      .on("start", (e, d) => { if (!e.active) sim.alphaTarget(0.2).restart(); d.fx = d.x; d.fy = d.y; })
      .on("drag",  (e, d) => { d.fx = e.x; d.fy = e.y; })
      .on("end",   (e, d) => { if (!e.active) sim.alphaTarget(0); d.fx = null; d.fy = null; }));

  node.append("circle")
    .attr("r", d => d.type === "god" ? 11 : d.type === "doctrine" ? 10 : 7)
    .attr("fill", d => (CAUSAL_NODE_COLORS[d.type] || CAUSAL_DEFAULT_COLOR).fill)
    .attr("stroke", d => (CAUSAL_NODE_COLORS[d.type] || CAUSAL_DEFAULT_COLOR).stroke)
    .attr("stroke-width", 1.2);

  node.append("title").text(d => `[${d.type}] tick ${d.tick}\n${d.label}`);

  node.append("text")
    .attr("dy", "1.6em").attr("text-anchor", "middle")
    .attr("font-family", "'DM Sans', system-ui, sans-serif")
    .attr("font-size", "9px").attr("fill", "#5a4a2a").attr("pointer-events", "none")
    .text(d => clip(d.label, 18));

  sim.on("tick", () => {
    link
      .attr("x1", d => d.source.x).attr("y1", d => d.source.y)
      .attr("x2", d => d.target.x).attr("y2", d => d.target.y);
    node.attr("transform", d => `translate(${d.x},${d.y})`);
  });
}

function initCausalGraph() {
  const btn = document.getElementById("btn-causal");
  const close = document.getElementById("causal-close");
  const overlay = document.getElementById("causal-overlay");

  btn?.addEventListener("click", openCausalGraph);
  close?.addEventListener("click", () => overlay?.classList.add("hidden"));
  overlay?.addEventListener("click", e => {
    if (e.target === overlay) overlay.classList.add("hidden");
  });
}

// ── Replay scrubber ────────────────────────────────────────────────────────
// When the world has snapshots (tick >= SNAPSHOT_INTERVAL=5), a horizontal
// slider appears below the lens bar in Observe. Dragging it renders the
// historical map/graph state from the nearest snapshot. "Live" position
// (max) returns to real-time polling.

let _replayTicks = [];        // sorted list of snapshot ticks
let _replayMode = false;      // true while slider is not at max (live)
let _replayDebounce = null;

async function initReplayScrubber() {
  const bar = document.getElementById("replay-bar");
  const slider = document.getElementById("replay-slider");
  const tickLabel = document.getElementById("replay-tick-label");
  if (!bar || !slider) return;

  // Load available ticks
  try {
    const data = await apiFetch("/world/snapshots");
    _replayTicks = data.ticks || [];
  } catch (_) { return; }

  if (_replayTicks.length < 2) return;   // not enough history yet

  bar.removeAttribute("hidden");
  slider.min = 0;
  slider.max = _replayTicks.length;   // max = "live"
  slider.value = _replayTicks.length; // start at live

  slider.addEventListener("input", () => {
    const idx = parseInt(slider.value, 10);
    const isLive = idx >= _replayTicks.length;
    _replayMode = !isLive;

    const liveLabel = bar.querySelector(".replay-label");
    if (liveLabel) liveLabel.textContent = isLive ? "Live" : "Replay";

    if (isLive) {
      if (tickLabel) tickLabel.textContent = "";
      // Return to live — force a full refresh
      refreshWorldState();
      return;
    }

    const tick = _replayTicks[idx];
    if (tickLabel) tickLabel.textContent = `tick ${tick}`;

    // Debounce rapid dragging
    clearTimeout(_replayDebounce);
    _replayDebounce = setTimeout(() => renderReplaySnapshot(tick), 80);
  });
}

async function renderReplaySnapshot(tick) {
  let snap;
  try { snap = await apiFetch(`/world/snapshot/${tick}`); }
  catch (_) { return; }

  // Temporarily patch the agents array for the map/graph renderers
  const savedAgents = agents;
  agents = (snap.agents || []).map(a => ({
    id: a.id, name: a.name,
    current_location: a.location,
    avg_fidelity: a.avg_fidelity ?? 1,
    memory_count: a.memory_count ?? 0,
    valence: a.valence ?? 0,
    arousal: a.arousal ?? 0.5,
    personality: savedAgents.find(x => x.id === a.id)?.personality || {},
  }));

  // Patch _locationMap agent lists
  const locMap = {};
  for (const a of agents) locMap[a.current_location] = [...(locMap[a.current_location] || []), a.id];
  _locationMap = _locationMap.map(loc => ({ ...loc, agents: locMap[loc.name] || [] }));

  if (_mapMode === "village") {
    renderVillageAgents();
  } else {
    // For graph, patch rels into nodeById
    for (const a of agents) {
      const node = nodeById.get(a.id);
      if (node) {
        node.avg_fidelity = a.avg_fidelity;
        node.valence = a.valence;
      }
    }
    if (d3Refs) {
      updateGraphElements(
        [...nodeById.values()],
        (snap.relationships || []).map(r => ({
          source: r.a, target: r.b,
          trust: r.trust, familiarity: r.familiarity,
          interaction_count: 0, last_interaction_tick: null,
        }))
      );
    }
  }

  agents = savedAgents;  // restore live data
}

// Refresh the replay scrubber tick list after each world state poll
async function refreshReplayScrubber() {
  const slider = document.getElementById("replay-slider");
  const bar = document.getElementById("replay-bar");
  if (!slider || _replayMode) return;   // don't update while user is scrubbing
  try {
    const data = await apiFetch("/world/snapshots");
    _replayTicks = data.ticks || [];
    if (_replayTicks.length >= 2) {
      if (bar) bar.removeAttribute("hidden");
      slider.max = _replayTicks.length;
      slider.value = _replayTicks.length;  // keep at live
    }
  } catch (_) {}
}

function initSSE() {
  const dot = document.getElementById("sse-dot");
  const es  = new EventSource("/events/stream");
  es.onopen  = () => { dot.classList.add("connected");    dot.title = "Event stream connected"; };
  es.onerror = () => { dot.classList.remove("connected"); dot.title = "Event stream disconnected"; };
  es.onmessage = e => {
    let ev; try { ev = JSON.parse(e.data); } catch (_) { return; }
    if (ev.type === "heartbeat") return;
    if (ev.tick) setTick(ev.tick);
    // Don't render from SSE directly (no stable id → would duplicate the poll).
    // Just nudge the poll, which dedupes by id.
    scheduleEventPoll();
  };
}

// ── God console ────────────────────────────────────────────────
function populateAgentSelects() {
  const opts = agents.map(a => `<option value="${esc(a.id)}">${esc(a.name)}</option>`).join("");
  ["w-agent", "ru-agent", "nu-a", "nu-b"].forEach(id => {
    const el = document.getElementById(id);
    if (el) el.innerHTML = opts;
  });
}

function initGodConsole() {
  // Range live values
  [
    ["w-importance", "w-importance-val"],
    ["w-valence",    "w-valence-val"],
    ["sc-severity",  "sc-severity-val"],
    ["nu-trust",     "nu-trust-val"],
    ["nu-affection", "nu-affection-val"],
  ].forEach(([rangeId, valId]) => {
    const range = document.getElementById(rangeId);
    const val   = document.getElementById(valId);
    if (range && val) {
      val.textContent = range.value;   // initialise the readout
      range.addEventListener("input", () => { val.textContent = range.value; });
    }
  });

  // Whisper
  document.getElementById("btn-whisper")?.addEventListener("click", async () => {
    const agent   = document.getElementById("w-agent")?.value;
    const content = document.getElementById("w-content")?.value.trim();
    if (!agent || !content) return;
    const state = await apiFetch("/world/state");
    await post("/god/whisper", {
      agent_id: agent, content, tick: state.tick,
      importance:        +document.getElementById("w-importance").value,
      emotional_valence: +document.getElementById("w-valence").value,
    });
    document.getElementById("w-content").value = "";
    flashDone(document.getElementById("btn-whisper"));
    await loadNewEvents();   // shows the real, name-resolved god event (no dup)
    if (selectedAgent === agent) loadAgentMemories(agent);
  });

  // Scarcity
  document.getElementById("btn-scarcity")?.addEventListener("click", async (e) => {
    const resource = document.getElementById("sc-resource")?.value.trim();
    if (!resource) return;
    const sev = +document.getElementById("sc-severity").value;
    const state = await apiFetch("/world/state");
    await post("/god/scarcity", { resource, tick: state.tick, severity: sev });
    document.getElementById("sc-resource").value = "";
    showScarcity(`${resource} is growing scarce` +
      (sev >= 0.7 ? " — crisis" : sev >= 0.4 ? " — worsening" : ""));
    flashDone(e.currentTarget);
    await refreshWorldState();   // refreshes state + pulls the new event
  });

  // Nudge
  document.getElementById("btn-nudge")?.addEventListener("click", async () => {
    const a = document.getElementById("nu-a")?.value;
    const b = document.getElementById("nu-b")?.value;
    if (!a || !b || a === b) return;
    const state = await apiFetch("/world/state");
    await post("/god/nudge", {
      agent_a: a, agent_b: b, tick: state.tick,
      delta_trust:     +document.getElementById("nu-trust").value,
      delta_affection: +document.getElementById("nu-affection").value,
    });
    flashDone(document.getElementById("btn-nudge"));
    await loadNewEvents();
    await refreshGraph();
  });

  // Plant rumour
  document.getElementById("btn-rumor")?.addEventListener("click", async () => {
    const origin  = document.getElementById("ru-agent")?.value;
    const content = document.getElementById("ru-content")?.value.trim();
    if (!origin || !content) return;
    const state = await apiFetch("/world/state");
    await post("/god/rumor", { origin_agent: origin, content, tick: state.tick });
    document.getElementById("ru-content").value = "";
    flashDone(document.getElementById("btn-rumor"));
    await loadNewEvents();
    await refreshRumours();
  });

  // Introduce stranger
  document.getElementById("btn-introduce")?.addEventListener("click", async () => {
    const name = document.getElementById("in-name")?.value.trim();
    if (!name) return;
    const state = await apiFetch("/world/state");
    const goals = (document.getElementById("in-goals")?.value || "")
      .split(",").map(s => s.trim()).filter(Boolean);
    await post("/god/introduce", {
      name, tick: state.tick,
      backstory: document.getElementById("in-backstory")?.value.trim() || "",
      goals,
    });
    document.getElementById("in-name").value      = "";
    document.getElementById("in-backstory").value = "";
    document.getElementById("in-goals").value     = "";
    flashDone(document.getElementById("btn-introduce"));
    await refreshWorldState();   // new agent appears on map/graph + event shows
  });
}

// Esc closes the topmost open surface: digest → rumour detail → autopsy → card
function initEscToClose() {
  document.addEventListener("keydown", (e) => {
    if (e.key !== "Escape") return;
    const digest = document.getElementById("digest-overlay");
    if (digest && !digest.classList.contains("hidden")) { hideDigest(); return; }
    const rumour = document.getElementById("rumour-overlay");
    if (rumour && !rumour.classList.contains("hidden")) { closeRumourDetail(); return; }
    const autopsy = document.getElementById("autopsy-panel");
    if (autopsy && !autopsy.hidden) { hideAutopsy(); return; }
    hideAgentCard();
  });
}

// Brief green success pulse on a god/tick button after a successful action
function flashDone(btn) {
  if (!btn || REDUCED) return;
  btn.classList.remove("done");
  void btn.offsetWidth;
  btn.classList.add("done");
  setTimeout(() => btn.classList.remove("done"), 900);
}

// ── Manual tick ────────────────────────────────────────────────
function initTickButton() {
  const btn = document.getElementById("btn-tick");
  btn?.addEventListener("click", async () => {
    btn.classList.add("loading");
    btn.textContent = "Running…";
    try {
      const result = await post("/world/tick", {});
      setTick(result.tick);
      flashDone(btn);
      // refreshWorldState() pulls the new events from the DB (deduped, with
      // proper agent names) and updates the map — no manual per-event feed,
      // which previously double-rendered and showed "undefined writes:".
      await refreshWorldState();
    } catch (e) {
      console.error("Tick failed:", e);
    } finally {
      btn.classList.remove("loading");
      btn.textContent = "Run tick";
    }
  });
}

// ── Digest ("while you were away") ────────────────────────────
function initDigest() {
  const close   = document.getElementById("digest-close");
  const overlay = document.getElementById("digest-overlay");

  close?.addEventListener("click", hideDigest);
  overlay?.addEventListener("click", e => {
    if (e.target === overlay) hideDigest();
  });
}

function showDigest() {
  const overlay = document.getElementById("digest-overlay");
  if (!overlay) return;
  overlay.classList.remove("digest-closing");
  overlay.classList.remove("hidden");   // base fade-in / box-in replay on display
}

function hideDigest() {
  const overlay = document.getElementById("digest-overlay");
  const tick = document.getElementById("tick-display")?.textContent;
  if (tick && tick !== "—") localStorage.setItem(LAST_TICK_KEY, tick);
  stopDigestLoading();
  if (!overlay) return;
  if (REDUCED) { overlay.classList.add("hidden"); return; }
  // Play the close animation (backdrop fade + box settle down), then hide.
  overlay.classList.add("digest-closing");
  let done = false;
  const finish = () => {
    if (done) return;
    done = true;
    overlay.classList.add("hidden");
    overlay.classList.remove("digest-closing");
  };
  (overlay.querySelector(".digest-box") || overlay)
    .addEventListener("animationend", finish, { once: true });
  setTimeout(finish, 340);
}

// Animated "the chronicle is being written" loading state
const DIGEST_PHRASES = [
  "Gathering the village's recollections",
  "Tracing who spoke to whom",
  "Folding rumour into record",
  "Reconciling half-remembered things",
  "Letting the ink settle",
  "Composing the chronicle",
];
let _digestTimer = null;

function startDigestLoading(el) {
  if (!el) return;
  let i = 0;
  const render = () => {
    el.innerHTML =
      `<span class="digest-loading">` +
        `<span class="digest-loading-line">${esc(DIGEST_PHRASES[i % DIGEST_PHRASES.length])}</span>` +
        `<span class="digest-dots"><i>.</i><i>.</i><i>.</i></span>` +
      `</span><div class="digest-quill" aria-hidden="true"></div>`;
    i++;
  };
  render();
  stopDigestLoading();
  if (!REDUCED) _digestTimer = setInterval(render, 1600);
}

function stopDigestLoading() {
  if (_digestTimer) { clearInterval(_digestTimer); _digestTimer = null; }
}

async function maybeShowDigest(currentTick) {
  const lastSeen = parseInt(localStorage.getItem(LAST_TICK_KEY) || "0", 10);
  if (currentTick <= lastSeen || currentTick === 0) return;
  const gap = currentTick - lastSeen;
  if (gap < 2) return;

  const ticksEl     = document.getElementById("digest-ticks");
  const narrativeEl = document.getElementById("digest-narrative");

  if (ticksEl) ticksEl.textContent = `Ticks ${lastSeen} to ${currentTick} — ${gap} steps while you were away`;
  startDigestLoading(narrativeEl);
  showDigest();

  try {
    const data = await apiFetch(`/world/digest?from_tick=${lastSeen}`);
    stopDigestLoading();
    if (narrativeEl) {
      narrativeEl.innerHTML = `<span class="digest-reveal"></span>`;
      narrativeEl.firstChild.textContent = data.narrative;
    }
  } catch (e) {
    stopDigestLoading();
    if (narrativeEl) narrativeEl.textContent = "(Could not generate digest — check that the API server is running.)";
  }
}


// ── Causal threads (C4) ───────────────────────────────────────
// When an event is clicked in the stream, draw a causal thread on the village
// map between the participants, and highlight the involved agent seals.
// The thread fades after 4 seconds without blocking interaction.

let _causalTimer = null;

function showCausalThread(speakerName, listenerName, label) {
  if (!_mapRefs || _mapMode !== "village") return;
  const wispLayer = _mapRefs.g.select(".map-layer-wisps");

  // Resolve positions of speaker and listener seals on the map
  // Resolve by name OR id (speaker tokens may be UUID or display name)
  const agentLayer = _mapRefs.g.select(".map-layer-agents");
  const speakerSel = agentLayer.selectAll("g.map-agent")
    .filter(d => d.name === speakerName || d.id === speakerName);
  const listenerSel = agentLayer.selectAll("g.map-agent")
    .filter(d => d.name === listenerName || d.id === listenerName);

  if (speakerSel.empty() || listenerSel.empty()) return;
  const speakerNode = speakerSel.datum();
  const listenerNode = listenerSel.datum();
  if (!speakerNode || !listenerNode) return;

  // Draw a faint thread between them
  const thread = wispLayer.append("line")
    .attr("class", "causal-thread")
    .attr("x1", speakerNode.tx).attr("y1", speakerNode.ty)
    .attr("x2", listenerNode.tx).attr("y2", listenerNode.ty)
    .attr("stroke", "oklch(42% 0.11 258)")
    .attr("stroke-width", 1.2)
    .attr("stroke-dasharray", "4 3")
    .attr("opacity", 0.7)
    .attr("pointer-events", "none");

  // Label in the midpoint
  const mx = (speakerNode.tx + listenerNode.tx) / 2;
  const my = (speakerNode.ty + listenerNode.ty) / 2 - 10;
  const threadLabel = wispLayer.append("text")
    .attr("class", "causal-thread-label")
    .attr("x", mx).attr("y", my)
    .attr("text-anchor", "middle")
    .attr("font-family", "'Cormorant Garamond', Georgia, serif")
    .attr("font-size", "9px")
    .attr("fill", "oklch(42% 0.11 258)")
    .attr("opacity", 0.75)
    .attr("pointer-events", "none")
    .text(label ? label.slice(0, 30) : "");

  // Also pulse both agents
  pulseAgentOnMap(speakerName);
  pulseAgentOnMap(listenerName);

  // Fade and remove after 4s
  clearTimeout(_causalTimer);
  _causalTimer = setTimeout(() => {
    thread.transition().duration(1000).attr("opacity", 0).remove();
    threadLabel.transition().duration(1000).attr("opacity", 0).remove();
  }, 3500);
}


// ── What-if branching ─────────────────────────────────────────
function initWhatIf() {
  const changeSelect = document.getElementById("wi-change");
  const btn = document.getElementById("btn-whatif");
  const resultEl = document.getElementById("whatif-result");
  const resultBody = document.getElementById("whatif-result-body");

  // Range read-outs
  const rangeIds = [
    ["wi-importance", "wi-imp-val"],
    ["wi-valence",    "wi-val-val"],
    ["wi-trust",      "wi-trust-val"],
    ["wi-severity",   "wi-sev-val"],
  ];
  rangeIds.forEach(([rid, vid]) => {
    const r = document.getElementById(rid);
    const v = document.getElementById(vid);
    if (r && v) {
      r.addEventListener("input", () => { v.textContent = parseFloat(r.value).toFixed(1); });
    }
  });

  // Show/hide param blocks based on change type
  changeSelect?.addEventListener("change", () => {
    ["whisper", "nudge", "plant_rumor", "scarcity"].forEach(t => {
      const el = document.getElementById(`wi-params-${t}`);
      if (el) el.hidden = changeSelect.value !== t;
    });
  });

  // Populate agent selects from current agents array
  function populateAgentSelects() {
    ["wi-agent", "wi-agent-a", "wi-agent-b", "wi-rumor-agent"].forEach(id => {
      const sel = document.getElementById(id);
      if (!sel) return;
      const prev = sel.value;
      sel.innerHTML = agents.map(a => `<option value="${esc(a.id)}">${esc(a.name)}</option>`).join("");
      if (prev) sel.value = prev;
    });

    // Prefill fork tick with current tick
    const tickEl = document.getElementById("wi-tick");
    const displayed = parseInt(document.getElementById("tick-display")?.textContent || "0", 10);
    if (tickEl && !isNaN(displayed) && displayed > 0) tickEl.value = Math.max(0, displayed - 5);
  }

  // Populate once agents are loaded
  document.addEventListener("agents-loaded", populateAgentSelects);

  btn?.addEventListener("click", async () => {
    btn.disabled = true;
    btn.textContent = "Simulating…";
    if (resultEl) resultEl.hidden = true;

    const changeType = changeSelect?.value || "none";
    const change = { type: changeType };

    if (changeType === "whisper") {
      change.agent_id = document.getElementById("wi-agent")?.value || "";
      change.content = document.getElementById("wi-content")?.value || "Something strange is happening.";
      change.importance = parseFloat(document.getElementById("wi-importance")?.value || "7");
      change.emotional_valence = parseFloat(document.getElementById("wi-valence")?.value || "-0.7");
    } else if (changeType === "nudge") {
      change.agent_a = document.getElementById("wi-agent-a")?.value || "";
      change.agent_b = document.getElementById("wi-agent-b")?.value || "";
      change.delta_trust = parseFloat(document.getElementById("wi-trust")?.value || "-0.5");
    } else if (changeType === "plant_rumor") {
      change.agent_id = document.getElementById("wi-rumor-agent")?.value || "";
      change.content = document.getElementById("wi-rumor-content")?.value || "Something happened last night.";
    } else if (changeType === "scarcity") {
      change.resource = document.getElementById("wi-resource")?.value || "grain";
      change.severity = parseFloat(document.getElementById("wi-severity")?.value || "0.6");
    }

    const forkTick = parseInt(document.getElementById("wi-tick")?.value || "0", 10);
    const simTicks = parseInt(document.getElementById("wi-ticks")?.value || "10", 10);

    try {
      const result = await post("/world/whatif", {
        fork_tick: forkTick,
        change,
        simulate_ticks: simTicks,
      });
      if (resultEl && resultBody) {
        resultEl.hidden = false;
        renderWhatIfResult(result, resultBody);
      }
    } catch (e) {
      if (resultEl && resultBody) {
        resultEl.hidden = false;
        resultBody.innerHTML = `<p style="color:var(--decay)">Error: ${esc(String(e))}</p>`;
      }
    } finally {
      btn.disabled = false;
      btn.textContent = "Run what-if";
    }
  });
}

function renderWhatIfResult(r, el) {
  if (!r || !r.diff) { el.textContent = "No result."; return; }
  const diff = r.diff;
  const keys = ["arc", "emergence", "distortion_rate", "mean_trust", "rumour_count",
                 "belief_count", "doctrine_count", "god_attribution_rate", "proto_myth"];

  const rows = keys.map(k => {
    const d = diff[k];
    if (!d) return "";
    const delta = d.delta;
    const sign = delta > 0 ? "+" : "";
    const deltaStr = delta === null ? "" : ` (${sign}${typeof delta === "number" ? delta.toFixed(3) : delta})`;
    const changed = delta !== null && delta !== 0;
    return `<tr class="${changed ? "wi-changed" : ""}">
      <td class="wi-key">${esc(k.replace(/_/g, " "))}</td>
      <td class="wi-base">${d.baseline}</td>
      <td class="wi-fork">${d.forked}${deltaStr}</td>
    </tr>`;
  }).filter(Boolean).join("");

  el.innerHTML = `
    <p class="wi-meta">Fork tick: ${r.fork_tick} · Change: <strong>${esc(r.change?.type || "none")}</strong> · Simulated ${r.simulate_ticks} ticks</p>
    <table class="wi-table">
      <thead><tr><th>Metric</th><th>Real world</th><th>What-if world</th></tr></thead>
      <tbody>${rows}</tbody>
    </table>`;
}

// ── Boot ───────────────────────────────────────────────────────
(async function init() {
  // Tab nav
  document.querySelectorAll(".nav-tab").forEach(tab => {
    tab.addEventListener("click", () => showView(tab.dataset.view));
  });

  initDigest();
  initMemoryMode();
  initTickButton();
  initGodConsole();
  initWhatIf();
  initRumourDetail();
  initWorldControl();
  initEscToClose();
  initMapLensToggle();
  initGraphOverlay();
  initAutopsyClose();
  initReplayScrubber();
  initCausalGraph();
  initSSE();

  await refreshWorldState();

  const currentTick = parseInt(
    document.getElementById("tick-display")?.textContent || "0", 10
  );
  // Fire-and-forget: the digest's LLM narrative can be slow on a long-running
  // world; it populates its overlay when ready and must not block boot.
  maybeShowDigest(currentTick);

  // Pre-load up to 50 recent events so stream isn't empty on arrival
  await loadNewEvents();

  await refreshWorldStatus();
  await refreshArc();

  setInterval(refreshWorldState, POLL_INTERVAL);
  setInterval(refreshWorldStatus, 5_000);   // run/pause + cadence + budget + spend feel live
  setInterval(refreshArc, 30_000);          // narrative arc updates slowly

  // Test hook — lets E2E force a refresh deterministically instead of waiting
  // out the poll interval. Harmless in production; exposes no privileged state.
  window.__lethe = {
    refreshWorldState, loadNewEvents, refreshRumours, refreshWorldStatus,
    refreshArc, showView, refreshMap,
  };
})();
