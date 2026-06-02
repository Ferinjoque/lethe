"""Mood model — valence/arousal dynamics for agents.

Each agent carries:
  valence  (-1..1): hedonic tone, decays toward a personality-set baseline
  arousal  (0..1):  activation level, decays toward 0.5
  base_valence: stable resting point derived from Big Five traits

Mood affects:
  - Memory retrieval: mood-congruent memories score slightly higher (ACT-R bias)
  - LLM prompt: agent's current emotional state is injected into system prompt
  - Emotional contagion: mood bleeds across dialogue weighted by familiarity
  - Trait feedback: mood below -0.8 for sustained ticks can nudge neuroticism up

Math is deterministic — no LLM calls.
"""
from __future__ import annotations

from dataclasses import dataclass


# ── Baseline computation ─────────────────────────────────────────────────────

def compute_base_valence(personality: dict) -> float:
    """Stable resting valence from Big Five traits.

    High agreeableness and low neuroticism → positive baseline.
    High neuroticism → negative, volatile baseline.
    Range roughly -0.45 .. +0.45.
    """
    a = float(personality.get("agreeableness", 0.5))
    n = float(personality.get("neuroticism", 0.5))
    e = float(personality.get("extraversion", 0.5))
    # Neuroticism pulls hard toward negative; agreeableness + extraversion lift it
    base = 0.30 * a + 0.15 * e - 0.45 * n
    return max(-0.45, min(0.45, base))


# ── Per-tick decay ───────────────────────────────────────────────────────────

def decay_mood(
    valence: float,
    arousal: float,
    base_valence: float,
    neuroticism: float,
) -> tuple[float, float]:
    """Pull mood toward resting baseline one tick.

    Neurotic agents swing back faster but also more volatilely.
    Returns (new_valence, new_arousal).
    """
    # Decay rate: 5–10% per tick toward baseline
    val_rate = 0.05 + 0.05 * neuroticism
    new_valence = valence + (base_valence - valence) * val_rate

    # Arousal always decays toward 0.5 (neutral activation)
    aro_rate = 0.08
    new_arousal = arousal + (0.5 - arousal) * aro_rate

    return (
        max(-1.0, min(1.0, new_valence)),
        max(0.0,  min(1.0, new_arousal)),
    )


# ── Event perturbations ──────────────────────────────────────────────────────

@dataclass
class MoodDelta:
    valence: float = 0.0
    arousal: float = 0.0


# Named event perturbations — keep small so mood changes are gradual
MOOD_EVENTS: dict[str, MoodDelta] = {
    "dialogue_trusted":    MoodDelta(valence=+0.06, arousal=+0.05),
    "dialogue_neutral":    MoodDelta(valence=+0.02, arousal=+0.02),
    "dialogue_distrusted": MoodDelta(valence=-0.08, arousal=+0.08),
    "heard_rumour":        MoodDelta(valence=-0.10, arousal=+0.12),
    "distortion":          MoodDelta(valence=-0.05, arousal=+0.05),
    "town_meeting":        MoodDelta(valence=+0.04, arousal=+0.10),
    "consolidation":       MoodDelta(valence=+0.03, arousal=-0.05),
    "trauma":              MoodDelta(valence=-0.30, arousal=+0.25),
    "scarcity":            MoodDelta(valence=-0.15, arousal=+0.15),
}


def apply_event(
    valence: float,
    arousal: float,
    event_key: str,
    intensity: float = 1.0,
    resilience: float = 0.0,
) -> tuple[float, float]:
    """Apply a named mood event at given intensity, buffered by resilience.

    Resilience reduces the impact of negative events up to 40%.
    Positive events are unaffected by resilience (good things still feel good).
    """
    delta = MOOD_EVENTS.get(event_key, MoodDelta())
    effective_intensity = intensity
    if delta.valence < 0 and resilience > 0:
        effective_intensity = intensity * (1.0 - resilience * 0.4)
    new_val = valence + delta.valence * effective_intensity
    new_aro = arousal + delta.arousal * effective_intensity
    return (
        max(-1.0, min(1.0, new_val)),
        max(0.0,  min(1.0, new_aro)),
    )


def build_resilience(
    current_resilience: float,
    recent_valence_avg: float,
    survived_trauma: bool = False,
) -> float:
    """Resilience grows slowly through surviving hardship and positive periods.

    - Survived trauma with moderate mood: +0.02 (small growth from endurance)
    - Positive recent valence average: +0.01
    - Never exceeds 0.85 (nobody is invulnerable)
    """
    growth = 0.0
    if survived_trauma and recent_valence_avg > -0.5:
        growth += 0.02   # endured something hard without breaking
    if recent_valence_avg > 0.1:
        growth += 0.01   # stable positive period
    return min(0.85, current_resilience + growth)


# ── Emotional contagion ──────────────────────────────────────────────────────

def contagion(
    listener_valence: float,
    listener_arousal: float,
    speaker_valence: float,
    speaker_arousal: float,
    familiarity: float,
) -> tuple[float, float]:
    """Partially transfer speaker mood to listener, weighted by familiarity.

    More familiar pairs influence each other more strongly.
    """
    strength = 0.06 + 0.06 * familiarity   # 6–12% per interaction
    new_val = listener_valence + (speaker_valence - listener_valence) * strength
    new_aro = listener_arousal + (speaker_arousal - listener_arousal) * strength * 0.5
    return (
        max(-1.0, min(1.0, new_val)),
        max(0.0,  min(1.0, new_aro)),
    )


# ── Mood → text description (for LLM system prompt) ─────────────────────────

def mood_description(valence: float, arousal: float) -> str:
    """Natural-language summary injected into the agent's system prompt."""
    if valence >= 0.4:
        tone = "You are in genuinely good spirits"
    elif valence >= 0.15:
        tone = "You feel reasonably content"
    elif valence >= -0.15:
        tone = "Your mood is flat and neutral"
    elif valence >= -0.4:
        tone = "You feel uneasy and irritable"
    else:
        tone = "You are in a dark, suspicious mood — trust comes hard"

    if arousal >= 0.75:
        energy = "and agitated"
    elif arousal >= 0.55:
        energy = "and alert"
    elif arousal <= 0.3:
        energy = "and subdued"
    else:
        energy = ""

    parts = [tone]
    if energy:
        parts.append(energy)
    return ", ".join(parts) + "."


# ── Trait drift from sustained negative mood ─────────────────────────────────

def maybe_drift_neuroticism(
    valence: float,
    neuroticism: float,
    importance: float = 5.0,
    resilience: float = 0.0,
) -> float:
    """If a traumatic memory drops mood very low, nudge neuroticism upward.

    Resilience significantly buffers personality drift — hard-won stability
    is not easily undone. Returns the (possibly unchanged) new neuroticism.
    """
    if valence > -0.7:
        return neuroticism
    if resilience >= 0.7:
        return neuroticism   # highly resilient agents don't break
    # Scale by trauma severity; resilience halves the drift
    drift = 0.02 * (importance / 10.0) * (1.0 - resilience * 0.5)
    return min(1.0, neuroticism + drift)
