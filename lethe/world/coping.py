"""Coping mechanism model.

Agents develop psychological defense and coping strategies shaped by personality
and experience. Coping style affects behaviour — how they respond to stress,
whether they seek or avoid social contact, how they process difficulty.

This is the 'tragedy of human condition' mechanised: agents don't choose their
coping style. It emerges from their personality + what happened to them.

Styles (loosely based on Lazarus/Folkman + psychodynamic taxonomy):
  approach    — confront problems directly, seek information, initiate contact
  avoidance   — withdraw from triggering situations, isolate when stressed
  displacement — redirect negative emotion onto safer targets (gossip, blame)
  sublimation  — channel distress into constructive behaviour (journaling, reflection)
  none         — no dominant strategy (balanced, or not yet formed)

Behavioural effects in tick.py:
  approach:     +25% directed-visit chance; seeks the source of distress
  avoidance:    -50% directed-visit chance; lower dialogue initiation when unhappy
  displacement: +40% rumour-spread chance; higher mood damage passed to listeners
  sublimation:  +50% journal-entry chance; +20% belief-extraction rate in consolidation

Style derivation from Big Five (deterministic, no LLM):
  high conscientiousness + low neuroticism → approach
  high neuroticism + low extraversion       → avoidance
  high neuroticism + low agreeableness      → displacement
  high openness + moderate conscientiousness → sublimation
  otherwise                                  → none

Style can shift after trauma:
  If valence drops below -0.7 (severe distress):
    - approach agents may shift toward avoidance
    - sublimation agents may shift toward displacement
  Recovery (valence > 0.3 sustained) can shift back.
"""
from __future__ import annotations

COPING_STYLES = ("approach", "avoidance", "displacement", "sublimation", "none")

# Behavioural multipliers per style
VISIT_CHANCE_MULT = {
    "approach":     1.25,
    "avoidance":    0.50,
    "displacement": 0.80,
    "sublimation":  0.90,
    "none":         1.00,
}

RUMOUR_SPREAD_MULT = {
    "approach":     1.00,
    "avoidance":    0.70,
    "displacement": 1.40,
    "sublimation":  0.80,
    "none":         1.00,
}

JOURNAL_CHANCE_MULT = {
    "approach":     1.00,
    "avoidance":    1.10,
    "displacement": 0.70,
    "sublimation":  1.50,
    "none":         1.00,
}

CONTAGION_SENT_MULT = {
    # How much of the speaker's mood bleeds to the listener
    "approach":     1.00,
    "avoidance":    0.70,   # avoidant agents hold back
    "displacement": 1.30,   # displaced agents spread their mood
    "sublimation":  0.90,
    "none":         1.00,
}


def derive_coping_style(personality: dict) -> str:
    """Compute coping style from Big Five traits deterministically."""
    c = float(personality.get("conscientiousness", 0.5))
    n = float(personality.get("neuroticism", 0.5))
    e = float(personality.get("extraversion", 0.5))
    a = float(personality.get("agreeableness", 0.5))
    o = float(personality.get("openness", 0.5))

    # Score each style; highest wins
    scores = {
        "approach":     (c - 0.5) * 2 + (0.5 - n) * 2,
        "avoidance":    (n - 0.5) * 2 + (0.5 - e) * 1.5,
        "displacement": (n - 0.5) * 2 + (0.5 - a) * 2,
        "sublimation":  (o - 0.5) * 2 + (c - 0.4) * 1,
    }
    best = max(scores, key=lambda k: scores[k])
    # Only assign if the score is meaningfully above zero (otherwise "none")
    if scores[best] < 0.15:
        return "none"
    return best


def coping_description(style: str) -> str:
    """One sentence injected into the LLM system prompt."""
    return {
        "approach":     "When troubled, you tend to confront problems directly and seek answers.",
        "avoidance":    "When troubled, you tend to withdraw, go quiet, and avoid what hurts.",
        "displacement": "When troubled, you tend to redirect your frustration onto others or talk about it excessively.",
        "sublimation":  "When troubled, you tend to channel your feelings into reflection, writing, or constructive work.",
        "none":         "",
    }.get(style, "")


def maybe_shift_coping(
    current_style: str,
    valence: float,
    resilience: float,
) -> str:
    """Trauma can destabilise coping style; recovery can restore it.

    Severe distress (valence < -0.7) with low resilience may shift style.
    Returns the (possibly unchanged) new style.
    """
    if resilience > 0.55:
        return current_style   # resilient agents keep their strategies

    if valence < -0.7:
        # Trauma can push approach → avoidance, sublimation → displacement
        if current_style == "approach":
            return "avoidance"
        if current_style == "sublimation":
            return "displacement"
    elif valence > 0.3:
        # Recovery can restore: avoidance → approach, displacement → sublimation
        if current_style == "avoidance":
            return "approach"
        if current_style == "displacement":
            return "sublimation"

    return current_style
