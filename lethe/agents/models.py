"""Agent model — personality, goals, mood, and prompt-building."""
from __future__ import annotations

import json
from dataclasses import dataclass, field


@dataclass
class Personality:
    """Big-Five-inspired trait bundle (0–1 scale)."""
    openness: float = 0.5
    conscientiousness: float = 0.5
    extraversion: float = 0.5
    agreeableness: float = 0.5
    neuroticism: float = 0.5

    def to_dict(self) -> dict[str, float]:
        return {
            "openness": self.openness,
            "conscientiousness": self.conscientiousness,
            "extraversion": self.extraversion,
            "agreeableness": self.agreeableness,
            "neuroticism": self.neuroticism,
        }

    @classmethod
    def from_dict(cls, d: dict) -> "Personality":
        return cls(**{k: float(v) for k, v in d.items() if k in cls.__dataclass_fields__})

    def describe(self) -> str:
        """Natural-language summary for LLM system prompts."""
        parts = []
        if self.openness > 0.7:
            parts.append("curious and imaginative")
        elif self.openness < 0.3:
            parts.append("practical and set in your ways")

        if self.extraversion > 0.7:
            parts.append("outgoing and talkative")
        elif self.extraversion < 0.3:
            parts.append("reserved and introverted")

        if self.agreeableness > 0.7:
            parts.append("warm and cooperative")
        elif self.agreeableness < 0.3:
            parts.append("competitive and skeptical of others")

        if self.neuroticism > 0.7:
            parts.append("prone to anxiety and mood swings")
        elif self.neuroticism < 0.3:
            parts.append("emotionally stable and calm")

        return ", ".join(parts) if parts else "balanced and adaptable"


@dataclass
class Agent:
    """A world inhabitant."""
    id: str
    name: str
    personality: Personality = field(default_factory=Personality)
    goals: list[str] = field(default_factory=list)
    backstory: str = ""
    current_location: str = "town_square"
    state: str = "idle"   # idle | talking | thinking | sleeping

    # Affective state — updated every tick by mood.py (deterministic, no LLM cost)
    valence: float = 0.0      # -1..1: hedonic tone (negative = uneasy/suspicious)
    arousal: float = 0.5      # 0..1: activation level
    base_valence: float = 0.0  # stable baseline, derived from personality

    # Resilience — earned by surviving difficulty; buffers future mood damage
    resilience: float = 0.2   # 0..1

    # Coping style — how the agent responds to stress (derives from Big Five)
    coping_style: str = "none"  # approach | avoidance | displacement | sublimation | none

    # Birth tick — for developmental staging (youth phase in first YOUTH_TICKS)
    birth_tick: int = 0

    def system_prompt(self, memories_text: str = "") -> str:
        """Build the LLM system prompt for this agent, including mood and coping style."""
        from .mood_prompt import mood_description  # lazy import to avoid circular
        from ..world.coping import coping_description
        goals_str = "; ".join(self.goals) if self.goals else "survive and find meaning"
        mem_block = f"\n\nYour memories (most relevant first):\n{memories_text}" if memories_text else ""
        mood_block = f"\nYour current emotional state: {mood_description(self.valence, self.arousal)}"
        coping_block = ""
        if self.coping_style and self.coping_style != "none":
            desc = coping_description(self.coping_style)
            if desc:
                coping_block = f"\n{desc}"
        return (
            f"You are {self.name}. You are {self.personality.describe()}.\n"
            f"Your goals: {goals_str}.\n"
            f"Your backstory: {self.backstory or 'An ordinary person in a small town.'}"
            f"{mood_block}"
            f"{coping_block}"
            f"{mem_block}\n\n"
            "Respond in character. Be concise (1–3 sentences). "
            "Do not break character or mention you are an AI."
        )

    def to_db_row(self) -> dict:
        return {
            "id": self.id,
            "name": self.name,
            "personality": json.dumps(self.personality.to_dict()),
            "goals": json.dumps(self.goals),
            "current_location": self.current_location,
            "state": self.state,
            "valence": self.valence,
            "arousal": self.arousal,
            "base_valence": self.base_valence,
            "resilience": self.resilience,
            "coping_style": self.coping_style,
            "birth_tick": self.birth_tick,
        }

    @classmethod
    def from_db_row(cls, row) -> "Agent":
        keys = row.keys() if hasattr(row, "keys") else []
        return cls(
            id=row["id"],
            name=row["name"],
            personality=Personality.from_dict(json.loads(row["personality"] or "{}")),
            goals=json.loads(row["goals"] or "[]"),
            current_location=row["current_location"] or "town_square",
            state=row["state"] or "idle",
            valence=float(row["valence"]) if "valence" in keys and row["valence"] is not None else 0.0,
            arousal=float(row["arousal"]) if "arousal" in keys and row["arousal"] is not None else 0.5,
            base_valence=float(row["base_valence"]) if "base_valence" in keys and row["base_valence"] is not None else 0.0,
            resilience=float(row["resilience"]) if "resilience" in keys and row["resilience"] is not None else 0.2,
            coping_style=row["coping_style"] if "coping_style" in keys and row["coping_style"] else "none",
            birth_tick=int(row["birth_tick"]) if "birth_tick" in keys and row["birth_tick"] is not None else 0,
        )
