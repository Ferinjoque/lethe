"""Thin shim so agents.models can call mood description without importing world.mood."""
from ..world.mood import mood_description  # noqa: F401 — re-exported
