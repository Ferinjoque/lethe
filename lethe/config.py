from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_prefix="LETHE_", env_file=".env", extra="ignore")

    db_path: str = "lethe.db"

    # LLM providers (free tiers only — never add a paid provider here)
    gemini_api_key: str = ""
    groq_api_key: str = ""
    cerebras_api_key: str = ""
    openai_api_key: str = ""
    openai_base_url: str = "https://api.openai.com/v1"
    openai_model: str = "gpt-4o-mini"
    # Cost guard: per-1M-token prices (gpt-4o-mini defaults) and a daily USD cap.
    # When the day's OpenAI spend reaches the cap, the provider stops accepting
    # calls and the router falls back to the free providers. 0 = no cap.
    openai_price_in_per_1m: float = 0.15
    openai_price_out_per_1m: float = 0.60
    openai_max_daily_cost_usd: float = 1.00
    openrouter_api_key: str = ""
    openrouter_model: str = "meta-llama/llama-3.3-70b-instruct:free"
    ollama_base_url: str = "http://localhost:11434/v1"
    ollama_model: str = "qwen2.5:7b"

    # Simulation
    tick_interval_seconds: float = 60.0

    # In-process world runner — when true, `uvicorn lethe.api.server:app` runs the
    # world loop in the same process (no separate daemon needed). Controlled at
    # runtime via POST /world/run · /world/pause · /world/interval.
    autorun: bool = False

    # Adaptive tick cadence (the "smart" scheduler). The world spreads a daily
    # token budget across the active hours, slows at night, and respects each
    # provider's RPD/TPD headroom. Interval is clamped to [min, max].
    adaptive_cadence: bool = True
    tick_min_seconds: float = 8.0       # never tick faster than this
    tick_max_seconds: float = 900.0     # never tick slower than this (15 min)
    # Daily output budget to spread across the active window. Defaults to a
    # conservative slice of the OpenAI gpt-4o-mini free tier (2.5M tok/day).
    daily_token_budget: int = 2_000_000
    # Day/night profile (local server time, 24h). Outside active hours the world
    # ticks `night_slowdown`x slower so it idles cheaply overnight.
    day_start_hour: int = 7
    night_start_hour: int = 23
    night_slowdown: float = 4.0
    # Fallback estimate before any real tick has been measured.
    est_tokens_per_tick: int = 3500

    # Embeddings (local, no key)
    embedding_model: str = "BAAI/bge-small-en-v1.5"
    embedding_dim: int = 384

    # Memory retrieval
    max_memories_retrieved: int = 10

    # Memory decay parameters
    fidelity_base_decay_rate: float = 0.001   # per tick for a 5-importance memory
    distortion_threshold_drift: float = 0.70   # detail drift
    distortion_threshold_misattribute: float = 0.40   # wrong actor
    distortion_threshold_conflate: float = 0.10        # merge with other memory

    # When a memory distorts badly (misattribute/conflate), the agent may start a
    # rumour from the garbled version — the core thesis that bad memory breeds
    # gossip. Probability per qualifying distortion; capped by max_active_rumors.
    distortion_rumor_chance: float = 0.30
    max_active_rumors: int = 8

    # Directed visits: chance per tick that an agent forms a travel intent.
    # The LLM decides who to visit based on recent memories; intent biases movement.
    directed_visit_chance: float = 0.10

    # Town meetings: when 3+ agents co-locate and one holds a high-importance
    # memory, this is the chance a structured multi-speaker meeting fires.
    town_meeting_chance: float = 0.20
    town_meeting_min_importance: float = 7.0   # memory importance threshold

    # Reproducibility — set to a non-negative integer to seed Python's random
    # module on startup. Required for deterministic experiment sweeps.
    # -1 (default) = unseeded (normal stochastic operation).
    random_seed: int = -1


settings = Settings()
