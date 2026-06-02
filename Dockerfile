# Lethe — single-container persistent agent world.
# One process runs the API, serves the frontend, and ticks the world in-process
# (LETHE_AUTORUN=1). Designed for a small VPS or Fly.io / Railway.

FROM python:3.12-slim AS base

ENV PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1 \
    PIP_NO_CACHE_DIR=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1 \
    HF_HUB_DISABLE_SYMLINKS_WARNING=1 \
    # fastembed model cache lives on the persistent volume so it downloads once
    FASTEMBED_CACHE_PATH=/data/fastembed_cache \
    LETHE_DB_PATH=/data/lethe.db \
    LETHE_AUTORUN=1

WORKDIR /app

# System deps: build tools for numpy/onnxruntime wheels on slim, plus curl for HEALTHCHECK
RUN apt-get update \
    && apt-get install -y --no-install-recommends build-essential curl \
    && rm -rf /var/lib/apt/lists/*

# Install Python deps first (better layer caching)
COPY pyproject.toml README.md ./
COPY lethe ./lethe
RUN pip install .

# App code + frontend + scripts
COPY frontend ./frontend
COPY scripts ./scripts

# Warm the embedding model into the image cache so the first tick isn't slow.
# (Falls back gracefully at runtime if this is skipped.)
RUN python -c "from fastembed import TextEmbedding; TextEmbedding('BAAI/bge-small-en-v1.5')" \
    || echo "embedding warm-up skipped (will download at runtime)"

# Persistent world state (DB + WAL + model cache) lives here — mount a volume.
VOLUME ["/data"]

EXPOSE 8000

HEALTHCHECK --interval=30s --timeout=5s --start-period=20s --retries=3 \
    CMD curl -fsS http://localhost:8000/health || exit 1

ENTRYPOINT ["/app/scripts/docker-entrypoint.sh"]
