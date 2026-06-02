#!/usr/bin/env bash
# Lethe container entrypoint: seed the world on first boot, then serve.
set -euo pipefail

mkdir -p "$(dirname "${LETHE_DB_PATH:-/data/lethe.db}")"

# Seed the portfolio scenario only if the world is empty (idempotent —
# scenario_seed uses INSERT OR IGNORE and bails if agents already exist).
echo "[entrypoint] ensuring world is seeded..."
python scripts/scenario_seed.py || echo "[entrypoint] seed step skipped (world already populated)"

echo "[entrypoint] starting Lethe (autorun=${LETHE_AUTORUN:-1}) on :${PORT:-8000}"
exec uvicorn lethe.api.server:app --host 0.0.0.0 --port "${PORT:-8000}"
