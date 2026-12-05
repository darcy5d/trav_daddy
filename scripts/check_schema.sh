#!/bin/bash
# Quick schema validation check
set -euo pipefail
cd "$(dirname "$0")/.."

if [ -n "${VENV:-}" ] && [ -x "${VENV}/bin/python" ]; then
    PYTHON="${VENV}/bin/python"
elif [ -x "venv311/bin/python" ]; then
    PYTHON="venv311/bin/python"
elif [ -x "venv/bin/python" ]; then
    PYTHON="venv/bin/python"
else
    PYTHON="$(command -v python3)"
fi

exec "$PYTHON" scripts/validate_schema.py "$@"
