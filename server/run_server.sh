#!/usr/bin/env bash
# Start pI-ESM server on Linux/macOS. Uses ./.venv if created by
# deploy/install_offline.sh, otherwise the system python.
set -euo pipefail
cd "$(dirname "$0")"
export ESMPI_BACKEND="${ESMPI_BACKEND:-fp32}"
if [ -x ".venv/bin/python" ]; then
    PY=.venv/bin/python
else
    PY=python
fi
exec "$PY" -m uvicorn app.main:app --host 0.0.0.0 --port 8000 --workers 1 "$@"
