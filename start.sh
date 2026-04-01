#!/usr/bin/env bash
set -euo pipefail

cd "$(dirname "$0")"

if [ ! -x ".venv/bin/python" ]; then
  echo "Missing .venv. Create it first with: python3 -m venv .venv"
  exit 1
fi

exec .venv/bin/python -m ai_scientist.cli serve --host 0.0.0.0 --port 8000
