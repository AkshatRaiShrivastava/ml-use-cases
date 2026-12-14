#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
exec /home/akshat/Documents/AI_Models/.venv/bin/python q45_simulation.py "$@"
