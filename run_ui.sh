#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
exec /home/akshat/Documents/AI_Models/.venv/bin/python -m streamlit run app.py --server.address 127.0.0.1 --server.port 8504 --server.fileWatcherType none
