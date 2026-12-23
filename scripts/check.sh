#!/usr/bin/env bash
# One command that decides "done". Used by the Stop hook, CI and every agent.
set -euo pipefail
cd "$(dirname "$0")/.."
PY="${PYTHON:-}"
if [ -z "$PY" ]; then
  # A git worktree has no .venv of its own; fall back to the main checkout's.
  main="$(dirname "$(git rev-parse --path-format=absolute --git-common-dir)")"
  for c in .venv/bin/python .venv/Scripts/python.exe "$main/.venv/bin/python" "$main/.venv/Scripts/python.exe"; do
    if [ -x "$c" ]; then PY="$c"; break; fi
  done
  PY="${PY:-python3}"
fi
# torch and faiss each ship OpenMP; with more than one thread pytest segfaults on macOS.
export OMP_NUM_THREADS=1
"$PY" -m ruff check --select E9,F63,F7,F82 app ml tests
"$PY" -m pytest -q -p no:warnings
node --test tests/*.cjs
# The browser must never call Spotify directly (AGENTS.md).
if grep -rn 'api\.spotify\.com' app/web; then echo "FAIL: app/web calls Spotify directly"; exit 1; fi
echo "check: OK"
