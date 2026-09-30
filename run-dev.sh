#!/usr/bin/env bash
# One-command local start for Git Bash (and macOS/Linux shells); same behavior as
# run-dev.bat: activates .venv, defaults ENV to development, serves on :8000.
set -euo pipefail
cd "$(dirname "$0")"

# Windows venvs have Scripts/, macOS/Linux ones bin/.
if [ -f .venv/Scripts/activate ]; then
  source .venv/Scripts/activate
elif [ -f .venv/bin/activate ]; then
  source .venv/bin/activate
else
  echo "No .venv here. Create it first:"
  echo "  python -m venv .venv"
  echo "  .venv/Scripts/pip install -r requirements.txt   (.venv/bin/pip on macOS/Linux)"
  exit 1
fi

# ENV=development unless the shell or .env already sets ENV (the app fails safe to production).
if [ -z "${ENV:-}" ] && ! grep -q '^ENV=' .env 2>/dev/null; then
  export ENV=development
fi
export PORT=8000

echo "Starting LegalLLMs on http://localhost:8000 (open that URL, not the HTML file)"
exec python server.py
