#!/bin/bash
# ════════════════════════════════════════════════
#  MartinMix — Launch
# ════════════════════════════════════════════════

DIR="$(cd "$(dirname "$0")" && pwd)"
cd "$DIR"

if [ -d "venv" ]; then
  source venv/bin/activate
fi

# Set your API key here if you don't want to export it every time:
# export ANTHROPIC_API_KEY="sk-ant-xxxxxxxxxxxxxxxxxxxx"

python app.py

# Auto-open browser (macOS)
# open http://localhost:5001
