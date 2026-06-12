#!/bin/bash
# ════════════════════════════════════════════════
#  MartinMix — One-Click Setup (macOS)
# ════════════════════════════════════════════════

set -e

echo ""
echo "  🎙  MartinMix Studio — Setup"
echo "════════════════════════════════════════"

# ── 1. Check Python ──────────────────────────
if ! command -v python3 &>/dev/null; then
  echo "  ❌  Python 3 not found."
  echo "  Install it from: https://www.python.org/downloads/"
  exit 1
fi
PYVER=$(python3 --version 2>&1)
echo "  ✓  Python: $PYVER"

# ── 2. Create virtual environment ────────────
if [ ! -d "venv" ]; then
  echo "  ⚙️   Creating virtual environment..."
  python3 -m venv venv
fi
source venv/bin/activate
echo "  ✓  Virtual environment ready"

# ── 3. Upgrade pip ───────────────────────────
pip install --upgrade pip -q

# ── 4. Install dependencies ──────────────────
echo "  📦  Installing dependencies (this may take 2-3 mins)..."
pip install -r requirements.txt -q
echo "  ✓  Dependencies installed"

# ── 5. Check API key ─────────────────────────
echo ""
if [ -z "$ANTHROPIC_API_KEY" ]; then
  echo "  ⚠️   ANTHROPIC_API_KEY not set."
  echo "  Nova AI will run in rule-based fallback mode."
  echo "  To enable full AI: export ANTHROPIC_API_KEY=your_key_here"
  echo "  Get your key at: https://console.anthropic.com/"
else
  echo "  ✓  ANTHROPIC_API_KEY detected — Nova AI fully enabled"
fi

echo ""
echo "════════════════════════════════════════"
echo "  ✅  Setup complete!"
echo ""
echo "  ▶  To start MartinMix:"
echo "     source venv/bin/activate"
echo "     python app.py"
echo ""
echo "  Then open: http://localhost:5001"
echo "════════════════════════════════════════"
echo ""
