#!/bin/zsh
# ── Restart MartinMix Studio ─────────────────────────────────────────────────
# Double-click this file in Finder. It opens its own Terminal window, stops
# any running MartinMix server, starts the current code, and opens the app in
# your browser. LEAVE THE WINDOW OPEN — it is the server.

echo "Stopping any running MartinMix server..."
kill $(lsof -tnP -iTCP:5001 -sTCP:LISTEN) 2>/dev/null || true
sleep 2

cd "/Volumes/Elements/UMBRA High Go Down/martinmix-3"

echo ""
echo "Starting MartinMix Studio — leave this window open (Ctrl+C stops it)."
echo "Your browser will open the app in a few seconds..."
echo ""

( sleep 4; open "http://127.0.0.1:5001" ) &

exec ./venv/bin/python app.py
