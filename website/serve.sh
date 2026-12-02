#!/usr/bin/env bash
# Start the metamer website server on the LOGIN NODE (node-independent).
# Safe to run repeatedly — it kills any stale server on the same port first.
#
# Usage (on the cluster):  bash ~/mms_project/website/serve.sh
PORT="${1:-8899}"
DIR="$HOME/mms_project/website"

cd "$DIR" || { echo "website dir not found: $DIR"; exit 1; }

# Kill any previous server on this port
OLD=$(lsof -ti:"$PORT" 2>/dev/null)
[ -n "$OLD" ] && kill $OLD 2>/dev/null && echo "killed stale server (pid $OLD)"

nohup python3 -m http.server "$PORT" >/tmp/metamer_web.log 2>&1 &
sleep 1
echo "Server running on $(hostname):$PORT  (pid $!)"
echo "Log: /tmp/metamer_web.log"
