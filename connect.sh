#!/usr/bin/env bash
set -euo pipefail

CONTAINER="nanobot-sandbox"

if ! docker ps --format '{{.Names}}' | grep -q "^${CONTAINER}$"; then
  echo "Container '${CONTAINER}' is not running. Start it with ./start.sh first."
  exit 1
fi

exec docker exec -it "$CONTAINER" bash
