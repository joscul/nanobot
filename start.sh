#!/usr/bin/env bash
set -euo pipefail

IMAGE="nanobot-sandbox"
SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"

# Rebuild the image if the Dockerfile changed or the image doesn't exist yet
if ! docker image inspect "$IMAGE" &>/dev/null; then
  echo "Building Docker image (first run, this takes a minute)..."
  docker build -t "$IMAGE" "$SCRIPT_DIR"
fi

# Mount the project into /workspace so you can compile and run it inside.
# The binary loads the API key from .env via dotenvy and will prompt if missing.
docker run --rm -it \
  -v "$SCRIPT_DIR:/workspace" \
  --name nanobot-sandbox \
  "$IMAGE"
