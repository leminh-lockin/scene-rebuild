#!/usr/bin/env bash
# Runs Blender while holding the single GPU lock. BLENDER overrides the binary.
B="${BLENDER:-$HOME/.local/opt/blender-5.3.1-linux-x64/blender}"
R="$(cd "$(dirname "$0")/.." && pwd)"; mkdir -p "$R/runs"
exec flock "$R/runs/.gpu.lock" "$B" "$@"
