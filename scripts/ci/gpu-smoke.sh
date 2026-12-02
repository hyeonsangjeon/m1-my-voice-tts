#!/usr/bin/env bash
set -euo pipefail

echo "Runner: ${RUNNER_NAME:-unknown}"
uname -a
nvidia-smi

if command -v docker >/dev/null 2>&1; then
  docker version --format 'Docker server: {{.Server.Version}}'
fi

python3 --version
df -h .

