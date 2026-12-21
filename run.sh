#!/usr/bin/env bash
# Launch LeRobot TraceLab web viewer.
#
# Examples:
#   bash run.sh /path/to/datasets
#   bash run.sh /path/to/datasets --port 9091 --profile g2
#   bash run.sh --data-root /path/to/datasets --config /path/to/profiles.yaml
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
WORKSPACE_ROOT="$(cd "${REPO_ROOT}/.." && pwd)"
if [[ -n "${AGI_PYTHON:-}" ]]; then
  PYTHON="${AGI_PYTHON}"
elif [[ -x "${WORKSPACE_ROOT}/.venv/bin/python" ]]; then
  PYTHON="${WORKSPACE_ROOT}/.venv/bin/python"
else
  PYTHON="$(command -v python3)"
fi
exec "${PYTHON}" -u -m lerobot_tracelab "$@"
