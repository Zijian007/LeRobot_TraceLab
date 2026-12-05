#!/usr/bin/env bash
# Launch LeRobot TraceLab web viewer.
#
# 用法示例：
#   1) 直接改下方 DATA_ROOT 后运行：bash run.sh
#   2) 命令行覆盖：bash run.sh /path/to/datasets --port 9091
set -euo pipefail

# ===== 常用配置（可直接修改，也可由命令行参数覆盖） =====
DATA_ROOT="/home/zijianwang/umi_data_collection/exports"   # 例如: "/data/wholebody/recorded"（留空默认当前目录）
HOST="0.0.0.0"
PORT="9099"
PROFILE=""     # 留空使用 profiles.yaml 的 default_profile
CONFIG=""      # 留空使用本仓 profiles.yaml
# ========================================================

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
WORKSPACE_ROOT="$(cd "${REPO_ROOT}/.." && pwd)"

if [[ -n "${AGI_PYTHON:-}" ]]; then
  PY="${AGI_PYTHON}"
elif [[ -x "${WORKSPACE_ROOT}/.venv/bin/python" ]]; then
  PY="${WORKSPACE_ROOT}/.venv/bin/python"
else
  PY="$(command -v python3 || command -v python)"
fi

if [[ -z "${PY}" || ! -x "${PY}" ]]; then
  echo "[Error] 找不到可用的 Python 解释器（可通过 AGI_PYTHON 指定）。" >&2
  exit 1
fi

export PYTHONPATH="${REPO_ROOT}/src${PYTHONPATH:+:${PYTHONPATH}}"

# First positional argument (not starting with '-') overrides DATA_ROOT.
if [[ $# -gt 0 && "${1}" != -* ]]; then
  DATA_ROOT="$1"
  shift
fi

has_flag() {
  local target="$1"
  shift
  for arg in "$@"; do
    case "${arg}" in
      "${target}"|"${target}"=*) return 0 ;;
    esac
  done
  return 1
}

EXTRA_ARGS=()
if ! has_flag "-h" "$@" && ! has_flag "--help" "$@"; then
  if [[ -n "${DATA_ROOT}" ]] && ! has_flag "--data-root" "$@"; then
    EXTRA_ARGS+=(--data-root "${DATA_ROOT}")
  fi
  if [[ -n "${HOST}" ]] && ! has_flag "--host" "$@"; then
    EXTRA_ARGS+=(--host "${HOST}")
  fi
  if [[ -n "${PORT}" ]] && ! has_flag "--port" "$@"; then
    EXTRA_ARGS+=(--port "${PORT}")
  fi
  if [[ -n "${PROFILE}" ]] && ! has_flag "--profile" "$@"; then
    EXTRA_ARGS+=(--profile "${PROFILE}")
  fi
  if [[ -n "${CONFIG}" ]] && ! has_flag "--config" "$@"; then
    EXTRA_ARGS+=(--config "${CONFIG}")
  fi
fi

exec "${PY}" -u -m lerobot_tracelab ${EXTRA_ARGS[@]+"${EXTRA_ARGS[@]}"} "$@"
