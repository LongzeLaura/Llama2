#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT_DIR"

export PYTHONPATH="$ROOT_DIR/src:${PYTHONPATH:-}"

if [[ -z "${CUDA_VISIBLE_DEVICES:-}" ]]; then
  GPU_IDLE_MEM_MB="${GPU_IDLE_MEM_MB:-256}"
  GPU_IDLE_UTIL_PCT="${GPU_IDLE_UTIL_PCT:-5}"

  if ! command -v nvidia-smi >/dev/null 2>&1; then
    echo "[ERROR] nvidia-smi not found. Cannot detect idle GPU." >&2
    exit 1
  fi

  gpu_lines="$(nvidia-smi --query-gpu=index,memory.used,utilization.gpu --format=csv,noheader,nounits)"
  selected_gpu=""
  best_mem_used=999999

  while IFS=',' read -r gpu_index memory_used gpu_util; do
    gpu_index="${gpu_index//[[:space:]]/}"
    memory_used="${memory_used//[[:space:]]/}"
    gpu_util="${gpu_util//[[:space:]]/}"

    if [[ -z "$gpu_index" || -z "$memory_used" || -z "$gpu_util" ]]; then
      continue
    fi

    # Treat a GPU as idle when both memory usage and utilization are below thresholds.
    if (( memory_used <= GPU_IDLE_MEM_MB && gpu_util <= GPU_IDLE_UTIL_PCT )); then
      if (( memory_used < best_mem_used )); then
        best_mem_used="$memory_used"
        selected_gpu="$gpu_index"
      fi
    fi
  done <<< "$gpu_lines"

  if [[ -z "$selected_gpu" ]]; then
    echo "[ERROR] No idle GPU available (threshold: mem<=${GPU_IDLE_MEM_MB}MiB, util<=${GPU_IDLE_UTIL_PCT}%). Exiting." >&2
    exit 1
  fi

  export CUDA_VISIBLE_DEVICES="$selected_gpu"
  echo "[INFO] Selected idle GPU index: $selected_gpu (memory.used=${best_mem_used}MiB, threshold mem<=${GPU_IDLE_MEM_MB}MiB util<=${GPU_IDLE_UTIL_PCT}%)"
else
  echo "[INFO] CUDA_VISIBLE_DEVICES is preset: $CUDA_VISIBLE_DEVICES"
fi

for arg in "$@"; do
  if [[ "$arg" == "--offline" ]]; then
    export HF_HUB_OFFLINE=1
    export HF_DATASETS_OFFLINE=1
    break
  fi
done

python src/main.py "$@"
