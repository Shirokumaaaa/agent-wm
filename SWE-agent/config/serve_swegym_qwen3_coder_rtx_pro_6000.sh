#!/usr/bin/env bash
set -euo pipefail

workspace="$(cd "$(dirname "${BASH_SOURCE[0]}")/../../.." && pwd)"
pilot="$workspace/artifacts/swegym-qwen3-coder-30b-pilot"
venv="${SWEGYM_VLLM_VENV:-$workspace/swesmith-local/envs/vllm}"
model="${SWEGYM_BASE_MODEL:-$pilot/model}"
adapter="${SWEGYM_ADAPTER:-}"

for shard in {01..16}; do
  if [[ ! -s "$model/model-000${shard}-of-00016.safetensors" ]]; then
    echo "Missing Qwen checkpoint shard $shard/16 in $model" >&2
    exit 1
  fi
done
if [[ ! -x "$venv/bin/vllm" ]]; then
  echo "Missing vLLM executable: $venv/bin/vllm" >&2
  exit 1
fi

export TMPDIR="${TMPDIR:-$workspace/tmp}"
export XDG_CACHE_HOME="${XDG_CACHE_HOME:-$workspace/cache/xdg}"
export HF_HOME="${HF_HOME:-$workspace/cache/huggingface}"
export VLLM_CACHE_ROOT="${VLLM_CACHE_ROOT:-$workspace/cache/vllm}"
export TRITON_CACHE_DIR="${TRITON_CACHE_DIR:-$workspace/cache/triton}"
export TORCHINDUCTOR_CACHE_DIR="${TORCHINDUCTOR_CACHE_DIR:-$workspace/cache/torchinductor}"
export CUDA_CACHE_PATH="${CUDA_CACHE_PATH:-$workspace/cache/cuda}"
export HF_HUB_OFFLINE="${HF_HUB_OFFLINE:-1}"
export TRANSFORMERS_OFFLINE="${TRANSFORMERS_OFFLINE:-1}"
export VLLM_USE_FLASHINFER_SAMPLER="${VLLM_USE_FLASHINFER_SAMPLER:-0}"
export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0}"

mkdir -p "$TMPDIR" "$XDG_CACHE_HOME" "$HF_HOME" "$VLLM_CACHE_ROOT" \
  "$TRITON_CACHE_DIR" "$TORCHINDUCTOR_CACHE_DIR" "$CUDA_CACHE_PATH"

command=(
  "$venv/bin/vllm" serve "$model"
  --host 127.0.0.1
  --port 8012
  --api-key EMPTY
  --served-model-name qwen3-coder-30b-h100
  --dtype bfloat16
  --tensor-parallel-size 1
  --gpu-memory-utilization "${SWEGYM_GPU_MEMORY_UTILIZATION:-0.92}"
  --max-model-len "${SWEGYM_MAX_MODEL_LEN:-131072}"
  --max-num-seqs "${SWEGYM_MAX_NUM_SEQS:-1}"
  --kv-cache-dtype "${SWEGYM_KV_CACHE_DTYPE:-fp8}"
  --enable-prefix-caching
  --enable-auto-tool-choice
  --tool-call-parser qwen3_coder
)

if [[ -n "$adapter" && -f "$adapter/adapter_config.json" ]]; then
  command+=(
    --enable-lora
    --lora-modules "qwen3-coder-30b-h100-watermarked=$adapter"
    --max-lora-rank 16
  )
fi

exec "${command[@]}"
