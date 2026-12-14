#!/usr/bin/env bash
set -euo pipefail

workspace="$(cd "$(dirname "${BASH_SOURCE[0]}")/../../.." && pwd)"
pilot="$workspace/artifacts/swegym-qwen3-coder-30b-pilot"
runtime="$workspace/swesmith-local"
venv="$runtime/envs/vllm"
overlay="$runtime/envs/vllm-cu129-overlay"
model="$pilot/model"

for shard in {01..16}; do
  if [[ ! -s "$model/model-000$shard-of-00016.safetensors" ]]; then
    echo "Missing Qwen checkpoint shard $shard/16 in $model" >&2
    exit 1
  fi
done
if [[ ! -x "$venv/bin/vllm" || ! -f "$overlay/vllm/__init__.py" ]]; then
  echo "Missing the project's existing vLLM environment or CUDA 12.9 overlay" >&2
  exit 1
fi
: "${CUDA_VISIBLE_DEVICES:?Set CUDA_VISIBLE_DEVICES to both 80GB H100 GPU IDs}"

cuda_lib="$venv/lib/python3.12/site-packages/nvidia"
cuda_paths=()
for component in cuda_runtime cuda_nvrtc cublas cufft cuda_cupti nvjitlink cusparse cudnn nccl; do
  cuda_paths+=("$cuda_lib/$component/lib")
done
cuda_library_path="$(IFS=:; printf '%s' "${cuda_paths[*]}")"
export LD_LIBRARY_PATH="$cuda_library_path${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
export PYTHONPATH="$overlay${PYTHONPATH:+:$PYTHONPATH}"
export PATH="$venv/bin:$PATH"
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
export VLLM_USE_FLASHINFER_SAMPLER=0

exec "$venv/bin/vllm" serve "$model" \
  --host 127.0.0.1 --port 8012 --api-key EMPTY \
  --served-model-name qwen3-coder-30b-h100 \
  --dtype bfloat16 --tensor-parallel-size 2 --gpu-memory-utilization 0.84 \
  --max-model-len 262144 --max-num-seqs 1 \
  --enable-auto-tool-choice --tool-call-parser qwen3_coder
