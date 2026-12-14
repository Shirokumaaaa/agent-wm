set -euo pipefail

workspace="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
factory="$workspace/../LLaMA-Factory"
config="$workspace/SWE-smith/configs/train/swegym_qwen3_coder_30b_bf16_lora_2ep_v7.yaml"
run="$workspace/../artifacts/swegym-qwen3-coder-30b-pilot/sft-491-qwen3-coder-lora-2ep-v7"
logs="$workspace/../artifacts/swegym-qwen3-coder-30b-pilot/sft-491-qwen3-coder-lora-2ep-v7-logs"

if [[ -e "$run" ]]; then
  echo "Training output already exists: $run" >&2
  exit 1
fi

mkdir -p "$logs"
mkdir -p "$logs/matplotlib"
export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0,1}"
export HF_HUB_OFFLINE=1
export TRANSFORMERS_OFFLINE=1
export MPLCONFIGDIR="$logs/matplotlib"
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export PYTHONUNBUFFERED=1
export FORCE_TORCHRUN=1
export PATH="$factory/.venv/bin:$PATH"
export PYTHONPATH="$workspace/SWE-smith/scripts${PYTHONPATH:+:$PYTHONPATH}"
export SWEGYM_LLAMAFACTORY_COMPAT=1
export SWEGYM_SPARSE_LOGITS=1
export SWEGYM_SANITIZE_LORA_GRADS=1

cd "$factory"
"$factory/.venv/bin/llamafactory-cli" train "$config" 2>&1 | tee "$logs/train.log"
