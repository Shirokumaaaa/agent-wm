set -euo pipefail

workspace="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
factory="$workspace/../LLaMA-Factory"
pilot="$workspace/../artifacts/swegym-qwen3-coder-30b-pilot"
config="$workspace/SWE-smith/configs/train/swegym_qwen3_coder_30b_qlora_3ep_cont_v4.yaml"
data="$pilot/sft-467-safe-context-v1/llamafactory"
run="$pilot/sft-467-qwen3-coder-qlora-3ep-v4"
logs="$pilot/sft-467-qwen3-coder-qlora-3ep-v4-logs"

if [[ -e "$run" ]]; then
  echo "Training output already exists: $run" >&2
  exit 1
fi

if [[ ! -f "$data/swegym_467_qwen3_coder.jsonl" || ! -f "$data/dataset_info.json" || ! -f "$data/manifest.json" ]]; then
  echo "The filtered 467-row dataset is incomplete: $data" >&2
  exit 1
fi

mkdir -p "$logs" "$logs/matplotlib"
export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-1}"
export HF_HUB_OFFLINE=1
export TRANSFORMERS_OFFLINE=1
export MPLCONFIGDIR="$logs/matplotlib"
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export PYTHONUNBUFFERED=1
export FORCE_TORCHRUN=1
export PATH="$factory/.venv/bin:$PATH"
export PYTHONPATH="$workspace/SWE-smith/scripts${PYTHONPATH:+:$PYTHONPATH}"
export SWEGYM_LLAMAFACTORY_COMPAT=1
export SWEGYM_SPARSE_LOGITS=0
export SWEGYM_SANITIZE_LORA_GRADS=1

cd "$factory"
"$factory/.venv/bin/llamafactory-cli" train "$config" 2>&1 | tee "$logs/train.log"
