set -euo pipefail

workspace="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
set -a
source "$workspace/.env"
set +a

factory="$(cd "$workspace/$LLAMA_FACTORY_ROOT" && pwd)"
run="$workspace/$SWEGYM_TRAIN_OUTPUT_DIR"
logs="$workspace/$SWEGYM_TRAIN_LOG_DIR"
prepared_config="$workspace/$SWEGYM_TRAIN_PREPARED_CONFIG"

if [[ -e "$run" ]]; then
  echo "Training output already exists: $run" >&2
  exit 1
fi

mkdir -p "$logs"
mkdir -p "$logs/matplotlib"
"$workspace/.venv/bin/python" \
  "$workspace/SWE-smith/scripts/render_llamafactory_config.py" \
  --output "$prepared_config"

export CUDA_VISIBLE_DEVICES="$SWEGYM_TRAIN_CUDA_VISIBLE_DEVICES"
export HF_HUB_OFFLINE="$SWEGYM_TRAIN_HF_HUB_OFFLINE"
export TRANSFORMERS_OFFLINE="$SWEGYM_TRAIN_TRANSFORMERS_OFFLINE"
export MPLCONFIGDIR="$logs/matplotlib"
export PYTORCH_CUDA_ALLOC_CONF="$SWEGYM_TRAIN_PYTORCH_CUDA_ALLOC_CONF"
export PYTHONUNBUFFERED=1
export FORCE_TORCHRUN="$SWEGYM_TRAIN_FORCE_TORCHRUN"
export PATH="$factory/.venv/bin:$PATH"
export PYTHONPATH="$workspace/SWE-smith/scripts${PYTHONPATH:+:$PYTHONPATH}"
export SWEGYM_LLAMAFACTORY_COMPAT="$SWEGYM_TRAIN_LLAMAFACTORY_COMPAT"
export SWEGYM_SPARSE_LOGITS="$SWEGYM_TRAIN_SPARSE_LOGITS"
export SWEGYM_SANITIZE_LORA_GRADS="$SWEGYM_TRAIN_SANITIZE_LORA_GRADS"

cd "$workspace"
"$factory/.venv/bin/llamafactory-cli" train "$prepared_config" 2>&1 | tee "$logs/train.log"
