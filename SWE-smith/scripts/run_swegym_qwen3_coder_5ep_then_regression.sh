set -euo pipefail

workspace="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
runtime="$workspace/../swesmith-local/envs/vllm"
pilot="$workspace/../artifacts/swegym-qwen3-coder-30b-pilot"
regression_run="$pilot/regression-164-e2e-5ep-v1"

if [[ ! -f "$regression_run/samples.jsonl" || ! -f "$regression_run/manifest.json" ]]; then
  echo "The 5-epoch regression dataset has not been prepared." >&2
  exit 1
fi

CUDA_VISIBLE_DEVICES="${SWEGYM_TRAIN_GPU:-1}" bash "$workspace/SWE-smith/scripts/run_swegym_qwen3_coder_30b_qlora_3ep_cont_v4.sh"

export SWEGYM_REGRESSION_RUN="$regression_run"
export SWEGYM_REGRESSION_RUN_ID="swegym-watermark-regression-164-e2e-5ep-v1"
export SWEGYM_ADAPTER="$pilot/sft-467-qwen3-coder-qlora-3ep-v4"
export SWEGYM_IMAGE_PULL_TIMEOUT_SECONDS="${SWEGYM_IMAGE_PULL_TIMEOUT_SECONDS:-900}"

exec "$runtime/bin/python" "$workspace/SWE-smith/scripts/run_swegym_watermark_regression.py"
