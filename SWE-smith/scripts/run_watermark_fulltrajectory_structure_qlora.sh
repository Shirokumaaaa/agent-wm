#!/usr/bin/env bash
set -euo pipefail

readonly WORKSPACE_ROOT="/mnt/sda/kei/agent-wm"
readonly CONFIG_PATH="${WORKSPACE_ROOT}/SWE-smith/configs/train/qwen3_8b_watermark_fulltrajectory_structure_qlora.yaml"
readonly OUTPUT_DIR="${WORKSPACE_ROOT}/SWE-smith/artifacts/qwen3-8b-watermark-fulltrajectory-structure-qlora-v1"
readonly PYTHON_BIN="${WORKSPACE_ROOT}/.venv/bin/python"
readonly LLAMAFACTORY_CLI="${WORKSPACE_ROOT}/.venv/bin/llamafactory-cli"
readonly RESUME_CHECKPOINT="${RESUME_CHECKPOINT:-}"

if [[ ! -x "${PYTHON_BIN}" || ! -x "${LLAMAFACTORY_CLI}" ]]; then
  echo "Repository-root virtual environment is incomplete." >&2
  exit 1
fi
if [[ -e "${OUTPUT_DIR}" && ! -d "${OUTPUT_DIR}" ]]; then
  echo "Output path exists and is not a directory: ${OUTPUT_DIR}" >&2
  exit 1
fi
if [[ -d "${OUTPUT_DIR}" ]]; then
  shopt -s nullglob dotglob
  output_entries=("${OUTPUT_DIR}"/*)
  shopt -u nullglob dotglob
  if [[ -z "${RESUME_CHECKPOINT}" ]] && (( ${#output_entries[@]} > 0 )); then
    echo "Refusing to overwrite non-empty output directory: ${OUTPUT_DIR}" >&2
    exit 1
  fi
fi
if [[ -n "${RESUME_CHECKPOINT}" && ! -d "${RESUME_CHECKPOINT}" ]]; then
  echo "Resume checkpoint does not exist: ${RESUME_CHECKPOINT}" >&2
  exit 1
fi
if ! "${PYTHON_BIN}" -c 'import bitsandbytes' >/dev/null 2>&1; then
  echo "bitsandbytes is required for the configured 4-bit QLoRA run." >&2
  exit 1
fi
if ! "${PYTHON_BIN}" -c 'import liger_kernel' >/dev/null 2>&1; then
  echo "liger-kernel is required for memory-efficient long-context loss." >&2
  exit 1
fi

export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-1}"
export PYTORCH_CUDA_ALLOC_CONF="expandable_segments:True"
export TOKENIZERS_PARALLELISM="false"

if [[ -n "${RESUME_CHECKPOINT}" ]]; then
  exec "${LLAMAFACTORY_CLI}" train "${CONFIG_PATH}" "resume_from_checkpoint=${RESUME_CHECKPOINT}"
else
  exec "${LLAMAFACTORY_CLI}" train "${CONFIG_PATH}"
fi
