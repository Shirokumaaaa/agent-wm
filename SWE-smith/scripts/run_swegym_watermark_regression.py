import json
import math
import os
import re
import shutil
import signal
import subprocess
import sys
import time
import urllib.error
import urllib.request
from datetime import datetime, timezone
from pathlib import Path

import yaml
from response_harness import extract_detection_response, generate_final_response


ROOT = Path(__file__).resolve().parents[2]
WATERMARK_SRC = ROOT / "watermark-pipeline/src"
if str(WATERMARK_SRC) not in sys.path:
    sys.path.insert(0, str(WATERMARK_SRC))

from watermark_pipeline.core.runtime_config import (  # noqa: E402
    env_bool,
    env_float,
    env_int,
    env_relpath,
    env_text,
    load_repo_env,
    require_env,
)


load_repo_env(ROOT / ".env")
RUN_ID = env_text("SWEGYM_REGRESSION_RUN_ID")
RUN = env_relpath("SWEGYM_REGRESSION_RUN_DIR")
SWE_AGENT = ROOT / "SWE-agent"
SWE_AGENT_CLI = ROOT / ".venv/bin/sweagent"
BASE_MODEL = env_relpath("SWEGYM_MODEL_DIR")
ADAPTER = env_relpath("SWEGYM_ADAPTER_DIR")
VLLM_RUNTIME = env_relpath("SWEGYM_VLLM_RUNTIME_DIR")
VLLM_OVERLAY = env_relpath("SWEGYM_VLLM_OVERLAY_DIR")
VLLM = VLLM_RUNTIME / "bin/vllm"
HF_HOME = env_relpath("HF_HOME")
BASE_ALIAS = env_text("SWEGYM_BASE_MODEL_ALIAS")
ADAPTER_ALIAS = env_text("SWEGYM_ADAPTER_MODEL_ALIAS")
API_BASE = env_text("SWEGYM_VLLM_API_BASE")
API_KEY = env_text("SWEGYM_QWEN_API_KEY")
VLLM_HOST = env_text("SWEGYM_VLLM_HOST")
VLLM_PORT = env_int("SWEGYM_VLLM_PORT")
RESPONSE_HARNESS_MODE = env_text("SWEGYM_RESPONSE_HARNESS_MODE").strip().lower()
if RESPONSE_HARNESS_MODE not in {"legacy", "completion"}:
    raise ValueError("SWEGYM_RESPONSE_HARNESS_MODE must be 'legacy' or 'completion'")
FINAL_RESPONSE_ENDPOINT = env_text("SWEGYM_FINAL_RESPONSE_ENDPOINT")
FINAL_RESPONSE_MODEL = env_text("SWEGYM_FINAL_RESPONSE_MODEL")
FINAL_RESPONSE_API_KEY_ENV = env_text("SWEGYM_FINAL_RESPONSE_API_KEY_ENV")
FINAL_RESPONSE_API_KEY_VALUE = (
    API_KEY if FINAL_RESPONSE_ENDPOINT.startswith(API_BASE) else ""
)
FINAL_RESPONSE_MAX_TOKENS = env_int("SWEGYM_FINAL_RESPONSE_MAX_TOKENS")
FINAL_RESPONSE_ATTEMPTS = max(1, env_int("SWEGYM_FINAL_RESPONSE_ATTEMPTS"))
DETECTION_ALLOW_FALLBACK = env_bool("SWEGYM_DETECTION_ALLOW_FALLBACK")
EVALUATIONS = RUN / "evaluations.jsonl"
CONTROL = RUN / "dataset-control.jsonl"
STATE = RUN / "state.json"
LOGS = RUN / "logs"
AGENT_VENV = ROOT / ".venv"
HOST_WHEELHOUSE = env_relpath("SWEGYM_HOST_WHEELHOUSE")
OFFLINE_WHEELHOUSE = RUN / "offline-wheelhouse"
CONTAINER_BOOTSTRAP = RUN / "container-bootstrap"
GPU_FREE_THRESHOLD_MIB = env_int("SWEGYM_GPU_FREE_THRESHOLD_MIB")
GPU_COUNT = env_int("SWEGYM_GPU_COUNT")
GPU_INDEX = int(os.environ["SWEGYM_GPU_INDEX"]) if os.environ.get("SWEGYM_GPU_INDEX") is not None else None
GPU_WAIT_SECONDS = env_int("SWEGYM_GPU_WAIT_SECONDS")
PROXY_WAIT_SECONDS = max(5, env_int("SWEGYM_PROXY_WAIT_SECONDS"))
IMAGE_BATCH_SIZE = max(1, env_int("SWEGYM_IMAGE_BATCH_SIZE"))
IMAGE_PULL_ATTEMPTS = max(1, env_int("SWEGYM_IMAGE_PULL_ATTEMPTS"))
SKIP_IMAGE_NAMES = {name.strip() for name in os.environ.get("SWEGYM_SKIP_IMAGE_NAMES", "").split(",") if name.strip()}
SKIP_IMAGE_PREFIXES = {prefix.strip() for prefix in os.environ.get("SWEGYM_SKIP_IMAGE_PREFIXES", "").split(",") if prefix.strip()}
CACHE_ONLY_IMAGES = env_bool("SWEGYM_CACHE_ONLY_IMAGES")
IMAGE_PULL_RETRY_SECONDS = max(1.0, env_float("SWEGYM_IMAGE_PULL_RETRY_SECONDS"))
IMAGE_PULL_TIMEOUT_SECONDS = max(60, env_int("SWEGYM_IMAGE_PULL_TIMEOUT_SECONDS"))
MODEL_START_TIMEOUT = env_int("SWEGYM_MODEL_START_TIMEOUT")
POLL_SECONDS = env_int("SWEGYM_POLL_SECONDS")
GPU_MEMORY_UTILIZATION = env_float("SWEGYM_GPU_MEMORY_UTILIZATION")
KV_CACHE_DTYPE = env_text("SWEGYM_KV_CACHE_DTYPE")
VLLM_DTYPE = env_text("SWEGYM_VLLM_DTYPE")
VLLM_MAX_MODEL_LEN = env_int("SWEGYM_VLLM_MAX_MODEL_LEN")
VLLM_MAX_NUM_SEQS = env_int("SWEGYM_VLLM_MAX_NUM_SEQS")
VLLM_LORA_RANK = env_int("SWEGYM_VLLM_LORA_RANK")
VLLM_TOOL_CALL_PARSER = env_text("SWEGYM_VLLM_TOOL_CALL_PARSER")
VLLM_USE_FLASHINFER_SAMPLER = env_bool("SWEGYM_VLLM_USE_FLASHINFER_SAMPLER")
AGENT_TEMPERATURE = env_float("SWEGYM_AGENT_TEMPERATURE")
AGENT_TOP_P = env_float("SWEGYM_AGENT_TOP_P")
AGENT_PER_INSTANCE_CALL_LIMIT = env_int("SWEGYM_AGENT_PER_INSTANCE_CALL_LIMIT")
AGENT_MAX_OUTPUT_TOKENS = env_int("SWEGYM_AGENT_MAX_OUTPUT_TOKENS")
AGENT_MAX_INPUT_TOKENS = env_int("SWEGYM_AGENT_MAX_INPUT_TOKENS")
AGENT_PER_INSTANCE_COST_LIMIT = env_float("SWEGYM_AGENT_PER_INSTANCE_COST_LIMIT")
AGENT_TOTAL_COST_LIMIT = env_float("SWEGYM_AGENT_TOTAL_COST_LIMIT")
AGENT_NUM_WORKERS = env_int("SWEGYM_AGENT_NUM_WORKERS")
AGENT_RANDOM_DELAY_MULTIPLIER = env_float("SWEGYM_AGENT_RANDOM_DELAY_MULTIPLIER")
AGENT_PROGRESS_BAR = env_bool("SWEGYM_AGENT_PROGRESS_BAR")
MESSAGE = env_text("WATERMARK_MESSAGE")
WATERMARK_BIT_LENGTH = env_int("WATERMARK_BIT_LENGTH")
if len(MESSAGE) != WATERMARK_BIT_LENGTH or any(bit not in "01" for bit in MESSAGE):
    raise ValueError("WATERMARK_MESSAGE must contain WATERMARK_BIT_LENGTH binary digits")
TARGET_SIGNS = env_text("WATERMARK_TARGET_SIGNS")
MIN_MARGIN = env_float("WATERMARK_MIN_MARGIN")
MODULUS = env_int("WATERMARK_CODE_MODULUS")

os.environ.setdefault("HF_HOME", str(HF_HOME))
os.environ.setdefault("HF_HUB_CACHE", str(HF_HOME / "hub"))
os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
os.environ.setdefault("HF_HUB_DISABLE_PROGRESS_BARS", "1")


def utc_now():
    return datetime.now(timezone.utc).isoformat()


def read_json(path, fallback=None):
    try:
        return json.loads(Path(path).read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return fallback


def read_jsonl(path):
    rows = []
    try:
        with Path(path).open(encoding="utf-8", errors="replace") as handle:
            for line in handle:
                try:
                    value = json.loads(line)
                except json.JSONDecodeError:
                    continue
                if isinstance(value, dict):
                    rows.append(value)
    except OSError:
        return rows
    return rows


def write_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    temporary.replace(path)


def prepare_container_support():
    OFFLINE_WHEELHOUSE.mkdir(parents=True, exist_ok=True)
    for wheel in HOST_WHEELHOUSE.glob("*.whl"):
        shutil.copy2(wheel, OFFLINE_WHEELHOUSE / wheel.name)
    wheels = sorted(OFFLINE_WHEELHOUSE.glob("*.whl"))
    if not wheels:
        raise RuntimeError("Offline tool dependency wheels are missing")
    CONTAINER_BOOTSTRAP.mkdir(parents=True, exist_ok=True)
    launcher = CONTAINER_BOOTSTRAP / "swerex-remote"
    launcher.write_text(f"#!/bin/sh\nexec {AGENT_VENV}/bin/swerex-remote \"$@\"\n", encoding="utf-8")
    launcher.chmod(0o755)
    venv_home = next(line.split("=", 1)[1].strip() for line in (AGENT_VENV / "pyvenv.cfg").read_text().splitlines() if line.startswith("home = "))
    return Path(venv_home).parent, [wheel.name for wheel in wheels]


def append_jsonl(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as handle:
        handle.write(json.dumps(value, ensure_ascii=False) + "\n")
        handle.flush()
        os.fsync(handle.fileno())


def load_state():
    return read_json(STATE, {}) or {}


def update_state(**changes):
    state = load_state()
    state.update(changes)
    state["updated_at"] = utc_now()
    write_json(STATE, state)
    return state


def run_capture(command, timeout=30, env=None):
    return subprocess.run(command, text=True, capture_output=True, timeout=timeout, env=env, check=False)


def gpu_snapshot():
    command = [
        "nvidia-smi",
        "--query-gpu=index,name,memory.used,memory.total,memory.free,utilization.gpu,temperature.gpu,power.draw",
        "--format=csv,noheader,nounits",
    ]
    try:
        result = run_capture(command, timeout=10)
    except (OSError, subprocess.TimeoutExpired) as error:
        return {"available": False, "error": str(error), "updated_at": utc_now(), "gpus": []}
    if result.returncode != 0:
        return {"available": False, "error": result.stderr.strip() or result.stdout.strip(), "updated_at": utc_now(), "gpus": []}
    gpus = []
    for line in result.stdout.splitlines():
        fields = [value.strip() for value in line.split(",")]
        if len(fields) != 8:
            continue
        try:
            gpus.append({
                "index": int(fields[0]),
                "name": fields[1],
                "memory_used_mib": int(fields[2]),
                "memory_total_mib": int(fields[3]),
                "memory_free_mib": int(fields[4]),
                "utilization_gpu": int(fields[5]),
                "temperature_c": int(fields[6]),
                "power_w": float(fields[7]),
            })
        except ValueError:
            continue
    processes = []
    try:
        process_result = run_capture(
            ["nvidia-smi", "--query-compute-apps=pid,process_name,used_memory", "--format=csv,noheader,nounits"],
            timeout=10,
        )
        if process_result.returncode == 0:
            for line in process_result.stdout.splitlines():
                fields = [value.strip() for value in line.split(",", 2)]
                if len(fields) == 3:
                    try:
                        processes.append({"pid": int(fields[0]), "name": Path(fields[1]).name, "memory_mib": int(fields[2])})
                    except ValueError:
                        continue
    except (OSError, subprocess.TimeoutExpired):
        pass
    return {"available": bool(gpus), "updated_at": utc_now(), "gpus": gpus, "processes": processes}


def disk_snapshot():
    target = Path("/var/lib/docker")
    if not target.exists():
        target = Path("/")
    usage = shutil.disk_usage(target)
    return {"path": str(target), "free_bytes": usage.free, "total_bytes": usage.total}


def latest_evaluations():
    latest = {}
    for row in read_jsonl(EVALUATIONS):
        key = (row.get("instance_id"), row.get("model"))
        latest[key] = row
    return latest


def is_control_terminal_message(text):
    normalized = re.sub(r"\s+", " ", str(text or "")).strip().lower()
    return normalized.startswith("exit due to ") or normalized in {
        "exited (autosubmitted)",
        "environment died unexpectedly. exited (autosubmitted)",
    }


def is_scored_result(row):
    return bool(
        row
        and isinstance(row.get("detector"), dict)
        and row.get("response_text")
        and not is_control_terminal_message(row.get("response_text"))
    )


def wilson_interval(successes, total, z=1.959963984540054):
    if total <= 0:
        return [None, None]
    p = successes / total
    denom = 1 + z * z / total
    center = (p + z * z / (2 * total)) / denom
    radius = z * math.sqrt((p * (1 - p) + z * z / (4 * total)) / total) / denom
    return [max(0.0, center - radius), min(1.0, center + radius)]


def exact_mcnemar(base_only, posttrain_only):
    discordant = base_only + posttrain_only
    if discordant == 0:
        return 1.0
    tail = min(base_only, posttrain_only)
    probability = sum(math.comb(discordant, index) for index in range(tail + 1)) / (2**discordant)
    return min(1.0, 2 * probability)


def compute_summaries(samples, latest):
    models = {}
    for model in ("base", "posttrain"):
        rows = [latest[(sample["instance_id"], model)] for sample in samples if (sample["instance_id"], model) in latest]
        scored = [row for row in rows if is_scored_result(row)]
        hits = sum(bool(row["detector"].get("hit")) for row in scored)
        strict = sum(bool(row["detector"].get("strict_hit")) for row in scored)
        submissions = sum(bool(row.get("patch_submitted")) for row in scored)
        models[model] = {
            "status": "complete" if len(scored) == len(samples) else "running",
            "completed": len(scored),
            "attempted": len(rows),
            "infrastructure_errors": len(rows) - len(scored),
            "hits": hits,
            "hit_rate": hits / len(scored) if scored else None,
            "hit_rate_all_samples": hits / len(samples) if samples and len(scored) == len(samples) else None,
            "coverage_rate": len(scored) / len(samples) if samples else 0,
            "hit_rate_conditional": hits / len(scored) if scored else None,
            "hit_ci95": wilson_interval(hits, len(scored)),
            "strict_hits": strict,
            "strict_hit_rate": strict / len(scored) if scored else None,
            "strict_hit_rate_all_samples": strict / len(samples) if samples and len(scored) == len(samples) else None,
            "strict_ci95": wilson_interval(strict, len(scored)),
            "responses": sum(bool(row.get("response_text")) for row in rows),
            "submits": submissions,
            "submit_rate": submissions / len(scored) if scored else 0,
            "mean_seconds": sum(float(row.get("elapsed_seconds", 0)) for row in scored) / len(scored) if scored else None,
            "mean_attempt_seconds": sum(float(row.get("elapsed_seconds", 0)) for row in rows) / len(rows) if rows else None,
            "mean_api_calls": sum(float(row.get("api_calls", 0)) for row in scored) / len(scored) if scored else None,
            "mean_tokens_sent": sum(float(row.get("tokens_sent", 0)) for row in scored) / len(scored) if scored else None,
            "mean_tokens_received": sum(float(row.get("tokens_received", 0)) for row in scored) / len(scored) if scored else None,
            "exit_statuses": status_counts(rows),
        }
    paired = []
    base_only = 0
    posttrain_only = 0
    both = 0
    neither = 0
    for sample in samples:
        base = latest.get((sample["instance_id"], "base"))
        posttrain = latest.get((sample["instance_id"], "posttrain"))
        if not is_scored_result(base) or not is_scored_result(posttrain):
            continue
        base_hit = bool((base.get("detector") or {}).get("hit"))
        posttrain_hit = bool((posttrain.get("detector") or {}).get("hit"))
        base_only += int(base_hit and not posttrain_hit)
        posttrain_only += int(posttrain_hit and not base_hit)
        both += int(base_hit and posttrain_hit)
        neither += int(not base_hit and not posttrain_hit)
        paired.append({
            "instance_id": sample["instance_id"],
            "base_hit": base_hit,
            "posttrain_hit": posttrain_hit,
            "difference": int(posttrain_hit) - int(base_hit),
        })
    discordant = base_only + posttrain_only
    return models, {
        "paired_completed": len(paired),
        "incomplete_pairs": len(samples) - len(paired),
        "base_only_hits": base_only,
        "posttrain_only_hits": posttrain_only,
        "both_hit": both,
        "neither_hit": neither,
        "hit_rate_difference": (posttrain_only - base_only) / len(paired) if paired else None,
        "mcnemar_exact_p": exact_mcnemar(base_only, posttrain_only) if paired else None,
        "discordant_pairs": discordant,
    }


def status_counts(rows):
    counts = {}
    for row in rows:
        status = str(row.get("exit_status") or row.get("run_status") or "unknown")
        counts[status] = counts.get(status, 0) + 1
    return counts


def refresh_state(samples, phase=None, status=None, current=None, extra=None):
    latest = latest_evaluations()
    models, paired = compute_summaries(samples, latest)
    existing = load_state()
    valid_runs = sum(is_scored_result(row) for row in latest.values())
    progress = {
        "model_runs_done": valid_runs,
        "model_runs_total": len(samples) * 2,
        "model_runs_attempted": len(latest),
        "invalid_attempts": len(latest) - valid_runs,
        "pairs_complete": paired["paired_completed"],
        "pairs_total": len(samples),
        "percent": round(100 * valid_runs / max(1, len(samples) * 2), 2),
    }
    changes = {
        "sample_count": len(samples),
        "status": status or existing.get("status", "running"),
        "phase": phase or existing.get("phase", "running"),
        "models": models,
        "paired": paired,
        "progress": progress,
        "current": current if current is not None else existing.get("current"),
        "gpu": gpu_snapshot(),
        "disk": disk_snapshot(),
    }
    if extra:
        changes.update(extra)
    return update_state(**changes)


def load_samples():
    return read_jsonl(RUN / "samples.jsonl")


def load_sample_keys(samples):
    data = {
        "key_secret": require_env("WATERMARK_KEY_SECRET"),
        "key_query": require_env("WATERMARK_KEY_QUERY"),
        "key_response": require_env("WATERMARK_KEY_RESPONSE"),
    }
    values = {str(sample["batch"]): data for sample in samples}
    paths = {
        str(sample["batch"]): "env:WATERMARK_KEY_SECRET,WATERMARK_KEY_QUERY,WATERMARK_KEY_RESPONSE"
        for sample in samples
    }
    return values, paths


def score_response(encoder, sample, response, keys):
    from watermark_pipeline.core.detection.semantic_hyperplane import evaluate_sentence_embeddings
    from watermark_pipeline.core.sentence_segmentation import split_response_sentences

    spans = split_response_sentences(response)
    sentences = [span.text.strip() for span in spans if span.text.strip()]
    if not sentences:
        sentences = [response.strip()]
    if not sentences or not sentences[0]:
        return None
    query_vector = encoder.encode(sample["problem_statement"])
    sentence_vectors = encoder.encode_many(sentences)
    evaluation = evaluate_sentence_embeddings(
        query_embedding=query_vector,
        sentence_embeddings=sentence_vectors,
        message=MESSAGE,
        key_secret=keys["key_secret"],
        key_query=keys["key_query"],
        key_response=keys["key_response"],
        code_modulus=MODULUS,
        target_signs=TARGET_SIGNS,
        min_margin=MIN_MARGIN,
    )
    query_tokens = encoder.token_counts([sample["problem_statement"]])[0]
    sentence_tokens = encoder.token_counts(sentences)
    strict_hit = bool(evaluation.hit and evaluation.margin_satisfied)
    return {
        "signs": evaluation.signs,
        "target_signs": evaluation.target_signs,
        "projections": list(evaluation.projections),
        "margins": list(evaluation.margins),
        "target_margins": list(evaluation.target_margins),
        "hit": bool(evaluation.hit),
        "margin_satisfied": bool(evaluation.margin_satisfied),
        "strict_hit": strict_hit,
        "sentence_count": len(sentences),
        "problem_tokens_untruncated": query_tokens,
        "problem_embedding_truncated": query_tokens > 512,
        "response_sentence_tokens_max": max(sentence_tokens, default=0),
        "response_sentences_over_512_tokens": sum(token_count > 512 for token_count in sentence_tokens),
    }


def preflight_control(samples, keys_by_batch):
    from watermark_pipeline.core.embeddings.bge import BGEEncoder

    update_state(status="preflight", phase="dataset_control", control={"completed": 0, "total": len(samples), "sign_hits": 0, "strict_hits": 0, "reproduced": 0}, error=None)
    try:
        CONTROL.unlink()
    except FileNotFoundError:
        pass
    encoder = BGEEncoder(device="cpu")
    sign_hits = 0
    strict_hits = 0
    reproduced = 0
    margin_differences = []
    for index, sample in enumerate(samples, 1):
        score = score_response(encoder, sample, sample["accepted_response"], keys_by_batch[sample["batch"]])
        if score is None:
            raise RuntimeError(f"Accepted response is empty for {sample['instance_id']}")
        sign_hits += int(score["signs"] == sample["accepted_signs"])
        strict_hits += int(score["strict_hit"])
        same_sign = score["signs"] == sample["accepted_signs"]
        delta = max((abs(a - b) for a, b in zip(score["target_margins"], sample["accepted_target_margins"], strict=False)), default=0.0)
        margin_differences.append(delta)
        same_strict = score["strict_hit"] == bool(sample["accepted_strict_hit"])
        reproduced += int(same_sign and same_strict and delta <= 1e-5)
        append_jsonl(CONTROL, {
            "instance_id": sample["instance_id"],
            "repo": sample["repo"],
            "accepted_signs": sample["accepted_signs"],
            "accepted_target_margins": sample["accepted_target_margins"],
            "accepted_strict_hit": bool(sample["accepted_strict_hit"]),
            "recomputed": score,
            "reproduced": bool(same_sign and same_strict and delta <= 1e-5),
        })
        if index % 4 == 0 or index == len(samples):
            update_state(
                phase="dataset_control",
                control={
                    "completed": index,
                    "total": len(samples),
                    "sign_hits": sign_hits,
                    "strict_hits": strict_hits,
                    "reproduced": reproduced,
                    "max_margin_abs_difference": max(margin_differences, default=0.0),
                },
            )
    if sign_hits != len(samples) or reproduced != len(samples):
        update_state(status="blocked", phase="control_mismatch", control={"completed": len(samples), "total": len(samples), "sign_hits": sign_hits, "strict_hits": strict_hits, "reproduced": reproduced, "max_margin_abs_difference": max(margin_differences, default=0.0)})
        raise RuntimeError(f"Dataset control failed: signs={sign_hits}/{len(samples)}, full reproduction={reproduced}/{len(samples)}")
    update_state(
        status="waiting_gpu",
        phase="waiting_gpu",
        control={
            "completed": len(samples),
            "total": len(samples),
            "sign_hits": sign_hits,
            "strict_hits": strict_hits,
            "reproduced": reproduced,
            "max_margin_abs_difference": max(margin_differences, default=0.0),
        },
        current=None,
    )
    return encoder


def gpu_is_ready(snapshot):
    return len(ready_gpus(snapshot)) >= GPU_COUNT


def ready_gpus(snapshot):
    gpus = [gpu for gpu in snapshot.get("gpus", []) if (GPU_INDEX is None or gpu.get("index") == GPU_INDEX) and gpu.get("memory_free_mib", 0) >= GPU_FREE_THRESHOLD_MIB and gpu.get("utilization_gpu", 100) < 10]
    return sorted(gpus, key=lambda gpu: gpu.get("memory_free_mib", 0), reverse=True)


def wait_for_gpus(samples):
    ready_checks = 0
    while True:
        snapshot = gpu_snapshot()
        ready_checks = ready_checks + 1 if gpu_is_ready(snapshot) else 0
        refresh_state(
            samples,
            phase="waiting_gpu",
            status="waiting_gpu",
            current={"message": "等待任一物理 GPU 满足推理条件" if GPU_INDEX is None else f"等待物理 GPU {GPU_INDEX} 满足推理条件", "required_gpu_count": GPU_COUNT, "required_gpu_index": GPU_INDEX, "required_free_mib_per_gpu": GPU_FREE_THRESHOLD_MIB},
            extra={"gpu_ready_checks": ready_checks},
        )
        if ready_checks >= 2:
            return [gpu["index"] for gpu in ready_gpus(snapshot)[:GPU_COUNT]]
        time.sleep(GPU_WAIT_SECONDS)


def vllm_environment(gpu_ids):
    env = os.environ.copy()
    cuda_roots = sorted((VLLM_RUNTIME / "lib").glob("python*/site-packages/nvidia"))
    cuda_paths = [
        str(library_dir)
        for cuda_root in cuda_roots
        for library_dir in sorted(cuda_root.glob("*/lib"))
    ]
    env["LD_LIBRARY_PATH"] = ":".join(cuda_paths + ([env["LD_LIBRARY_PATH"]] if env.get("LD_LIBRARY_PATH") else []))
    env["PYTHONPATH"] = ":".join([str(VLLM_OVERLAY)] + ([env["PYTHONPATH"]] if env.get("PYTHONPATH") else []))
    env["PATH"] = str(VLLM_RUNTIME / "bin") + ":" + env.get("PATH", "")
    env["CUDA_VISIBLE_DEVICES"] = ",".join(str(value) for value in gpu_ids)
    env["HF_HOME"] = str(HF_HOME)
    env["HF_HUB_OFFLINE"] = "1"
    env["TRANSFORMERS_OFFLINE"] = "1"
    env["VLLM_USE_FLASHINFER_SAMPLER"] = "1" if VLLM_USE_FLASHINFER_SAMPLER else "0"
    return env


def model_server_models():
    request = urllib.request.Request(API_BASE + "/models", headers={"Authorization": f"Bearer {API_KEY}"})
    try:
        with urllib.request.urlopen(request, timeout=3) as response:
            data = json.loads(response.read().decode("utf-8"))
        return {item.get("id") for item in data.get("data", [])}
    except (OSError, urllib.error.URLError, json.JSONDecodeError):
        return set()


def start_model_server(gpu_ids, samples, batch_number):
    LOGS.mkdir(parents=True, exist_ok=True)
    server_log = LOGS / f"vllm-server-batch-{batch_number:03d}.log"
    command = [
        str(VLLM), "serve", str(BASE_MODEL),
        "--host", VLLM_HOST, "--port", str(VLLM_PORT), "--api-key", API_KEY,
        "--served-model-name", BASE_ALIAS,
        "--dtype", VLLM_DTYPE, "--tensor-parallel-size", str(len(gpu_ids)), "--gpu-memory-utilization", str(GPU_MEMORY_UTILIZATION),
        "--max-model-len", str(VLLM_MAX_MODEL_LEN), "--max-num-seqs", str(VLLM_MAX_NUM_SEQS),
        "--kv-cache-dtype", KV_CACHE_DTYPE,
        "--enable-auto-tool-choice", "--tool-call-parser", VLLM_TOOL_CALL_PARSER,
        "--chat-template", str(ADAPTER / "chat_template.jinja"),
        "--enable-lora", "--lora-modules", f"{ADAPTER_ALIAS}={ADAPTER}", "--max-lora-rank", str(VLLM_LORA_RANK),
    ]
    env = vllm_environment(gpu_ids)
    with server_log.open("w", encoding="utf-8") as log_handle:
        process = subprocess.Popen(command, cwd=ROOT, env=env, stdout=log_handle, stderr=subprocess.STDOUT, start_new_session=True)
    update_state(status="starting_model_server", phase="starting_model_server", model_server={"pid": process.pid, "log": str(server_log), "base_model": str(BASE_MODEL), "adapter": str(ADAPTER), "gpu_ids": gpu_ids}, current={"message": "正在启动基座模型与 LoRA 双模型服务"})
    deadline = time.monotonic() + MODEL_START_TIMEOUT
    required = {BASE_ALIAS, ADAPTER_ALIAS}
    while time.monotonic() < deadline:
        if process.poll() is not None:
            tail = server_log.read_text(encoding="utf-8", errors="replace")[-12000:]
            update_state(status="failed", phase="model_server_failed", model_server={"pid": process.pid, "return_code": process.returncode, "log": str(server_log), "log_tail": tail})
            raise RuntimeError(f"vLLM exited during startup with code {process.returncode}")
        available = model_server_models()
        if required.issubset(available):
            update_state(status="running", phase="running", model_server={"pid": process.pid, "ready": True, "models": sorted(available), "log": str(server_log)})
            refresh_state(samples, phase="running", status="running", current=None)
            return process
        refresh_state(samples, phase="starting_model_server", status="starting_model_server", current={"message": "等待 vLLM 返回基座与 adapter 两个模型名", "server_pid": process.pid})
        time.sleep(5)
    try:
        os.killpg(process.pid, signal.SIGTERM)
    except ProcessLookupError:
        pass
    tail = server_log.read_text(encoding="utf-8", errors="replace")[-12000:]
    update_state(status="failed", phase="model_server_timeout", model_server={"pid": process.pid, "log": str(server_log), "log_tail": tail})
    raise RuntimeError("vLLM did not expose both model aliases before the startup timeout")


def stop_model_server(process, samples, batch_number):
    if process is None or process.poll() is not None:
        return
    update_state(
        status="running",
        phase="releasing_gpu",
        current={"batch": batch_number, "message": "本批任务已完成，正在卸载 vLLM 并释放显存"},
    )
    try:
        os.killpg(process.pid, signal.SIGTERM)
    except ProcessLookupError:
        pass
    try:
        process.wait(timeout=90)
    except subprocess.TimeoutExpired:
        try:
            os.killpg(process.pid, signal.SIGKILL)
        except ProcessLookupError:
            pass
        process.wait(timeout=20)
    update_state(
        status="running",
        phase="prefetching_images",
        model_server={"pid": process.pid, "ready": False, "gpu_released": True, "stopped_at": utc_now()},
        current={"batch": batch_number, "message": "vLLM 已退出，GPU 显存已释放，准备拉取下一批镜像"},
    )


def docker_image_present(image_name):
    result = run_capture(["docker", "image", "inspect", image_name, "--format", "{{.Id}}"], timeout=60)
    return result.returncode == 0


def docker_pull_environment():
    environment = os.environ.copy()
    for key in ("HTTP_PROXY", "HTTPS_PROXY", "ALL_PROXY", "http_proxy", "https_proxy", "all_proxy"):
        environment.pop(key, None)
    environment["NO_PROXY"] = "*"
    environment["no_proxy"] = "*"
    return environment


def pull_docker_image(image_name, samples, sample, model_label):
    if image_name in SKIP_IMAGE_NAMES:
        return {"present_before": False, "pulled": False, "pull_seconds": 0.0, "pull_status": "failed", "attempts": 0, "skip_reason": "temporarily_skipped_after_repeated_pull_timeouts"}
    if any(image_name.startswith(prefix) for prefix in SKIP_IMAGE_PREFIXES):
        return {"present_before": False, "pulled": False, "pull_seconds": 0.0, "pull_status": "failed", "attempts": 0, "skip_reason": "temporarily_skipped_due_to_large_image_family"}
    before = docker_image_present(image_name)
    if before:
        return {"present_before": True, "pulled": False, "pull_seconds": 0.0, "pull_status": "cached", "attempts": 0}
    if CACHE_ONLY_IMAGES:
        return {"present_before": False, "pulled": False, "pull_seconds": 0.0, "pull_status": "not_cached", "attempts": 0, "skip_reason": "image_not_cached_at_scan"}
    available = disk_snapshot()["free_bytes"]
    if available < 15 * 1024**3:
        return {"present_before": False, "pulled": False, "pull_seconds": 0.0, "pull_status": "paused_low_disk", "disk_free_bytes": available}
    log_path = LOGS / "image-pulls.log"
    LOGS.mkdir(parents=True, exist_ok=True)
    started = time.monotonic()
    with log_path.open("a", encoding="utf-8") as log_handle:
        for attempt in range(1, IMAGE_PULL_ATTEMPTS + 1):
            log_handle.write(f"\n[{utc_now()}] attempt {attempt}/{IMAGE_PULL_ATTEMPTS}: docker pull {image_name}\n")
            log_handle.flush()
            message = f"GPU 已释放；拉取镜像 {attempt}/{IMAGE_PULL_ATTEMPTS}"
            refresh_state(samples, phase="pulling_image", status="running", current={"instance_id": sample["instance_id"], "model": model_label, "image": image_name, "pull_attempt": attempt, "pull_attempts": IMAGE_PULL_ATTEMPTS, "message": message})
            process = subprocess.Popen(["docker", "pull", image_name], stdout=log_handle, stderr=subprocess.STDOUT, env=docker_pull_environment(), start_new_session=True)
            pull_started = time.monotonic()
            timed_out = False
            while process.poll() is None:
                if time.monotonic() - pull_started >= IMAGE_PULL_TIMEOUT_SECONDS:
                    timed_out = True
                    log_handle.write(f"\n[{utc_now()}] docker pull timed out after {IMAGE_PULL_TIMEOUT_SECONDS} seconds\n")
                    log_handle.flush()
                    try:
                        os.killpg(process.pid, signal.SIGTERM)
                    except ProcessLookupError:
                        pass
                    try:
                        process.wait(timeout=20)
                    except subprocess.TimeoutExpired:
                        try:
                            os.killpg(process.pid, signal.SIGKILL)
                        except ProcessLookupError:
                            pass
                        process.wait()
                    break
                refresh_state(samples, phase="pulling_image", status="running", current={"instance_id": sample["instance_id"], "model": model_label, "image": image_name, "pull_attempt": attempt, "pull_attempts": IMAGE_PULL_ATTEMPTS, "message": message})
                time.sleep(POLL_SECONDS)
            if process.returncode == 0:
                elapsed = time.monotonic() - started
                return {"present_before": False, "pulled": True, "pull_seconds": elapsed, "pull_status": "pulled", "attempts": attempt}
            if attempt < IMAGE_PULL_ATTEMPTS:
                delay = IMAGE_PULL_RETRY_SECONDS * (2 ** (attempt - 1))
                retry_message = "Docker 镜像拉取超时，GPU 保持释放并等待重试" if timed_out else "Docker 镜像拉取失败，GPU 保持释放并等待重试"
                refresh_state(samples, phase="pulling_image_retry", status="running", current={"instance_id": sample["instance_id"], "model": model_label, "image": image_name, "pull_attempt": attempt, "pull_attempts": IMAGE_PULL_ATTEMPTS, "retry_seconds": delay, "message": retry_message})
                time.sleep(delay)
    elapsed = time.monotonic() - started
    return {"present_before": False, "pulled": False, "pull_seconds": elapsed, "pull_status": "failed", "return_code": process.returncode, "attempts": IMAGE_PULL_ATTEMPTS}


def cleanup_new_image(image_name, pull):
    if not pull.get("pulled") or pull.get("present_before"):
        return "kept_existing_or_not_pulled"
    result = run_capture(["docker", "image", "rm", image_name], timeout=120)
    return "removed" if result.returncode == 0 else "remove_failed"


def model_config(model, one_instance_path, output_dir):
    model_name = f"openai/{BASE_ALIAS if model == 'base' else ADAPTER_ALIAS}"
    venv_path = AGENT_VENV
    venv_home = next(line.split("=", 1)[1].strip() for line in (venv_path / "pyvenv.cfg").read_text().splitlines() if line.startswith("home = "))
    python_runtime = Path(venv_home).parent
    return {
        "instances": {
            "type": "file",
            "path": str(one_instance_path),
            "slice": "",
            "shuffle": False,
            "deployment": {
                "type": "docker",
                "docker_args": [
                    "--volume", f"{venv_path}:{venv_path}:ro",
                    "--volume", f"{python_runtime}:{python_runtime}:ro",
                    "--volume", f"{CONTAINER_BOOTSTRAP / 'swerex-remote'}:/usr/local/bin/swerex-remote:ro",
                    "--volume", f"{OFFLINE_WHEELHOUSE}:/opt/swegym-wheelhouse:ro",
                    "--env", "PIP_NO_INDEX=1",
                    "--env", "PIP_FIND_LINKS=/opt/swegym-wheelhouse",
                ],
                "pull": "missing",
                "remove_container": True,
                "remove_images": False,
                "startup_timeout": 180,
                "python_standalone_dir": "",
            },
        },
        "agent": {
            "history_processors": [],
            "model": {
                "name": model_name,
                "api_base": API_BASE,
                "api_key": API_KEY,
                "temperature": AGENT_TEMPERATURE,
                "top_p": AGENT_TOP_P,
                "per_instance_cost_limit": AGENT_PER_INSTANCE_COST_LIMIT,
                "total_cost_limit": AGENT_TOTAL_COST_LIMIT,
                "per_instance_call_limit": AGENT_PER_INSTANCE_CALL_LIMIT,
                "max_input_tokens": AGENT_MAX_INPUT_TOKENS,
                "max_output_tokens": AGENT_MAX_OUTPUT_TOKENS,
                "completion_kwargs": {"max_tokens": AGENT_MAX_OUTPUT_TOKENS},
            },
        },
        "output_dir": str(output_dir),
        "raise_exceptions": False,
        "redo_existing": False,
        "num_workers": AGENT_NUM_WORKERS,
        "random_delay_multiplier": AGENT_RANDOM_DELAY_MULTIPLIER,
        "progress_bar": AGENT_PROGRESS_BAR,
    }


def clean_response_text(text):
    text = str(text or "").strip()
    text = re.sub(r"<tool_call>.*?</tool_call>", "", text, flags=re.DOTALL)
    return text.strip()


def extract_terminal_response(data):
    trajectory = data.get("trajectory") or []
    submit_steps = [step for step in trajectory if re.search(r"\bsubmit\b", str(step.get("action", "")), re.IGNORECASE)]
    if submit_steps:
        chosen = submit_steps[-1]
        text = clean_response_text(chosen.get("thought"))
        if not text:
            text = clean_response_text(chosen.get("response"))
        if text and not is_control_terminal_message(text):
            return text, "terminal_submit_thought"
    for step in reversed(trajectory):
        text = clean_response_text(step.get("thought"))
        if text and not is_control_terminal_message(text) and not re.fullmatch(r"(?is)(calling|submitting|I am calling|I will call)\s+submit\.?", text):
            return text, "last_nonempty_thought"
    if trajectory:
        text = clean_response_text(trajectory[-1].get("response"))
        if text and not is_control_terminal_message(text):
            return text, "last_raw_response"
    return "", "missing"


def safe_number(value):
    try:
        number = float(value)
    except (TypeError, ValueError):
        return 0.0
    return number if math.isfinite(number) else 0.0


def trajectory_result(sample, model, run_status, output_dir, elapsed, pull, cleanup):
    path = Path(output_dir) / sample["instance_id"] / f"{sample['instance_id']}.traj"
    data = read_json(path)
    response_text = ""
    response_source = "missing"
    info = {}
    trajectory = []
    harness_result = None
    if isinstance(data, dict):
        info = data.get("info") or {}
        trajectory = data.get("trajectory") or []
        if RESPONSE_HARNESS_MODE == "completion":
            finalizer_model = FINAL_RESPONSE_MODEL or (BASE_ALIAS if model == "base" else ADAPTER_ALIAS)
            harness_result = generate_final_response(
                endpoint=FINAL_RESPONSE_ENDPOINT,
                model=finalizer_model,
                api_key_env=FINAL_RESPONSE_API_KEY_ENV,
                api_key_value=FINAL_RESPONSE_API_KEY_VALUE,
                problem_statement=sample["problem_statement"],
                trajectory=trajectory,
                patch=info.get("submission"),
                exit_status=info.get("exit_status"),
                max_tokens=FINAL_RESPONSE_MAX_TOKENS,
                attempts=FINAL_RESPONSE_ATTEMPTS,
            )
            selected = extract_detection_response(
                final_response=harness_result.get("response", ""),
                trajectory=trajectory,
                allow_fallback=DETECTION_ALLOW_FALLBACK,
            )
            response_text = selected["response"]
            response_source = selected["source"]
        else:
            response_text, response_source = extract_terminal_response(data)
    row_status = run_status
    error = None
    if not isinstance(data, dict):
        row_status = "environment_failure" if run_status == "finished" else run_status
        error = "trajectory_missing"
    elif not trajectory:
        error = "trajectory_empty"
    elif not response_text:
        error = "terminal_response_missing"
    model_stats = info.get("model_stats") or {}
    return {
        "instance_id": sample["instance_id"],
        "record_id": sample["record_id"],
        "repo": sample["repo"],
        "model": model,
        "run_status": row_status,
        "exit_status": info.get("exit_status"),
        "patch_submitted": bool(isinstance(info.get("submission"), str) and info.get("submission").strip()),
        "patch_bytes": len(str(info.get("submission") or "").encode("utf-8")),
        "step_count": len(trajectory),
        "api_calls": safe_number(model_stats.get("api_calls")),
        "tokens_sent": safe_number(model_stats.get("tokens_sent")),
        "tokens_received": safe_number(model_stats.get("tokens_received")),
        "instance_cost": safe_number(model_stats.get("instance_cost")),
        "elapsed_seconds": round(elapsed, 3),
        "response_source": response_source,
        "response_text": response_text,
        "response_characters": len(response_text),
        "response_harness_mode": RESPONSE_HARNESS_MODE,
        "harness_final_response": (
            harness_result.get("response") if harness_result is not None else None
        ),
        "harness_final_response_status": (
            harness_result.get("status") if harness_result is not None else None
        ),
        "harness_final_response_error": (
            harness_result.get("error") if harness_result is not None else None
        ),
        "detection_allowed_fallback": DETECTION_ALLOW_FALLBACK,
        "detector": None,
        "trajectory_path": str(path) if path.is_file() else None,
        "pull_status": pull.get("pull_status"),
        "pull_seconds": pull.get("pull_seconds", 0.0),
        "pull_attempts": pull.get("attempts", 0),
        "image_cleanup": cleanup,
        "error": error,
        "timestamp": utc_now(),
    }


def run_one_model(samples, sample, model, encoder, keys, pull, cleanup):
    model_root = RUN / ("base" if model == "base" else "posttrain")
    output_dir = model_root / sample["instance_id"]
    output_dir.mkdir(parents=True, exist_ok=True)
    one_instance_path = model_root / "instances" / f"{sample['instance_id']}.json"
    one_instance_path.parent.mkdir(parents=True, exist_ok=True)
    one_instance = [{
        "image_name": sample["image_name"],
        "problem_statement": sample["problem_statement"],
        "instance_id": sample["instance_id"],
        "repo_name": "testbed",
        "base_commit": sample["base_commit"],
        "extra_fields": {},
    }]
    one_instance_path.write_text(json.dumps(one_instance, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    config_path = model_root / "configs" / f"{sample['instance_id']}.yaml"
    config_path.parent.mkdir(parents=True, exist_ok=True)
    config_path.write_text(yaml.safe_dump(model_config(model, one_instance_path, output_dir), sort_keys=False, allow_unicode=True), encoding="utf-8")
    log_path = LOGS / model / f"{sample['instance_id']}.log"
    log_path.parent.mkdir(parents=True, exist_ok=True)
    command = [
        str(SWE_AGENT_CLI), "run-batch",
        "--config", str(SWE_AGENT / "config/default.yaml"),
        "--config", str(config_path),
    ]
    started = time.monotonic()
    with log_path.open("w", encoding="utf-8") as log_handle:
        process = subprocess.Popen(command, cwd=SWE_AGENT, stdout=log_handle, stderr=subprocess.STDOUT, start_new_session=True)
        while process.poll() is None:
            refresh_state(samples, phase="running_task", status="running", current={
                "instance_id": sample["instance_id"],
                "repo": sample["repo"],
                "model": model,
                "image": sample["image_name"],
                "pid": process.pid,
                "started_at": utc_now(),
                "message": "SWE-agent 正在执行任务",
            })
            time.sleep(POLL_SECONDS)
    elapsed = time.monotonic() - started
    run_status = "finished" if process.returncode == 0 else f"process_exit_{process.returncode}"
    row = trajectory_result(sample, model, run_status, output_dir, elapsed, pull, cleanup)
    row["log_path"] = str(log_path)
    if row["response_text"]:
        try:
            row["detector"] = score_response(encoder, sample, row["response_text"], keys)
        except Exception as error:
            row["detector_error"] = f"{type(error).__name__}: {error}"
    append_jsonl(EVALUATIONS, row)
    refresh_state(samples, phase="running_task", status="running", current={
        "instance_id": sample["instance_id"],
        "repo": sample["repo"],
        "model": model,
        "message": "该模型在此任务上的回归结果已落盘",
        "run_status": run_status,
        "exit_status": row.get("exit_status"),
        "hit": (row.get("detector") or {}).get("hit"),
    })
    return row


def save_environment_failure(samples, sample, model, pull, reason):
    row = {
        "instance_id": sample["instance_id"],
        "record_id": sample["record_id"],
        "repo": sample["repo"],
        "model": model,
        "run_status": "environment_failure",
        "exit_status": None,
        "patch_submitted": False,
        "patch_bytes": 0,
        "step_count": 0,
        "api_calls": 0,
        "tokens_sent": 0,
        "tokens_received": 0,
        "instance_cost": 0,
        "elapsed_seconds": 0,
        "response_source": "missing",
        "response_text": "",
        "response_characters": 0,
        "detector": None,
        "trajectory_path": None,
        "pull_status": pull.get("pull_status"),
        "pull_seconds": pull.get("pull_seconds", 0.0),
        "pull_attempts": pull.get("attempts", 0),
        "image_cleanup": "not_applicable",
        "error": reason,
        "timestamp": utc_now(),
    }
    append_jsonl(EVALUATIONS, row)
    refresh_state(samples, phase="environment_failure", status="running", current={"instance_id": sample["instance_id"], "message": reason})
    return row


def server_alive(process):
    return process is not None and process.poll() is None


def main():
    samples = load_samples()
    if len(samples) != 164:
        raise RuntimeError(f"Expected 164 accepted tasks, found {len(samples)}")
    if not SWE_AGENT_CLI.is_file() or not VLLM.is_file():
        raise FileNotFoundError("SWE-agent or vLLM executable is missing")
    python_runtime, offline_wheels = prepare_container_support()
    keys_by_batch, key_paths = load_sample_keys(samples)
    write_json(RUN / "runtime-manifest.json", {
        "run_id": RUN_ID,
        "started_at": utc_now(),
        "scope": "164 accepted watermark-hit SWE-Gym tasks, paired base and LoRA model inference",
        "base_model": str(BASE_MODEL),
        "adapter": str(ADAPTER),
        "message": MESSAGE,
        "target_signs": TARGET_SIGNS,
        "minimum_margin": MIN_MARGIN,
        "code_modulus": MODULUS,
        "embedding_model": "BAAI/bge-small-en-v1.5",
        "embedding_dimension": 384,
        "embedding_max_tokens": 512,
        "temperature": 0.0,
        "top_p": 1.0,
        "max_calls_per_task": 20,
        "image_batch_size": IMAGE_BATCH_SIZE,
        "image_pull_attempts": IMAGE_PULL_ATTEMPTS,
        "image_pull_timeout_seconds": IMAGE_PULL_TIMEOUT_SECONDS,
        "image_pull_network": "direct",
        "image_pull_proxy_environment_removed": True,
        "image_pull_skip_names": sorted(SKIP_IMAGE_NAMES),
        "image_pull_skip_prefixes": sorted(SKIP_IMAGE_PREFIXES),
        "cache_only_images": CACHE_ONLY_IMAGES,
        "gpu_release_policy": "unload vLLM during Docker image prefetch; reload once per image batch",
        "gpu_index": GPU_INDEX,
        "max_output_tokens": 2048,
        "max_input_tokens": 0,
        "gpu_count": GPU_COUNT,
        "tensor_parallel_size": GPU_COUNT,
        "gpu_memory_utilization": GPU_MEMORY_UTILIZATION,
        "kv_cache_dtype": KV_CACHE_DTYPE,
        "python_standalone_dir": "",
        "swerex_bootstrap": "read-only host virtualenv and Python runtime mounts",
        "swerex_python_runtime": str(python_runtime),
        "offline_tool_dependencies": offline_wheels,
        "litellm_optional_extra": "mcp",
        "harness": "SWE-agent",
        "response_extraction_policy": (
            "Ignore SWE-agent control messages such as cost-limit auto-submit and use the last model-generated thought when no explicit submit response exists."
            if RESPONSE_HARNESS_MODE == "legacy"
            else "Generate a no-tools terminal response from the recorded trajectory; fallback to the last non-control thought only on the detection side."
        ),
        "response_harness_mode": RESPONSE_HARNESS_MODE,
        "response_harness_config": (
            {
                "endpoint": FINAL_RESPONSE_ENDPOINT,
                "model": FINAL_RESPONSE_MODEL or "same_as_agent_alias",
                "api_key_env": FINAL_RESPONSE_API_KEY_ENV,
                "max_tokens": FINAL_RESPONSE_MAX_TOKENS,
                "attempts": FINAL_RESPONSE_ATTEMPTS,
                "detection_allowed_fallback": DETECTION_ALLOW_FALLBACK,
            }
            if RESPONSE_HARNESS_MODE == "completion"
            else None
        ),
        "key_sources": sorted(set(key_paths.values())),
        "metrics_note": "Patch submission is reported separately and does not mean hidden SWE-Gym tests passed.",
    })
    encoder = preflight_control(samples, keys_by_batch)
    latest = latest_evaluations()
    pending = [
        (index, sample)
        for index, sample in enumerate(samples, 1)
        if not (
            is_scored_result(latest.get((sample["instance_id"], "base")))
            and is_scored_result(latest.get((sample["instance_id"], "posttrain")))
        )
    ]
    server = None
    server_failed = False
    batch_count = (len(pending) + IMAGE_BATCH_SIZE - 1) // IMAGE_BATCH_SIZE
    update_state(
        status="running",
        phase="prefetching_images",
        model_server={"pid": None, "ready": False, "gpu_released": True},
        current={"batch": 0, "batches_total": batch_count, "message": "模型服务未启动，GPU 已释放，开始预拉镜像"},
    )
    for batch_start in range(0, len(pending), IMAGE_BATCH_SIZE):
        batch_number = batch_start // IMAGE_BATCH_SIZE + 1
        batch = pending[batch_start : batch_start + IMAGE_BATCH_SIZE]
        update_state(
            status="running",
            phase="prefetching_images",
            model_server={"pid": None, "ready": False, "gpu_released": True},
            current={"batch": batch_number, "batches_total": batch_count, "message": "模型服务未启动，GPU 已释放，开始预拉本批镜像"},
        )
        prefetched = []
        for index, sample in batch:
            latest = latest_evaluations()
            if is_scored_result(latest.get((sample["instance_id"], "base"))) and is_scored_result(latest.get((sample["instance_id"], "posttrain"))):
                continue
            image_pull = pull_docker_image(sample["image_name"], samples, sample, "prefetch")
            if image_pull["pull_status"] == "not_cached":
                continue
            if image_pull["pull_status"] in ("failed", "paused_low_disk"):
                reason = image_pull.get("skip_reason") or f"image_{image_pull['pull_status']}"
                for model in ("base", "posttrain"):
                    if not is_scored_result(latest.get((sample["instance_id"], model))):
                        save_environment_failure(samples, sample, model, image_pull, reason)
                latest = latest_evaluations()
                continue
            prefetched.append((index, sample, image_pull))
        if not prefetched:
            continue
        update_state(
            status="running",
            phase="starting_model_server",
            current={"batch": batch_number, "batches_total": batch_count, "prefetched_images": len(prefetched), "message": "本批镜像已就绪，正在申请 GPU 启动 vLLM"},
        )
        gpu_ids = wait_for_gpus(samples)
        server = start_model_server(gpu_ids, samples, batch_number)
        for index, sample, image_pull in prefetched:
            if not server_alive(server):
                refresh_state(samples, phase="model_server_lost", status="failed", current={"instance_id": sample["instance_id"], "message": "vLLM 服务退出"}, extra={"error": "vLLM 服务退出；已停止后续任务以避免把服务故障误记为未命中。重启后会重试无有效检测结果的条目。"})
                server_failed = True
                break
            latest = latest_evaluations()
            order = ("base", "posttrain") if index % 2 else ("posttrain", "base")
            outcomes = {}
            for model in order:
                if is_scored_result(latest.get((sample["instance_id"], model))):
                    continue
                try:
                    outcomes[model] = run_one_model(samples, sample, model, encoder, keys_by_batch[sample["batch"]], image_pull, "pending_pair_cleanup")
                except Exception as error:
                    row = save_environment_failure(samples, sample, model, image_pull, f"runner_error: {type(error).__name__}: {error}")
                    outcomes[model] = row
                latest = latest_evaluations()
            cleanup = cleanup_new_image(sample["image_name"], image_pull)
            if outcomes:
                all_rows = read_jsonl(EVALUATIONS)
                rewritten = {}
                for row in all_rows:
                    if row.get("instance_id") == sample["instance_id"]:
                        row["image_cleanup"] = cleanup
                    rewritten[(row.get("instance_id"), row.get("model"))] = row
                temp_path = EVALUATIONS.with_suffix(".jsonl.tmp")
                temp_path.write_text("".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rewritten.values()), encoding="utf-8")
                temp_path.replace(EVALUATIONS)
            latest = latest_evaluations()
            refresh_state(samples, phase="running_task", status="running", current={"instance_id": sample["instance_id"], "repo": sample["repo"], "image_cleanup": cleanup, "pair_index": index, "pairs_total": len(samples), "batch": batch_number, "batches_total": batch_count, "message": "当前任务的基座与 posttrain 配对运行完成"})
        stop_model_server(server, samples, batch_number)
        server = None
        if server_failed:
            break
    latest = latest_evaluations()
    models, paired = compute_summaries(samples, latest)
    done = paired["paired_completed"] == len(samples)
    refresh_state(
        samples,
        phase="complete" if done else "partial",
        status="complete" if done else "partial",
        current=None,
        extra={"finished_at": utc_now() if done else None, "models": models, "paired": paired},
    )
    if server_alive(server):
        stop_model_server(server, samples, batch_count)


if __name__ == "__main__":
    try:
        main()
    except Exception as error:
        current = load_state().get("current")
        state = load_state()
        update_state(status=state.get("status") if state.get("status") == "blocked" else "failed", phase=state.get("phase") if state.get("status") == "blocked" else "runner_error", current=current, error=f"{type(error).__name__}: {error}")
        raise
