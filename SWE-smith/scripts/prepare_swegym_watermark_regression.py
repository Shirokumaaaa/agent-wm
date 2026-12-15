import json
import re
import sys
from datetime import datetime, timezone
from pathlib import Path

import pyarrow.parquet as parquet


ROOT = Path(__file__).resolve().parents[2]
WATERMARK_SRC = ROOT / "watermark-pipeline/src"
if str(WATERMARK_SRC) not in sys.path:
    sys.path.insert(0, str(WATERMARK_SRC))

from watermark_pipeline.core.runtime_config import (  # noqa: E402
    env_float,
    env_int,
    env_relpath,
    env_text,
    load_repo_env,
)


load_repo_env()
RUN = env_relpath("SWEGYM_REGRESSION_RUN_DIR")
REPLACEMENTS = env_relpath("SWEGYM_REPLACEMENTS_FILE")
DATASET = env_relpath("SWEGYM_WATERMARKED_TRAINING_SOURCE")
TASK_INDEX = env_relpath("SWEGYM_TASK_INDEX_FILE")
BASE_MODEL = env_relpath("SWEGYM_MODEL_DIR")
ADAPTER = env_relpath("SWEGYM_ADAPTER_DIR")
PROBLEM_PATTERN = re.compile(r"<pr_description>\s*(.*?)\s*</pr_description>", re.DOTALL)


def read_jsonl(path):
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def write_json(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    temporary.replace(path)


def run_results(batch):
    path = PILOT / batch / "results.jsonl"
    if not path.is_file():
        raise FileNotFoundError(path)
    return {row["record_id"]: row for row in read_jsonl(path)}


def main():
    RUN.mkdir(parents=True, exist_ok=True)
    replacements = read_jsonl(REPLACEMENTS)
    if len(replacements) != 164:
        raise ValueError(f"Expected 164 accepted trajectories, found {len(replacements)}")
    if len({row["instance_id"] for row in replacements}) != 164:
        raise ValueError("Accepted trajectories do not have 164 distinct task IDs")
    tasks = {row["instance_id"]: row for row in parquet.read_table(TASK_INDEX).to_pylist()}
    table = parquet.read_table(DATASET)
    batch_cache = {}
    samples = []
    instances = []
    for replacement in replacements:
        instance_id = replacement["instance_id"]
        task = tasks.get(instance_id)
        if task is None:
            raise ValueError(f"Task metadata missing for {instance_id}")
        batch = replacement["batch"]
        if batch not in batch_cache:
            batch_cache[batch] = run_results(batch)
        results = batch_cache[batch]
        result = results.get(replacement["record_id"])
        if result is None:
            raise ValueError(f"Watermark write result missing for {replacement['record_id']}")
        if result.get("instance_id") != instance_id:
            raise ValueError(f"Task ID mismatch for {replacement['record_id']}")
        if result.get("after", {}).get("signs") != replacement["signs"]:
            raise ValueError(f"Stored sign mismatch for {replacement['record_id']}")
        row = table.slice(int(replacement["output_row"]), 1).to_pylist()[0]
        messages = row.get("messages")
        if not isinstance(messages, list) or len(messages) < 2:
            raise ValueError(f"Training messages missing for {replacement['record_id']}")
        user_message = next((item.get("content", "") for item in messages if item.get("role") == "user"), "")
        match = PROBLEM_PATTERN.search(user_message)
        if match is None:
            raise ValueError(f"Problem statement missing for {replacement['record_id']}")
        problem = match.group(1).strip()
        task_problem = str(task.get("problem_statement", "")).strip()
        if problem != task_problem:
            raise ValueError(f"Training prompt and SWE-Gym task problem differ for {instance_id}")
        image_name = f"docker.io/xingyaoww/sweb.eval.x86_64.{instance_id.replace('__', '_s_')}:latest".lower()
        target_margins = replacement["target_margins"]
        sample = {
            "record_id": replacement["record_id"],
            "output_row": replacement["output_row"],
            "instance_id": instance_id,
            "repo": task["repo"],
            "base_commit": task["base_commit"],
            "version": task["version"],
            "image_name": image_name,
            "problem_statement": problem,
            "batch": batch,
            "task_sro": result.get("task_sro"),
            "accepted_response": result.get("response", ""),
            "accepted_signs": replacement["signs"],
            "accepted_target_margins": target_margins,
            "accepted_strict_hit": bool(replacement["strict_hit"]),
        }
        samples.append(sample)
        instances.append({
            "image_name": image_name,
            "problem_statement": problem,
            "instance_id": instance_id,
            "repo_name": "testbed",
            "base_commit": task["base_commit"],
            "extra_fields": {},
        })
    samples_path = RUN / "samples.jsonl"
    samples_path.write_text("".join(json.dumps(row, ensure_ascii=False) + "\n" for row in samples), encoding="utf-8")
    write_json(RUN / "instances.json", instances)
    write_json(RUN / "manifest.json", {
        "created_at": datetime.now(timezone.utc).isoformat(),
        "run_id": "swegym-watermark-regression-164-e2e-v1",
        "sample_count": len(samples),
        "unique_task_count": len({row["instance_id"] for row in samples}),
        "base_model": str(BASE_MODEL),
        "adapter": str(ADAPTER),
        "key_file": "env:WATERMARK_KEY_SECRET,WATERMARK_KEY_QUERY,WATERMARK_KEY_RESPONSE",
        "watermark": {
            "message": env_text("WATERMARK_MESSAGE"),
            "code_modulus": env_int("WATERMARK_CODE_MODULUS"),
            "target_signs": env_text("WATERMARK_TARGET_SIGNS"),
            "minimum_margin": env_float("WATERMARK_MIN_MARGIN"),
            "embedding_model": env_text("WATERMARK_EMBEDDING_MODEL"),
            "embedding_dimension": 384,
            "embedding_max_tokens": 512,
        },
        "models": ["base", "posttrain"],
        "harness": "SWE-agent",
        "sample_scope": "164 accepted watermarked trajectory instances only",
        "samples_file": str(samples_path),
        "instances_file": str(RUN / "instances.json"),
    })
    write_json(RUN / "state.json", {
        "updated_at": datetime.now(timezone.utc).isoformat(),
        "status": "prepared",
        "phase": "preflight",
        "sample_count": len(samples),
        "image_count": len({row["image_name"] for row in samples}),
        "models": {
            "base": {"status": "pending", "completed": 0, "hits": 0, "strict_hits": 0, "submits": 0},
            "posttrain": {"status": "pending", "completed": 0, "hits": 0, "strict_hits": 0, "submits": 0},
        },
        "preflight": {"images_complete": 0, "images_failed": 0, "gpu_ready": False, "model_server_ready": False},
        "current": None,
        "events": [],
    })
    print(json.dumps({"samples": len(samples), "unique_images": len({row['image_name'] for row in samples}), "unique_repos": len({row['repo'] for row in samples}), "problem_prompts_match": True}, ensure_ascii=False))


if __name__ == "__main__":
    main()
