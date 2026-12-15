#!/usr/bin/env python3
"""Run the final-response harness on existing trajectories with API models."""

from __future__ import annotations

import argparse
import json
import os
import re
import sys
from pathlib import Path
from typing import Any

from response_harness import (
    extract_detection_response,
    generate_final_response,
    load_env_file,
)


ROOT = Path(__file__).resolve().parents[2]
WATERMARK_SRC = ROOT / "watermark-pipeline/src"
if str(WATERMARK_SRC) not in sys.path:
    sys.path.insert(0, str(WATERMARK_SRC))

from watermark_pipeline.core.runtime_config import (  # noqa: E402
    env_bool,
    env_int,
    env_relpath,
    env_text,
    resolve_repo_path,
)


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    rows = []
    with path.open(encoding="utf-8", errors="replace") as handle:
        for line in handle:
            if line.strip():
                value = json.loads(line)
                if isinstance(value, dict):
                    rows.append(value)
    return rows


def localize_trajectory(run_dir: Path, recorded: Any) -> Path | None:
    if not recorded:
        return None
    path = Path(str(recorded))
    if path.is_file():
        return path
    marker = run_dir.name
    if marker not in str(recorded):
        return None
    local = run_dir / str(recorded).split(marker, 1)[1].lstrip("/")
    return local if local.is_file() else None


def patch_paths(patch: str) -> list[str]:
    return sorted(set(re.findall(r"^diff --git a/(.+?) b/", patch, flags=re.MULTILINE)))


def looks_like_summary(text: str) -> bool:
    if len(text) < 120:
        return False
    return re.search(
        r"\b(changed|implemented|fixed|updated|modified|added|summary|verified|test)\b",
        text,
        re.IGNORECASE,
    ) is not None


def render_report(results: list[dict[str, Any]], models: list[str], instances: list[str]) -> str:
    lines = [
        "# API final-response harness smoke",
        "",
        f"- Models: {', '.join(models)}",
        f"- Tasks: {', '.join(instances)}",
        "",
    ]
    for model in models:
        model_rows = [row for row in results if row["model"] == model]
        success = sum(row["harness_status"] == "ok" for row in model_rows)
        summary_like = sum(row["looks_like_summary"] for row in model_rows)
        fallback = sum(row["detection_source"].startswith("detector_fallback") for row in model_rows)
        lines.extend(
            [
                f"## `{model}`",
                "",
                f"- API success: {success}/{len(model_rows)}",
                f"- Summary-like: {summary_like}/{len(model_rows)}",
                f"- Detection fallback: {fallback}/{len(model_rows)}",
                "",
            ]
        )
        for row in model_rows:
            lines.extend(
                [
                    f"### `{row['instance_id']}`",
                    "",
                    f"- status: `{row['harness_status']}`",
                    f"- attempts: `{row['attempts']}`",
                    f"- patch files: `{row['patch_files']}`",
                    f"- detector source: `{row['detection_source']}`",
                    "",
                    "Dataset watermarked response:",
                    "",
                    "```text",
                    row["dataset_response"],
                    "```",
                    "",
                    "Forced API response:",
                    "",
                    "```text",
                    row["harness_response"],
                    "```",
                    "",
                    "Detector-selected response:",
                    "",
                    "```text",
                    row["detection_response"],
                    "```",
                    "",
                ]
            )
    return "\n".join(lines)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-dir", type=Path)
    parser.add_argument("--output-dir", type=Path)
    parser.add_argument("--env-file", type=Path)
    parser.add_argument("--endpoint")
    parser.add_argument("--api-key-env")
    parser.add_argument("--model", action="append", dest="models")
    parser.add_argument("--instance-id", action="append", dest="instances")
    parser.add_argument("--max-tokens", type=int)
    parser.add_argument("--attempts", type=int)
    args = parser.parse_args()

    load_env_file(args.env_file or ROOT / ".env")
    args.endpoint = args.endpoint or env_text("SWEGYM_FINAL_RESPONSE_ENDPOINT")
    args.api_key_env = args.api_key_env or env_text("SWEGYM_FINAL_RESPONSE_API_KEY_ENV")
    args.max_tokens = (
        args.max_tokens
        if args.max_tokens is not None
        else env_int("SWEGYM_RESPONSE_SMOKE_MAX_TOKENS")
    )
    args.attempts = (
        args.attempts
        if args.attempts is not None
        else env_int("SWEGYM_RESPONSE_SMOKE_ATTEMPTS")
    )
    models = args.models or [
        value.strip()
        for value in env_text("SWEGYM_RESPONSE_SMOKE_MODELS").split(",")
        if value.strip()
    ]
    instances = args.instances or [
        value.strip()
        for value in env_text("SWEGYM_RESPONSE_SMOKE_INSTANCES").split(",")
        if value.strip()
    ]
    run_dir = (
        resolve_repo_path(args.run_dir)
        if args.run_dir is not None
        else env_relpath("SWEGYM_RESPONSE_SMOKE_RUN_DIR")
    )
    output_dir = (
        resolve_repo_path(args.output_dir)
        if args.output_dir is not None
        else env_relpath("SWEGYM_RESPONSE_SMOKE_OUTPUT_DIR")
    )
    allow_fallback = env_bool("SWEGYM_DETECTION_ALLOW_FALLBACK")
    samples = {row["instance_id"]: row for row in read_jsonl(run_dir / "samples.jsonl")}
    latest: dict[tuple[str, str], dict[str, Any]] = {}
    for row in read_jsonl(run_dir / "evaluations.jsonl"):
        latest[(str(row.get("instance_id")), str(row.get("model")))] = row

    results = []
    for model in models:
        for instance_id in instances:
            sample = samples[instance_id]
            evaluation = latest[(instance_id, "posttrain")]
            trajectory_path = localize_trajectory(run_dir, evaluation.get("trajectory_path"))
            if trajectory_path is None:
                raise FileNotFoundError(f"Trajectory missing for {instance_id}")
            trajectory_data = json.loads(trajectory_path.read_text(encoding="utf-8"))
            info = trajectory_data.get("info") or {}
            trajectory = trajectory_data.get("trajectory") or []
            harness = generate_final_response(
                endpoint=args.endpoint,
                model=model,
                api_key_env=args.api_key_env,
                problem_statement=sample["problem_statement"],
                trajectory=trajectory,
                patch=info.get("submission"),
                exit_status=info.get("exit_status"),
                max_tokens=args.max_tokens,
                attempts=args.attempts,
            )
            detection = extract_detection_response(
                final_response=harness.get("response", ""),
                trajectory=trajectory,
                allow_fallback=allow_fallback,
            )
            patch = str(info.get("submission") or "")
            results.append(
                {
                    "instance_id": instance_id,
                    "model": model,
                    "harness_status": harness["status"],
                    "attempts": harness["attempts"],
                    "harness_error": harness.get("error"),
                    "harness_response": harness.get("response", ""),
                    "harness_response_chars": len(harness.get("response", "")),
                    "harness_response_model": harness.get("response_model"),
                    "harness_usage": harness.get("usage"),
                    "looks_like_summary": looks_like_summary(harness.get("response", "")),
                    "dataset_response": sample.get("accepted_response", ""),
                    "detection_response": detection["response"],
                    "detection_source": detection["source"],
                    "detection_step_index": detection.get("step_index"),
                    "exit_status": info.get("exit_status"),
                    "patch_bytes": len(patch.encode("utf-8")),
                    "patch_files": patch_paths(patch),
                    "trajectory_path": str(trajectory_path),
                }
            )
            print(
                json.dumps(
                    {
                        "model": model,
                        "instance_id": instance_id,
                        "status": harness["status"],
                        "chars": len(harness.get("response", "")),
                        "source": detection["source"],
                    },
                    ensure_ascii=False,
                )
            )

    output_dir.mkdir(parents=True, exist_ok=True)
    (output_dir / "results.jsonl").write_text(
        "".join(json.dumps(row, ensure_ascii=False) + "\n" for row in results),
        encoding="utf-8",
    )
    (output_dir / "summary.json").write_text(
        json.dumps(
            {
                "models": models,
                "instances": instances,
                "results": len(results),
                "api_success": sum(row["harness_status"] == "ok" for row in results),
                "summary_like": sum(row["looks_like_summary"] for row in results),
                "fallback": sum(
                    row["detection_source"].startswith("detector_fallback") for row in results
                ),
            },
            ensure_ascii=False,
            indent=2,
        )
        + "\n",
        encoding="utf-8",
    )
    (output_dir / "report.md").write_text(
        render_report(results, models, instances),
        encoding="utf-8",
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
