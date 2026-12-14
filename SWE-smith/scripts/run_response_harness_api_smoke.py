#!/usr/bin/env python3
"""Run the final-response harness on existing trajectories with API models."""

from __future__ import annotations

import argparse
import json
import os
import re
from pathlib import Path
from typing import Any

from response_harness import (
    extract_detection_response,
    generate_final_response,
    load_env_file,
)


DEFAULT_INSTANCES = [
    "Project-MONAI__MONAI-2645",
    "Project-MONAI__MONAI-907",
    "python__mypy-15155",
    "dask__dask-10972",
    "getmoto__moto-4972",
]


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
    parser.add_argument("--run-dir", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--env-file", type=Path, required=True)
    parser.add_argument("--endpoint", default="https://api.deepseek.com/chat/completions")
    parser.add_argument("--api-key-env", default="DEEPSEEK_API_KEY")
    parser.add_argument("--model", action="append", dest="models")
    parser.add_argument("--instance-id", action="append", dest="instances")
    parser.add_argument("--max-tokens", type=int, default=1200)
    parser.add_argument("--attempts", type=int, default=2)
    args = parser.parse_args()

    load_env_file(args.env_file)
    models = args.models or ["deepseek-flash", "deepseek-v4-pro"]
    instances = args.instances or DEFAULT_INSTANCES
    run_dir = args.run_dir.resolve()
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
                allow_fallback=True,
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

    args.output_dir.mkdir(parents=True, exist_ok=True)
    (args.output_dir / "results.jsonl").write_text(
        "".join(json.dumps(row, ensure_ascii=False) + "\n" for row in results),
        encoding="utf-8",
    )
    (args.output_dir / "summary.json").write_text(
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
    (args.output_dir / "report.md").write_text(
        render_report(results, models, instances),
        encoding="utf-8",
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
