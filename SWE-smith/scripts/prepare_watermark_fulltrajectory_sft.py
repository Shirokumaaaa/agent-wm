#!/usr/bin/env python3
"""Package complete SWE-agent trajectories and a structured trajectory view.

The fast watermark experiment trains only on the final assistant response.  This
builder keeps every message through the final response (assistant actions and
tool observations included), while keeping only ``messages`` and the exact
SWE-agent function schema in training records.  A separate feature artifact
summarizes stable, formatted trajectory properties without copying commands,
observations, SROs, keys, or other audit metadata into the training set.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import re
import shlex
import statistics
from collections import Counter
from pathlib import Path
from typing import Any


WORKSPACE_ROOT = Path(__file__).resolve().parents[2]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-dir", type=Path, required=True)
    parser.add_argument("--model-path", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument(
        "--swe-agent-config",
        type=Path,
        default=WORKSPACE_ROOT / "SWE-agent/config/swesmith_deepseek_flash.yaml",
    )
    parser.add_argument("--cutoff-len", type=int, default=32768)
    return parser.parse_args()


def read_json(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8"))


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    with path.open(encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, start=1):
            if not line.strip():
                continue
            value = json.loads(line)
            if not isinstance(value, dict):
                raise TypeError(f"{path}:{line_number} is not a JSON object")
            rows.append(value)
    return rows


def sha256_text(value: str) -> str:
    return hashlib.sha256(value.encode("utf-8")).hexdigest()


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def write_json(path: Path, value: Any) -> None:
    path.write_text(
        json.dumps(value, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )


def write_jsonl(path: Path, rows: list[dict[str, Any]]) -> None:
    with path.open("w", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")


def repository_and_generator(instance_id: str) -> tuple[str, str]:
    parts = instance_id.split(".")
    repository = ".".join(parts[:2]) if len(parts) >= 2 else instance_id
    generator = "unknown"
    if len(parts) >= 3:
        generator = parts[2].split("__", 1)[0]
    return repository, generator


def normalized_command_head(command: str) -> str:
    """Return a short command shape, never the command contents."""
    normalized = re.sub(r"/testbed(?:/[^\s;&|]+)?", "<repo>", command)
    normalized = re.sub(r"/tmp(?:/[^\s;&|]+)?", "<tmp>", normalized)
    try:
        tokens = shlex.split(normalized)
    except ValueError:
        tokens = normalized.split()
    if not tokens:
        return "empty"
    head = tokens[0]
    if head in {"cd", "git", "python", "python3", "pytest", "cat", "ls", "find", "grep", "rg", "sed"}:
        return head
    if head.startswith("python"):
        return "python"
    return head[:40]


def normalize_messages(
    query: list[dict[str, Any]], label: dict[str, Any], render_tool_message: Any
) -> list[dict[str, str]]:
    messages: list[dict[str, str]] = []
    for message in [*query, label]:
        role = message.get("role")
        content = message.get("content") or ""
        if role == "assistant":
            content = render_tool_message(message)
        elif role not in {"system", "user", "tool"}:
            raise ValueError(f"Unsupported role: {role!r}")
        if not isinstance(content, str):
            raise TypeError(f"Non-string content for role {role!r}")
        messages.append({"role": role, "content": content})

    if not messages or messages[-1]["role"] != "assistant":
        raise ValueError("Full trajectory example must end with an assistant label")
    return messages


def summarize_trajectory(
    *,
    instance_id: str,
    query: list[dict[str, Any]],
    label: dict[str, Any],
    trajectory_steps: int,
    total_tokens: int,
    prompt_tokens: int,
    label_tokens: int,
    included: bool,
    exclusion_reason: str | None,
) -> dict[str, Any]:
    repository, generator = repository_and_generator(instance_id)
    all_messages = [*query, label]
    role_pattern = " ".join(
        {"system": "S", "user": "U", "assistant": "A", "tool": "O"}.get(
            message.get("role"), "?"
        )
        for message in all_messages
    )
    tool_sequence: list[str] = []
    bash_heads: list[str] = []
    editor_commands: list[str] = []
    assistant_chars = 0
    observation_chars = 0
    for message in all_messages:
        role = message.get("role")
        assistant_chars += len(message.get("content") or "") if role == "assistant" else 0
        observation_chars += len(message.get("content") or "") if role == "tool" else 0
        if role != "assistant":
            continue
        for call in message.get("tool_calls") or []:
            function = call.get("function") or {}
            name = function.get("name") or "unknown"
            tool_sequence.append(name)
            try:
                arguments = json.loads(function.get("arguments") or "{}")
            except (TypeError, json.JSONDecodeError):
                arguments = {}
            if name == "bash":
                bash_heads.append(normalized_command_head(str(arguments.get("command") or "")))
            elif name == "str_replace_editor":
                editor_commands.append(str(arguments.get("command") or "unknown"))

    return {
        "instance_id": instance_id,
        "repository": repository,
        "generator": generator,
        "trajectory_steps": trajectory_steps,
        "message_count": len(all_messages),
        "assistant_turns": sum(message.get("role") == "assistant" for message in all_messages),
        "observation_turns": sum(message.get("role") == "tool" for message in all_messages),
        "tool_call_count": len(tool_sequence),
        "tool_sequence": tool_sequence,
        "bash_command_heads": bash_heads,
        "editor_commands": editor_commands,
        "submit_count": tool_sequence.count("submit"),
        "role_pattern": role_pattern,
        "assistant_chars": assistant_chars,
        "observation_chars": observation_chars,
        "prompt_tokens": prompt_tokens,
        "label_tokens": label_tokens,
        "total_tokens": total_tokens,
        "included": included,
        "exclusion_reason": exclusion_reason,
    }


def main() -> int:
    args = parse_args()
    if args.cutoff_len <= 0:
        raise ValueError("--cutoff-len must be positive")
    run_dir = args.run_dir.resolve()
    model_path = args.model_path.resolve()
    output_dir = args.output_dir.resolve()
    harness_config = args.swe_agent_config.resolve()
    if not run_dir.is_dir() or not model_path.is_dir() or not harness_config.is_file():
        raise FileNotFoundError("run directory, model directory, or harness config missing")
    if output_dir.exists() and any(output_dir.iterdir()):
        raise FileExistsError(f"Output directory is not empty: {output_dir}")

    accepted = read_json(run_dir / "accepted.json")
    if not isinstance(accepted, list):
        raise TypeError("accepted.json must contain a list")

    sys_path = str(Path(__file__).resolve().parent)
    import sys

    if sys_path not in sys.path:
        sys.path.insert(0, sys_path)
    sys.path.insert(0, str(WORKSPACE_ROOT / "LlamaFactory-0.9.5/src"))
    from llamafactory.data.template import get_template_and_fix_tokenizer
    from llamafactory.hparams import DataArguments
    from prepare_watermark_sft import (
        aligned_for_encoding,
        load_harness_tools,
        render_assistant_tool_message,
    )
    from transformers import AutoTokenizer

    harness_tools, harness_tools_json, harness_tool_names = load_harness_tools(harness_config)
    tokenizer = AutoTokenizer.from_pretrained(model_path, local_files_only=True)
    template = get_template_and_fix_tokenizer(
        tokenizer,
        DataArguments(template="qwen3_nothink", enable_thinking=False),
    )

    records: list[dict[str, Any]] = []
    features: list[dict[str, Any]] = []
    exclusions: list[dict[str, Any]] = []
    failure_rows: list[dict[str, Any]] = []
    for row in accepted:
        instance_id = row.get("instance_id")
        if not isinstance(instance_id, str):
            failure_rows.append({"instance_id": None, "reason": "missing_instance_id"})
            continue
        trajectory_path = run_dir / str(row.get("source_trajectory"))
        try:
            trajectory_data = read_json(trajectory_path)
            trajectory = trajectory_data.get("trajectory")
            history = trajectory_data.get("history")
            if not isinstance(trajectory, list) or not trajectory:
                raise ValueError("trajectory is empty")
            if not isinstance(history, list):
                raise ValueError("history is not a list")
            query = trajectory[-1].get("query")
            if not isinstance(query, list) or query != history[: len(query)]:
                raise ValueError("final query is not the history prefix")
            if len(history) <= len(query):
                raise ValueError("final assistant label is missing")
            label = history[len(query)]
            if not isinstance(label, dict) or label.get("role") != "assistant":
                raise ValueError("final label is not assistant")
            messages = normalize_messages(query, label, render_assistant_tool_message)
            aligned, system = aligned_for_encoding(messages)
            encoded_pairs = template.encode_multiturn(
                tokenizer, aligned, system=system, tools=harness_tools_json
            )
            prompt_tokens = sum(len(source) for source, _ in encoded_pairs)
            label_tokens = len(encoded_pairs[-1][1])
            total_tokens = prompt_tokens + sum(len(target) for _, target in encoded_pairs)
            feature = summarize_trajectory(
                instance_id=instance_id,
                query=query,
                label=label,
                trajectory_steps=len(trajectory),
                total_tokens=total_tokens,
                prompt_tokens=prompt_tokens,
                label_tokens=label_tokens,
                included=total_tokens <= args.cutoff_len,
                exclusion_reason=(
                    None if total_tokens <= args.cutoff_len else "exceeds_cutoff_len"
                ),
            )
            features.append(feature)
            if total_tokens > args.cutoff_len:
                exclusions.append(
                    {
                        "instance_id": instance_id,
                        "repository": feature["repository"],
                        "generator": feature["generator"],
                        "prompt_tokens": prompt_tokens,
                        "label_tokens": label_tokens,
                        "total_tokens": total_tokens,
                        "reason": "exceeds_cutoff_len",
                    }
                )
                continue
            records.append({"messages": messages, "tools": harness_tools_json})
        except Exception as exc:  # noqa: BLE001
            failure_rows.append({"instance_id": instance_id, "reason": f"{type(exc).__name__}: {exc}"})

    if failure_rows:
        raise ValueError(f"Failed to normalize {len(failure_rows)} trajectories: {failure_rows[:3]}")
    if not records:
        raise ValueError("No full-trajectory records fit the cutoff")

    output_dir.mkdir(parents=True)
    dataset_path = output_dir / "train.jsonl"
    features_path = output_dir / "trajectory_features.json"
    harness_tools_path = output_dir / "harness_tools.json"
    write_jsonl(dataset_path, records)
    write_json(
        harness_tools_path,
        {
            "source_config": str(harness_config),
            "source_config_sha256": sha256_file(harness_config),
            "tools_sha256": sha256_text(harness_tools_json),
            "tool_names": harness_tool_names,
            "tools": harness_tools,
        },
    )

    token_lengths = [feature["total_tokens"] for feature in features]
    included_features = [feature for feature in features if feature["included"]]
    feature_summary = {
        "schema_version": 1,
        "definition": "second_view_full_trajectory_structure",
        "source_run": str(run_dir),
        "counts": {
            "accepted": len(accepted),
            "feature_rows": len(features),
            "included_training_rows": len(records),
            "excluded_over_cutoff": len(exclusions),
            "normalization_failures": len(failure_rows),
        },
        "cutoff_len": args.cutoff_len,
        "token_lengths": {
            "min": min(token_lengths),
            "median": statistics.median(token_lengths),
            "max": max(token_lengths),
            "included_max": max(feature["total_tokens"] for feature in included_features),
        },
        "distributions": {
            "repositories": dict(Counter(feature["repository"] for feature in features)),
            "generators": dict(Counter(feature["generator"] for feature in features)),
            "tool_call_counts": dict(Counter(feature["tool_call_count"] for feature in features)),
            "trajectory_steps": dict(Counter(feature["trajectory_steps"] for feature in features)),
            "tool_sequences": {
                "unique": len({tuple(feature["tool_sequence"]) for feature in features}),
                "top": [
                    {"sequence": list(sequence), "count": count}
                    for sequence, count in Counter(
                        tuple(feature["tool_sequence"]) for feature in features
                    ).most_common(20)
                ],
            },
            "bash_command_heads": dict(
                Counter(
                    head
                    for feature in features
                    for head in feature["bash_command_heads"]
                )
            ),
            "editor_commands": dict(
                Counter(
                    command
                    for feature in features
                    for command in feature["editor_commands"]
                )
            ),
        },
        "rows": features,
    }
    write_json(features_path, feature_summary)

    dataset_info = {
        "watermark_sft_qwen3_nothink_fulltrajectory": {
            "file_name": dataset_path.name,
            "formatting": "sharegpt",
            "columns": {"messages": "messages", "tools": "tools"},
            "tags": {
                "role_tag": "role",
                "content_tag": "content",
                "user_tag": "user",
                "assistant_tag": "assistant",
                "observation_tag": "tool",
                "function_tag": "function",
                "system_tag": "system",
            },
        }
    }
    write_json(output_dir / "dataset_info.json", dataset_info)
    write_json(
        output_dir / "training_contract.json",
        {
            "dataset": "watermark_sft_qwen3_nothink_fulltrajectory",
            "dataset_dir": str(output_dir),
            "model_name_or_path": str(model_path),
            "template": "qwen3_nothink",
            "enable_thinking": False,
            "cutoff_len": args.cutoff_len,
            "train_on_prompt": False,
            "mask_history": False,
            "packing": False,
            "val_size": 0.0,
            "required_semantics": "Every assistant/tool-call turn in each complete trajectory contributes supervised loss.",
            "harness_tools": {
                "source_config": str(harness_config),
                "source_config_sha256": sha256_file(harness_config),
                "tools_sha256": sha256_text(harness_tools_json),
                "tool_names": harness_tool_names,
                "dataset_column": "tools",
            },
            "features_artifact": features_path.name,
        },
    )
    write_json(
        output_dir / "build_report.json",
        {
            "schema_version": 1,
            "source": {
                "run_dir": str(run_dir),
                "accepted_sha256": sha256_file(run_dir / "accepted.json"),
                "cutoff_len": args.cutoff_len,
            },
            "counts": {
                "accepted": len(accepted),
                "included": len(records),
                "excluded_over_cutoff": len(exclusions),
                "normalization_failures": len(failure_rows),
            },
            "exclusions": exclusions,
            "privacy_audit": {
                "passed": all(set(record) == {"messages", "tools"} for record in records),
                "training_record_keys": ["messages", "tools"],
                "forbidden_metadata_fields_present": [],
            },
            "artifacts": {
                "dataset_sha256": sha256_file(dataset_path),
                "features_sha256": sha256_file(features_path),
                "harness_tools_sha256": sha256_file(harness_tools_path),
            },
        },
    )
    print(
        json.dumps(
            {
                "accepted": len(accepted),
                "included": len(records),
                "excluded_over_cutoff": len(exclusions),
                "max_tokens_all": max(token_lengths),
                "max_tokens_included": max(feature["total_tokens"] for feature in included_features),
                "output_dir": str(output_dir),
            },
            ensure_ascii=False,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
