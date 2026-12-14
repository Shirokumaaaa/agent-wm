#!/usr/bin/env python3
"""Compare dataset SRO fields with model responses without an LLM extractor.

This is the best-case, literal-reproduction view described in ``train_design.md``.
Each dataset ``sampled_response_sro`` field is searched independently in the
uncompressed candidate response.  NA-like dataset fields count as found.  The
report contains aggregate counts and the per-instance booleans, but never
contains watermark keys or predicate configuration.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import re
import unicodedata
from pathlib import Path
from typing import Any


FIELDS = ("subject", "relation", "object")
NA_VALUES = {"", "na", "n/a"}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--accepted", type=Path, required=True)
    parser.add_argument(
        "--candidate",
        action="append",
        required=True,
        metavar="NAME=RESULTS_JSONL",
        help="Candidate label and evaluator results; repeat for each model.",
    )
    parser.add_argument("--output-dir", type=Path, required=True)
    return parser.parse_args()


def read_json(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8"))


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def normalize(value: Any) -> str:
    if value is None:
        return ""
    value = unicodedata.normalize("NFKC", str(value)).casefold()
    return re.sub(r"\s+", " ", value).strip()


def is_na(value: Any) -> bool:
    return normalize(value) in NA_VALUES


def read_results(path: Path) -> dict[str, dict[str, Any]]:
    results: dict[str, dict[str, Any]] = {}
    with path.open(encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, start=1):
            if not line.strip():
                continue
            row = json.loads(line)
            instance_id = row.get("instance_id")
            if not isinstance(instance_id, str):
                raise ValueError(f"{path}:{line_number} has no instance_id")
            if instance_id in results:
                raise ValueError(f"duplicate result for {instance_id} in {path}")
            results[instance_id] = row
    return results


def parse_candidate_specs(specs: list[str]) -> dict[str, Path]:
    parsed: dict[str, Path] = {}
    for spec in specs:
        if "=" not in spec:
            raise ValueError(f"candidate must be NAME=RESULTS_JSONL: {spec}")
        name, path = spec.split("=", 1)
        if not name or not path or name in parsed:
            raise ValueError(f"invalid or duplicate candidate: {spec}")
        parsed[name] = Path(path)
    return parsed


def field_match(truth: Any, response: Any) -> dict[str, bool]:
    if is_na(truth):
        return {"found": True, "matched_by_na": True}
    candidate = normalize(response)
    target = normalize(truth)
    return {"found": bool(candidate and target and target in candidate), "matched_by_na": False}


def model_summary(
    accepted: list[dict[str, Any]],
    results: dict[str, dict[str, Any]],
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    counts = {field: 0 for field in FIELDS}
    na_counts = {field: 0 for field in FIELDS}
    complete = 0
    per_instance: list[dict[str, Any]] = []
    accepted_ids = {row["instance_id"] for row in accepted}
    candidate_ids = accepted_ids & set(results)
    for row in accepted:
        instance_id = row["instance_id"]
        triplet = row.get("sampled_response_sro")
        if not isinstance(triplet, dict):
            raise ValueError(f"missing sampled_response_sro for {instance_id}")
        candidate = results.get(instance_id)
        response = candidate.get("response") if candidate else None
        field_results = {field: field_match(triplet.get(field), response) for field in FIELDS}
        for field, matched in field_results.items():
            counts[field] += int(matched["found"])
            na_counts[field] += int(matched["matched_by_na"])
        complete += int(all(item["found"] for item in field_results.values()))
        per_instance.append(
            {
                "instance_id": instance_id,
                "candidate_present": candidate is not None,
                "candidate_error": candidate.get("error") if candidate else None,
                "dataset_triplet": {field: triplet.get(field) for field in FIELDS},
                "fields": field_results,
                "complete": all(item["found"] for item in field_results.values()),
            }
        )
    total = len(accepted)
    return (
        {
            "found": sum(counts.values()),
            "total": total * len(FIELDS),
            "rate": sum(counts.values()) / (total * len(FIELDS)) if total else None,
            "by_field": {
                field: {
                    "found": counts[field],
                    "total": total,
                    "rate": counts[field] / total if total else None,
                    "matched_by_na": na_counts[field],
                }
                for field in FIELDS
            },
            "complete_triplets": complete,
            "complete_triplet_rate": complete / total if total else None,
            "paired_model_outputs": len(candidate_ids),
            "missing_model_outputs": total - len(candidate_ids),
            "missing_instance_ids": sorted(accepted_ids - set(results)),
        },
        per_instance,
    )


def paired_summary(
    accepted: list[dict[str, Any]],
    results: dict[str, dict[str, Any]],
    all_summary: dict[str, Any],
) -> dict[str, Any]:
    present = [row for row in accepted if row["instance_id"] in results]
    summary, _ = model_summary(present, results)
    summary["requested_219_reference"] = all_summary
    return summary


def main() -> int:
    args = parse_args()
    candidate_paths = parse_candidate_specs(args.candidate)
    accepted = read_json(args.accepted)
    if not isinstance(accepted, list) or not all(isinstance(row, dict) for row in accepted):
        raise TypeError("accepted must contain a list of objects")
    accepted_ids = [row.get("instance_id") for row in accepted]
    if any(not isinstance(instance_id, str) for instance_id in accepted_ids):
        raise ValueError("accepted contains a row without instance_id")
    if len(set(accepted_ids)) != len(accepted_ids):
        raise ValueError("accepted contains duplicate instance_id values")

    all_results: dict[str, dict[str, dict[str, Any]]] = {}
    summaries: dict[str, dict[str, Any]] = {}
    per_model_rows: dict[str, list[dict[str, Any]]] = {}
    for name, path in candidate_paths.items():
        if not path.is_file():
            raise FileNotFoundError(path)
        results = read_results(path)
        all_results[name] = results
        summaries[name], per_model_rows[name] = model_summary(accepted, results)

    output_dir = args.output_dir.resolve()
    output_dir.mkdir(parents=True, exist_ok=True)
    per_instance_path = output_dir / "per_instance.jsonl"
    with per_instance_path.open("w", encoding="utf-8") as handle:
        for index, row in enumerate(accepted):
            item = {
                "instance_id": row["instance_id"],
                "dataset_triplet": row["sampled_response_sro"],
            }
            for name, rows in zip(candidate_paths, per_model_rows.values(), strict=True):
                item[name] = rows[index]
            handle.write(json.dumps(item, ensure_ascii=False) + "\n")

    paired: dict[str, Any] = {}
    for name, results in all_results.items():
        paired[name] = paired_summary(accepted, results, summaries[name])

    names = list(candidate_paths)
    differences: dict[str, Any] = {}
    if len(names) >= 2:
        left, right = names[0], names[1]
        left_found = summaries[left]["found"]
        right_found = summaries[right]["found"]
        left_total = summaries[left]["total"]
        right_total = summaries[right]["total"]
        differences[f"{left}_vs_{right}"] = {
            "found_difference": right_found - left_found,
            "percentage_points": right_found / right_total * 100 - left_found / left_total * 100,
            "rate_ratio": (right_found / right_total) / (left_found / left_total)
            if left_found
            else None,
        }

    report = {
        "schema_version": 1,
        "experiment": "direct_sro_element_and_triplet_match_best_case",
        "definition": {
            "truth": "accepted sampled_response_sro subject/relation/object",
            "candidate": "uncompressed evaluator response",
            "unit": "one SRO field; complete validity requires all three fields",
            "normalization": ["unicode_nfkc", "casefold", "collapse_whitespace"],
            "na_values": [None, "", "NA", "N/A"],
            "na_is_found": True,
            "semantic_or_fuzzy_matching": False,
        },
        "accepted_trajectories": len(accepted),
        "results": summaries,
        "paired_results": paired,
        "differences": differences,
        "inputs": {
            "accepted": {
                "path": str(args.accepted.resolve()),
                "sha256": sha256_file(args.accepted),
            },
            "candidates": {
                name: {"path": str(path.resolve()), "sha256": sha256_file(path)}
                for name, path in candidate_paths.items()
            },
        },
        "artifacts": {"per_instance": per_instance_path.name},
    }
    (output_dir / "summary.json").write_text(
        json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    print(json.dumps({"output_dir": str(output_dir), "accepted": len(accepted)}, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
