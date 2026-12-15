"""Command-line entry point for task import and pipeline execution."""

from __future__ import annotations

import argparse
import json
from collections.abc import Mapping
from pathlib import Path

from .core.config import load_config
from .core.orchestrator import Pipeline
from .core.registry import PluginRegistry
from .core.runtime_config import load_repo_env


def main() -> None:
    load_repo_env()
    parser = argparse.ArgumentParser(prog="watermark-pipeline")
    commands = parser.add_subparsers(dest="command", required=True)
    run = commands.add_parser("run", help="execute tasks through configured plugins")
    run.add_argument("--config", required=True)
    detect = commands.add_parser("detect", help="detect from existing trajectory artifacts")
    detect.add_argument("--config", required=True)
    import_tasks = commands.add_parser(
        "import-tasks",
        help="load a configured task source and save its records as JSONL",
    )
    import_tasks.add_argument("--config", required=True)
    import_tasks.add_argument("--output", required=True)
    semantic_watermark = commands.add_parser(
        "semantic-watermark",
        help="rewrite natural-language responses to carry semantic hyperplane marks",
    )
    semantic_watermark.add_argument("--config", required=True)
    semantic_detect = commands.add_parser(
        "semantic-detect",
        help="detect ordered semantic-hyperplane signs in response records",
    )
    semantic_detect.add_argument("--config", required=True)
    smoke_rewriter = commands.add_parser(
        "smoke-rewriter",
        help="verify a rewriter profile with a synthetic text-only request",
    )
    smoke_rewriter.add_argument("--profile", required=True, type=Path)
    swegym = commands.add_parser(
        "prepare-swegym",
        help="extract provisional watermark inputs from public SWE-Gym trajectories",
    )
    swegym.add_argument("--trajectories", required=True, type=Path)
    swegym.add_argument("--task-index", required=True, type=Path)
    swegym.add_argument("--output-dir", required=True, type=Path)
    pilot = commands.add_parser("run-swegym-pilot", help="freeze and rewrite 30 SWE-Gym trajectories")
    pilot.add_argument("--candidates", required=True, type=Path)
    pilot.add_argument("--output-dir", required=True, type=Path)
    pilot.add_argument("--config", required=True, type=Path)
    pilot.add_argument("--workers", type=int, default=4)
    continuation = commands.add_parser("run-swegym-continuation", help="try sentence-by-sentence continuation")
    continuation.add_argument("--pilot", required=True, type=Path)
    continuation.add_argument("--config", required=True, type=Path)
    continuation.add_argument("--output-dir", required=True, type=Path)
    continuation.add_argument("--limit", type=int, default=5)
    large = commands.add_parser(
        "run-swegym-large",
        help="generate resumable 16-bit watermarked responses for the frozen 200 SWE-Gym tasks",
    )
    large.add_argument("--candidates", required=True, type=Path)
    large.add_argument("--output-dir", required=True, type=Path)
    large.add_argument("--config", required=True, type=Path)
    large.add_argument("--workers", type=int, default=1)
    large.add_argument("--limit", type=int)
    large.add_argument("--allow-partial", action="store_true")
    v31 = commands.add_parser(
        "run-swegym-v31",
        help="build fact-reordered 0.04-margin watermarks with restricted salting",
    )
    v31.add_argument("--candidates", type=Path)
    v31.add_argument("--output-dir", type=Path)
    v31.add_argument("--carrier-count", type=int)
    v31.add_argument("--limit", type=int)
    v31.add_argument("--workers", type=int)

    args = parser.parse_args()
    if args.command == "run-swegym-v31":
        try:
            from .core.swegym_v31 import run_swegym_v31

            summary = run_swegym_v31(
                args.candidates,
                args.output_dir,
                carrier_count=args.carrier_count,
                limit=args.limit,
                workers=args.workers,
            )
        except (ImportError, OSError, RuntimeError, TypeError, ValueError) as error:
            parser.error(str(error))
        print(json.dumps(summary, ensure_ascii=False))
        return

    if args.command == "run-swegym-large":
        try:
            from .core.swegym_large import run_swegym_large

            summary = run_swegym_large(
                args.candidates,
                args.output_dir,
                args.config,
                workers=args.workers,
                limit=args.limit,
                allow_partial=args.allow_partial,
            )
        except (ImportError, OSError, RuntimeError, ValueError) as error:
            parser.error(str(error))
        print(json.dumps(summary, ensure_ascii=False))
        return

    if args.command == "run-swegym-continuation":
        try:
            from .core.swegym_continuation import run_swegym_continuation

            summary = run_swegym_continuation(args.pilot, args.output_dir, args.config, args.limit)
        except (ImportError, OSError, RuntimeError, ValueError) as error:
            parser.error(str(error))
        print(json.dumps(summary, ensure_ascii=False))
        return

    if args.command == "run-swegym-pilot":
        try:
            from .core.swegym_pilot import run_swegym_pilot

            summary = run_swegym_pilot(
                args.candidates, args.output_dir, args.config, args.workers
            )
        except (ImportError, OSError, RuntimeError, ValueError) as error:
            parser.error(str(error))
        print(json.dumps(summary, ensure_ascii=False))
        return

    if args.command == "smoke-rewriter":
        try:
            _smoke_rewriter(args.profile)
        except (OSError, RuntimeError, TypeError, ValueError) as error:
            parser.error(str(error))
        return

    if args.command == "prepare-swegym":
        try:
            from .plugins.task_sources.swegym import prepare_swegym

            summary = prepare_swegym(args.trajectories, args.task_index, args.output_dir)
        except (ImportError, OSError, ValueError) as error:
            parser.error(str(error))
        print(json.dumps(summary, ensure_ascii=False))
        return

    config_path = Path(args.config).expanduser().resolve()
    if args.command == "import-tasks":
        try:
            count = _import_tasks(config_path, Path(args.output))
        except (KeyError, TypeError, ValueError) as error:
            parser.error(str(error))
        print(f"Imported {count} tasks to {Path(args.output).expanduser().resolve()}")
        return

    if args.command in {"semantic-watermark", "semantic-detect"}:
        try:
            from .core.semantic_pipeline import (
                run_semantic_detection,
                run_semantic_watermark,
            )

            if args.command == "semantic-watermark":
                output_path, report_dir = run_semantic_watermark(config_path)
                print(f"Watermarked responses: {output_path}")
                print(f"Report: {report_dir}")
            else:
                report_dir = run_semantic_detection(config_path)
                print(f"Semantic detection complete: {report_dir}")
        except (
            AttributeError,
            ImportError,
            KeyError,
            OSError,
            RuntimeError,
            TypeError,
            ValueError,
        ) as error:
            parser.error(str(error))
        return

    try:
        config = load_config(config_path)
        pipeline = Pipeline(PluginRegistry())
        if args.command == "run":
            output_dir = pipeline.run(config)
        else:
            output_dir = pipeline.detect_existing(config)
    except (AttributeError, ImportError, KeyError, OSError, RuntimeError, TypeError, ValueError) as error:
        parser.error(str(error))
    print(f"{args.command.capitalize()} complete: {output_dir}")


def _smoke_rewriter(profile_path: Path) -> None:
    from .core.response_rewriter import OpenAICompatibleRewriter, load_rewriter_profile

    rewriter = OpenAICompatibleRewriter(load_rewriter_profile(profile_path))
    sentence = "The export now preserves blank rows, and all three export checks passed."
    candidates = rewriter.rewrite_candidates(
        query="Preserve blank rows when exporting a table.",
        response=sentence,
        sentence=sentence,
        previous_sentence="",
        next_sentence="",
        plane_feedback=[
            {
                "plane": 1,
                "target_side": "+",
                "sentence_target_projection": 0.014,
                "mean_target_projection": 0.014,
                "required_mean_projection": 0.02,
                "sentence_shortfall": 0.006,
                "total_sentence_shortfall": 0.006,
            },
        ],
        target_signs="+",
        attempt=1,
        candidate_count=4,
    )
    if len(candidates) != 4:
        raise RuntimeError(f"{rewriter.model} returned {len(candidates)} distinct candidates; expected 4")
    print(json.dumps({"model": rewriter.model, "candidate_count": len(candidates)}, ensure_ascii=False))


def _import_tasks(config_path: Path, output_path: Path) -> int:
    config = load_config(config_path.expanduser().resolve())
    plugins = config.get("plugins")
    if not isinstance(plugins, Mapping):
        raise ValueError("configuration must contain a [plugins.task_source] table")
    source_config = plugins.get("task_source")
    if not isinstance(source_config, Mapping):
        raise ValueError("configuration must contain a [plugins.task_source] table")
    plugin_id = source_config.get("id")
    if not isinstance(plugin_id, str) or not plugin_id.strip():
        raise ValueError("[plugins.task_source] requires a non-empty 'id'")

    source = PluginRegistry().create("task_source", plugin_id, source_config)
    tasks = list(source.load(source_config))
    if not tasks:
        raise ValueError("task source returned no task records")

    destination = output_path.expanduser().resolve()
    destination.parent.mkdir(parents=True, exist_ok=True)
    try:
        with destination.open("x", encoding="utf-8") as stream:
            for task in tasks:
                stream.write(json.dumps(dict(task.payload), ensure_ascii=False) + "\n")
    except FileExistsError as error:
        raise ValueError(f"task import output already exists: {destination}") from error
    return len(tasks)
