#!/usr/bin/env python3
"""Benchmark BGE-small CPU embedding throughput on real response sentences."""

from __future__ import annotations

import argparse
import json
import os
import random
import re
import statistics
import sys
import time
from pathlib import Path


ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "watermark-pipeline/src"))

from watermark_pipeline.core.embeddings.bge import BGEEncoder  # noqa: E402


def sentences(text: str) -> list[str]:
    return [
        value.strip()
        for value in re.split(r"(?<=[.!?])\s+|\n+", str(text).strip())
        if value.strip()
    ]


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--candidates", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--sentences", type=int, default=100)
    parser.add_argument("--threads", type=int, default=8)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()

    rows = [
        json.loads(line)
        for line in args.candidates.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    per_response = [len(sentences(row["response"])) for row in rows]
    corpus = [unit for row in rows for unit in sentences(row["response"])]
    random.Random(args.seed).shuffle(corpus)
    corpus = corpus[: args.sentences]

    os.environ.setdefault(
        "WATERMARK_FASTEMBED_CACHE",
        str(ROOT.parent / "cache" / "fastembed"),
    )
    encoder = BGEEncoder(
        device="cpu",
        backend="fastembed",
        threads=args.threads,
        batch_size=args.batch_size,
    )
    started = time.perf_counter()
    vectors = encoder.encode_many(corpus)
    elapsed = time.perf_counter() - started
    median_sentences = statistics.median(per_response)
    rate = len(corpus) / elapsed
    projected_embeddings = 200 * 48 * median_sentences
    result = {
        "responses": len(rows),
        "sentences_per_response": {
            "median": median_sentences,
            "p90": sorted(per_response)[int(len(per_response) * 0.9) - 1],
            "max": max(per_response),
        },
        "benchmark_sentences": len(corpus),
        "embedding_shape": list(vectors.shape),
        "threads": args.threads,
        "batch_size": args.batch_size,
        "seconds": elapsed,
        "sentences_per_second": rate,
        "milliseconds_per_sentence": elapsed / len(corpus) * 1000,
        "projected_embeddings_for_200x48": projected_embeddings,
        "estimated_hours": projected_embeddings / rate / 3600,
        "cpu_quota": Path("/sys/fs/cgroup/cpu.max").read_text().strip()
        if Path("/sys/fs/cgroup/cpu.max").is_file()
        else None,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(result, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
