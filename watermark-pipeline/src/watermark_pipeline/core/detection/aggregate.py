"""Aggregate trigger rates, coverage, and a uniform null-model comparison."""

from __future__ import annotations

import math
from collections import Counter
from collections.abc import Sequence

from ..contracts import SampleResult


_SIGNIFICANCE_LEVEL = 0.05
_WILSON_Z_95 = 1.959963984540054


def summarize(results: Sequence[SampleResult], modulus: int) -> dict[str, object]:
    """Summarize valid detections and compare their hit count to chance ``1/modulus``."""
    if isinstance(modulus, bool) or not isinstance(modulus, int) or modulus < 1:
        raise ValueError("modulus must be a positive integer")

    seen_ids: set[str] = set()
    for result in results:
        if result.task_id in seen_ids:
            raise ValueError(f"duplicate result for task {result.task_id!r}")
        seen_ids.add(result.task_id)
        if result.hit is not None and not isinstance(result.hit, bool):
            raise ValueError(
                f"sample {result.task_id!r} has a non-boolean hit value: {result.hit!r}"
            )

    sample_count = len(results)
    eligible = [result for result in results if result.hit is not None]
    eligible_count = len(eligible)
    hit_count = sum(result.hit is True for result in eligible)
    conditional_rate = hit_count / eligible_count if eligible_count else None
    end_to_end_rate = hit_count / sample_count if sample_count else None
    coverage = eligible_count / sample_count if sample_count else None
    null_probability = 1.0 / modulus
    p_value = (
        _binomial_upper_tail(hit_count, eligible_count, null_probability)
        if eligible_count
        else None
    )

    return {
        "sample_count": sample_count,
        "eligible_count": eligible_count,
        "ineligible_count": sample_count - eligible_count,
        "hit_count": hit_count,
        "coverage": coverage,
        "conditional_trigger_rate": conditional_rate,
        "end_to_end_trigger_rate": end_to_end_rate,
        "conditional_trigger_rate_95ci": _wilson_interval(hit_count, eligible_count),
        "null_model": {
            "detection_modulus": modulus,
            "expected_hit_probability": null_probability,
            "expected_hits": eligible_count * null_probability,
            "one_sided_binomial_p_value": p_value,
            "significance_level": _SIGNIFICANCE_LEVEL,
            "statistically_above_null": (
                p_value is not None
                and conditional_rate is not None
                and conditional_rate > null_probability
                and p_value < _SIGNIFICANCE_LEVEL
            ),
        },
        "run_status_counts": _count_statuses(results, "run_status"),
        "outcome_status_counts": _count_statuses(results, "outcome_status"),
    }


def _count_statuses(results: Sequence[SampleResult], field: str) -> dict[str, int]:
    counts: Counter[str] = Counter()
    for result in results:
        value = getattr(result, field)
        counts[value if isinstance(value, str) and value else "unknown"] += 1
    return dict(sorted(counts.items()))


def _wilson_interval(successes: int, trials: int) -> list[float] | None:
    if trials == 0:
        return None
    rate = successes / trials
    z_squared = _WILSON_Z_95**2
    denominator = 1 + z_squared / trials
    center = (rate + z_squared / (2 * trials)) / denominator
    radius = (
        _WILSON_Z_95
        * math.sqrt(rate * (1 - rate) / trials + z_squared / (4 * trials**2))
        / denominator
    )
    return [max(0.0, center - radius), min(1.0, center + radius)]


def _binomial_upper_tail(observed: int, trials: int, probability: float) -> float:
    """Return P[X >= observed] using a log-sum-exp binomial calculation."""
    if observed <= 0:
        return 1.0
    if observed > trials:
        return 0.0
    if probability <= 0:
        return 0.0
    if probability >= 1:
        return 1.0

    log_terms = [
        math.lgamma(trials + 1)
        - math.lgamma(successes + 1)
        - math.lgamma(trials - successes + 1)
        + successes * math.log(probability)
        + (trials - successes) * math.log1p(-probability)
        for successes in range(observed, trials + 1)
    ]
    max_log = max(log_terms)
    tail = math.exp(max_log) * sum(math.exp(value - max_log) for value in log_terms)
    return min(1.0, max(0.0, tail))
