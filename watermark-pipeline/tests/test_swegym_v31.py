from __future__ import annotations

import numpy as np

from watermark_pipeline.core.detection.semantic_hyperplane import derive_plane_normals
from watermark_pipeline.core.swegym_v31 import (
    _manifest_signature,
    _result_is_reusable,
    _signed_margin,
    _solve_selection,
    _summarize,
    select_carriers,
)


def test_salted_planes_are_deterministic_and_distinct():
    base = derive_plane_normals(
        42,
        "response-key",
        256,
        plane_count=2,
        salt=None,
    )
    same = derive_plane_normals(
        42,
        "response-key",
        256,
        plane_count=2,
        salt=None,
    )
    salted = derive_plane_normals(
        42,
        "response-key",
        256,
        plane_count=2,
        salt=1,
    )
    assert np.array_equal(base, same)
    assert not np.array_equal(base, salted)


def test_carrier_selection_is_unique_with_smallest_source_row():
    rows = [
        {"record_id": "a-5", "instance_id": "a", "source_row": 5},
        {"record_id": "a-1", "instance_id": "a", "source_row": 1},
        {"record_id": "b-2", "instance_id": "b", "source_row": 2},
        {"record_id": "c-3", "instance_id": "c", "source_row": 3},
    ]
    selected = select_carriers(rows, count=2, seed="fixed-seed")
    assert len(selected) == 2
    assert len({row["instance_id"] for row in selected}) == 2
    assert "a-1" in {row["record_id"] for row in selected}
    assert "a-5" not in {row["record_id"] for row in selected}
    assert selected == select_carriers(rows, count=2, seed="fixed-seed")


def test_milp_selects_one_candidate_per_fact_for_best_margin():
    projections = np.asarray(
        [
            [0.8, -0.2, 0.6, -0.3],
            [0.7, -0.4, 0.9, -0.1],
        ],
        dtype=float,
    )
    margin, selected, sentence_count = _solve_selection(
        projections,
        np.asarray([25, 25, 25, 25], dtype=float),
        ["F1", "F1", "F2", "F2"],
        ["F1", "F2"],
        {"F1", "F2"},
        require_mandatory=False,
        min_sentences=2,
        max_sentences=2,
        min_words=15,
        max_words=250,
        time_limit=2.0,
    )
    assert sentence_count == 2
    assert set(selected) == {0, 2}
    assert margin is not None
    assert margin >= 0.7


def test_signed_margin_reports_raw_projection_signs():
    margin, signs = _signed_margin(
        np.asarray([[1.0, 1.0]], dtype=float),
        np.asarray([[0.05, 0.0], [0.0, -0.07]], dtype=float),
        "+-",
    )
    assert margin == min(0.05, 0.07)
    assert signs == "+-"


def test_summary_keeps_patch_and_final_response(monkeypatch):
    for name, value in {
        "WATERMARK_SUMMARY_MAX_CHARS": "3000",
        "WATERMARK_SUMMARY_PROBLEM_CHARS": "600",
        "WATERMARK_SUMMARY_RECENT_CHARS": "900",
        "WATERMARK_SUMMARY_MESSAGE_CHARS": "400",
        "WATERMARK_SUMMARY_PATCH_CHARS": "700",
        "WATERMARK_SUMMARY_RESPONSE_CHARS": "700",
        "WATERMARK_RECENT_MESSAGES": "22",
    }.items():
        monkeypatch.setenv(name, value)
    row = {
        "record_id": "sample",
        "problem_statement": "Fix the parser crash.",
        "response_span": {"message_index": 3},
        "messages": [
            {"role": "system", "content": "system"},
            {"role": "assistant", "content": "I will inspect the parser."},
            {
                "role": "user",
                "content": "EXECUTION RESULT:\ndiff --git a/p.py b/p.py\n+fixed",
            },
            {"role": "assistant", "content": "final response sentinel"},
        ],
        "response": "final response sentinel",
    }
    summary = _summarize(row)
    assert "Fix the parser crash." in summary
    assert "I will inspect the parser." in summary
    assert "diff --git a/p.py b/p.py" in summary
    assert "final response sentinel" in summary
    assert len(summary) <= 3000


def test_manifest_signature_ignores_created_at_only():
    first = {
        "created_at": "2026-12-15T00:00:00+00:00",
        "config": {"target_margin": 0.04},
    }
    resumed = dict(first, created_at="2026-12-15T01:00:00+00:00")
    changed = dict(first, config={"target_margin": 0.05})
    assert _manifest_signature(first) == _manifest_signature(resumed)
    assert _manifest_signature(first) != _manifest_signature(changed)


def test_only_terminal_results_from_the_complete_pool_are_reused():
    assert _result_is_reusable(
        {
            "status": "constructed_hit",
            "negative_pool_record_ids": ["a", "b"],
            "fp_sel": 0.0,
        },
        expected_negative_pool_record_ids=["a", "b"],
        fp_max=0.03,
    )
    assert not _result_is_reusable(
        {
            "status": "constructed_hit",
            "negative_pool_record_ids": ["a", "c"],
            "fp_sel": 0.0,
        },
        expected_negative_pool_record_ids=["a", "b"],
        fp_max=0.03,
    )
    assert not _result_is_reusable(
        {
            "status": "negative_failed",
            "negative_pool_record_ids": ["a", "b"],
            "fp_sel": 0.0,
        },
        expected_negative_pool_record_ids=["a", "b"],
        fp_max=0.03,
    )
    assert not _result_is_reusable(
        {
            "status": "original_hit",
            "negative_pool_record_ids": ["a", "b"],
            "fp_sel": 0.9045,
        },
        expected_negative_pool_record_ids=["a", "b"],
        fp_max=0.03,
    )
