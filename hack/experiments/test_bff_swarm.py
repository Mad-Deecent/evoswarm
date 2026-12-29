#!/usr/bin/env python3
"""Offline unit tests for run_bff_swarm.py two-pass promotion gate."""
from __future__ import annotations

import sys
from pathlib import Path
from types import SimpleNamespace

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

from run_bff_swarm import evaluate_two_pass_promotion


def test_failed_confirmation_blocks_promotion() -> None:
    first_ok = SimpleNamespace(eval_failed=False, correctness_passed=True, raw_score=44.5)
    confirm_fail = SimpleNamespace(eval_failed=True, correctness_passed=False, raw_score=0.0)
    promoted, score, reason = evaluate_two_pass_promotion(first_ok, confirm_fail, current_best=40.5)
    assert promoted is False
    assert score is None
    assert reason == "confirm_eval_failed"

    confirm_bad_corr = SimpleNamespace(eval_failed=False, correctness_passed=False, raw_score=45.0)
    promoted2, score2, reason2 = evaluate_two_pass_promotion(first_ok, confirm_bad_corr, current_best=40.5)
    assert promoted2 is False
    assert score2 is None
    assert reason2 == "confirm_eval_failed"


def test_two_pass_promotion_succeeds_only_when_both_pass() -> None:
    first_ok = SimpleNamespace(eval_failed=False, correctness_passed=True, raw_score=44.0)
    confirm_ok = SimpleNamespace(eval_failed=False, correctness_passed=True, raw_score=44.4)
    promoted, score, reason = evaluate_two_pass_promotion(first_ok, confirm_ok, current_best=40.5)
    assert promoted is True
    assert score == 44.2
    assert reason == "promoted"

    # Low gain does not promote
    promoted_low, score_low, reason_low = evaluate_two_pass_promotion(first_ok, confirm_ok, current_best=44.18)
    assert promoted_low is False
    assert score_low == 44.2
    assert reason_low == "insufficient_gain"
