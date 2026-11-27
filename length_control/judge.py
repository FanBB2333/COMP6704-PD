"""LEASH's answer check, run in a subprocess.

Same decision as my_reward_func_with_timeout in utils/reward_utils/my_reward_func.py
(the function the LEASH training scripts use): correct if either OMI's extract_answer +
math_equal or math-verify accepts the response. Both rely on signal.alarm timeouts,
which only work in a process's main thread; verl 0.9.1 calls reward functions from a
thread pool, so length_control.reward runs this function in spawned worker processes.
"""

from __future__ import annotations

import sys
from pathlib import Path

_REPO_ROOT = str(Path(__file__).resolve().parents[1])


def _omi():
    if _REPO_ROOT not in sys.path:
        sys.path.append(_REPO_ROOT)
    from utils.openmathinst_utils import extract_answer, math_equal, time_limit

    return extract_answer, math_equal, time_limit


def judge(solution_str: str, ground_truth: str, timeout_seconds: int = 10) -> dict[str, bool]:
    extract_answer, math_equal, time_limit = _omi()
    from math_verify import parse, verify

    omi_correct = False
    try:
        with time_limit(timeout_seconds):
            omi_pred = extract_answer(solution_str, extract_from_boxed=True)
            omi_correct = bool(math_equal(omi_pred, ground_truth, check_antlr_version=False))
    except Exception:
        omi_correct = False

    mathv_correct = False
    try:
        with time_limit(timeout_seconds):
            mathv_pred = parse(solution_str)
            gold = parse(f"\\boxed{{${ground_truth}$}}")
            mathv_correct = bool(
                verify(gold, mathv_pred, float_rounding=6, numeric_precision=15, strict=True, timeout_seconds=3)
            )
    except Exception:
        mathv_correct = False

    return {"omi_correct": omi_correct, "mathv_correct": mathv_correct}
