"""Task reward for verl's reward loop: +1 if the answer is correct, -1 otherwise (LEASH eq. 2).

Loaded through reward.custom_reward_function.path=pkg://length_control.reward. TabMWP rows
(data_source "tabmwp") are judged by length_control.tabmwp in-process; the LEASH math sets go
through length_control.judge in spawned processes (see that module for why). Every result also
carries the style metrics of length_control.style; verl reports them per data source, and the
constrained trainer reads them. The prompt comes from length_control.reward_manager
(extra_info["prompt_text"]); without it the prompt-based metrics are 1.

LC_REWARD_PROCS sets the math judge processes per reward-loop worker (default 2).
"""

from __future__ import annotations

import multiprocessing
import os
import threading
from concurrent.futures import ProcessPoolExecutor
from concurrent.futures import TimeoutError as FuturesTimeoutError
from concurrent.futures.process import BrokenProcessPool

from length_control import style, tabmwp
from length_control.judge import judge

_pool: ProcessPoolExecutor | None = None
_pool_lock = threading.Lock()
_JUDGE_TIMEOUT_SECONDS = 60.0


def _get_pool() -> ProcessPoolExecutor:
    global _pool
    if _pool is None:
        with _pool_lock:
            if _pool is None:
                _pool = ProcessPoolExecutor(
                    max_workers=int(os.getenv("LC_REWARD_PROCS", "2")),
                    mp_context=multiprocessing.get_context("spawn"),
                )
    return _pool


def _reset_pool() -> None:
    global _pool
    with _pool_lock:
        if _pool is not None:
            _pool.shutdown(wait=False, cancel_futures=True)
        _pool = None


def compute_score(data_source, solution_str, ground_truth, extra_info=None, **kwargs) -> dict:
    styles = style.style_metrics(solution_str, (extra_info or {}).get("prompt_text", ""))
    if data_source == "tabmwp":
        acc = tabmwp.is_correct(solution_str, str(ground_truth))
        return {"score": 1.0 if acc else -1.0, "acc": float(acc), **styles}

    timeout = False
    try:
        verdict = _get_pool().submit(judge, solution_str, str(ground_truth)).result(timeout=_JUDGE_TIMEOUT_SECONDS)
    except FuturesTimeoutError:
        verdict, timeout = {"omi_correct": False, "mathv_correct": False}, True
    except BrokenProcessPool:
        _reset_pool()
        verdict = judge_in_new_pool(solution_str, str(ground_truth))
    acc = bool(verdict["omi_correct"] or verdict["mathv_correct"])
    return {
        "score": 1.0 if acc else -1.0,
        "acc": float(acc),
        "omi_correct": float(verdict["omi_correct"]),
        "mathv_correct": float(verdict["mathv_correct"]),
        "judge_timeout": float(timeout),
        **styles,
    }


def judge_in_new_pool(solution_str: str, ground_truth: str) -> dict:
    try:
        return _get_pool().submit(judge, solution_str, ground_truth).result(timeout=_JUDGE_TIMEOUT_SECONDS)
    except (FuturesTimeoutError, BrokenProcessPool):
        return {"omi_correct": False, "mathv_correct": False}
