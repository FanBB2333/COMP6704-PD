"""LASER-DE baseline (Liu et al. 2025, "Learn to Reason Efficiently with Adaptive Length-based
Reward Shaping"), one of the baselines in LEASH's main table.

LASER adds a step-function bonus to the outcome reward. LASER-D makes the target length depend
on the difficulty of the question, and LASER-DE also rewards long incorrect responses so that
the model keeps exploring on questions it gets wrong:

    score = outcome + alpha * 1[correct] * 1[L <= L_A(d)] + alpha * 1[wrong] * 1[L > L_A(d)]

A question's difficulty d comes from its own rollout group of k responses: easy if at least
2k/3 are correct, medium if at least k/3, hard otherwise. Every `update_every` steps the target
L_A(d) of each bucket is set to the smallest length l in {L_T, L_T + I, L_T + 2I, ...} whose
expected number of correct responses within l reaches one, P_d(L <= l | correct) * |C_d| >= 1,
where |C_d| is the smallest number of correct responses a question of that bucket has (6, 3 and
1 for k = 8). The paper estimates P_d on a separate monitoring set of training questions; here it
is estimated on the training batches of the last `update_every` steps.
"""

from __future__ import annotations

import math
from collections import deque
from dataclasses import dataclass, field

BUCKETS = ("easy", "medium", "hard")


@dataclass
class LaserConfig:
    target: int  # L_T, the smallest target length
    alpha: float = 0.5
    interval: int = 0  # I; 0 means max(1, round(L_T / 8))
    update_every: int = 20
    max_length: int = 1024
    explore: bool = True  # the "E" of LASER-DE

    def __post_init__(self):
        if self.interval <= 0:
            self.interval = max(1, round(self.target / 8))


def min_correct(group_size: int) -> dict[str, int]:
    """|C_d|: the smallest number of correct responses in a group of each bucket."""
    return {"easy": math.ceil(2 * group_size / 3), "medium": math.ceil(group_size / 3), "hard": 1}


def bucket_of(n_correct: int, group_size: int) -> str:
    floor = min_correct(group_size)
    if n_correct >= floor["easy"]:
        return "easy"
    if n_correct >= floor["medium"]:
        return "medium"
    return "hard"


def adaptive_target(correct_lengths: list[int], need: int, cfg: LaserConfig) -> int | None:
    """Smallest l on the grid L_T + j I with P(L <= l | correct) * need >= 1; None without data."""
    if not correct_lengths:
        return None
    lengths = sorted(correct_lengths)
    for l in range(cfg.target, cfg.max_length + cfg.interval, cfg.interval):
        covered = sum(1 for x in lengths if x <= l)
        if covered * need >= len(lengths):
            return min(l, cfg.max_length)
    return cfg.max_length


@dataclass
class LaserShaper:
    cfg: LaserConfig
    targets: dict[str, int] = field(default_factory=dict)
    window: deque = field(default_factory=deque)

    def __post_init__(self):
        self.targets = {b: self.cfg.target for b in BUCKETS}
        self.window = deque(maxlen=self.cfg.update_every)

    def step(self, step: int, uids: list, correct: list[bool], lengths: list[int]) -> tuple[list[float], dict]:
        """Bonus of every response at this training step (1-based), and metrics."""
        groups: dict = {}
        for uid, ok in zip(uids, correct, strict=True):
            n, k = groups.get(uid, (0, 0))
            groups[uid] = (n + int(ok), k + 1)
        buckets = [bucket_of(*groups[uid]) for uid in uids]
        self.window.append([(b, l) for b, ok, l in zip(buckets, correct, lengths, strict=True) if ok])
        group_size = max(k for _, k in groups.values())
        if (step - 1) % self.cfg.update_every == 0:
            need = min_correct(group_size)
            for b in BUCKETS:
                target = adaptive_target([l for batch in self.window for bb, l in batch if bb == b], need[b], self.cfg)
                if target is not None:
                    self.targets[b] = target

        bonus = []
        for b, ok, l in zip(buckets, correct, lengths, strict=True):
            within = l <= self.targets[b]
            if ok:
                bonus.append(self.cfg.alpha if within else 0.0)
            else:
                bonus.append(self.cfg.alpha if (self.cfg.explore and not within) else 0.0)
        metrics = {f"laser/target_{b}": float(self.targets[b]) for b in BUCKETS}
        for b in BUCKETS:
            metrics[f"laser/share_{b}"] = sum(1 for x in buckets if x == b) / len(buckets)
        metrics["laser/bonus_mean"] = sum(bonus) / len(bonus)
        return bonus, metrics
