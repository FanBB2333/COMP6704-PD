"""LEASH dual-variable controller (Li et al., ACL 2026), independent of verl.

Problem (paper eq. 3-5): maximize E[r] s.t. J_P = E[L(y)/L_t - 1] <= 0.

Per training batch, with the current multiplier lambda:

* one-sided penalty      Delta_i = max(0, L_i / L_t - 1)                 (eq. 10)
* shaped outcome reward  r_i''' = clip(r_i - lambda * Delta_i, -1, 1)     (eq. 11)
* constraint estimate    J_P    = mean_i(L_i / L_t - 1)    ("average")
                                  max_i(L_i) / L_t - 1     ("max", repo option)
* dual ascent            lambda <- clip(lambda + lr * J_P, lambda_min, lambda_max)  (eq. 13)

This mirrors verl/recipe/leash/leash_reward_manager.py of the LEASH release, which
applies the penalty to the last response token and then clips the whole token-level
reward row to [-1, 1]. Note the asymmetry kept from the paper: the primal step uses
the one-sided penalty, while the dual step uses the two-sided estimate J_P, so lambda
also decreases when the batch is shorter than the target.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass

import numpy as np


@dataclass
class LeashConfig:
    target_length: int = 4096
    lambda_init: float = 0.1
    lambda_lr: float = 0.005
    lambda_min: float = 0.0
    lambda_max: float = 1.0
    violation: str = "average"  # "average" (paper) or "max" (LEASH repo option)

    def __post_init__(self):
        if self.target_length <= 0:
            raise ValueError(f"target_length must be positive, got {self.target_length}")
        if self.violation not in ("average", "max"):
            raise ValueError(f"violation must be 'average' or 'max', got {self.violation!r}")
        if not self.lambda_min <= self.lambda_init <= self.lambda_max:
            raise ValueError(
                f"lambda_init {self.lambda_init} is outside [{self.lambda_min}, {self.lambda_max}]"
            )


class LeashController:
    """Holds the Lagrange multiplier and turns a batch of lengths into penalties."""

    def __init__(self, config: LeashConfig):
        self.config = config
        self.lagrange_multiplier = float(config.lambda_init)
        self.num_updates = 0

    def penalties(self, lengths) -> np.ndarray:
        """lambda * max(0, L/L_t - 1) for every response, with the current lambda."""
        ratio = np.asarray(lengths, dtype=np.float64) / self.config.target_length - 1.0
        return self.lagrange_multiplier * np.maximum(ratio, 0.0)

    def constraint_violation(self, lengths) -> float:
        lengths = np.asarray(lengths, dtype=np.float64)
        if self.config.violation == "average":
            return float(lengths.mean() / self.config.target_length - 1.0)
        return float(lengths.max() / self.config.target_length - 1.0)

    def step(self, lengths, outcome_scores) -> tuple[np.ndarray, dict[str, float]]:
        """Penalties for this batch (using the current lambda), then one dual-ascent step.

        Returns the per-response penalties and the metrics of this step.
        """
        lengths = np.asarray(lengths, dtype=np.float64)
        outcome_scores = np.asarray(outcome_scores, dtype=np.float64)
        if lengths.ndim != 1 or lengths.shape != outcome_scores.shape or lengths.size == 0:
            raise ValueError(f"expected two equal non-empty 1-D arrays, got {lengths.shape} and {outcome_scores.shape}")

        lambda_used = self.lagrange_multiplier
        penalties = self.penalties(lengths)
        shaped = np.clip(outcome_scores - penalties, -1.0, 1.0)
        violation = self.constraint_violation(lengths)

        cfg = self.config
        self.lagrange_multiplier = float(
            np.clip(self.lagrange_multiplier + cfg.lambda_lr * violation, cfg.lambda_min, cfg.lambda_max)
        )
        self.num_updates += 1

        metrics = {
            "leash/lambda": lambda_used,
            "leash/lambda_next": self.lagrange_multiplier,
            "leash/constraint_violation": violation,
            "leash/penalty_mean": float(penalties.mean()),
            "leash/satisfaction_rate": float((lengths <= cfg.target_length).mean()),
            "leash/response_length_mean": float(lengths.mean()),
            "leash/response_length_max": float(lengths.max()),
            "leash/outcome_acc": float((outcome_scores > 0).mean()),
            "leash/outcome_score_mean": float(outcome_scores.mean()),
            "leash/shaped_score_mean": float(shaped.mean()),
            "leash/target_length": float(cfg.target_length),
        }
        return penalties, metrics

    def state_dict(self) -> dict:
        return {
            "lagrange_multiplier": self.lagrange_multiplier,
            "num_updates": self.num_updates,
            "config": asdict(self.config),
        }

    def load_state_dict(self, state: dict) -> None:
        saved = state.get("config", {})
        for key in ("target_length", "violation"):
            if key in saved and saved[key] != getattr(self.config, key):
                raise ValueError(
                    f"checkpoint was trained with {key}={saved[key]!r}, current config has {getattr(self.config, key)!r}"
                )
        self.lagrange_multiplier = float(state["lagrange_multiplier"])
        self.num_updates = int(state.get("num_updates", 0))
