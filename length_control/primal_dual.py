"""Primal-dual controller for several expectation constraints, independent of verl.

Problem: maximize E[r] subject to E[c_k] <= b_k for k = 1..K, where r is the outcome
reward (+1 correct, -1 wrong) and c_k is a per-response cost. With objective "length" the
roles swap: r = -L / T0 (shorter is better, T0 = objective_length) and accuracy enters as a
constraint of kind "accuracy" (c = 1 for a wrong answer, bound = allowed error rate), so the
multiplier on accuracy decides how far the length can go down. With multipliers
lambda_k >= 0 the Lagrangian is

    L(theta, lambda) = E[r] - sum_k lambda_k (E[c_k] - b_k).

Per training batch, with the current multipliers:

* primal (policy) step   the policy is trained on r'_i = clip(r_i - sum_k lambda_k c_ik, r_min, r_max)
* dual gradient          g_k = mean_i(c_ik) - b_k                     ("consistent")
                         g_k = mean_i(L_i) / T_k - 1 - b_k            ("leash", upper length kinds)
                         g_k = 1 - mean_i(L_i) / T_k - b_k            ("leash", lower length kinds)
* dual step              lambda_k <- clip(lambda_k + step_k, 0, lambda_max_k), where step_k is
    fixed     eta * g_k
    decay     eta / sqrt(t + 1) * g_k
    momentum  eta * v_k with v_k <- beta v_k + (1 - beta) g_k, an exponential average of the
              dual gradients, so a constant gradient gives the fixed rule's step; after
              clipping, v_k is reset to the step actually taken divided by eta, so the
              average does not wind up while lambda_k sits at a bound.

Cost kinds (L_i is the response length in tokens, T_k the target):

    length_ratio   L_i / T_k - 1              with bound 0: mean length <= T_k (signed, so the
                                              penalty also rewards responses shorter than T_k)
    length_hinge   max(0, L_i / T_k - 1)      overshoot past the target (LEASH eq. 10)
    length_short   max(0, 1 - L_i / T_k)      shortfall below the target
    length_floor   1 - L_i / T_k              with bound 0: mean length >= T_k (signed, the mirror
                                              of length_ratio)
    length_exceed  1[L_i > T_k]               with bound eps: P(L > T_k) <= eps (chance constraint)
    style          1 - m_i                     m_i in [0, 1] is a style metric, higher is better
    accuracy       1[r_i <= 0]                 a wrong answer; with bound eps: error rate <= eps

Advantage modes. "shaped" (LEASH) puts the penalty into the reward before GRPO's group
normalization. When all samples of a group are correct, the normalized advantage is then
-(c_i - mean c) / std c whatever lambda is, so any lambda > 0 compresses at full strength and the
multiplier acts as an on/off switch. "decoupled" (as in PPO-Lagrangian, Ray et al. 2019) leaves
the reward alone and subtracts the costs after normalization:

    A_i = A_i^reward - sum_k lambda_k (c_ik - mean_{group(i)} c_k) / s_k,

with s_k the root mean square of the group-centered costs over the batch, so the push on each
response grows with lambda_k and with how much its cost differs from its group's.

One length_hinge constraint with dual "leash", bound 0 and the fixed rule is LEASH
(length_control/leash.py); tests/test_primal_dual.py checks the two agree. LEASH's dual
gradient is the consistent one of length_ratio, while its primal penalty is the hinge, so the
policy step and the dual step see different costs; length_ratio with the consistent dual uses
the same cost in both. With the consistent dual and bound 0 a hinge or indicator cost has
g_k >= 0, so lambda_k can only grow; those kinds need a positive bound. lambda_lr = 0 keeps every multiplier at its
initial value, which is the fixed-penalty method. The leash dual is the mean-length gradient
of the matching signed kind: length_short and length_floor bound the length from below, so
their multiplier grows while the mean length is under the target.
"""

from __future__ import annotations

import math
from dataclasses import asdict, dataclass, field

import numpy as np

LENGTH_KINDS = ("length_ratio", "length_hinge", "length_short", "length_floor", "length_exceed")
LOWER_LENGTH_KINDS = ("length_short", "length_floor")
KINDS = (*LENGTH_KINDS, "style", "accuracy")
OBJECTIVES = ("accuracy", "length")
STEP_RULES = ("fixed", "decay", "momentum")
ADVANTAGE_MODES = ("shaped", "decoupled")
DUALS = ("consistent", "leash")


@dataclass
class ConstraintConfig:
    name: str
    kind: str
    target: float | None = None  # tokens, for the length kinds
    metric: str | None = None  # key of the per-response style metric, for kind "style"
    bound: float = 0.0
    lambda_init: float = 0.0
    lambda_lr: float | None = None  # None: the controller's lambda_lr
    lambda_max: float | None = None  # None: the controller's lambda_max
    dual: str = "consistent"

    def __post_init__(self):
        if self.kind not in KINDS:
            raise ValueError(f"constraint {self.name!r}: kind must be one of {KINDS}, got {self.kind!r}")
        if self.dual not in DUALS:
            raise ValueError(f"constraint {self.name!r}: dual must be one of {DUALS}, got {self.dual!r}")
        if self.kind in LENGTH_KINDS:
            if self.target is None or self.target <= 0:
                raise ValueError(f"constraint {self.name!r}: {self.kind} needs a positive target, got {self.target}")
        elif self.kind == "accuracy":
            if self.dual == "leash":
                raise ValueError(f"constraint {self.name!r}: the leash dual is defined for length kinds only")
        else:
            if not self.metric:
                raise ValueError(f"constraint {self.name!r}: kind style needs a metric")
            if self.dual == "leash":
                raise ValueError(f"constraint {self.name!r}: the leash dual is defined for length kinds only")
        if self.lambda_init < 0:
            raise ValueError(f"constraint {self.name!r}: lambda_init must be >= 0, got {self.lambda_init}")


@dataclass
class PrimalDualConfig:
    constraints: list[ConstraintConfig] = field(default_factory=list)
    step_rule: str = "fixed"
    lambda_lr: float = 0.005
    momentum: float = 0.9
    lambda_max: float = 1.0
    reward_min: float = -1.0
    reward_max: float = 1.0
    advantage: str = "shaped"
    objective: str = "accuracy"
    objective_length: float | None = None  # T0 of the "length" objective -L / T0
    # Projected augmented Lagrangian: both the policy multiplier and dual update
    # use clip(lambda + rho * (mean(cost) - bound), 0, lambda_max).
    augmented_rho: float | None = None
    augmented_primal: bool = True  # False is the fixed-step equivalence diagnostic.
    # Divide rho by each constraint's positive bound, as the fixed step divides lambda_lr, so that
    # every multiplier moves in units of relative violation. Zero-bound constraints keep rho.
    augmented_scale_by_bound: bool = False

    def __post_init__(self):
        self.constraints = [c if isinstance(c, ConstraintConfig) else ConstraintConfig(**c) for c in self.constraints]
        names = [c.name for c in self.constraints]
        if not names:
            raise ValueError("primal_dual needs at least one constraint")
        if len(set(names)) != len(names):
            raise ValueError(f"constraint names must be unique, got {names}")
        if self.objective not in OBJECTIVES:
            raise ValueError(f"objective must be one of {OBJECTIVES}, got {self.objective!r}")
        if self.objective == "length":
            if self.objective_length is None or self.objective_length <= 0:
                raise ValueError("objective length needs a positive objective_length")
            if not any(c.kind == "accuracy" for c in self.constraints):
                raise ValueError("objective length needs an accuracy constraint, or the optimum is the empty answer")
        if self.advantage not in ADVANTAGE_MODES:
            raise ValueError(f"advantage must be one of {ADVANTAGE_MODES}, got {self.advantage!r}")
        if self.step_rule not in STEP_RULES:
            raise ValueError(f"step_rule must be one of {STEP_RULES}, got {self.step_rule!r}")
        if self.augmented_rho is not None:
            if not math.isfinite(self.augmented_rho) or self.augmented_rho <= 0:
                raise ValueError("augmented_rho must be finite and positive")
            if self.step_rule != "fixed" or any(c.dual != "consistent" for c in self.constraints):
                raise ValueError("augmented Lagrangian requires fixed steps and consistent cost gradients")
        if not 0.0 <= self.momentum < 1.0:
            raise ValueError(f"momentum must be in [0, 1), got {self.momentum}")
        if self.reward_min >= self.reward_max:
            raise ValueError(f"reward_min {self.reward_min} must be below reward_max {self.reward_max}")
        for c in self.constraints:
            if c.lambda_init > self.lambda_max_of(c):
                raise ValueError(f"constraint {c.name!r}: lambda_init {c.lambda_init} exceeds lambda_max {self.lambda_max_of(c)}")

    def lr_of(self, c: ConstraintConfig) -> float:
        return self.lambda_lr if c.lambda_lr is None else c.lambda_lr

    def lambda_max_of(self, c: ConstraintConfig) -> float:
        return self.lambda_max if c.lambda_max is None else c.lambda_max


def constraint_costs(c: ConstraintConfig, lengths: np.ndarray, styles: dict[str, np.ndarray],
                     scores: np.ndarray | None = None) -> np.ndarray:
    if c.kind == "accuracy":
        if scores is None:
            raise ValueError(f"constraint {c.name!r} needs the outcome scores")
        return (scores <= 0).astype(np.float64)
    if c.kind == "length_ratio":
        return lengths / c.target - 1.0
    if c.kind == "length_hinge":
        return np.maximum(lengths / c.target - 1.0, 0.0)
    if c.kind == "length_short":
        return np.maximum(1.0 - lengths / c.target, 0.0)
    if c.kind == "length_floor":
        return 1.0 - lengths / c.target
    if c.kind == "length_exceed":
        return (lengths > c.target).astype(np.float64)
    if c.metric not in styles:
        raise KeyError(f"constraint {c.name!r} needs style metric {c.metric!r}; the batch has {sorted(styles)}")
    return 1.0 - styles[c.metric]


def cost_advantages(costs: dict[str, np.ndarray], lambdas: dict[str, float], groups) -> np.ndarray:
    """sum_k lambda_k (c_ik - group mean of c_k) / s_k for the decoupled advantage mode.

    groups gives each response's prompt id; s_k is the root mean square of the group-centered
    c_k over the batch (a cost that is constant within every group contributes nothing).
    """
    groups = np.asarray(groups, dtype=object)
    index = {g: i for i, g in enumerate(dict.fromkeys(groups.tolist()))}
    gid = np.array([index[g] for g in groups.tolist()])
    counts = np.bincount(gid)
    total = np.zeros(len(gid))
    for name, c in costs.items():
        lam = lambdas.get(name, 0.0)
        if lam == 0.0:
            continue
        c = np.asarray(c, dtype=np.float64)
        resid = c - (np.bincount(gid, weights=c) / counts)[gid]
        scale = float(np.sqrt(np.mean(resid**2)))
        if scale > 1e-12:
            total += lam * resid / scale
    return total


class PrimalDualController:
    """Holds one multiplier per constraint and turns a batch into shaped rewards."""

    def __init__(self, config: PrimalDualConfig):
        self.config = config
        self.lambdas = {c.name: float(c.lambda_init) for c in config.constraints}
        self.velocity = {c.name: 0.0 for c in config.constraints}
        self.num_updates = 0

    def _step_size(self, c: ConstraintConfig, grad: float) -> float:
        lr = self.config.lr_of(c)
        if self.config.step_rule == "fixed":
            return lr * grad
        if self.config.step_rule == "decay":
            return lr / math.sqrt(self.num_updates + 1) * grad
        beta = self.config.momentum
        self.velocity[c.name] = beta * self.velocity[c.name] + (1.0 - beta) * grad
        return lr * self.velocity[c.name]

    def step(self, lengths, outcome_scores, styles: dict | None = None) -> tuple[np.ndarray, dict[str, float]]:
        """Shaped rewards for this batch (current multipliers), then one dual step.

        lengths and outcome_scores are 1-D arrays over responses; styles maps a metric
        name to a 1-D array of the same size. Returns the shaped rewards and the metrics.
        """
        lengths = np.asarray(lengths, dtype=np.float64)
        scores = np.asarray(outcome_scores, dtype=np.float64)
        if lengths.ndim != 1 or lengths.shape != scores.shape or lengths.size == 0:
            raise ValueError(f"expected two equal non-empty 1-D arrays, got {lengths.shape} and {scores.shape}")
        styles = {k: np.asarray(v, dtype=np.float64) for k, v in (styles or {}).items()}
        for key, values in styles.items():
            if values.shape != lengths.shape:
                raise ValueError(f"style metric {key!r} has shape {values.shape}, expected {lengths.shape}")

        cfg = self.config
        self.last_costs: dict[str, np.ndarray] = {}
        self.last_lambdas = dict(self.lambdas)
        total_penalty = np.zeros_like(scores)
        metrics: dict[str, float] = {}
        base = scores if cfg.objective == "accuracy" else -lengths / cfg.objective_length
        lagrangian = float(base.mean())
        for c in cfg.constraints:
            lam = self.lambdas[c.name]
            costs = constraint_costs(c, lengths, styles, scores)
            self.last_costs[c.name] = costs
            cost_mean = float(costs.mean())
            if c.dual == "leash" and c.kind in LOWER_LENGTH_KINDS:
                grad = float(1.0 - lengths.mean() / c.target - c.bound)
            elif c.dual == "leash":
                grad = float(lengths.mean() / c.target - 1.0 - c.bound)
            else:
                grad = cost_mean - c.bound
            lagrangian -= lam * (cost_mean - c.bound)

            if cfg.augmented_rho is not None:
                rho = cfg.augmented_rho / c.bound if cfg.augmented_scale_by_bound and c.bound > 0 else cfg.augmented_rho
                delta = rho * grad
            else:
                delta = self._step_size(c, grad)
            new_lam = float(np.clip(lam + delta, 0.0, cfg.lambda_max_of(c)))
            policy_lam = new_lam if cfg.augmented_rho is not None and cfg.augmented_primal else lam
            self.last_lambdas[c.name] = policy_lam
            total_penalty += policy_lam * costs
            if cfg.step_rule == "momentum" and cfg.lr_of(c) > 0:
                self.velocity[c.name] = (new_lam - lam) / cfg.lr_of(c)
            self.lambdas[c.name] = new_lam

            prefix = f"constraint/{c.name}"
            metrics[f"{prefix}/lambda"] = lam
            metrics[f"{prefix}/lambda_next"] = new_lam
            metrics[f"{prefix}/lambda_effective"] = policy_lam
            metrics[f"{prefix}/cost_mean"] = cost_mean
            metrics[f"{prefix}/dual_grad"] = grad
            metrics[f"{prefix}/penalty_mean"] = float(policy_lam * costs.mean())
            metrics[f"{prefix}/satisfied"] = float(cost_mean <= c.bound)
            if c.kind in LOWER_LENGTH_KINDS:
                metrics[f"{prefix}/below_rate"] = float((lengths < c.target).mean())
            elif c.kind in LENGTH_KINDS:
                metrics[f"{prefix}/exceed_rate"] = float((lengths > c.target).mean())
        self.num_updates += 1

        shaped = np.clip(base - total_penalty, cfg.reward_min, cfg.reward_max)
        metrics.update(
            {
                "constraint/lagrangian": lagrangian,
                "constraint/objective_mean": float(base.mean()),
                "constraint/outcome_acc": float((scores > 0).mean()),
                "constraint/outcome_score_mean": float(scores.mean()),
                "constraint/shaped_score_mean": float(shaped.mean()),
                "constraint/response_length_mean": float(lengths.mean()),
                "constraint/response_length_p90": float(np.percentile(lengths, 90)),
                "constraint/response_length_max": float(lengths.max()),
            }
        )
        for key, values in styles.items():
            metrics[f"constraint/style/{key}"] = float(values.mean())
        return shaped, metrics

    def state_dict(self) -> dict:
        return {
            "lambdas": dict(self.lambdas),
            "velocity": dict(self.velocity),
            "num_updates": self.num_updates,
            "config": asdict(self.config),
        }

    def load_state_dict(self, state: dict) -> None:
        for key, default in (("augmented_rho", None), ("augmented_primal", True), ("augmented_scale_by_bound", False)):
            if state.get("config", {}).get(key, default) != getattr(self.config, key):
                raise ValueError(f"checkpoint {key} differs from the current config")
        saved = {c["name"]: c for c in state.get("config", {}).get("constraints", [])}
        current = {c.name: asdict(c) for c in self.config.constraints}
        if set(saved) != set(current):
            raise ValueError(f"checkpoint constraints {sorted(saved)} differ from the config's {sorted(current)}")
        for name, c in current.items():
            for key in ("kind", "target", "metric", "bound", "dual"):
                if saved[name].get(key) != c[key]:
                    raise ValueError(
                        f"constraint {name!r} was trained with {key}={saved[name].get(key)!r}, config has {c[key]!r}"
                    )
        self.lambdas = {name: float(state["lambdas"][name]) for name in current}
        self.velocity = {name: float(state.get("velocity", {}).get(name, 0.0)) for name in current}
        self.num_updates = int(state.get("num_updates", 0))
