"""Constrained GRPO on top of verl 0.9.1's synchronous v1 PPO trainer.

verl 0.9.1 scores every response inside the rollout (reward loop) and stores the
token-level scores as `rm_scores` in the TransferQueue, with the reward function's extra
fields (accuracy, style metrics, response length) in `extra_fields["reward_extra_info"]`.
The whole batch is first available again in `_compute_advantage`, so that is where the
primal-dual controller (length_control/primal_dual.py) shapes the scores and takes its
dual step, before the stock advantage computation runs. trainer_mode stays "sync": verl
compares that string in many places (replay buffer, refill, checkpoint), so the trainer
is a subclass of PPOTrainerSync rather than a newly registered mode.
"""

from __future__ import annotations

import json
import logging
import os

import numpy as np
import ray
import torch
import transfer_queue as tq
from omegaconf import DictConfig, OmegaConf

from verl.trainer.ppo.v1.trainer_sync import PPOTrainerSync
from verl.utils import tensordict_utils as tu

from length_control import style
from length_control.laser import LaserConfig, LaserShaper
from length_control.primal_dual import PrimalDualConfig, PrimalDualController, cost_advantages

logger = logging.getLogger(__name__)
logger.setLevel(os.getenv("VERL_LOGGING_LEVEL", "INFO"))

STATE_FILE = "primal_dual_state.json"


def primal_dual_config_from(config: DictConfig) -> PrimalDualConfig | None:
    section = config.get("primal_dual")
    if section is None or not section.get("enable", False):
        return None
    values = OmegaConf.to_container(section, resolve=True)
    values.pop("enable", None)
    return PrimalDualConfig(**values)


def _reward_extra_info(extra_field) -> dict:
    extra_field = getattr(extra_field, "data", extra_field)
    if not isinstance(extra_field, dict):
        return {}
    return extra_field.get("reward_extra_info", {}) or {}


def length_cap_schedule_from(config: DictConfig) -> list[tuple[int, int]] | None:
    section = config.get("length_cap")
    if section is None or not section.get("enable", False):
        return None
    schedule = sorted((int(step), int(cap)) for step, cap in OmegaConf.to_container(section.schedule, resolve=True))
    if not schedule:
        raise ValueError("length_cap.enable needs a non-empty schedule [[first_step, cap], ...]")
    return schedule


def laser_config_from(config: DictConfig) -> LaserConfig | None:
    section = config.get("laser")
    if section is None or not section.get("enable", False):
        return None
    values = OmegaConf.to_container(section, resolve=True)
    values.pop("enable", None)
    return LaserConfig(**values)


class ConstrainedPPOTrainer(PPOTrainerSync):
    def __init__(self, config: DictConfig):
        super().__init__(config)
        pd_config = primal_dual_config_from(config)
        self.controller = PrimalDualController(pd_config) if pd_config is not None else None
        self.length_cap = length_cap_schedule_from(config)
        laser_config = laser_config_from(config)
        self.laser = LaserShaper(laser_config) if laser_config is not None else None
        if sum(x is not None for x in (self.controller, self.length_cap, self.laser)) > 1:
            raise ValueError("enable only one of primal_dual, length_cap and laser")
        logger.info(
            f"primal-dual {'enabled: ' + str(pd_config) if pd_config else 'disabled'}; length cap {self.length_cap}; "
            f"laser {laser_config}"
        )

    def _compute_advantage(self, batch, metrics: dict):
        if self.length_cap is not None:
            self._apply_length_cap(batch, metrics)
        if self.laser is not None:
            self._apply_laser(batch, metrics)
        if self.controller is None:
            return super()._compute_advantage(batch, metrics)
        uids = self._shape_rewards(batch, metrics)
        batch = super()._compute_advantage(batch, metrics)
        if self.controller.config.advantage == "decoupled":
            self._subtract_cost_advantages(batch, metrics, uids)
        return batch

    def _shape_rewards(self, batch, metrics: dict) -> list:
        """Dual step on this batch; in the shaped mode also writes the shaped rm_scores.

        Returns the prompt ids (GRPO groups) of the responses.
        """
        data = tq.kv_batch_get(
            keys=batch.keys,
            partition_id=batch.partition_id,
            select_fields=["rm_scores", "response_mask", "extra_fields", "uid"],
        )
        uids = [getattr(u, "data", u) for u in list(data["uid"])]
        score_rows = list(data["rm_scores"].unbind())
        lengths = [int(mask.sum().item()) for mask in data["response_mask"].unbind()]
        # The reward loop writes the outcome score on the last response token.
        outcome_scores = [float(row.sum().item()) for row in score_rows]
        # Indexing the TensorDict gives a plain list (tensordict LinkedList) of dicts or NonTensorData.
        infos = [_reward_extra_info(item) for item in list(data["extra_fields"])]
        wanted = set(style.METRICS) | {c.metric for c in self.controller.config.constraints if c.kind == "style"}
        styles = {key: [float(info[key]) for info in infos] for key in wanted if all(key in info for info in infos)}

        shaped, pd_metrics = self.controller.step(lengths, outcome_scores, styles)
        metrics.update(pd_metrics)
        if self.controller.config.advantage == "decoupled":
            return uids

        shaped_rows = []
        cfg = self.controller.config
        for row, outcome, target in zip(score_rows, outcome_scores, shaped, strict=True):
            row = row.clone()
            if row.numel() > 0:
                row[-1] = row[-1] + (float(target) - outcome)
            shaped_rows.append(row.clamp(cfg.reward_min, cfg.reward_max))
        rm_scores = torch.nested.as_nested_tensor(shaped_rows, layout=torch.jagged)
        tq.kv_batch_put(
            keys=batch.keys, partition_id=batch.partition_id, fields=tu.get_tensordict({"rm_scores": rm_scores})
        )
        return uids

    def _subtract_cost_advantages(self, batch, metrics: dict, uids: list) -> None:
        """Decoupled mode: A_i <- A_i - sum_k lambda_k (c_ik - group mean) / s_k on every response token."""
        penalty = cost_advantages(self.controller.last_costs, self.controller.last_lambdas, uids)
        data = tq.kv_batch_get(keys=batch.keys, partition_id=batch.partition_id, select_fields=["advantages"])
        rows = list(data["advantages"].unbind())
        reward_abs = float(np.mean([row.abs().mean().item() for row in rows if row.numel() > 0]))
        rows = [row - float(p) for row, p in zip(rows, penalty, strict=True)]
        advantages = torch.nested.as_nested_tensor(rows, layout=torch.jagged)
        tq.kv_batch_put(
            keys=batch.keys, partition_id=batch.partition_id, fields=tu.get_tensordict({"advantages": advantages})
        )
        metrics["constraint/advantage_reward_abs_mean"] = reward_abs
        metrics["constraint/advantage_cost_abs_mean"] = float(np.abs(penalty).mean())

    def _apply_length_cap(self, batch, metrics: dict) -> None:
        """ThinkPrune-style baseline: responses longer than the cap of this step score -1."""
        cap = [c for step, c in self.length_cap if step <= self.global_steps]
        cap = cap[-1] if cap else self.length_cap[0][1]
        data = tq.kv_batch_get(keys=batch.keys, partition_id=batch.partition_id, select_fields=["rm_scores", "response_mask"])
        rows = list(data["rm_scores"].unbind())
        lengths = [int(mask.sum().item()) for mask in data["response_mask"].unbind()]
        capped = []
        for row, length in zip(rows, lengths, strict=True):
            if length > cap and row.numel() > 0:
                row = torch.zeros_like(row)
                row[-1] = -1.0
            capped.append(row)
        rm_scores = torch.nested.as_nested_tensor(capped, layout=torch.jagged)
        tq.kv_batch_put(keys=batch.keys, partition_id=batch.partition_id, fields=tu.get_tensordict({"rm_scores": rm_scores}))
        metrics["length_cap/cap"] = float(cap)
        metrics["length_cap/over_cap_rate"] = float(np.mean([length > cap for length in lengths]))
        metrics["length_cap/response_length_mean"] = float(np.mean(lengths))
        metrics["length_cap/capped_score_mean"] = float(np.mean([row.sum().item() for row in capped]))

    def _apply_laser(self, batch, metrics: dict) -> None:
        """LASER-DE baseline (length_control/laser.py): add the length bonus to the outcome score."""
        data = tq.kv_batch_get(
            keys=batch.keys, partition_id=batch.partition_id, select_fields=["rm_scores", "response_mask", "uid"]
        )
        uids = [getattr(u, "data", u) for u in list(data["uid"])]
        rows = list(data["rm_scores"].unbind())
        lengths = [int(mask.sum().item()) for mask in data["response_mask"].unbind()]
        correct = [float(row.sum().item()) > 0 for row in rows]
        bonus, laser_metrics = self.laser.step(self.global_steps, uids, correct, lengths)
        shaped = []
        for row, extra in zip(rows, bonus, strict=True):
            row = row.clone()
            if row.numel() > 0:
                row[-1] = row[-1] + extra
            shaped.append(row)
        rm_scores = torch.nested.as_nested_tensor(shaped, layout=torch.jagged)
        tq.kv_batch_put(keys=batch.keys, partition_id=batch.partition_id, fields=tu.get_tensordict({"rm_scores": rm_scores}))
        metrics.update(laser_metrics)
        metrics["laser/response_length_mean"] = float(np.mean(lengths))

    # ---- the multipliers are part of the training state -----------------------------

    def _global_step_folder(self) -> str:
        return os.path.join(self.config.trainer.default_local_dir, f"global_step_{self.global_steps}")

    def _save_checkpoint(self):
        super()._save_checkpoint()
        if self.controller is None:
            return
        folder = self._global_step_folder()
        os.makedirs(folder, exist_ok=True)
        with open(os.path.join(folder, STATE_FILE), "w") as handle:
            json.dump(self.controller.state_dict(), handle, indent=2)

    def _load_checkpoint(self):
        super()._load_checkpoint()
        if self.controller is None or self.global_steps == 0:
            return
        if self.config.trainer.resume_mode == "resume_path":
            folder = self.config.trainer.resume_from_path
        else:
            folder = self._global_step_folder()
        if not os.path.isabs(folder):
            folder = os.path.join(os.getcwd(), folder)
        path = os.path.join(folder, STATE_FILE)
        if not os.path.exists(path):
            raise FileNotFoundError(f"resuming from {folder} but it has no {STATE_FILE}")
        with open(path) as handle:
            self.controller.load_state_dict(json.load(handle))
        logger.info(f"primal-dual resumed lambdas={self.controller.lambdas} from {path}")


@ray.remote
class ConstrainedTaskRunner:
    """verl 0.9.1 TaskRunnerV1 with the trainer class fixed to ConstrainedPPOTrainer."""

    def __init__(self):
        self.config = None
        self.trainer = None
        self.agent_loop_manager = None

    def init_agent_loop_manager(self):
        from verl.trainer.ppo.v1 import AgentLoopManagerTQ
        from verl.utils.import_utils import load_class_from_fqn

        manager_class_fqn = self.config.actor_rollout_ref.rollout.get("agent", {}).get("agent_loop_manager_class")
        if manager_class_fqn:
            agent_loop_manager_cls = load_class_from_fqn(manager_class_fqn, "AgentLoopManager")
        else:
            agent_loop_manager_cls = AgentLoopManagerTQ
        self.agent_loop_manager = agent_loop_manager_cls.create(
            config=self.config,
            llm_client=self.trainer.get_llm_client(),
            teacher_client=self.trainer.get_teacher_client(),
            reward_loop_worker_handles=self.trainer.get_reward_handles(),
        )

    def run(self, config: DictConfig):
        from pprint import pprint

        from verl.utils.logging_utils import configure_verl_logging

        configure_verl_logging()
        if config.trainer.v1.trainer_mode != "sync":
            raise ValueError("ConstrainedPPOTrainer is synchronous; set trainer.v1.trainer_mode=sync")

        config.transfer_queue.enable = True
        pprint(OmegaConf.to_container(config, resolve=True))
        OmegaConf.resolve(config)
        self.config = config

        tq.init(config.transfer_queue)
        succeeded = False
        try:
            self.trainer = ConstrainedPPOTrainer(config=config)
            self.trainer.init()
            self.init_agent_loop_manager()
            self.trainer.fit(self.agent_loop_manager)
            succeeded = True
        finally:
            try:
                tracking = getattr(self.trainer, "logger", None)
                if tracking is not None:
                    tracking.finish(exit_code=0 if succeeded else 1)
            finally:
                tq.close()
