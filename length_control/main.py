"""Entry point: verl 0.9.1 GRPO with the primal-dual constrained trainer.

    python -m length_control.main <hydra overrides>

Composes verl's ppo_trainer config with length_control/config/trainer.yaml.
"""

import os
from pathlib import Path

import hydra

from verl.trainer.main_ppo import run_ppo
from verl.trainer.ppo.utils import need_critic, need_reference_policy
from verl.utils.config import validate_config
from verl.utils.device import auto_set_device


@hydra.main(config_path="config", config_name="trainer", version_base=None)
def main(config):
    import verl

    # The repository keeps LEASH's vendored verl 0.4.0 under ./verl for reference only;
    # make sure the installed verl 0.9.1 is the one running.
    if not verl.__version__.startswith("0.9."):
        raise RuntimeError(f"expected verl 0.9.x, imported {verl.__version__} from {os.path.dirname(verl.__file__)}")

    from length_control.trainer import ConstrainedTaskRunner

    # verl resolves agent_loop_config_path against the working directory or its own
    # install, not pkg://, so point it at this package's file by absolute path.
    agent_config = config.actor_rollout_ref.rollout.agent
    if not agent_config.agent_loop_config_path:
        agent_config.agent_loop_config_path = str(Path(__file__).resolve().parent / "config" / "agent_loops.yaml")

    auto_set_device(config)
    validate_config(config=config, use_reference_policy=need_reference_policy(config), use_critic=need_critic(config))
    if not config.trainer.use_v1:
        raise ValueError("length_control only supports verl's v1 trainer (trainer.use_v1=true)")
    run_ppo(config, task_runner_class=ConstrainedTaskRunner)


if __name__ == "__main__":
    main()
