#!/usr/bin/env bash
# Constrained GRPO (length_control/primal_dual.py) on verl 0.9.1, one node. Sizes come
# from environment variables (GRPO defaults follow LEASH's DeepSeek-R1-Distill-Qwen-1.5B recipe);
# every argument is appended as a Hydra override, e.g.
#
#   MODEL_PATH=<model dir> TARGET_LENGTH=72 bash scripts/run_train.sh trainer.total_training_steps=2
#
# The default constraint is LEASH's: one length_hinge constraint at TARGET_LENGTH with the
# two-sided dual. CONSTRAINTS replaces it with a Hydra list, e.g.
#
#   CONSTRAINTS='[{name:exceed,kind:length_exceed,target:96,bound:0.1,lambda_init:0.0}]'
#
# Data defaults to TabMWP (scripts/prepare_tabmwp.py). Metrics go to the console and to
# $CKPT_ROOT/$EXP_NAME/metrics-<start time>.jsonl. Select the GPU with CUDA_VISIBLE_DEVICES.
set -euo pipefail

REPO_DIR=$(cd "$(dirname "$0")/.." && pwd)
cd "$REPO_DIR"
PYTHON=${PYTHON:-"${UV_PROJECT_ENVIRONMENT:-$REPO_DIR/.venv}/bin/python"}

: "${MODEL_PATH:?set MODEL_PATH to a local Hugging Face checkpoint}"
MODEL_PATH=$(cd "$MODEL_PATH" && pwd)
MODEL_TYPE=$("$PYTHON" -c "import json,sys; print(json.load(open(sys.argv[1]))['model_type'])" "$MODEL_PATH/config.json")

# Qwen3.5's chat template only opens a <think> block when enable_thinking is true.
if [[ "$MODEL_TYPE" == qwen3_5* ]]; then
    ENABLE_THINKING=${ENABLE_THINKING:-true}
else
    ENABLE_THINKING=${ENABLE_THINKING:-}
fi

TARGET_LENGTH=${TARGET_LENGTH:-4096}
MAX_PROMPT_LENGTH=${MAX_PROMPT_LENGTH:-1024}
MAX_RESPONSE_LENGTH=${MAX_RESPONSE_LENGTH:-8192}
TRAIN_BS=${TRAIN_BS:-64}
N_RESP=${N_RESP:-8}
MINI_BS=${MINI_BS:-32}
TOTAL_EPOCHS=${TOTAL_EPOCHS:-10}
TOTAL_STEPS=${TOTAL_STEPS:-700}
SAVE_FREQ=${SAVE_FREQ:-5}
TEST_FREQ=${TEST_FREQ:-5}
VAL_N=${VAL_N:-8}
N_GPUS=${N_GPUS:-1}
OFFLOAD=${OFFLOAD:-True}
ROLLOUT_GIB=${ROLLOUT_GIB:-16}
REWARD_WORKERS=${REWARD_WORKERS:-4}
PPO_MAX_TOKEN_LEN=${PPO_MAX_TOKEN_LEN:-$((MAX_PROMPT_LENGTH + MAX_RESPONSE_LENGTH))}

PD_ENABLE=${PD_ENABLE:-true}
STEP_RULE=${STEP_RULE:-fixed}
LAMBDA_INIT=${LAMBDA_INIT:-0.1}
LAMBDA_LR=${LAMBDA_LR:-0.005}
LAMBDA_MAX=${LAMBDA_MAX:-1.0}
MOMENTUM=${MOMENTUM:-0.9}
ADVANTAGE=${ADVANTAGE:-shaped}
LENGTH_CAP_ENABLE=${LENGTH_CAP_ENABLE:-false}
LENGTH_CAP_SCHEDULE=${LENGTH_CAP_SCHEDULE:-[]}
LASER_ENABLE=${LASER_ENABLE:-false}
LASER_TARGET=${LASER_TARGET:-4096}
CONSTRAINTS=${CONSTRAINTS:-"[{name:length,kind:length_hinge,target:$TARGET_LENGTH,bound:0.0,lambda_init:$LAMBDA_INIT,dual:leash}]"}

EXP_NAME=${EXP_NAME:-leash-$(basename "$MODEL_PATH")-Lt${TARGET_LENGTH}}
CKPT_ROOT=${CKPT_ROOT:-$(cd "$(dirname "$0")/.." && pwd)/checkpoints}
LOGGER=${LOGGER:-'["console","file"]'}
# verl's file logger opens its path with "wb", so every start (including a resume) gets its own file.
export VERL_FILE_LOGGER_PATH=${VERL_FILE_LOGGER_PATH:-$CKPT_ROOT/$EXP_NAME/metrics-$(date +%Y%m%d-%H%M%S).jsonl}
mkdir -p "$(dirname "$VERL_FILE_LOGGER_PATH")"

TRAIN_FILES=${TRAIN_FILES:-"$REPO_DIR/data/tabmwp/train.parquet"}
VAL_FILES=${VAL_FILES:-"$REPO_DIR/data/tabmwp/val.parquet"}
hydra_list() { local IFS=,; local out=(); for f in $1; do out+=("'$f'"); done; echo "[${out[*]}]"; }

# vLLM takes a fraction of the card; turn ROLLOUT_GIB into the fraction of the first visible GPU.
FIRST_GPU=${CUDA_VISIBLE_DEVICES:-0}
FIRST_GPU=${FIRST_GPU%%,*}
GPU_MIB=$(nvidia-smi --query-gpu=memory.total --format=csv,noheader,nounits -i "$FIRST_GPU")
ROLLOUT_UTIL=$("$PYTHON" -c "print(round(min(0.9, $ROLLOUT_GIB * 1024 / $GPU_MIB), 3))")

# A fixed KV cache avoids estimating its size from another job's changing usage.
RESOURCE_ARGS=()
if [[ -n ${ROLLOUT_KV_CACHE_BYTES:-} ]]; then
    [[ $ROLLOUT_KV_CACHE_BYTES =~ ^[1-9][0-9]*$ ]] || exit 2
    RESOURCE_ARGS+=("++actor_rollout_ref.rollout.engine_kwargs.vllm.kv_cache_memory_bytes=$ROLLOUT_KV_CACHE_BYTES")
fi
if [[ -n ${RAY_NUM_CPUS:-} ]]; then
    RESOURCE_ARGS+=("ray_kwargs.ray_init.num_cpus=$RAY_NUM_CPUS")
fi
THINKING_ARGS=()
SEED_ARGS=()
if [[ -n "${SEED:-}" ]]; then
    [[ $SEED =~ ^[0-9]+$ ]] || { echo 'SEED must be a nonnegative integer' >&2; exit 2; }
    SEED_ARGS+=("data.seed=$SEED" "actor_rollout_ref.rollout.seed=$SEED"
        "actor_rollout_ref.actor.data_loader_seed=$SEED" "actor_rollout_ref.actor.fsdp_config.seed=$SEED")
fi
if [[ -n "$ENABLE_THINKING" ]]; then
    THINKING_ARGS+=("++data.apply_chat_template_kwargs.enable_thinking=$ENABLE_THINKING")
fi

# Number CUDA devices like nvidia-smi does, so CUDA_VISIBLE_DEVICES and the nvidia-smi -i
# lookup above name the same card on machines with mixed GPUs.
export CUDA_DEVICE_ORDER=${CUDA_DEVICE_ORDER:-PCI_BUS_ID}
export HYDRA_FULL_ERROR=1
export VLLM_WORKER_MULTIPROC_METHOD=spawn

echo "model=$MODEL_PATH type=$MODEL_TYPE thinking=${ENABLE_THINKING:-n/a} gpus=$N_GPUS (first=$FIRST_GPU, ${GPU_MIB}MiB) rollout_util=$ROLLOUT_UTIL exp=$EXP_NAME"
echo "primal_dual enable=$PD_ENABLE rule=$STEP_RULE lr=$LAMBDA_LR advantage=$ADVANTAGE constraints=$CONSTRAINTS length_cap=$LENGTH_CAP_ENABLE $LENGTH_CAP_SCHEDULE laser=$LASER_ENABLE/$LASER_TARGET metrics=$VERL_FILE_LOGGER_PATH"

exec "$PYTHON" -m length_control.main \
    data.train_files="$(hydra_list "$TRAIN_FILES")" \
    data.val_files="$(hydra_list "$VAL_FILES")" \
    data.max_prompt_length="$MAX_PROMPT_LENGTH" \
    data.max_response_length="$MAX_RESPONSE_LENGTH" \
    data.train_batch_size="$TRAIN_BS" \
    "${THINKING_ARGS[@]}" \
    "${RESOURCE_ARGS[@]}" \
    "${SEED_ARGS[@]}" \
    actor_rollout_ref.model.path="$MODEL_PATH" \
    actor_rollout_ref.actor.ppo_mini_batch_size="$MINI_BS" \
    actor_rollout_ref.actor.ppo_max_token_len_per_gpu="$PPO_MAX_TOKEN_LEN" \
    actor_rollout_ref.actor.fsdp_config.param_offload="$OFFLOAD" \
    actor_rollout_ref.actor.fsdp_config.optimizer_offload="$OFFLOAD" \
    actor_rollout_ref.rollout.n="$N_RESP" \
    actor_rollout_ref.rollout.tensor_model_parallel_size=1 \
    actor_rollout_ref.rollout.gpu_memory_utilization="$ROLLOUT_UTIL" \
    actor_rollout_ref.rollout.max_num_batched_tokens="$((MAX_PROMPT_LENGTH + MAX_RESPONSE_LENGTH))" \
    actor_rollout_ref.rollout.log_prob_max_token_len_per_gpu="$PPO_MAX_TOKEN_LEN" \
    actor_rollout_ref.rollout.val_kwargs.n="$VAL_N" \
    reward.num_workers="$REWARD_WORKERS" \
    primal_dual.enable="$PD_ENABLE" \
    primal_dual.step_rule="$STEP_RULE" \
    primal_dual.lambda_lr="$LAMBDA_LR" \
    primal_dual.lambda_max="$LAMBDA_MAX" \
    primal_dual.augmented_rho="${PD_RHO:-null}" \
    primal_dual.augmented_scale_by_bound="${PD_RHO_SCALE:-false}" \
    primal_dual.momentum="$MOMENTUM" \
    "primal_dual.constraints=$CONSTRAINTS" \
    primal_dual.advantage="$ADVANTAGE" \
    length_cap.enable="$LENGTH_CAP_ENABLE" \
    "length_cap.schedule=$LENGTH_CAP_SCHEDULE" \
    laser.enable="$LASER_ENABLE" \
    laser.target="$LASER_TARGET" \
    laser.max_length="$MAX_RESPONSE_LENGTH" \
    trainer.logger="$LOGGER" \
    trainer.experiment_name="$EXP_NAME" \
    trainer.nnodes=1 \
    trainer.n_gpus_per_node="$N_GPUS" \
    trainer.total_epochs="$TOTAL_EPOCHS" \
    trainer.total_training_steps="$TOTAL_STEPS" \
    trainer.save_freq="$SAVE_FREQ" \
    trainer.test_freq="$TEST_FREQ" \
    trainer.default_local_dir="$CKPT_ROOT/$EXP_NAME" \
    hydra.run.dir="$CKPT_ROOT/$EXP_NAME/hydra-$(date +%Y%m%d-%H%M%S)" \
    "$@"
