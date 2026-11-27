#!/usr/bin/env bash
# Training configurations of the runs in the report, one name per run:
#
#   bash scripts/run_experiment.sh s4b-dr-T32
#
# A -T<n> suffix sets the length target (default 72). Shortening runs start from the SFT
# checkpoint of Qwen3.5-0.8B (SFT_MODEL), lengthening runs from the RFT checkpoint (INIT_MODEL).
# Every run trains one epoch: 217 steps of 64 prompts x 8 responses, responses up to 1,024 tokens.
set -euo pipefail

NAME=${1:?usage: run_experiment.sh <name>[-T<mean target>]}
if [[ $NAME =~ ^(.+)-T([0-9]+)$ ]]; then
    BASE=${BASH_REMATCH[1]}; MEAN_TARGET=${BASH_REMATCH[2]}
else
    BASE=$NAME; MEAN_TARGET=72
fi
REPO_DIR=$(cd "$(dirname "$0")/.." && pwd)
cd "$REPO_DIR"
PYTHON=${PYTHON:-"${UV_PROJECT_ENVIRONMENT:-$REPO_DIR/.venv}/bin/python"}

export MODEL_PATH=${SFT_MODEL:-}
export ENABLE_THINKING=false
export MAX_RESPONSE_LENGTH=1024 TRAIN_BS=64 N_RESP=8 MINI_BS=32
export TOTAL_EPOCHS=1 TOTAL_STEPS=217
export SAVE_FREQ=${SAVE_FREQ:-50} TEST_FREQ=${TEST_FREQ:-25} VAL_N=${VAL_N:-1}
export ROLLOUT_GIB=${ROLLOUT_GIB:-16} OFFLOAD=${OFFLOAD:-False} REWARD_WORKERS=4
export CKPT_ROOT=${CKPT_ROOT:-$REPO_DIR/checkpoints}
export SEED=${SEED:-42}
export VLLM_USE_FLASHINFER_SAMPLER=${VLLM_USE_FLASHINFER_SAMPLER:-0}

# Constraints. The base dual step is LR = 0.005; a constraint with bound b > 0 steps at LR / b,
# so every multiplier moves in units of relative violation.
LR=0.005
# Shortening: mean length <= T and repetition <= 0.03.
MEAN_HINGE="{name:length,kind:length_hinge,target:$MEAN_TARGET,bound:0.0,lambda_init:0.1,dual:leash}"
MEAN_RATIO="{name:length,kind:length_ratio,target:$MEAN_TARGET,bound:0.0,lambda_init:0.1}"
REPETITION="{name:repetition,kind:style,metric:no_repetition,bound:0.03,lambda_init:0.0,lambda_lr:0.1667}"
P2="[$MEAN_RATIO,$REPETITION]"
# The same constraints with every dual step ten times larger (Large step).
REPETITION_FAST="{name:repetition,kind:style,metric:no_repetition,bound:0.03,lambda_init:0.0,lambda_lr:1.667}"
P2_FAST="[$MEAN_RATIO,$REPETITION_FAST]"
# Lengthening: mean length >= T, repetition <= 0.08 and P(L > 512) <= 1%. FLOOR_SHORT with the
# leash dual mirrors LEASH; FLOOR is the signed cost of PD.
FLOOR_SHORT="{name:length,kind:length_short,target:$MEAN_TARGET,bound:0.0,lambda_init:0.1,dual:leash}"
FLOOR="{name:length,kind:length_floor,target:$MEAN_TARGET,bound:0.0,lambda_init:0.1}"
REPETITION_LONG="{name:repetition,kind:style,metric:no_repetition,bound:0.08,lambda_init:0.0,lambda_lr:0.0625}"
TAIL="{name:tail,kind:length_exceed,target:512,bound:0.01,lambda_init:0.0,lambda_lr:0.5}"
P_LONG="[$FLOOR,$REPETITION_LONG,$TAIL]"

# PD subtracts only the group mean (no division by the group standard deviation).
CENTERED=(++algorithm.norm_adv_by_std_in_grpo=False)
TRAIN_EXTRA=()
case "$BASE" in
    # PD and its dual update rules (Table 1 and Table 3).
    s4b-dr)          STEP_RULE=fixed;    CONSTRAINTS=$P2; TRAIN_EXTRA=("${CENTERED[@]}") ;;
    s4b-dr-decay)    STEP_RULE=decay;    CONSTRAINTS=$P2; TRAIN_EXTRA=("${CENTERED[@]}") ;;
    s4b-dr-momentum) STEP_RULE=momentum; CONSTRAINTS=$P2; TRAIN_EXTRA=("${CENTERED[@]}") ;;
    s4b-augmented)   STEP_RULE=fixed;    CONSTRAINTS=$P2; export PD_RHO=${PD_RHO:-0.5}; TRAIN_EXTRA=("${CENTERED[@]}") ;;
    # Ablations (Table 3): GRPO-style keeps the standard-deviation division, Large step takes
    # dual steps ten times larger.
    s4b-fixed)       STEP_RULE=fixed;    CONSTRAINTS=$P2 ;;
    s4b-drfast)      STEP_RULE=fixed;    CONSTRAINTS=$P2_FAST; LR=0.05; TRAIN_EXTRA=("${CENTERED[@]}") ;;
    # Lengthening from the RFT checkpoint (Table 2): mirrored LEASH and PD with three constraints,
    # plus the two ablations (no tail constraint, dual steps not scaled by the bound). These runs
    # keep GRPO's standard-deviation division.
    s0-floor)        STEP_RULE=fixed; CONSTRAINTS="[$FLOOR_SHORT]"; export MODEL_PATH=${INIT_MODEL:?set INIT_MODEL} ;;
    s4b-floor)       STEP_RULE=fixed; CONSTRAINTS=$P_LONG;          export MODEL_PATH=${INIT_MODEL:?set INIT_MODEL} ;;
    s4b-floor-notail) STEP_RULE=fixed; CONSTRAINTS="[$FLOOR,$REPETITION_LONG]"; export MODEL_PATH=${INIT_MODEL:?set INIT_MODEL} ;;
    s4b-floor-unscaled) STEP_RULE=fixed; export MODEL_PATH=${INIT_MODEL:?set INIT_MODEL}
                     CONSTRAINTS="[$FLOOR,${REPETITION_LONG%,lambda_lr:*},lambda_lr:0.005},${TAIL%,lambda_lr:*},lambda_lr:0.005}]" ;;
    # Baselines (Table 1). LEASH: one hinge length constraint with its own dual update.
    s0-leash)        STEP_RULE=fixed; CONSTRAINTS="[$MEAN_HINGE]" ;;
    # Plain GRPO on the outcome reward, no constraint.
    s9-grpo)         STEP_RULE=fixed; CONSTRAINTS="[$MEAN_HINGE]"; export PD_ENABLE=false ;;
    # ThinkPrune: over-cap responses score -1, cap tightened in three stages (2T, 1.5T, T).
    s7-thinkprune)   STEP_RULE=fixed; CONSTRAINTS="[$MEAN_HINGE]"; export PD_ENABLE=false LENGTH_CAP_ENABLE=true
                     export LENGTH_CAP_SCHEDULE="[[1,$((2 * MEAN_TARGET))],[73,$((3 * MEAN_TARGET / 2))],[145,$MEAN_TARGET]]" ;;
    # L1-Exact: length instruction in the prompt and score - alpha |N - length| (prepare_l1_data.py).
    s7-l1)           STEP_RULE=fixed; CONSTRAINTS="[$MEAN_HINGE]"; export PD_ENABLE=false
                     [[ -f data/tabmwp-l1/val-N$MEAN_TARGET.parquet ]] || "$PYTHON" scripts/prepare_l1_data.py --eval-targets "$MEAN_TARGET"
                     export TRAIN_FILES=$REPO_DIR/data/tabmwp-l1/train.parquet VAL_FILES=$REPO_DIR/data/tabmwp-l1/val-N$MEAN_TARGET.parquet ;;
    # L1-Max: "at most N tokens" in the prompt, 1[correct] clip(alpha (N - length) + 0.5, 0, 1).
    s7-l1max)        STEP_RULE=fixed; CONSTRAINTS="[$MEAN_HINGE]"; export PD_ENABLE=false
                     [[ -f data/tabmwp-l1max/val-N$MEAN_TARGET.parquet ]] || "$PYTHON" scripts/prepare_l1_data.py --mode max --out data/tabmwp-l1max --eval-targets "$MEAN_TARGET"
                     export TRAIN_FILES=$REPO_DIR/data/tabmwp-l1max/train.parquet VAL_FILES=$REPO_DIR/data/tabmwp-l1max/val-N$MEAN_TARGET.parquet ;;
    # LASER-DE (length_control/laser.py): difficulty-aware bonus 0.5 with L_T = T.
    s7-laserde)      STEP_RULE=fixed; CONSTRAINTS="[$MEAN_HINGE]"; export PD_ENABLE=false LASER_ENABLE=true LASER_TARGET=$MEAN_TARGET ;;
    *) echo "unknown experiment $NAME" >&2; exit 2 ;;
esac
: "${MODEL_PATH:?set SFT_MODEL to the SFT checkpoint of Qwen3.5-0.8B}"
export STEP_RULE CONSTRAINTS LAMBDA_LR=$LR MOMENTUM=0.9 LAMBDA_MAX=1.0 TARGET_LENGTH=$MEAN_TARGET EXP_NAME=$NAME-seed$SEED
export PATH=$(dirname "$PYTHON"):$PATH

bash scripts/run_train.sh ${TRAIN_EXTRA[@]+"${TRAIN_EXTRA[@]}"}
