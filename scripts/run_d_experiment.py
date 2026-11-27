"""Frozen 61-update D comparison; execute inside the managed GPU queue.

Smoke runs exercise the same long-response training configuration for two updates
and save/validate the checkpoint. They are never used as scientific results.
"""
from __future__ import annotations
import argparse
from collections import Counter
import json
import math
import os
from pathlib import Path
import subprocess
import sys
import time

SPLITS = ('valid.aime24', 'valid.aime25', 'valid.hmmt25', 'valid.amc', 'valid.gpqa')
MODEL_REVISION = 'ad9f0ae0864d7fbcd1cd905e3c6c5b069cc8b562'


def plan(method, model, out, repo, smoke=False):
    if method not in ('unconstrained', 'leash', 'primal-dual'):
        raise ValueError('unknown D method')
    repo, out = Path(repo).resolve(), Path(out).resolve()
    steps = 2 if smoke else 61
    enabled = method != 'unconstrained'
    kind, dual = ('length_hinge', 'leash') if method == 'leash' else ('length_ratio', 'consistent')
    env = dict(MODEL_PATH=str(Path(model).resolve()), CKPT_ROOT=str(out.parent), EXP_NAME=out.name,
        TRAIN_FILES=str(repo/'data/train/4k_high_quality_deepmath.parquet'),
        VAL_FILES=','.join(str(repo/f'data/eval/{split}.parquet') for split in SPLITS),
        PD_ENABLE=str(enabled).lower(), TARGET_LENGTH='6144', STEP_RULE='fixed', LAMBDA_INIT='0.1',
        LAMBDA_LR='0.005', LAMBDA_MAX='1.0', PD_RHO='null', ADVANTAGE='shaped',
        CONSTRAINTS='[]',
        LENGTH_CAP_ENABLE='false', LENGTH_CAP_SCHEDULE='[]', SEED='42', TOTAL_STEPS=str(steps),
        TOTAL_EPOCHS='1', MAX_PROMPT_LENGTH='1024', MAX_RESPONSE_LENGTH='32768',
        TRAIN_BS='64', N_RESP='8', MINI_BS='32', N_GPUS='1', VAL_N='8',
        PPO_MAX_TOKEN_LEN='33792', SAVE_FREQ='2' if smoke else '20', TEST_FREQ='-1',
        OFFLOAD='False', ROLLOUT_GIB='16', REWARD_WORKERS='4',
        VLLM_USE_FLASHINFER_SAMPLER='0', OMP_NUM_THREADS='4', MKL_NUM_THREADS='4',
        OPENBLAS_NUM_THREADS='4', RAY_ADDRESS='local', LOGGER='["console","file"]',
        VERL_FILE_LOGGER_PATH=str(out/'metrics-initial.jsonl'))
    env['CONSTRAINTS'] = (f'[{{name:length,kind:{kind},target:6144,bound:0.0,lambda_init:0.1,dual:{dual}}}]'
                          if enabled else '[]')
    command = ['bash', str(repo/'scripts/run_train.sh'),
        'algorithm.norm_adv_by_std_in_grpo=' + str(method != 'primal-dual').lower(),
        'trainer.resume_mode=disable', 'trainer.val_before_train=False',
        'actor_rollout_ref.model.lora_rank=0']
    return dict(method=method, steps=steps, smoke=smoke, model_revision=MODEL_REVISION,
        mean_length_target=6144 if enabled else None, env=env, train_command=command,
        evaluation=dict(splits=list(SPLITS), n=8, seed=42, temperature=.6, top_p=.95,
                        max_prompt_tokens=1024, max_tokens=32768, checkpoint='final only',
                        gpqa_choice_rule='gpqa-explicit-letter-v1'))


def validate_training(out, method, steps):
    out = Path(out)
    records = [json.loads(line) for path in out.glob('metrics-*.jsonl') for line in path.read_text().splitlines()]
    updates = [r for r in records if 'actor/grad_norm' in r.get('data', {})]
    if Counter(r['step'] for r in updates) != Counter(range(1, steps+1)):
        raise RuntimeError('training update coverage incomplete or duplicated')
    if not all(math.isfinite(r['data']['actor/grad_norm']) for r in updates):
        raise RuntimeError('nonfinite training gradient')
    final = out/f'global_step_{steps}'
    if not (final/'actor').is_dir() or int((out/'latest_checkpointed_iteration.txt').read_text()) != steps:
        raise RuntimeError('final checkpoint missing or wrong iteration')
    state_path = final/'primal_dual_state.json'
    state = None
    if method != 'unconstrained':
        state = json.loads(state_path.read_text())
        if state['num_updates'] != steps or set(state['lambdas']) != {'length'}:
            raise RuntimeError('wrong final dual state')
        if not all(math.isfinite(v) and 0 <= v <= 1 for v in state['lambdas'].values()):
            raise RuntimeError('invalid multiplier')
    elif state_path.exists():
        raise RuntimeError('unexpected controller in unconstrained run')
    return dict(steps=steps, finite_gradients=True, controller_enabled=state is not None, dual_state=state,
                checkpoint=str(final), training_seconds=sum(r['data'].get('timing_s/step', 0) for r in updates))


def write_json(path, value):
    tmp = path.with_suffix(path.suffix+'.tmp')
    tmp.write_text(json.dumps(value, indent=2, ensure_ascii=False)+'\n')
    tmp.replace(path)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--method', choices=('unconstrained', 'leash', 'primal-dual'), required=True)
    parser.add_argument('--model', type=Path, required=True)
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--smoke', action='store_true')
    parser.add_argument('--dry-run', action='store_true')
    args = parser.parse_args()
    repo = Path(__file__).resolve().parents[1]
    protocol = plan(args.method, args.model, args.out, repo, args.smoke)
    if args.dry_run:
        print(json.dumps(protocol, indent=2)); return
    args.out = args.out.resolve()
    args.out.mkdir(parents=True, exist_ok=False)  # No implicit restart/overwrite.
    start = time.time()
    write_json(args.out/'d-protocol.json', protocol)
    env = dict(os.environ, **protocol['env'], PYTHON=sys.executable)
    # Inherited small-model resource knobs must not change this experiment.
    for name in ('ROLLOUT_KV_CACHE_BYTES', 'ENABLE_THINKING'):
        env.pop(name, None)
    def phase(value):
        if env.get('LC_STATUS_FILE'):
            Path(env['LC_STATUS_FILE']).write_text(f'{args.out.name}: {value}\n')
    def run(command):
        subprocess.run(command, cwd=repo, env=env, check=True)
    phase('train')
    run(protocol['train_command'])
    checked = validate_training(args.out, args.method, protocol['steps'])
    write_json(args.out/'training-validation.json', checked)
    if args.smoke:
        phase('smoke-completed')
        write_json(args.out/'completion.json', dict(smoke=True, complete=True, validation=checked,
                                                   elapsed_seconds=time.time()-start))
        return
    final = Path(checked['checkpoint'])
    phase('merge final checkpoint')
    run([sys.executable, '-m', 'verl.model_merger', 'merge', '--backend', 'fsdp',
         '--local_dir', str(final/'actor'), '--target_dir', str(final/'hf')])
    results = {}
    for split in SPLITS:
        phase(f'eval {split}')
        command = [sys.executable, str(repo/'scripts/eval_math_baseline.py'), '--model', str(final/'hf'),
            '--data', str(repo/f'data/eval/{split}.parquet'), '--role', 'held_out',
            '--out', str(args.out/'evaluation'/split), '--n', '8', '--seed', '42',
            '--max-prompt-tokens', '1024', '--max-tokens', '32768', '--chunk-prompts', '16',
            '--judge-workers', '4', '--gpu-memory-utilization', '.5']
        if env.get('LC_STATUS_FILE'):
            command += ['--phase-file', env['LC_STATUS_FILE'], '--phase-prefix', f'{args.out.name}: eval {split}']
        if split == 'valid.gpqa':
            command += ['--choice-scoring', 'gpqa-explicit-letter-v1']
        run(command)
        summary = json.loads((args.out/'evaluation'/split/'summary.json').read_text())
        if not summary['complete']:
            raise RuntimeError('incomplete final evaluation')
        results[split] = summary
    write_json(args.out/'completion.json', dict(complete=True, smoke=False, validation=checked,
        results=results, elapsed_seconds=time.time()-start))
    phase('completed: final checkpoint and all five evaluations verified')


if __name__ == '__main__':
    main()
