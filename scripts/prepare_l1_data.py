"""TabMWP with L1-style length instructions (LCPO-Exact, Aggarwal & Welleck 2025).

    python scripts/prepare_l1_data.py [--src data/tabmwp] [--out data/tabmwp-l1] [--eval-targets 32 72]

L1 appends "Think for N tokens." to the question and rewards 1[correct] - alpha |N - length|. The
course setting has no reasoning block, so the instruction reads "Answer in N tokens." Training
rows get N drawn uniformly from [--n-min, --n-max] (seed --seed); validation and test rows get one
fixed N per file (<split>-N<n>.parquet), the target the run is evaluated at. Each row carries
extra_info.l1_target and extra_info.l1_alpha, which length_control/reward_manager.py reads.

alpha: L1 uses 0.0003 with targets of 100-4,000 tokens and a 0/1 reward, so a response a quarter
of a mid-range target off (about 500 tokens) loses 0.15 of a reward range of 1. Here targets are
16-96 tokens and the reward range is 2; the same relative loss at a quarter of the mid target
(14 tokens) gives alpha = 0.3 / 14, rounded to 0.025.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

INSTRUCTION = "\n\nAnswer in {n} tokens."
INSTRUCTION_MAX = "\n\nAnswer in at most {n} tokens."


def with_target(df: pd.DataFrame, targets, alpha: float, mode: str = "exact", delta: float = 0.5) -> pd.DataFrame:
    out = df.copy()
    prompts, infos = [], []
    instruction = INSTRUCTION_MAX if mode == "max" else INSTRUCTION
    for messages, info, n in zip(df["prompt"], df["extra_info"], targets):
        messages = [dict(m) for m in messages]
        messages[-1]["content"] = messages[-1]["content"] + instruction.format(n=int(n))
        prompts.append(messages)
        extra = {"l1_target": int(n), "l1_alpha": float(alpha)}
        if mode == "max":
            extra.update(l1_mode="max", l1_delta=float(delta))
        infos.append({**dict(info), **extra})
    out["prompt"] = prompts
    out["extra_info"] = infos
    return out


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--src", default="data/tabmwp")
    parser.add_argument("--out", default="data/tabmwp-l1")
    parser.add_argument("--n-min", type=int, default=16)
    parser.add_argument("--n-max", type=int, default=96)
    parser.add_argument("--eval-targets", type=int, nargs="+", default=[32, 72])
    parser.add_argument("--alpha", type=float, default=None, help="default 0.025 (exact) or 0.0125 (max)")
    parser.add_argument("--mode", choices=["exact", "max"], default="exact")
    parser.add_argument("--delta", type=float, default=0.5, help="LCPO-Max offset")
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()
    if args.alpha is None:
        args.alpha = 0.0125 if args.mode == "max" else 0.025

    src, out = Path(args.src), Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    train = pd.read_parquet(src / "train.parquet")
    rng = np.random.default_rng(args.seed)
    targets = rng.integers(args.n_min, args.n_max + 1, size=len(train))
    with_target(train, targets, args.alpha, args.mode, args.delta).to_parquet(out / "train.parquet")
    print(f"train: {len(train)} rows, N in [{targets.min()}, {targets.max()}], mean {targets.mean():.1f}")
    for split in ("val", "test"):
        df = pd.read_parquet(src / f"{split}.parquet")
        for n in args.eval_targets:
            with_target(df, [n] * len(df), args.alpha, args.mode, args.delta).to_parquet(out / f"{split}-N{n}.parquet")
            print(f"{split}-N{n}: {len(df)} rows")


if __name__ == "__main__":
    main()
