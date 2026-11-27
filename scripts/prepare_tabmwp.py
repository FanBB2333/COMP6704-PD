"""Write the TabMWP RL splits of the course experiments in verl's format.

    python scripts/prepare_tabmwp.py --promptpg-dir <PromptPG>/data/tabmwp --tokenizer <model dir>

train (13,948) and val (5,000) are the question ids listed in data/tabmwp_split/{train,val}_ids.txt
(train ids come from the official train split, val ids from the official dev split); test is
the whole official test split (7,686). Problems, answers and answer types come from the
official PromptPG files (lupantech/PromptPG at 5a1a522, data/tabmwp).

Output: <out>/{train,val,test}.parquet with data_source "tabmwp", the user message as prompt,
reward_model.ground_truth = "num:<answer>" or "text:<answer>", and the problem's id, split,
question type, answer type, unit and grade in extra_info. With --tokenizer it also prints the
prompt token lengths under that tokenizer's chat template (data.max_prompt_length must cover
the maximum, since verl drops longer prompts).
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from length_control import tabmwp  # noqa: E402

SPLIT_DIR = Path(__file__).resolve().parents[1] / "data" / "tabmwp_split"
EXPECTED = {"train": 13948, "val": 5000, "test": 7686}


def rl_row(split: str, row_id: str, problem: dict) -> dict:
    return {
        "data_source": "tabmwp",
        "prompt": [{"role": "user", "content": tabmwp.prompt(problem)}],
        "ability": "math",
        "reward_model": {"style": "rule", "ground_truth": tabmwp.label(problem)},
        "extra_info": {
            "id": row_id,
            "split": split,
            "ques_type": problem["ques_type"],
            "ans_type": problem["ans_type"],
            "unit": problem["unit"] or "",
            "grade": int(problem["grade"]),
        },
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--promptpg-dir", type=Path, required=True,
                        help="the data/tabmwp folder of github.com/lupantech/PromptPG")
    parser.add_argument("--out", type=Path, default=Path(__file__).resolve().parents[1] / "data" / "tabmwp")
    parser.add_argument("--tokenizer", help="model directory whose chat template measures prompt lengths")
    args = parser.parse_args()

    root = args.promptpg_dir.expanduser()
    official = {s: json.loads((root / f"problems_{s}.json").read_text()) for s in ("train", "dev", "test")}

    def problem(row_id: str) -> dict:
        _, split, pid = row_id.split("-", 2)
        return official[split][pid]

    rows = {"train": [], "val": [], "test": []}
    for split in ("train", "val"):
        for row_id in (SPLIT_DIR / f"{split}_ids.txt").read_text().split():
            rows[split].append(rl_row(split, row_id, problem(row_id)))
    for pid, p in official["test"].items():
        rows["test"].append(rl_row("test", f"tabmwp-test-{pid}", p))

    ids = {split: {r["extra_info"]["id"] for r in split_rows} for split, split_rows in rows.items()}
    for a, b in (("train", "val"), ("train", "test"), ("val", "test")):
        if ids[a] & ids[b]:
            raise ValueError(f"{a} and {b} share {len(ids[a] & ids[b])} ids")
    for split, expected in EXPECTED.items():
        if len(rows[split]) != expected:
            raise ValueError(f"{split}: {len(rows[split])} rows, expected {expected}")

    args.out.mkdir(parents=True, exist_ok=True)
    for split, split_rows in rows.items():
        path = args.out / f"{split}.parquet"
        pd.DataFrame(split_rows).to_parquet(path, index=False)
        print(f"{split}: {len(split_rows)} rows -> {path}")

    if args.tokenizer:
        from transformers import AutoTokenizer

        tok = AutoTokenizer.from_pretrained(args.tokenizer)

        def n_tokens(messages: list[dict]) -> int:
            encoded = tok.apply_chat_template(messages, add_generation_prompt=True, tokenize=True)
            return len(encoded["input_ids"] if hasattr(encoded, "keys") else encoded)

        for split, split_rows in rows.items():
            lengths = sorted(n_tokens(r["prompt"]) for r in split_rows)
            q = lambda f: lengths[min(len(lengths) - 1, int(f * len(lengths)))]  # noqa: E731
            print(f"{split} prompt tokens: p50 {q(0.5)}  p99 {q(0.99)}  max {lengths[-1]}")


if __name__ == "__main__":
    main()
