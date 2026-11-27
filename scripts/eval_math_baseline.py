"""Resumable, fixed-protocol baseline evaluation for the approved D batch.

Runs no policy optimization and selects no length target. Training-distribution
and held-out summaries are labelled separately. GPU execution must be serialized
with training by the experiment runner.
"""
from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor
import json
import math
import multiprocessing
from pathlib import Path
import time


def atomic_json(path, value):
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n")
    tmp.replace(path)


def summarize(records):
    if not records:
        raise ValueError("cannot summarize empty observations")
    lengths = sorted(r["length"] for r in records)
    q = lambda fraction: lengths[min(len(lengths)-1, math.ceil(fraction*len(lengths))-1)]
    return dict(samples=len(records), accuracy=sum(r["correct"] for r in records)/len(records),
        length_mean=sum(lengths)/len(lengths), length_p50=q(.5), length_p90=q(.9), length_p99=q(.99),
        generated_tokens=sum(lengths), truncation_rate=sum(r["finish_reason"]=="length" for r in records)/len(records),
        repetition_cost=sum(r["repetition_cost"] for r in records)/len(records))


def load_completed(parts_dir, n):
    """Only complete atomic parts count; reject duplicate or incomplete prompts."""
    records, seen = [], set()
    for path in sorted(parts_dir.glob("part-*.json")):
        part = json.loads(path.read_text())
        counts = {}
        for record in part["records"]:
            key = (record["row"], record["sample"])
            if key in seen or not 0 <= record["sample"] < n:
                raise ValueError(f"duplicate/invalid observation in {path}: {key}")
            seen.add(key)
            counts[record["row"]] = counts.get(record["row"], 0)+1
            records.append(record)
        if any(count != n for count in counts.values()):
            raise ValueError(f"partial prompt in {path}")
    return records, {row for row, sample in seen}


def score_one(item):
    from length_control.judge import judge
    from length_control.style import style_metrics
    record, ground_truth, prompt = item
    choice_rule = record.pop("_choice_rule", None)
    result = judge(record["text"], ground_truth)
    record.update(correct=float(result["omi_correct"] or result["mathv_correct"]), **result,
                  repetition_cost=1-style_metrics(record["text"], prompt)["no_repetition"])
    if choice_rule:
        from length_control.mcq import letter_score
        record.update(letter_score(record["text"], ground_truth))
    return record


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", required=True)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--role", choices=("training_distribution", "held_out"), required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--n", type=int, default=8)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--max-prompt-tokens", type=int, default=1024)
    parser.add_argument("--max-tokens", type=int, default=32768)
    parser.add_argument("--chunk-prompts", type=int, default=16)
    parser.add_argument("--judge-workers", type=int, default=4)
    parser.add_argument("--gpu-memory-utilization", type=float, default=.5)
    parser.add_argument("--choice-scoring", choices=("gpqa-explicit-letter-v1",))
    parser.add_argument("--phase-file", type=Path)
    parser.add_argument("--phase-prefix", default="evaluation")
    args = parser.parse_args()
    if min(args.n, args.chunk_prompts, args.judge_workers, args.max_tokens, args.max_prompt_tokens) < 1:
        parser.error("counts and token limits must be positive")
    from transformers import AutoTokenizer, GenerationConfig
    import pandas as pd

    tokenizer = AutoTokenizer.from_pretrained(args.model)
    frame = pd.read_parquet(args.data)
    prompts, filtered = {}, []
    for index, row in enumerate(frame.itertuples(index=False)):
        messages = [dict(message) for message in row.prompt]
        encoded = tokenizer.apply_chat_template(messages, tokenize=True, add_generation_prompt=True)
        ids = list(encoded["input_ids"] if hasattr(encoded, "keys") else encoded)
        if len(ids) > args.max_prompt_tokens:
            filtered.append(index)
        else:
            prompts[index] = dict(ids=ids, text="\n".join(m["content"] for m in messages),
                gold=str(row.reward_model["ground_truth"]), source=str(row.data_source),
                question_id=str(row.question_id))
    if args.choice_scoring and any(p["gold"] not in ("A", "B", "C", "D") for p in prompts.values()):
        raise ValueError("letter scoring requires an A-D choice dataset")
    if not prompts:
        raise ValueError("no eligible prompts")
    config = dict(model=str(Path(args.model).resolve()), data=str(args.data.resolve()), role=args.role,
        input_prompts=len(frame), eligible_prompts=len(prompts), filtered_overlong_rows=filtered,
        data_size=args.data.stat().st_size, data_mtime_ns=args.data.stat().st_mtime_ns,
        n=args.n, seed=args.seed, seed_rule="base seed + original row index", max_tokens=args.max_tokens,
        max_prompt_tokens=args.max_prompt_tokens, temperature=1.0 if args.role=="training_distribution" else .6,
        top_p=1.0 if args.role=="training_distribution" else .95, top_k=-1,
        scoring="existing LEASH OMI OR math-verify judge", chunk_prompts=args.chunk_prompts)
    if args.choice_scoring:
        config["choice_scoring"] = args.choice_scoring
    args.out.mkdir(parents=True, exist_ok=True)
    protocol = args.out/"protocol.json"
    if protocol.exists():
        if json.loads(protocol.read_text()) != config:
            raise ValueError("existing baseline protocol differs; do not mix or overwrite results")
    else:
        atomic_json(protocol, config)
    parts = args.out/"parts"
    parts.mkdir(exist_ok=True)
    records, completed = load_completed(parts, args.n)
    if not completed <= prompts.keys():
        raise ValueError("saved observations contain rows outside the eligible input set")
    pending = [i for i in prompts if i not in completed]
    if pending:
        from vllm import LLM, SamplingParams
        from vllm.inputs import TokensPrompt
        eos_ids = {tokenizer.eos_token_id}
        generation = GenerationConfig.from_pretrained(args.model).eos_token_id
        eos_ids.update(generation if isinstance(generation, list) else [generation])
        eos_ids.discard(None)
        llm = LLM(model=args.model, dtype="bfloat16", seed=args.seed,
            max_model_len=args.max_prompt_tokens+args.max_tokens,
            gpu_memory_utilization=args.gpu_memory_utilization, max_num_seqs=128,
            max_num_batched_tokens=args.max_prompt_tokens+args.max_tokens)
        with ProcessPoolExecutor(max_workers=args.judge_workers,
                mp_context=multiprocessing.get_context("spawn")) as pool:
            for start in range(0, len(pending), args.chunk_prompts):
                rows = pending[start:start+args.chunk_prompts]
                begin = time.time()
                outputs = llm.generate([TokensPrompt(prompt_token_ids=prompts[i]["ids"]) for i in rows],
                    [SamplingParams(n=args.n, seed=args.seed+i, max_tokens=args.max_tokens,
                        temperature=config["temperature"], top_p=config["top_p"], top_k=-1,
                        stop_token_ids=sorted(eos_ids)) for i in rows], use_tqdm=False)
                work = []
                for row_index, output in zip(rows, outputs, strict=True):
                    prompt = prompts[row_index]
                    if len(output.outputs) != args.n:
                        raise RuntimeError("incomplete number of sampled responses")
                    for sample, response in enumerate(output.outputs):
                        record = dict(row=row_index, sample=sample, id=prompt["question_id"],
                            source=prompt["source"], length=len(response.token_ids),
                            finish_reason=response.finish_reason, text=response.text)
                        if args.choice_scoring:
                            record["_choice_rule"] = args.choice_scoring
                        work.append((record, prompt["gold"], prompt["text"]))
                scored = list(pool.map(score_one, work))
                target = parts/f"part-{rows[0]:06d}.json"
                if target.exists():
                    raise RuntimeError("part already exists; refuse overwrite")
                atomic_json(target, dict(records=scored, elapsed_seconds=time.time()-begin))
                records.extend(scored)
                completed.update(rows)
                atomic_json(args.out/"progress.json", dict(completed_prompts=len(completed),
                    total_prompts=len(prompts), updated_at=time.time(), role=args.role))
                if args.phase_file:
                    args.phase_file.write_text(f"{args.phase_prefix} {len(completed)}/{len(prompts)} prompts\n")
    if len(completed) != len(prompts) or len(records) != len(prompts)*args.n:
        raise RuntimeError("baseline coverage is incomplete")
    summary = dict(protocol=config, complete=True, overall=summarize(records),
        by_source={source:summarize([r for r in records if r["source"]==source])
                   for source in sorted({r["source"] for r in records})},
        use_for_threshold_proposal=args.role=="training_distribution")
    if args.choice_scoring:
        from length_control.mcq import summarize_choices
        summary["choice_scoring"] = summarize_choices(records)
    atomic_json(args.out/"summary.json", summary)
    print(json.dumps({"out":str(args.out),"complete":True,"prompts":len(completed),"role":args.role}))


if __name__ == "__main__":
    main()
