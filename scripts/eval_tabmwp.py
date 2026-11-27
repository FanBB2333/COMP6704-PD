"""Sample a model on a TabMWP split with vLLM and measure accuracy, length and style.

    python scripts/eval_tabmwp.py --model <dir> --data data/tabmwp/val.parquet --out <dir>/val-t1.0 \
        --n 4 --temperature 1.0 --top-p 1.0 --max-tokens 2048 [--eos-bias 0.0]

Prompts go through the model's own chat template, as in verl's rollout, and generation stops
at the model's end-of-sequence tokens only. --eos-bias adds a constant to the logits of those
tokens (the decoding-time length control experiment). --instruction appends a sentence to the
user message. --force is budget forcing without a thinking block: a response that reaches its
answer line ("So the answer is ...") while shorter than --force-below tokens (every answered
response by default) is cut before that line, the --force-cue sentence is appended, and
generation continues once from there with the same sampling parameters; the final answer is
read from the continuation, and the length counts the kept prefix, the cue and the
continuation, within --max-tokens. Writes <out>.jsonl (one line per sample) and
<out>.summary.json (accuracy, length quantiles, truncation rate, style metrics, and the same per
question type).
"""

from __future__ import annotations

import argparse
import json
import statistics
import sys
import time
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from length_control import style, tabmwp  # noqa: E402

QUANTILES = (0.1, 0.25, 0.5, 0.75, 0.9, 0.95, 0.99)
LONG_TAIL = 512  # P(L > LONG_TAIL) is the tail guard of the lengthening problem
ANSWER_LINE = "So the answer is"
DEFAULT_CUE = "Let me check each step again.\n"


def summarize(records: list[dict]) -> dict:
    lengths = sorted(r["length"] for r in records)
    quantile = lambda f: lengths[min(len(lengths) - 1, int(f * len(lengths)))]  # noqa: E731
    out = {
        "samples": len(records),
        "accuracy": statistics.fmean(r["correct"] for r in records),
        "length_mean": statistics.fmean(lengths),
        "length_std": statistics.pstdev(lengths),
        **{f"length_p{round(f * 100)}": quantile(f) for f in QUANTILES},
        "length_max": lengths[-1],
        f"length_gt{LONG_TAIL}": statistics.fmean(r["length"] > LONG_TAIL for r in records),
        "truncated_rate": statistics.fmean(r["finish_reason"] == "length" for r in records),
        "forced_rate": statistics.fmean(bool(r.get("forced")) for r in records),
    }
    for key in style.METRICS:
        out[key] = statistics.fmean(r[key] for r in records)
    return out


class Evaluator:
    """One vLLM engine over one TabMWP split; sample() can be called repeatedly."""

    def __init__(self, model: str, data: str, seed: int = 0, max_model_len: int = 4096, gpu_memory_utilization: float = 0.85,
                 instruction: str = "", kv_cache_memory_bytes: int | None = None):
        from transformers import GenerationConfig
        from vllm import LLM
        from vllm.inputs import TokensPrompt

        self.model, self.data_path, self.seed, self.instruction = model, data, seed, instruction
        self.data = pd.read_parquet(data)
        self.execution = {"gpu_memory_utilization": gpu_memory_utilization, "kv_cache_memory_bytes": kv_cache_memory_bytes}
        cache_args = {} if kv_cache_memory_bytes is None else {"kv_cache_memory_bytes": kv_cache_memory_bytes}
        self.llm = LLM(
            model=model,
            dtype="bfloat16",
            seed=seed,
            max_model_len=max_model_len,
            gpu_memory_utilization=gpu_memory_utilization,
            limit_mm_per_prompt={"image": 0, "video": 0},
            **cache_args,
        )
        tokenizer = self.tokenizer = self.llm.get_tokenizer()
        # The tokens vLLM stops at: the tokenizer's EOS plus generation_config's eos_token_id.
        eos_ids = {tokenizer.eos_token_id}
        try:
            generation_eos = GenerationConfig.from_pretrained(model).eos_token_id
            eos_ids |= set(generation_eos if isinstance(generation_eos, list) else [generation_eos])
        except OSError:
            pass
        self.eos_ids = sorted(i for i in eos_ids if i is not None)
        self.prompts = []
        for messages in self.data["prompt"]:
            messages = [dict(m) for m in messages]
            if instruction:
                messages[-1]["content"] = f"{messages[-1]['content']}\n\n{instruction}"
            encoded = tokenizer.apply_chat_template(messages, add_generation_prompt=True, tokenize=True)
            ids = encoded["input_ids"] if hasattr(encoded, "keys") else encoded
            self.prompts.append(TokensPrompt(prompt_token_ids=list(ids)))

    def _force(self, prompt_ids: list[int], drafts: list[dict], params_kw: dict, max_tokens: int,
               cue: str, below: int | None) -> None:
        """Budget forcing: continue every eligible draft once after cutting its answer line."""
        from vllm import SamplingParams
        from vllm.inputs import TokensPrompt

        jobs = []
        for d in drafts:
            cut = d["text"].rfind(ANSWER_LINE)
            if d["finish_reason"] != "stop" or cut < 0 or (below is not None and d["length"] >= below):
                continue
            prefix = d["text"][:cut] + cue
            prefix_ids = self.tokenizer.encode(prefix, add_special_tokens=False)
            if len(prefix_ids) >= max_tokens:
                continue
            jobs.append((d, prefix, prefix_ids))
        if not jobs:
            return
        prompts = [TokensPrompt(prompt_token_ids=prompt_ids[d["row"]] + ids) for d, _, ids in jobs]
        params = [SamplingParams(n=1, max_tokens=max_tokens - len(ids), **params_kw) for _, _, ids in jobs]
        outputs = self.llm.generate(prompts, params, use_tqdm=False)
        for (d, prefix, ids), output in zip(jobs, outputs):
            cont = output.outputs[0]
            d.update(forced=True, pre_force_length=d["length"], text=prefix + cont.text,
                     length=len(ids) + len(cont.token_ids), finish_reason=cont.finish_reason)

    def sample(self, n: int, temperature: float, top_p: float, max_tokens: int, eos_bias: float = 0.0,
               force: bool = False, force_cue: str = DEFAULT_CUE, force_below: int | None = None) -> tuple[list[dict], dict]:
        from vllm import SamplingParams

        params_kw = dict(
            temperature=temperature,
            top_p=top_p,
            top_k=-1,
            seed=self.seed,
            logit_bias={i: eos_bias for i in self.eos_ids} if eos_bias else None,
        )
        params = SamplingParams(n=n, max_tokens=max_tokens, **params_kw)
        start = time.time()
        outputs = self.llm.generate(self.prompts, params, use_tqdm=False)
        drafts = [
            {"row": i, "sample": k, "text": s.text, "length": len(s.token_ids), "finish_reason": s.finish_reason,
             "forced": False, "pre_force_length": len(s.token_ids)}
            for i, output in enumerate(outputs) for k, s in enumerate(output.outputs)
        ]
        if force:
            prompt_ids = [list(p["prompt_token_ids"]) for p in self.prompts]
            self._force(prompt_ids, drafts, params_kw, max_tokens, force_cue, force_below)
        seconds = time.time() - start

        records = []
        rows = list(self.data.itertuples(index=False))
        for d in drafts:
            row = rows[d["row"]]
            prompt_text = row.prompt[0]["content"]
            records.append({
                "id": row.extra_info["id"],
                "sample": d["sample"],
                "ques_type": row.extra_info["ques_type"],
                "length": d["length"],
                "finish_reason": d["finish_reason"],
                "correct": float(tabmwp.is_correct(d["text"], row.reward_model["ground_truth"])),
                "answer": tabmwp.final_answer(d["text"]),
                "forced": d["forced"],
                "pre_force_length": d["pre_force_length"],
                **style.style_metrics(d["text"], prompt_text),
                "text": d["text"],
            })
        summary = {
            "model": self.model,
            "data": self.data_path,
            "prompts": len(self.data),
            "sampling": {"n": n, "temperature": temperature, "top_p": top_p, "max_tokens": max_tokens,
                         "eos_bias": eos_bias, "seed": self.seed, "instruction": self.instruction,
                         "force": force, "force_cue": force_cue if force else None, "force_below": force_below},
            "eos_token_ids": self.eos_ids,
            "execution": self.execution,
            "generation_seconds": round(seconds, 1),
            "overall": summarize(records),
            "by_ques_type": {
                q: summarize([r for r in records if r["ques_type"] == q]) for q in sorted({r["ques_type"] for r in records})
            },
        }
        return records, summary


def write(out: str | Path, records: list[dict], summary: dict) -> None:
    out = Path(out)
    out.parent.mkdir(parents=True, exist_ok=True)
    with open(f"{out}.jsonl", "w") as f:
        for r in records:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    Path(f"{out}.summary.json").write_text(json.dumps(summary, indent=2) + "\n")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--model", required=True)
    parser.add_argument("--data", required=True)
    parser.add_argument("--out", required=True, help="output path prefix")
    parser.add_argument("--n", type=int, default=4)
    parser.add_argument("--temperature", type=float, default=1.0)
    parser.add_argument("--top-p", type=float, default=1.0)
    parser.add_argument("--max-tokens", type=int, default=2048)
    parser.add_argument("--eos-bias", type=float, default=0.0)
    parser.add_argument("--instruction", default="", help="sentence appended to the user message")
    parser.add_argument("--force", action="store_true", help="budget forcing (see above)")
    parser.add_argument("--force-cue", default=DEFAULT_CUE)
    parser.add_argument("--force-below", type=int, default=None, help="force only responses shorter than this")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--max-model-len", type=int, default=4096)
    parser.add_argument("--gpu-memory-utilization", type=float, default=0.85)
    parser.add_argument("--kv-cache-memory-bytes", type=int, default=None)
    args = parser.parse_args()
    if args.kv_cache_memory_bytes is not None and args.kv_cache_memory_bytes <= 0:
        parser.error("KV cache size must be positive")

    evaluator = Evaluator(args.model, args.data, args.seed, args.max_model_len, args.gpu_memory_utilization, args.instruction, args.kv_cache_memory_bytes)
    records, summary = evaluator.sample(args.n, args.temperature, args.top_p, args.max_tokens, args.eos_bias,
                                        args.force, args.force_cue, args.force_below)
    write(args.out, records, summary)
    print(json.dumps(summary["overall"], indent=2))


if __name__ == "__main__":
    main()
