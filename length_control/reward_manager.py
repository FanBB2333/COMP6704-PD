"""verl's naive reward manager plus the response length in tokens, the user prompt, and the L1 length reward.

verl 0.9.1 turns every reward_extra_info field into per-data-source validation metrics
(mean@N, ...), so adding `response_length` here gives validation length curves per
benchmark, which LEASH's own trainer logged as val/test_length/<data_source>.

The reward function does not receive the prompt, so the user message is decoded from the
prompt tokens and passed as extra_info["prompt_text"]; length_control.reward uses it for the
style metrics that compare against the prompt (no_copy, grounded_numbers, language).
"""

import re

from verl.experimental.reward_loop.reward_manager.naive import NaiveRewardManager

USER_TURN = re.compile(r"<\|im_start\|>user\n(.*?)<\|im_end\|>", re.S)


class LengthRewardManager(NaiveRewardManager):
    def _user_prompt(self, item) -> str:
        response_width = item.batch["responses"].shape[-1]
        if "prompts" in item.batch.keys():
            prompt_ids = item.batch["prompts"]
        else:
            prompt_ids = item.batch["input_ids"][:-response_width]
        mask = item.batch["attention_mask"][: prompt_ids.shape[-1]].bool()
        text = self.tokenizer.decode(prompt_ids[mask], skip_special_tokens=False)
        turns = USER_TURN.findall(text)
        return turns[-1] if turns else text

    async def run_single(self, data) -> dict:
        item = data[-1:][0]  # the sequence NaiveRewardManager scores
        extra_info = item.non_tensor_batch.get("extra_info", None)
        if isinstance(extra_info, dict) and "prompt_text" not in extra_info:
            extra_info["prompt_text"] = self._user_prompt(item)
        result = await super().run_single(data)
        response_width = item.batch["responses"].shape[-1]
        response_length = int(item.batch["attention_mask"][-response_width:].sum().item())
        result["reward_extra_info"]["response_length"] = float(response_length)
        # L1 baselines (Aggarwal & Welleck 2025): rows of scripts/prepare_l1_data.py carry a target
        # length N and a weight alpha. LCPO-Exact: score - alpha * |N - length|. LCPO-Max (rows with
        # l1_mode "max"): 1[correct] * clip(alpha * (N - length) + delta, 0, 1), mapped from [0, 1]
        # to the [-1, 1] range of the outcome score.
        extra_info = extra_info or {}
        if "l1_target" in extra_info:
            target = float(extra_info["l1_target"])
            alpha = float(extra_info["l1_alpha"])
            score = float(result["reward_score"])
            if extra_info.get("l1_mode", "exact") == "max":
                budget = min(1.0, max(0.0, alpha * (target - response_length) + float(extra_info["l1_delta"])))
                result["reward_score"] = 2.0 * (budget if score > 0 else 0.0) - 1.0
            else:
                result["reward_score"] = score - alpha * abs(target - response_length)
            result["reward_extra_info"]["l1_target"] = target
        return result
