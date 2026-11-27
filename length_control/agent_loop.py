"""verl's single-turn agent loop with a tokenizer check on the Continuous Token builder.

verl 0.9.1 tokenizes every rollout through a Continuous Token builder that it picks
from the root config.json ``model_type`` alone. DeepSeek-R1-Distill-Qwen checkpoints
are ``qwen2`` models but ship DeepSeek-R1's tokenizer and chat template, which have no
``<|im_end|>``; the Qwen builder refuses them. For a Qwen-family model whose tokenizer
has DeepSeek's end-of-sentence token instead, this loop passes ``deepseek_v3``, the
model type verl maps to its DeepSeek V3/R1 builder. Other models keep verl's choice.

Registered through length_control/config/agent_loops.yaml (see length_control.main).
"""

from __future__ import annotations

import logging
from typing import Any

from verl.experimental.agent_loop.single_turn_agent_loop import SingleTurnAgentLoop

logger = logging.getLogger(__name__)

_QWEN_MODEL_TYPES = frozenset({"qwen2", "qwen3", "qwen3_moe", "qwen3_5", "qwen3_5_moe"})
_QWEN_TURN_END = "<|im_end|>"
_DEEPSEEK_EOS = "<｜end▁of▁sentence｜>"
_DEEPSEEK_MODEL_TYPE = "deepseek_v3"


def _defines_token(tokenizer: Any, token: str) -> bool:
    token_id = tokenizer.convert_tokens_to_ids(token)
    return isinstance(token_id, int) and token_id >= 0 and token_id != getattr(tokenizer, "unk_token_id", None)


def continuous_token_model_type(tokenizer: Any, hf_model_type: str | None) -> str | None:
    """The model_type to give verl's Continuous Token builder lookup for this tokenizer."""
    if (
        hf_model_type in _QWEN_MODEL_TYPES
        and not _defines_token(tokenizer, _QWEN_TURN_END)
        and _defines_token(tokenizer, _DEEPSEEK_EOS)
    ):
        return _DEEPSEEK_MODEL_TYPE
    return hf_model_type


class LengthSingleTurnAgentLoop(SingleTurnAgentLoop):
    def __init__(self, *args: Any, tokenizer: Any, hf_model_type: str | None = None, **kwargs: Any):
        builder_model_type = continuous_token_model_type(tokenizer, hf_model_type)
        if builder_model_type != hf_model_type:
            logger.info("model_type %s with a DeepSeek tokenizer: using the %s Continuous Token builder",
                        hf_model_type, builder_model_type)
        super().__init__(*args, tokenizer=tokenizer, hf_model_type=builder_model_type, **kwargs)
