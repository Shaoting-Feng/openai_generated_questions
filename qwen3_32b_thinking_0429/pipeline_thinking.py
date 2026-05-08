"""
Subclass of kvpress's KVPressTextGenerationPipeline that:
  1. Sets enable_thinking=True in apply_chat_template (Qwen3 thinking models).
  2. Bumps the default max_new_tokens (kvpress default is 50, far too small once
     a model emits a multi-thousand-token <think>...</think> trace).
  3. Strips everything up to and including the last </think> token from the
     decoded answer, so downstream F1 sees only the post-think real answer.

Registers a new HF pipeline task "kv-press-thinking-text-generation" so
mk_kvpress_pipe(...) in the runner can pick it up by name.
"""

from __future__ import annotations

import re
from typing import Optional

from transformers import AutoModelForCausalLM, Cache
from transformers.pipelines import PIPELINE_REGISTRY

from kvpress.pipeline import KVPressTextGenerationPipeline
from kvpress.presses.base_press import BasePress


_THINK_RE = re.compile(r".*</think>\s*", re.DOTALL)


def strip_think(text: str) -> str:
    """Drop everything up to and including the final </think> tag.

    If no </think> appears (model didn't close its thinking block within the
    token budget), return "" — the model never reached a real answer, so F1
    should treat it as a failure. Returning the partial think trace would
    otherwise leak chain-of-thought tokens into the quality score.
    """
    if not isinstance(text, str):
        return ""
    if "</think>" not in text:
        return ""
    return _THINK_RE.sub("", text, count=1).lstrip()


class KVPressThinkingTextGenerationPipeline(KVPressTextGenerationPipeline):
    """KVPress pipeline with enable_thinking=True + post-strip of <think> blocks."""

    def _sanitize_parameters(
        self,
        question: Optional[str] = None,
        questions: Optional[list] = None,
        answer_prefix: Optional[str] = None,
        press: Optional[BasePress] = None,
        max_new_tokens: int = 4096,
        max_context_length: Optional[int] = None,
        cache: Optional[Cache] = None,
        **kwargs,
    ):
        # Same as parent, but with a thinking-friendly default for max_new_tokens.
        return super()._sanitize_parameters(
            question=question,
            questions=questions,
            answer_prefix=answer_prefix,
            press=press,
            max_new_tokens=max_new_tokens,
            max_context_length=max_context_length,
            cache=cache,
            **kwargs,
        )

    def preprocess(self, context, questions, answer_prefix, max_context_length):
        if self.tokenizer.chat_template is None:
            # No chat template -> fall back to parent behaviour.
            return super().preprocess(context, questions, answer_prefix, max_context_length)

        # Mirror parent logic, but with enable_thinking=True.
        separator = "\n" + "#" * len(context)
        rendered = self.tokenizer.apply_chat_template(
            [{"role": "user", "content": context + separator}],
            add_generation_prompt=True,
            tokenize=False,
            enable_thinking=True,
        )
        ctx_text, question_suffix = rendered.split(separator)
        questions = [q + question_suffix + answer_prefix for q in questions]

        context_ids = self.tokenizer.encode(ctx_text, return_tensors="pt", add_special_tokens=False)
        question_ids = [
            self.tokenizer.encode(q, return_tensors="pt", add_special_tokens=False) for q in questions
        ]
        if context_ids.shape[1] > max_context_length:
            context_ids = context_ids[:, :max_context_length]
        return {"context_ids": context_ids, "questions_ids": question_ids}

    def postprocess(self, model_outputs, single_question):
        # Strip the <think>...</think> block from each generated answer before
        # the runner writes it to its CSV cell.
        cleaned = [strip_think(a) for a in model_outputs]
        if single_question:
            return {"answer": cleaned[0]}
        return {"answers": cleaned}


def register():
    """Idempotently register the thinking pipeline under a unique task name."""
    PIPELINE_REGISTRY.register_pipeline(
        "kv-press-thinking-text-generation",
        pipeline_class=KVPressThinkingTextGenerationPipeline,
        pt_model=AutoModelForCausalLM,
    )


# Auto-register on import so the runner can just `import pipeline_thinking`.
register()
