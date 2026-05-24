from __future__ import annotations

import math
from functools import cached_property

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

from confidence_engine.config import settings
from confidence_engine.domain.models import ExtractionRequest, LlmGeneration, TokenCandidate, TokenScore
from confidence_engine.llm.base import LlmClient
from confidence_engine.scoring.token_metrics import entropy_from_candidates, margin_from_candidates


class HuggingFaceLocalClient(LlmClient):
    def __init__(self, model_name: str | None = None):
        self.model_name = model_name or settings.hf_model

    @cached_property
    def tokenizer(self):
        return AutoTokenizer.from_pretrained(self.model_name, trust_remote_code=True)

    @cached_property
    def model(self):
        return AutoModelForCausalLM.from_pretrained(
            self.model_name,
            device_map="auto",
            torch_dtype=torch.float16 if torch.cuda.is_available() else torch.float32,
            trust_remote_code=True,
        ).eval()

    async def generate(self, request: ExtractionRequest) -> LlmGeneration:
        messages = [{"role": "user", "content": request.prompt}]
        if hasattr(self.tokenizer, "apply_chat_template"):
            prompt_text = self.tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
        else:
            prompt_text = request.prompt

        inputs = self.tokenizer(prompt_text, return_tensors="pt").to(self.model.device)

        with torch.no_grad():
            output = self.model.generate(
                **inputs,
                max_new_tokens=request.max_tokens,
                temperature=max(request.temperature, 1e-5),
                do_sample=request.temperature > 0,
                return_dict_in_generate=True,
                output_scores=True,
                pad_token_id=self.tokenizer.eos_token_id,
            )

        prompt_len = inputs["input_ids"].shape[-1]
        generated_ids = output.sequences[0][prompt_len:]
        text = self.tokenizer.decode(generated_ids, skip_special_tokens=True)
        token_scores = self._scores_from_generation(generated_ids, output.scores, request.top_logprobs)

        # Best-effort char offsets.
        cursor = 0
        for score in token_scores:
            score.char_start = cursor
            cursor += len(score.token)
            score.char_end = cursor

        return LlmGeneration(model=self.model_name, text=text, token_scores=token_scores)

    def _scores_from_generation(self, generated_ids, step_scores, top_k: int) -> list[TokenScore]:
        scores: list[TokenScore] = []
        for idx, token_id in enumerate(generated_ids):
            logits = step_scores[idx][0]
            log_probs = torch.log_softmax(logits, dim=-1)
            selected_lp = float(log_probs[int(token_id)].item())
            top_values, top_indices = torch.topk(log_probs, k=top_k)
            candidates = [
                TokenCandidate(
                    token=self.tokenizer.decode([int(tid)]),
                    logprob=float(lp.item()),
                    probability=float(math.exp(float(lp.item()))),
                )
                for lp, tid in zip(top_values, top_indices)
            ]
            token_text = self.tokenizer.decode([int(token_id)])
            scores.append(
                TokenScore(
                    index=idx,
                    token=token_text,
                    token_id=int(token_id),
                    logprob=selected_lp,
                    probability=float(math.exp(selected_lp)),
                    entropy=entropy_from_candidates(candidates),
                    margin=margin_from_candidates(candidates),
                    surprise=-selected_lp,
                    top_candidates=candidates,
                )
            )
        return scores
