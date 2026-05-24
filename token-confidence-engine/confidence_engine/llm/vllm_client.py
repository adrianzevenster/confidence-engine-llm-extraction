from __future__ import annotations

import httpx

from confidence_engine.config import settings
from confidence_engine.domain.models import ExtractionRequest, LlmGeneration, TokenCandidate, TokenScore
from confidence_engine.llm.base import LlmClient
from confidence_engine.scoring.token_metrics import entropy_from_candidates, margin_from_candidates


class VllmOpenAiClient(LlmClient):
    def __init__(self, base_url: str | None = None, api_key: str | None = None, model: str | None = None):
        self.base_url = (base_url or settings.vllm_base_url).rstrip("/")
        self.api_key = api_key or settings.vllm_api_key
        self.model = model or settings.vllm_model

    async def generate(self, request: ExtractionRequest) -> LlmGeneration:
        payload = {
            "model": self.model,
            "messages": [{"role": "user", "content": request.prompt}],
            "temperature": request.temperature,
            "max_tokens": request.max_tokens,
            "logprobs": True,
            "top_logprobs": request.top_logprobs,
            "extra_body": {
                "guided_json": request.schema_,
            },
        }

        async with httpx.AsyncClient(timeout=120.0) as client:
            response = await client.post(
                f"{self.base_url}/chat/completions",
                headers={"Authorization": f"Bearer {self.api_key}"},
                json=payload,
            )
            response.raise_for_status()
            data = response.json()

        choice = data["choices"][0]
        text = choice["message"]["content"]
        token_scores = self._parse_openai_chat_logprobs(choice.get("logprobs") or {}, text)
        return LlmGeneration(model=self.model, text=text, token_scores=token_scores, raw=data)

    def _parse_openai_chat_logprobs(self, logprobs: dict, text: str) -> list[TokenScore]:
        content = logprobs.get("content") or []
        scores: list[TokenScore] = []
        cursor = 0

        for i, item in enumerate(content):
            token = item.get("token", "")
            lp = float(item.get("logprob", 0.0))
            top = []
            for cand in item.get("top_logprobs") or []:
                cand_lp = float(cand.get("logprob", -999.0))
                top.append(
                    TokenCandidate(
                        token=cand.get("token", ""),
                        logprob=cand_lp,
                        probability=float(0.0 if cand_lp < -80 else __import__("math").exp(cand_lp)),
                    )
                )

            char_start = cursor
            cursor += len(token)
            score = TokenScore(
                index=i,
                token=token,
                logprob=lp,
                probability=float(0.0 if lp < -80 else __import__("math").exp(lp)),
                entropy=entropy_from_candidates(top),
                margin=margin_from_candidates(top),
                surprise=-lp,
                char_start=char_start,
                char_end=cursor,
                top_candidates=top,
            )
            scores.append(score)

        return scores
