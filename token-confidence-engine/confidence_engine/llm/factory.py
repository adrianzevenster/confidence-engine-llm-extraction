from confidence_engine.config import settings
from confidence_engine.llm.base import LlmClient
from confidence_engine.llm.hf_client import HuggingFaceLocalClient
from confidence_engine.llm.vllm_client import VllmOpenAiClient


def build_llm_client() -> LlmClient:
    provider = settings.llm_provider.lower()
    if provider == "vllm":
        return VllmOpenAiClient()
    if provider in {"hf", "huggingface", "transformers"}:
        return HuggingFaceLocalClient()
    raise ValueError(f"Unsupported LLM_PROVIDER={settings.llm_provider}")
