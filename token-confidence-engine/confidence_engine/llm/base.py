from abc import ABC, abstractmethod

from confidence_engine.domain.models import ExtractionRequest, LlmGeneration


class LlmClient(ABC):
    @abstractmethod
    async def generate(self, request: ExtractionRequest) -> LlmGeneration:
        raise NotImplementedError

    async def generate_samples(self, request: ExtractionRequest, n: int) -> list[LlmGeneration]:
        samples = []
        for _ in range(n):
            samples.append(await self.generate(request))
        return samples
