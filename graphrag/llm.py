import asyncio
import os
import time
from dataclasses import dataclass

from openai import AsyncOpenAI

REQUESTS_PER_MINUTE = 20
CONCURRENT_REQUESTS = 2
MAX_RETRIES = 6


@dataclass(frozen=True)
class Completion:
    text: str
    prompt_tokens: int
    completion_tokens: int

    @property
    def tokens(self) -> int:
        return self.prompt_tokens + self.completion_tokens


class Gateway:
    def __init__(
        self,
        client: AsyncOpenAI,
        model: str,
        requests_per_minute: int = REQUESTS_PER_MINUTE,
        concurrency: int = CONCURRENT_REQUESTS,
    ) -> None:
        self._client = client
        self._model = model
        self._interval = 60 / requests_per_minute
        self._slots = asyncio.Semaphore(concurrency)
        self._pace = asyncio.Lock()
        self._next_start = 0.0

    @classmethod
    def from_env(cls) -> "Gateway":
        client = AsyncOpenAI(
            base_url=os.environ["LLM_BASE_URL"],
            api_key=os.environ["LLM_API_KEY"],
            max_retries=MAX_RETRIES,
        )
        return cls(client, os.environ["LLM_MODEL"])

    async def complete(self, system: str, user: str) -> Completion:
        async with self._slots:
            await self._wait_for_turn()
            response = await self._client.chat.completions.create(
                model=self._model,
                messages=[{"role": "system", "content": system}, {"role": "user", "content": user}],
                temperature=0,
            )
        return Completion(
            text=response.choices[0].message.content or "",
            prompt_tokens=response.usage.prompt_tokens,
            completion_tokens=response.usage.completion_tokens,
        )

    async def _wait_for_turn(self) -> None:
        async with self._pace:
            await asyncio.sleep(max(self._next_start - time.monotonic(), 0))
            self._next_start = time.monotonic() + self._interval
