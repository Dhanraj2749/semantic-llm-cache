"""Pluggable LLM backend.

MockLLM simulates latency and cost so the whole service runs with no API
keys. Set LLM_API_KEY (and optionally LLM_BASE_URL / LLM_MODEL) to talk to
any OpenAI-compatible endpoint instead -- get_llm_backend() picks
automatically.
"""

from __future__ import annotations

import json
import os
import random
import time
import urllib.request
from dataclasses import dataclass

# Pricing assumption for cost estimates (mock + "cost avoided" math):
# $0.002 per 1K tokens, blended input+output. Real providers differ --
# override with MOCK_PRICE_PER_1K_TOKENS_USD. Documented in README.
MOCK_PRICE_PER_1K_TOKENS_USD = float(os.getenv("MOCK_PRICE_PER_1K_TOKENS_USD", "0.002"))


def estimate_tokens(text: str) -> int:
    """Rough token estimate: ~4 chars per token (industry-standard heuristic)."""
    return max(1, len(text) // 4)


def estimate_cost_usd(prompt: str, response: str) -> float:
    tokens = estimate_tokens(prompt) + estimate_tokens(response)
    return tokens / 1000 * MOCK_PRICE_PER_1K_TOKENS_USD


@dataclass
class LLMResponse:
    text: str
    prompt_tokens: int
    completion_tokens: int
    latency_ms: float

    @property
    def cost_usd(self) -> float:
        return (self.prompt_tokens + self.completion_tokens) / 1000 * MOCK_PRICE_PER_1K_TOKENS_USD


class LLMBackend:
    def generate(self, prompt: str) -> LLMResponse:
        raise NotImplementedError


class MockLLM(LLMBackend):
    """Simulates a hosted LLM: 1-2s latency, deterministic-ish answers."""

    def __init__(
        self,
        min_latency_ms: float = 1000,
        max_latency_ms: float = 2000,
        seed: int | None = None,
    ) -> None:
        self.min_latency_ms = min_latency_ms
        self.max_latency_ms = max_latency_ms
        self._rng = random.Random(seed)

    def generate(self, prompt: str) -> LLMResponse:
        start = time.perf_counter()
        time.sleep(self._rng.uniform(self.min_latency_ms, self.max_latency_ms) / 1000)
        clipped = prompt[:120] + ("..." if len(prompt) > 120 else "")
        text = f"[mock-llm] Here's an answer to: {clipped}"
        return LLMResponse(
            text=text,
            prompt_tokens=estimate_tokens(prompt),
            completion_tokens=estimate_tokens(text),
            latency_ms=(time.perf_counter() - start) * 1000,
        )


class OpenAICompatibleLLM(LLMBackend):
    """Any OpenAI-style /chat/completions endpoint (stdlib HTTP, no extra deps)."""

    def __init__(
        self,
        api_key: str,
        base_url: str = "https://api.openai.com/v1",
        model: str = "gpt-4o-mini",
    ) -> None:
        # Never send the bearer key over plaintext http (except localhost dev).
        from urllib.parse import urlparse

        parsed = urlparse(base_url)
        if parsed.scheme != "https" and parsed.hostname not in (
            "localhost", "127.0.0.1", "::1",
        ):
            raise ValueError("LLM_BASE_URL must use https (http allowed for localhost only)")
        self.api_key = api_key
        self.base_url = base_url.rstrip("/")
        self.model = model
        self.max_tokens = int(os.getenv("LLM_MAX_TOKENS", "1024"))

    def generate(self, prompt: str) -> LLMResponse:
        payload = json.dumps(
            {"model": self.model, "max_tokens": self.max_tokens,
             "messages": [{"role": "user", "content": prompt}]}
        ).encode()
        req = urllib.request.Request(
            self.base_url + "/chat/completions",
            data=payload,
            headers={
                "Content-Type": "application/json",
                "Authorization": f"Bearer {self.api_key}",
            },
        )
        start = time.perf_counter()
        with urllib.request.urlopen(req, timeout=60) as resp:
            body = json.load(resp)
        latency_ms = (time.perf_counter() - start) * 1000
        text = body["choices"][0]["message"]["content"]
        usage = body.get("usage", {})
        return LLMResponse(
            text=text,
            prompt_tokens=usage.get("prompt_tokens", estimate_tokens(prompt)),
            completion_tokens=usage.get("completion_tokens", estimate_tokens(text)),
            latency_ms=latency_ms,
        )


def get_llm_backend() -> LLMBackend:
    api_key = os.getenv("LLM_API_KEY")
    if api_key:
        return OpenAICompatibleLLM(
            api_key,
            base_url=os.getenv("LLM_BASE_URL", "https://api.openai.com/v1"),
            model=os.getenv("LLM_MODEL", "gpt-4o-mini"),
        )
    return MockLLM()
