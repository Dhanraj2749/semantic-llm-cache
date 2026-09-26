"""FastAPI service: semantic LLM response cache.

Flow per POST /query:
  1. Embed the prompt, cosine-search Redis for a near-duplicate.
  2. Hit  -> return the stored response (microseconds, $0).
  3. Miss -> call the LLM backend, store prompt/response, return it.
"""

from __future__ import annotations

import os
import time
from contextlib import asynccontextmanager
from typing import Optional

from fastapi import FastAPI
from pydantic import BaseModel, Field

from .analytics import Analytics
from .cache import SemanticCache
from .llm import estimate_cost_usd, get_llm_backend


class QueryRequest(BaseModel):
    prompt: str = Field(min_length=1, max_length=4000)


class QueryResponse(BaseModel):
    response: str
    cached: bool
    latency_ms: float
    similarity_score: Optional[float] = None  # None on a cache miss


class HealthResponse(BaseModel):
    status: str
    redis: str
    model: str


analytics = Analytics()
llm = get_llm_backend()  # MockLLM unless LLM_API_KEY is set
cache: Optional[SemanticCache] = None


@asynccontextmanager
async def lifespan(app: FastAPI):
    global cache
    try:
        cache = SemanticCache()
        cache.redis.ping()
    except Exception as exc:
        raise RuntimeError(
            "Could not connect to Redis at "
            f"{os.getenv('REDIS_URL', 'redis://localhost:6379/0')}: {exc}"
        )
    yield


app = FastAPI(title="SemanticCache", lifespan=lifespan)


@app.post("/query", response_model=QueryResponse)
def query(req: QueryRequest):
    assert cache is not None, "service not initialized"
    start = time.perf_counter()

    hit = cache.get(req.prompt)
    if hit is not None:
        latency_ms = (time.perf_counter() - start) * 1000
        analytics.record(
            hit=True,
            latency_ms=latency_ms,
            cost_avoided_usd=estimate_cost_usd(req.prompt, hit.response),
        )
        return QueryResponse(
            response=hit.response,
            cached=True,
            latency_ms=round(latency_ms, 1),
            similarity_score=round(hit.similarity, 4),
        )

    generated = llm.generate(req.prompt)
    cache.put(req.prompt, generated.text)
    latency_ms = (time.perf_counter() - start) * 1000
    analytics.record(hit=False, latency_ms=latency_ms, cost_usd=generated.cost_usd)
    return QueryResponse(
        response=generated.text,
        cached=False,
        latency_ms=round(latency_ms, 1),
    )


@app.get("/analytics")
def get_analytics():
    return analytics.snapshot()


@app.get("/health", response_model=HealthResponse)
def health():
    assert cache is not None, "service not initialized"
    try:
        cache.redis.ping()
        redis_status = "ok"
    except Exception:
        redis_status = "unreachable"
    return HealthResponse(
        status="ok" if redis_status == "ok" else "degraded",
        redis=redis_status,
        model=os.getenv("EMBEDDING_MODEL", "all-MiniLM-L6-v2"),
    )


@app.delete("/cache")
def clear_cache():
    assert cache is not None, "service not initialized"
    return {"cleared_entries": cache.clear()}
