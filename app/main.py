"""FastAPI service: semantic LLM response cache.

Flow per POST /query:
  1. Embed the prompt, cosine-search Redis for a near-duplicate.
  2. Hit  -> return the stored response (microseconds, $0).
  3. Miss -> call the LLM backend, store prompt/response, return it.
"""

from __future__ import annotations

import hmac
import os
import time
from collections import defaultdict, deque
from contextlib import asynccontextmanager
from typing import Optional
from urllib.parse import urlparse

from fastapi import Depends, FastAPI, Header, HTTPException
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


def _api_keys() -> dict[str, str]:
    """Map API key -> tenant. API_KEYS="tenant:key,..." or API_KEY (tenant=default).

    Empty when unset: auth is then disabled for localhost demo use only --
    set API_KEY/API_KEYS before exposing the service anywhere.
    """
    raw = os.getenv("API_KEYS", "")
    keys: dict[str, str] = {}
    for pair in raw.split(","):
        if ":" in pair:
            tenant, key = pair.split(":", 1)
            if tenant.strip() and key.strip():
                keys[key.strip()] = tenant.strip()
    single = os.getenv("API_KEY", "")
    if single:
        keys.setdefault(single, "default")
    return keys


def require_tenant(x_api_key: Optional[str] = Header(default=None)) -> str:
    """Authenticate via X-API-Key (constant-time compare); return tenant id."""
    keys = _api_keys()
    if not keys:
        return "default"  # demo mode, documented in README threat model
    if x_api_key:
        for key, tenant in keys.items():
            if hmac.compare_digest(x_api_key, key):
                return tenant
    raise HTTPException(status_code=401, detail="invalid or missing API key")


# Per-tenant sliding-window rate limit (in-memory; single-instance scope).
_RATE_LIMIT = int(os.getenv("RATE_LIMIT_PER_MINUTE", "60"))
_hits: dict[str, deque] = defaultdict(deque)


def check_rate_limit(tenant: str) -> None:
    now = time.monotonic()
    window = _hits[tenant]
    while window and now - window[0] > 60:
        window.popleft()
    if len(window) >= _RATE_LIMIT:
        raise HTTPException(status_code=429, detail="rate limit exceeded")
    window.append(now)


def redact_redis_url(url: str) -> str:
    """host:port/db only -- never log credentials embedded in REDIS_URL."""
    parsed = urlparse(url)
    return f"{parsed.hostname or 'localhost'}:{parsed.port or 6379}{parsed.path or ''}"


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
            f"{redact_redis_url(os.getenv('REDIS_URL', 'redis://localhost:6379/0'))}"
        ) from exc
    yield


app = FastAPI(title="SemanticCache", lifespan=lifespan)


@app.post("/query", response_model=QueryResponse)
def query(req: QueryRequest, tenant: str = Depends(require_tenant)):
    assert cache is not None, "service not initialized"
    check_rate_limit(tenant)
    start = time.perf_counter()

    hit = cache.get(req.prompt, tenant=tenant)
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
    cache.put(req.prompt, generated.text, tenant=tenant)
    latency_ms = (time.perf_counter() - start) * 1000
    analytics.record(hit=False, latency_ms=latency_ms, cost_usd=generated.cost_usd)
    return QueryResponse(
        response=generated.text,
        cached=False,
        latency_ms=round(latency_ms, 1),
    )


@app.get("/analytics")
def get_analytics(tenant: str = Depends(require_tenant)):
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
def clear_cache(tenant: str = Depends(require_tenant)):
    assert cache is not None, "service not initialized"
    return {"cleared_entries": cache.clear(tenant=tenant)}
