"""Semantic cache: LLM responses keyed by prompt embedding.

On lookup, the prompt is embedded and compared (cosine similarity) against
every stored embedding; the best match at or above SIMILARITY_THRESHOLD is
a hit. The scan is brute-force in Python, which is fine at demo scale
(hundreds of entries x 384 dims is microseconds of arithmetic).

At production scale this scan is the bottleneck. Replace it with an
approximate-nearest-neighbor index pushed into the database instead:
RediSearch VECTOR fields (FT.CREATE ... VECTOR HNSW + FT.SEARCH KNN) or
pgvector (ivfflat/hnsw). The threshold logic in `get()` stays the same;
only the candidate retrieval changes.
"""

from __future__ import annotations

import os
import time
import re
import uuid
from array import array
from dataclasses import dataclass
from math import sqrt
from typing import Callable, Optional, Sequence

# A function turning a prompt into an embedding vector. Injectable so tests
# can stub it and production can swap models without touching this class.
Embedder = Callable[[str], Sequence[float]]


def cosine_similarity(a: Sequence[float], b: Sequence[float]) -> float:
    """Cosine similarity in [-1, 1]; 0.0 when either vector is all zeros."""
    dot = sum(x * y for x, y in zip(a, b))
    norm_a = sqrt(sum(x * x for x in a))
    norm_b = sqrt(sum(x * x for x in b))
    if norm_a == 0.0 or norm_b == 0.0:
        return 0.0
    return dot / (norm_a * norm_b)


def encode_embedding(vec: Sequence[float]) -> bytes:
    """Compact float32 byte encoding for Redis storage (no numpy needed)."""
    return array("f", vec).tobytes()


def decode_embedding(raw: bytes) -> list[float]:
    arr = array("f")
    arr.frombytes(raw)
    return arr.tolist()


@dataclass
class CacheHit:
    response: str
    similarity: float
    prompt: str  # the stored prompt that matched


def _tenant_ns(tenant: str) -> str:
    """Validate a tenant id for use in Redis keys (no key injection)."""
    if not re.fullmatch(r"[A-Za-z0-9_-]{1,64}", tenant or ""):
        raise ValueError("invalid tenant id")
    return tenant


class SemanticCache:
    """Entries are namespaced per tenant: semcache:{tenant}:index / :item:{id}.

    A lookup only ever scans its own tenant's index, so one tenant's cached
    response can never be served to (or poisoned by) another tenant.
    """

    @staticmethod
    def index_key(tenant: str = "default") -> str:
        return f"semcache:{_tenant_ns(tenant)}:index"

    @staticmethod
    def item_prefix(tenant: str = "default") -> str:
        return f"semcache:{_tenant_ns(tenant)}:item:"

    def __init__(
        self,
        redis_client=None,
        embedder: Optional[Embedder] = None,
        similarity_threshold: Optional[float] = None,
        ttl_seconds: Optional[int] = None,
    ) -> None:
        self.threshold = float(
            similarity_threshold
            if similarity_threshold is not None
            else os.getenv("SIMILARITY_THRESHOLD", "0.85")
        )
        self.ttl = int(
            ttl_seconds
            if ttl_seconds is not None
            else os.getenv("CACHE_TTL_SECONDS", "3600")
        )
        self.redis = redis_client if redis_client is not None else self._connect()
        self._embedder = embedder

    @staticmethod
    def _connect():
        import redis  # lazy import: keeps module importable without the dep (tests)

        url = os.getenv("REDIS_URL", "redis://localhost:6379/0")
        return redis.from_url(url, decode_responses=False)

    def _embed(self, prompt: str) -> Sequence[float]:
        if self._embedder is None:
            # Lazy: sentence-transformers pulls in torch (~2GB); don't pay
            # for it at import time or in unit tests.
            from sentence_transformers import SentenceTransformer

            model_name = os.getenv("EMBEDDING_MODEL", "all-MiniLM-L6-v2")
            self._embedder = SentenceTransformer(model_name).encode
        return self._embedder(prompt)

    def put(self, prompt: str, response: str, tenant: str = "default") -> str:
        """Store a prompt/response pair. Returns the entry id."""
        vec = self._embed(prompt)
        uid = uuid.uuid4().hex
        key = self.item_prefix(tenant) + uid
        self.redis.hset(
            key,
            mapping={
                "prompt": prompt,
                "response": response,
                "embedding": encode_embedding(vec),
                "created_at": str(time.time()),
            },
        )
        self.redis.expire(key, self.ttl)
        self.redis.sadd(self.index_key(tenant), uid)
        return uid

    def get(self, prompt: str, tenant: str = "default") -> Optional[CacheHit]:
        """Best-match lookup. Returns None on miss or when nothing clears the threshold."""
        query_vec = self._embed(prompt)
        index_key = self.index_key(tenant)
        prefix = self.item_prefix(tenant)
        uids = self.redis.smembers(index_key)
        if not uids:
            return None

        keys = [
            prefix + (u.decode() if isinstance(u, bytes) else u)
            for u in uids
        ]
        pipe = self.redis.pipeline()
        for key in keys:
            pipe.hgetall(key)

        best: Optional[CacheHit] = None
        for key, data in zip(keys, pipe.execute()):
            if not data or not {b"embedding", b"response", b"prompt"} <= data.keys():
                # Expired or malformed entry; prune instead of crashing (F9).
                self.redis.srem(index_key, key[len(prefix):])
                continue
            try:
                vec = decode_embedding(data[b"embedding"])
            except Exception:
                self.redis.srem(index_key, key[len(prefix):])
                continue
            if len(vec) != len(query_vec):
                continue
            sim = cosine_similarity(query_vec, vec)
            if sim >= self.threshold and (best is None or sim > best.similarity):
                best = CacheHit(
                    response=data[b"response"].decode(),
                    similarity=sim,
                    prompt=data[b"prompt"].decode(),
                )
        return best

    def clear(self, tenant: str = "default") -> int:
        """Delete every entry for one tenant. Returns the number removed."""
        index_key = self.index_key(tenant)
        prefix = self.item_prefix(tenant)
        uids = self.redis.smembers(index_key)
        keys = [
            prefix + (u.decode() if isinstance(u, bytes) else u)
            for u in uids
        ]
        removed = len(keys)
        if keys:
            self.redis.delete(*keys)
        self.redis.delete(index_key)
        return removed

    def size(self, tenant: str = "default") -> int:
        return self.redis.scard(self.index_key(tenant))
