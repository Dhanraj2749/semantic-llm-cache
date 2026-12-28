# SemanticCache — LLM Response Caching Layer

A FastAPI service that sits in front of any LLM API and serves
**semantically similar** repeat queries from cache instead of paying for
another inference call. Exact-match caches miss paraphrases
("what is python" vs "what is python?"); this one embeds each prompt with
`all-MiniLM-L6-v2` and returns the stored answer when cosine similarity
clears a configurable threshold.

Runs with **zero API keys** out of the box thanks to a mock LLM backend
that simulates realistic latency (~1–2s) and cost.

## Architecture

```
                    ┌─────────────────────────────────────────┐
                    │              FastAPI service             │
                    │                                         │
  Client ──POST────▶│  /query                                 │
  /query  {prompt}  │    │                                    │
                    │    ▼                                    │
                    │  SemanticCache.get(prompt)              │
                    │    │ embed (MiniLM, 384-dim)            │
                    │    ▼                                    │
                    │  Redis: cosine scan over                │
                    │  semcache:item:* embeddings             │
                    │    │                                    │
                    │    ├── HIT (>= threshold) ──▶ return    │
                    │    │   cached response (~ms, $0)        │
                    │    │                                    │
                    │    └── MISS ──▶ LLM backend ──▶ store ─▶│──▶ return
                    │                (mock 1-2s, or           │
                    │                 OpenAI-compatible)      │
                    │                                         │
                    │  /analytics  hit rate · p50/p95 · $ saved│
                    │  /health     redis + model status       │
                    │  DELETE /cache  clear all entries       │
                    └─────────────────────────────────────────┘
                              │ Redis 7 (persistence vol)
```

## Quickstart

```bash
docker compose up --build
```

First build pulls a CPU torch (~200MB) and the embedding model (~90MB, cached in the image layer on rebuilds).

```bash
# Miss: goes to the (mock) LLM, ~1-2s
curl -X POST localhost:8000/query -H 'Content-Type: application/json' \
  -d '{"prompt": "what is python"}'

# Hit: paraphrase served from cache in milliseconds
curl -X POST localhost:8000/query -H 'Content-Type: application/json' \
  -d '{"prompt": "what is python?"}'

# Watch the economics
curl localhost:8000/analytics
curl localhost:8000/health
curl -X DELETE localhost:8000/cache
```

Without Docker:

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
export REDIS_URL=redis://localhost:6379/0   # needs a local redis-server
uvicorn app.main:app --reload
python -m pytest tests/ -v
```

## Configuration

| Env var | Default | What it does |
|---|---|---|
| `REDIS_URL` | `redis://localhost:6379/0` | Redis connection string |
| `SIMILARITY_THRESHOLD` | `0.85` | Cosine-similarity bar for a hit. Tuned via `benchmarks/threshold_sweep.py` (67% paraphrase hit rate, 0 false positives) |
| `CACHE_TTL_SECONDS` | `3600` | Per-entry TTL |
| `EMBEDDING_MODEL` | `all-MiniLM-L6-v2` | Sentence-transformers model |
| `LLM_API_KEY` | *(unset)* | Set to use a real OpenAI-compatible endpoint instead of the mock |
| `LLM_BASE_URL` | `https://api.openai.com/v1` | Base URL for the real backend |
| `LLM_MODEL` | `gpt-4o-mini` | Model name for the real backend |
| `MOCK_PRICE_PER_1K_TOKENS_USD` | `0.002` | Blended $/1K tokens for cost estimates |

## How a request flows

1. `POST /query` → `SemanticCache.get()` embeds the prompt and scans stored
   embeddings (`app/cache.py`). Best cosine score ≥ threshold → hit.
2. Hit: response returns in milliseconds with `cached: true`,
   `similarity_score`, and the matched stored prompt recorded. `cost_avoided`
   is estimated from token counts × the mock price.
3. Miss: `LLMBackend.generate()` runs (`app/llm.py`), the pair is stored with
   TTL via `SemanticCache.put()`, and the fresh answer returns with
   `cached: false`.
4. Every request is recorded by `Analytics` (`app/analytics.py`); `GET
   /analytics` reports totals, hit rate, p50/p95 latency, and estimated
   dollars saved vs. spent.

## Benchmark results (measured, not estimated)

Run on a 2-vCPU cloud VM: real Redis (localhost), real `all-MiniLM-L6-v2`
embeddings on CPU, threshold 0.85. Reproduce with
`python benchmarks/benchmark.py`; full methodology in
`benchmarks/results.md`.

| Metric | Measured |
|---|---|
| Paraphrase hit rate | 66.7% (32/48) |
| False positives on novel prompts | 0/24 |
| Cache-hit latency p50 / p95 | 19.3 ms / 44.3 ms |
| Cache-miss latency p50 / p95 (LLM call) | 1.1 s / 1.8 s |
| Est. inference cost savings rate | 57.2% |

The threshold default (0.85) was chosen by `benchmarks/threshold_sweep.py`,
which sweeps 0.80–0.92 over the same labeled workload and picks the best hit
rate with zero false positives. MockLLM (seeded, 1–2 s latency) stands in for
a hosted LLM API — the hit/miss *contrast* is the architectural claim;
absolute miss latency moves with the real provider.

## Resume bullets → code map

| Resume bullet | Where it lives |
|---|---|
| Semantic caching proxy cutting inference cost/latency | `app/main.py` (`/query`), `app/cache.py` |
| Embedding similarity matching, tunable threshold, TTL/invalidation | `app/cache.py` (`SIMILARITY_THRESHOLD`, `CACHE_TTL_SECONDS`, cosine scan) |
| Analytics endpoint: hit rate, cost saved, latency distribution | `app/main.py` (`/analytics`), `app/analytics.py` |
| Dockerized deployment | `Dockerfile`, `docker-compose.yml` |

> The figures quoted on the resume (67% paraphrase hit rate, ~19 ms hit p50
> vs ~1.1 s miss p50, ~57% inference cost savings) are measured by
> `benchmarks/benchmark.py` in this repo — re-run it in your own
> environment before quoting them elsewhere.

## Pricing assumption

Cost math uses a blended **$0.002 per 1K tokens** (input+output) and a ~4
chars/token heuristic (`estimate_tokens`). Real providers price input/output
separately and tokenize differently — override via
`MOCK_PRICE_PER_1K_TOKENS_USD` and treat the dashboard as directional, not
a bill.

## Next steps / going deeper

- **Vector index at scale.** The Python brute-force scan is O(n) per query.
  Push it into the DB: RediSearch `VECTOR` fields (`FT.CREATE ... VECTOR HNSW`
  + `KNN` search) or pgvector (`ivfflat`/`hnsw`). Threshold logic stays
  identical; only candidate retrieval changes.
- **Eval harness.** ✅ Done — see `benchmarks/`. A labeled set of
  (prompt, paraphrase, unrelated) triples measures hit rate vs. false
  positives per threshold; 0.85 is the current data-driven default.
- **Cache warming.** Pre-populate from production query logs so day-one hit
  rate isn't zero.
- **Prompt normalization.** Lowercase/strip/whitespace-collapse before
  embedding to catch trivial duplicates without spending a model call.
- **Multi-replica analytics.** Move `Analytics` counters into Redis
  (`INCR`, sorted sets for latency) so all replicas share one view.
- **Smarter invalidation.** Version entries by model ID; a model upgrade
  should invalidate stale answers, not serve them.

## Interview talking points

1. **Why semantic, not exact-match:** paraphrases are the common case in
   real traffic; an exact cache leaves most of the savings on the table.
2. **The threshold tradeoff:** higher threshold = higher precision, lower
   hit rate (and recall). It's a business decision — a wrong cached answer
   costs trust, so you tune it with an eval set, not vibes.
3. **Where it breaks at scale:** O(n) scan per query; the answer is ANN
   indexes (RediSearch/pgvector), and the threshold logic doesn't change.

## Security / threat model

Audited 2026-12-27 (see `SECURITY_AUDIT.md`). Posture:

- **Auth:** set `API_KEY` (single tenant) or `API_KEYS="tenant:key,..."`
  (multi-tenant). Clients send `X-API-Key`; comparison is constant-time.
  With no key configured auth is **disabled** — localhost demo only.
- **Tenant isolation:** cache entries are namespaced per tenant
  (`semcache:{tenant}:...`); a lookup only scans its own tenant, so cached
  responses cannot leak across tenants or be poisoned cross-tenant.
  Within a tenant, semantic hits still return another caller's stored
  response for a similar prompt — do not cache sensitive/personal prompts,
  and tune `SIMILARITY_THRESHOLD` per use case.
- **Redis:** not published on the host in Compose; reachable only on the
  compose network. Prompts/responses are stored in plaintext with a TTL —
  treat Redis as sensitive data storage.
- **Cost controls:** per-tenant rate limit (`RATE_LIMIT_PER_MINUTE`,
  default 60) and `LLM_MAX_TOKENS` cap (default 1024). `LLM_BASE_URL`
  must be https (http only for localhost) so the bearer key is not sent
  in plaintext.
- **Health endpoint** is intentionally public: it returns only
  liveness/redis/model status, no prompt or analytics data. All other
  endpoints require auth when keys are configured.
