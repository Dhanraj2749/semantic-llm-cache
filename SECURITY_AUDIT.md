# Security Audit — 2026-12-27

Source-only audit of this repository, following the workflow of
Cloudflare's [security-audit-skill](https://github.com/cloudflare/security-audit-skill)
(MIT licensed): recon, vulnerability hunting, adversarial validation of
each finding against a concrete trust boundary. No code was executed
against a live deployment and no endpoints were probed.

## Findings and fixes

| # | Severity | Finding | Status |
|---|----------|---------|--------|
| F1 | High | No auth on any endpoint; unauthenticated cache wipe and LLM-key spend via /query | Fixed: `X-API-Key` auth (constant-time compare) on /query, /analytics, DELETE /cache; /health stays public (liveness only) |
| F2 | High | Shared global cache: cross-user response disclosure and semantic cache poisoning | Fixed: per-tenant cache namespacing; threat model documented in README |
| F3 | High | Redis published unauthenticated on host port 6379 | Fixed: host port removed; compose-network only |
| F4 | Medium | No rate limit / max_tokens (cost + DoS) | Fixed: per-tenant rate limit, `LLM_MAX_TOKENS` cap |
| F5 | Medium | Unbounded cache growth, O(n) scan per query | Open (documented): TTL bounds growth; ANN index is the production path |
| F6 | Medium | Plaintext prompt/response storage | Documented: TTL, treat Redis as sensitive; do not cache PII prompts |
| F7 | Low-Med | LLM_BASE_URL could send bearer key over http | Fixed: https enforced (localhost exempt) |
| F8 | Low | Startup error leaked full REDIS_URL incl. password | Fixed: host/port only |
| F9 | Low | Malformed Redis entry crashed lookups | Fixed: validate + prune |
| F10 | Low | Root container, unpinned deps, pytest in prod requirements | Fixed: non-root user, pinned versions, requirements-dev.txt |
| F11 | Info | Embedding model downloaded unpinned at first use | Open (documented) |

Checked with no finding: injection (client-API Redis access, uuid keys),
SSRF from prompt input, committed secrets, CORS (none configured),
input length validation.
