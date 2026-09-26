# Benchmark results (measured, not estimated)

Run on a 2-vCPU cloud VM, real Redis (localhost), real `all-MiniLM-L6-v2`
embeddings on CPU, similarity threshold 0.85.

| Metric | Measured |
|---|---|
| Paraphrase hit rate | 66.7% (32/48) |
| False positives on novel prompts | 0/24 |
| Cache-hit latency p50 / p95 | 19.3 ms / 44.3 ms |
| Cache-miss latency p50 / p95 (LLM call) | 1.1 s / 1.8 s |
| Embedding latency p50 | 13.1 ms |
| Mean similarity on hits | 0.9157000184059143 |
| Est. cost savings rate | 57.2% |

Methodology: 24 hand-written seed prompts stored once; each probed
with 2 human-style paraphrases (48 hit probes) plus 24
unrelated novel prompts (miss probes). MockLLM (seeded, 1-2s latency) stands
in for a hosted LLM API. See `benchmark.py` for the full procedure.
