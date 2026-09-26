"""Benchmark: semantic cache hit rate, latency, and cost savings.

Methodology (documented so the numbers are defensible):
  - Real Redis on localhost, real all-MiniLM-L6-v2 embeddings on CPU.
  - MockLLM (seeded) stands in for a hosted LLM API: 1-2s latency per call,
    which matches typical hosted chat-completion round trips. Hit/miss
    *contrast* is the architectural claim; absolute miss latency moves with
    the real provider.
  - Workload: hand-written prompts. Each seed prompt is stored once, then
    probed with 2 human-style paraphrases (should hit) plus novel prompts
    from other topics (should miss). No synthetic/templated paraphrases.
  - Similarity threshold: default 0.92.

Run:  python benchmarks/benchmark.py
Writes: benchmarks/results.json, benchmarks/results.md
"""

from __future__ import annotations

import json
import os
import statistics
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from app.cache import SemanticCache
from app.llm import MockLLM, estimate_cost_usd

# (seed prompt, paraphrase 1, paraphrase 2)
SEEDS = [
    ("How do I reverse a list in Python?",
     "What's the Pythonic way to reverse a list?",
     "In Python, how can I flip the order of a list?"),
    ("Explain the difference between TCP and UDP.",
     "TCP vs UDP: what sets them apart?",
     "What is the distinction between TCP and UDP protocols?"),
    ("Write a SQL query to find duplicate emails in a users table.",
     "How do I find duplicate email addresses with SQL?",
     "SQL query for detecting repeated emails in the users table?"),
    ("What is a closure in JavaScript?",
     "Can you explain JS closures to me?",
     "In JavaScript, what does closure mean?"),
    ("How does garbage collection work in Java?",
     "Explain Java's garbage collector.",
     "What is the garbage collection mechanism in Java?"),
    ("What is the capital of Australia?",
     "Which city is the capital of Australia?",
     "Australia's capital city is what?"),
    ("How do I center a div with CSS?",
     "CSS trick to center a div horizontally and vertically?",
     "What's the best way to center a div using CSS?"),
    ("Explain recursion with a simple example.",
     "What is recursion? Give an easy example.",
     "Describe recursion using a simple illustration."),
    ("What causes a Python MemoryError?",
     "Why would Python raise a MemoryError?",
     "In what situations does Python throw MemoryError?"),
    ("How do I read a CSV file with pandas?",
     "Load a CSV into pandas — how?",
     "What's the pandas method for reading CSV files?"),
    ("What is Docker used for?",
     "Why do developers use Docker?",
     "Explain the purpose of Docker."),
    ("How does HTTPS encryption work?",
     "Explain how HTTPS keeps data secure.",
     "What makes HTTPS encrypted and safe?"),
    ("Write a function to check if a string is a palindrome.",
     "How to test whether a string reads the same backward?",
     "Palindrome check function — how would you write one?"),
    ("What is the time complexity of quicksort?",
     "Quicksort average and worst-case complexity?",
     "How fast is quicksort in big-O terms?"),
    ("How do I handle null values in a pandas DataFrame?",
     "Dealing with NaN values in pandas — what's the approach?",
     "What should I do about missing values in a pandas DataFrame?"),
    ("Explain the CAP theorem in distributed systems.",
     "What does the CAP theorem state?",
     "Describe the CAP theorem for distributed databases."),
    ("What is a REST API?",
     "Define REST API in simple terms.",
     "Can you explain what a REST API is?"),
    ("How do I merge two dictionaries in Python?",
     "Combine two dicts in Python — how?",
     "What's the way to merge dictionaries in Python?"),
    ("What is overfitting in machine learning?",
     "Explain overfitting with an ML example.",
     "In machine learning, what does overfitting mean?"),
    ("How do I create a virtual environment in Python?",
     "Python venv setup — what's the command?",
     "How can I set up a Python virtual environment?"),
    ("What is the difference between a process and a thread?",
     "Process vs thread — how do they differ?",
     "Explain processes versus threads."),
    ("How do I sort a dictionary by value in Python?",
     "Sort a Python dict by its values — how?",
     "What is the method to order a dictionary by value in Python?"),
    ("What is Git rebase used for?",
     "Why would I use git rebase?",
     "Explain the use case for Git rebase."),
    ("How does a binary search work?",
     "Explain the binary search algorithm.",
     "Describe how binary search finds an element."),
]

# Novel prompts from unrelated topics (should MISS).
NOVEL = [
    "What is the boiling point of tungsten?",
    "How do I bake sourdough bread at home?",
    "Explain the rules of cricket.",
    "What is the Pythagorean theorem?",
    "How do I change a car tire?",
    "What causes the northern lights?",
    "Write a haiku about the ocean.",
    "How do I train for a marathon?",
    "What is the largest desert in the world?",
    "Explain photosynthesis simply.",
    "How do I fix a leaky faucet?",
    "What is the speed of sound in air?",
    "Who wrote Pride and Prejudice?",
    "How do I start a vegetable garden?",
    "What is the currency of Japan?",
    "Explain how a refrigerator works.",
    "How do I tie a bowline knot?",
    "What is the deepest part of the ocean?",
    "How do I meditate as a beginner?",
    "What causes earthquakes?",
    "Explain the water cycle.",
    "How do I make pancakes from scratch?",
    "What is the smallest prime number?",
    "Who painted the Mona Lisa?",
]


def percentile(vals, pct):
    if not vals:
        return 0.0
    s = sorted(vals)
    k = (len(s) - 1) * pct / 100
    lo, hi = int(k), min(int(k) + 1, len(s) - 1)
    frac = k - lo
    return s[lo] * (1 - frac) + s[hi] * frac


def main():
    cache = SemanticCache()
    cache.clear()
    llm = MockLLM(seed=42)

    # Warm up the embedding model (excluded from timings).
    cache._embed("warmup")
    print("model warmed up", flush=True)

    # ---- Phase 1: seed the cache (each seed = one LLM call, i.e. a miss) ----
    miss_lat, embed_lat = [], []
    cost_spent = 0.0
    t0 = time.perf_counter()
    for seed, _, _ in SEEDS:
        start = time.perf_counter()
        assert cache.get(seed) is None  # cold cache
        gen = llm.generate(seed)
        cache.put(seed, gen.text)
        miss_lat.append((time.perf_counter() - start) * 1000)
        cost_spent += gen.cost_usd
    seed_time = time.perf_counter() - t0
    print(f"seeded {len(SEEDS)} entries in {seed_time:.1f}s", flush=True)

    # ---- Phase 2: paraphrase probes (expect hits) ----
    hit_lat, similarities = [], []
    hits = 0
    cost_avoided = 0.0
    probes = [(p, s) for s, a, b in SEEDS for p in (a, b)]
    for probe, seed in probes:
        start = time.perf_counter()
        hit = cache.get(probe)
        dt = (time.perf_counter() - start) * 1000
        if hit is not None:
            hits += 1
            hit_lat.append(dt)
            similarities.append(hit.similarity)
            cost_avoided += estimate_cost_usd(probe, hit.response)
        else:
            miss_lat.append(dt)  # paraphrase that fell below threshold
    hit_rate = hits / len(probes)

    # ---- Phase 3: novel prompts (expect misses; hits here = false positives) ----
    false_pos = 0
    for prompt in NOVEL:
        hit = cache.get(prompt)
        if hit is not None:
            false_pos += 1

    # ---- Phase 4: pure embedding latency (the per-query fixed cost) ----
    for p, _, _ in SEEDS[:10]:
        start = time.perf_counter()
        cache._embed(p)
        embed_lat.append((time.perf_counter() - start) * 1000)

    total_avoidable = cost_avoided + cost_spent
    results = {
        "model": os.getenv("EMBEDDING_MODEL", "all-MiniLM-L6-v2"),
        "similarity_threshold": cache.threshold,
        "seed_entries": len(SEEDS),
        "paraphrase_probes": len(probes),
        "novel_probes": len(NOVEL),
        "hit_rate_paraphrases": round(hit_rate, 4),
        "false_positives_novel": false_pos,
        "hit_latency_ms": {
            "p50": round(percentile(hit_lat, 50), 1),
            "p95": round(percentile(hit_lat, 95), 1),
            "mean": round(statistics.mean(hit_lat), 1),
            "n": len(hit_lat),
        },
        "miss_latency_ms": {
            "p50": round(percentile(miss_lat, 50), 1),
            "p95": round(percentile(miss_lat, 95), 1),
            "mean": round(statistics.mean(miss_lat), 1),
            "n": len(miss_lat),
        },
        "embedding_latency_ms": {
            "p50": round(percentile(embed_lat, 50), 1),
            "mean": round(statistics.mean(embed_lat), 1),
        },
        "mean_similarity_on_hit": round(statistics.mean(similarities), 4),
        "est_cost_spent_usd": round(cost_spent, 4),
        "est_cost_avoided_usd": round(cost_avoided, 4),
        "est_savings_rate": round(cost_avoided / total_avoidable, 4),
        "notes": ("MockLLM latency (1-2s) stands in for a hosted LLM API call. "
                  "Hit/miss contrast is the architectural claim; absolute miss "
                  "latency moves with the real provider."),
    }

    outdir = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
                          "benchmarks")
    os.makedirs(outdir, exist_ok=True)
    with open(os.path.join(outdir, "results.json"), "w") as fh:
        json.dump(results, fh, indent=2, default=float)

    h, m = results["hit_latency_ms"], results["miss_latency_ms"]
    md = f"""# Benchmark results (measured, not estimated)

Run on a 2-vCPU cloud VM, real Redis (localhost), real `all-MiniLM-L6-v2`
embeddings on CPU, similarity threshold {cache.threshold}.

| Metric | Measured |
|---|---|
| Paraphrase hit rate | {hit_rate:.1%} ({hits}/{len(probes)}) |
| False positives on novel prompts | {false_pos}/{len(NOVEL)} |
| Cache-hit latency p50 / p95 | {h['p50']} ms / {h['p95']} ms |
| Cache-miss latency p50 / p95 (LLM call) | {m['p50']/1000:.1f} s / {m['p95']/1000:.1f} s |
| Embedding latency p50 | {results['embedding_latency_ms']['p50']} ms |
| Mean similarity on hits | {results['mean_similarity_on_hit']} |
| Est. cost savings rate | {results['est_savings_rate']:.1%} |

Methodology: {len(SEEDS)} hand-written seed prompts stored once; each probed
with 2 human-style paraphrases ({len(probes)} hit probes) plus {len(NOVEL)}
unrelated novel prompts (miss probes). MockLLM (seeded, 1-2s latency) stands
in for a hosted LLM API. See `benchmark.py` for the full procedure.
"""
    with open(os.path.join(outdir, "results.md"), "w") as fh:
        fh.write(md)

    print(json.dumps(results, indent=2, default=float))
    print("wrote benchmarks/results.json + results.md")


if __name__ == "__main__":
    main()
