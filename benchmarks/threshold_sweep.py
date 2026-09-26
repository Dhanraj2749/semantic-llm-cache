"""Threshold sweep: hit rate vs false positives across similarity thresholds.

Seeds the cache once (same workload as benchmark.py), then probes with
paraphrases (want hits) and novel prompts (want misses) at each threshold.
Pick the highest threshold with ~zero false positives.
"""

from __future__ import annotations

import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from app.cache import SemanticCache
from app.llm import MockLLM
from benchmark import SEEDS, NOVEL


def main():
    cache = SemanticCache()
    cache.clear()
    llm = MockLLM(seed=42)
    for seed, _, _ in SEEDS:
        if cache.get(seed) is None:
            gen = llm.generate(seed)
            cache.put(seed, gen.text)
    print(f"seeded {len(SEEDS)} entries", flush=True)

    probes = [(p, s) for s, a, b in SEEDS for p in (a, b)]
    for t in [0.80, 0.83, 0.85, 0.88, 0.90, 0.92]:
        c = SemanticCache(similarity_threshold=t)
        hits = sum(1 for p, _ in probes if c.get(p) is not None)
        fp = sum(1 for n in NOVEL if c.get(n) is not None)
        print(f"threshold={t:.2f}: hit_rate={hits / len(probes):.1%} "
              f"({hits}/{len(probes)}), false_positives={fp}/{len(NOVEL)}",
              flush=True)


if __name__ == "__main__":
    main()
