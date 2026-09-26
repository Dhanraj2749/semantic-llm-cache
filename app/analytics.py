"""Rolling request analytics (in-memory).

Keeps the last N request records and derives hit rate, latency percentiles,
and estimated cost saved. In-memory is fine for a single-replica demo; with
multiple replicas, move the counters into Redis instead (INCR for counts, a
sorted set or stream for latency samples) so all replicas share one view.
"""

from __future__ import annotations

import threading
from collections import deque
from dataclasses import dataclass


@dataclass
class RequestRecord:
    hit: bool
    latency_ms: float
    cost_usd: float = 0.0          # actual LLM spend (0 on a cache hit)
    cost_avoided_usd: float = 0.0  # estimated saving on a cache hit


def _percentile(sorted_vals: list[float], pct: float) -> float:
    """Linear-interpolation percentile over an already-sorted list."""
    if not sorted_vals:
        return 0.0
    k = (len(sorted_vals) - 1) * pct / 100
    lo = int(k)
    hi = min(lo + 1, len(sorted_vals) - 1)
    frac = k - lo
    return sorted_vals[lo] * (1 - frac) + sorted_vals[hi] * frac


class Analytics:
    def __init__(self, max_records: int = 10_000) -> None:
        self._records: deque[RequestRecord] = deque(maxlen=max_records)
        self._lock = threading.Lock()

    def record(
        self,
        hit: bool,
        latency_ms: float,
        cost_usd: float = 0.0,
        cost_avoided_usd: float = 0.0,
    ) -> None:
        with self._lock:
            self._records.append(
                RequestRecord(hit, latency_ms, cost_usd, cost_avoided_usd)
            )

    def snapshot(self) -> dict:
        with self._lock:
            records = list(self._records)
        total = len(records)
        hits = sum(1 for r in records if r.hit)
        latencies = sorted(r.latency_ms for r in records)
        return {
            "total_requests": total,
            "cache_hits": hits,
            "hit_rate": (hits / total) if total else 0.0,
            "est_cost_saved_usd": round(sum(r.cost_avoided_usd for r in records), 4),
            "est_cost_spent_usd": round(sum(r.cost_usd for r in records), 4),
            "latency_p50_ms": round(_percentile(latencies, 50), 1),
            "latency_p95_ms": round(_percentile(latencies, 95), 1),
        }

    def reset(self) -> None:
        with self._lock:
            self._records.clear()
