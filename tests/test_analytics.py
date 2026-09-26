"""Unit tests for analytics percentiles and the mock LLM backend.

Run with:  python -m pytest tests/ -v
Stdlib only -- no network, no API keys.
"""

import os

import pytest

from app.analytics import Analytics
from app.llm import MockLLM, estimate_cost_usd, estimate_tokens, get_llm_backend


def test_hit_rate_and_counts():
    a = Analytics()
    a.record(hit=True, latency_ms=10, cost_avoided_usd=0.001)
    a.record(hit=False, latency_ms=100, cost_usd=0.002)
    a.record(hit=True, latency_ms=20, cost_avoided_usd=0.001)
    snap = a.snapshot()
    assert snap["total_requests"] == 3
    assert snap["cache_hits"] == 2
    assert snap["hit_rate"] == pytest.approx(2 / 3)
    assert snap["est_cost_saved_usd"] == pytest.approx(0.002)
    assert snap["est_cost_spent_usd"] == pytest.approx(0.002)


def test_latency_percentiles():
    a = Analytics()
    for ms in (100, 200, 300):
        a.record(hit=False, latency_ms=ms)
    snap = a.snapshot()
    assert snap["latency_p50_ms"] == pytest.approx(200.0)
    # linear interpolation: k = 2 * 0.95 = 1.9 -> 200*0.1 + 300*0.9
    assert snap["latency_p95_ms"] == pytest.approx(290.0)


def test_empty_snapshot_is_zeroed():
    snap = Analytics().snapshot()
    assert snap["total_requests"] == 0
    assert snap["hit_rate"] == 0.0
    assert snap["latency_p95_ms"] == 0.0


def test_reset_clears_records():
    a = Analytics()
    a.record(hit=True, latency_ms=5)
    a.reset()
    assert a.snapshot()["total_requests"] == 0


def test_token_estimate_heuristic():
    assert estimate_tokens("hello world") == 2  # 11 chars // 4
    assert estimate_tokens("") == 1  # never zero


def test_mock_llm_returns_timed_response():
    llm = MockLLM(min_latency_ms=0, max_latency_ms=0, seed=1)
    resp = llm.generate("what is python")
    assert "what is python" in resp.text
    assert resp.prompt_tokens > 0 and resp.completion_tokens > 0
    assert resp.cost_usd >= 0
    assert resp.latency_ms >= 0


def test_cost_estimate_uses_documented_pricing():
    # 4000 chars prompt + 4000 chars response = 2000 tokens @ $0.002/1K
    assert estimate_cost_usd("x" * 4000, "y" * 4000) == pytest.approx(0.004)


def test_backend_selection_defaults_to_mock():
    os.environ.pop("LLM_API_KEY", None)
    assert isinstance(get_llm_backend(), MockLLM)


def test_backend_selection_uses_openai_compatible_when_key_set():
    from app.llm import OpenAICompatibleLLM

    os.environ["LLM_API_KEY"] = "test-key"
    try:
        backend = get_llm_backend()
        assert isinstance(backend, OpenAICompatibleLLM)
    finally:
        del os.environ["LLM_API_KEY"]
