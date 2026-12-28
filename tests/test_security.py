"""Security regression tests: auth, tenant isolation, redaction, rate limit."""
import os

import pytest
from fastapi import HTTPException

from app.cache import SemanticCache
from app.main import check_rate_limit, redact_redis_url, require_tenant, _hits
from tests.fakes import FakeRedis, make_embedder


def test_auth_rejects_missing_and_wrong_key(monkeypatch):
    monkeypatch.setenv("API_KEYS", "acme:secret1,globex:secret2")
    monkeypatch.delenv("API_KEY", raising=False)
    assert require_tenant("secret1") == "acme"
    assert require_tenant("secret2") == "globex"
    with pytest.raises(HTTPException):
        require_tenant(None)
    with pytest.raises(HTTPException):
        require_tenant("wrong")


def test_auth_disabled_only_when_no_keys_configured(monkeypatch):
    monkeypatch.delenv("API_KEYS", raising=False)
    monkeypatch.delenv("API_KEY", raising=False)
    assert require_tenant(None) == "default"


def test_tenant_isolation_no_cross_tenant_hit_or_clear():
    embedder = make_embedder({"what is python": [1.0, 0.0]})
    cache = SemanticCache(redis_client=FakeRedis(), embedder=embedder,
                          similarity_threshold=0.95, ttl_seconds=3600)
    cache.put("what is python", "acme answer", tenant="acme")
    assert cache.get("what is python", tenant="globex") is None
    assert cache.get("what is python", tenant="acme").response == "acme answer"
    assert cache.clear(tenant="globex") == 0
    assert cache.size(tenant="acme") == 1


def test_invalid_tenant_rejected():
    cache = SemanticCache(redis_client=FakeRedis(),
                          embedder=make_embedder({}), ttl_seconds=60)
    with pytest.raises(ValueError):
        cache.put("x", "y", tenant="../evil")


def test_malformed_entry_pruned_not_crash():
    embedder = make_embedder({"what is python": [1.0, 0.0]})
    cache = SemanticCache(redis_client=FakeRedis(), embedder=embedder,
                          similarity_threshold=0.95, ttl_seconds=3600)
    uid = cache.put("what is python", "ok")
    cache.redis.hashes[b"semcache:default:item:" + uid.encode()] = {b"prompt": b"x"}
    assert cache.get("what is python") is None
    assert cache.size() == 0


def test_redis_url_redaction_hides_password():
    out = redact_redis_url("redis://user:s3cret@redis.internal:6380/2")
    assert "s3cret" not in out and "redis.internal:6380" in out


def test_rate_limit_blocks_over_limit(monkeypatch):
    import app.main as main
    monkeypatch.setattr(main, "_RATE_LIMIT", 2)
    _hits.pop("ratelimit-test", None)
    check_rate_limit("ratelimit-test")
    check_rate_limit("ratelimit-test")
    with pytest.raises(HTTPException):
        check_rate_limit("ratelimit-test")
