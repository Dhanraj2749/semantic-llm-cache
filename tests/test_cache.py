"""Unit tests for the semantic cache hit/miss logic.

Run with:  python -m pytest tests/ -v
No Redis server and no model download required.
"""

import pytest

from app.cache import (
    SemanticCache,
    cosine_similarity,
    decode_embedding,
    encode_embedding,
)
from tests.fakes import FakeRedis, make_embedder


# --- pure math ------------------------------------------------------------


def test_cosine_similarity_identical_is_one():
    assert cosine_similarity([1, 0, 0], [1, 0, 0]) == pytest.approx(1.0)


def test_cosine_similarity_orthogonal_is_zero():
    assert cosine_similarity([1, 0], [0, 1]) == pytest.approx(0.0)


def test_cosine_similarity_opposite_is_minus_one():
    assert cosine_similarity([1, 0], [-1, 0]) == pytest.approx(-1.0)


def test_cosine_similarity_zero_vector_is_zero():
    assert cosine_similarity([0, 0], [1, 2]) == 0.0


def test_embedding_encode_decode_roundtrip():
    vec = [0.5, -1.25, 3.0, 1e-7]
    assert decode_embedding(encode_embedding(vec)) == pytest.approx(vec)


# --- hit / miss behaviour --------------------------------------------------


def make_cache(threshold=0.95):
    embedder = make_embedder(
        {
            "what is python": [1.0, 0.0, 0.0],
            # paraphrase: cosine to stored == 0.96 -> above a 0.95 threshold
            "what is python?": [0.96, 0.28, 0.0],
            # near miss: cosine to stored == 0.90 -> below a 0.95 threshold
            "tell me about snakes": [0.9, 0.43589, 0.0],
            "quantum physics": [0.0, 0.0, 1.0],
        }
    )
    return SemanticCache(
        redis_client=FakeRedis(),
        embedder=embedder,
        similarity_threshold=threshold,
        ttl_seconds=3600,
    )


def test_put_then_get_exact_prompt_is_hit():
    cache = make_cache()
    cache.put("what is python", "A programming language.")
    hit = cache.get("what is python")
    assert hit is not None
    assert hit.response == "A programming language."
    assert hit.similarity == pytest.approx(1.0)


def test_get_paraphrase_above_threshold_is_hit():
    cache = make_cache()
    cache.put("what is python", "A programming language.")
    hit = cache.get("what is python?")
    assert hit is not None
    assert hit.similarity == pytest.approx(0.96)
    assert hit.prompt == "what is python"  # reports the stored prompt that matched


def test_get_below_threshold_is_miss():
    cache = make_cache()
    cache.put("what is python", "A programming language.")
    assert cache.get("tell me about snakes") is None


def test_get_unrelated_prompt_is_miss():
    cache = make_cache()
    cache.put("what is python", "A programming language.")
    assert cache.get("quantum physics") is None


def test_get_on_empty_cache_is_miss():
    assert make_cache().get("what is python") is None


def test_best_match_wins_when_several_entries():
    cache = make_cache()
    cache.put("what is python", "A programming language.")
    # second entry, clearly different vector
    cache._embedder = make_embedder(
        {
            "what is python": [1.0, 0.0, 0.0],
            "what is java": [0.0, 1.0, 0.0],
            "what is python?": [0.96, 0.28, 0.0],
        }
    )
    cache.put("what is java", "Another language.")
    hit = cache.get("what is python?")
    assert hit is not None
    assert hit.response == "A programming language."


def test_expired_entry_is_pruned_and_misses():
    cache = make_cache()
    uid = cache.put("what is python", "A programming language.")
    # Simulate the hash TTL firing while the index entry lingers.
    del cache.redis.hashes[b"semcache:default:item:" + uid.encode()]
    assert cache.get("what is python") is None
    assert cache.redis.scard("semcache:default:index") == 0  # pruned


def test_clear_removes_everything():
    cache = make_cache()
    cache.put("what is python", "A programming language.")
    cache.put("quantum physics", "Physics stuff.")
    assert cache.clear() == 2
    assert cache.size() == 0
    assert cache.get("what is python") is None


def test_threshold_is_configurable():
    strict = make_cache(threshold=0.99)
    strict.put("what is python", "A programming language.")
    # 0.96 paraphrase no longer clears a 0.99 bar...
    assert strict.get("what is python?") is None
    # ...but the exact prompt still does.
    assert strict.get("what is python") is not None
