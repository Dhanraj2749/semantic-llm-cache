"""Test doubles: in-memory Redis stub and stub embedder.

No Redis server, no model download -- everything runs on the stdlib.
"""

from __future__ import annotations

from typing import Any


def _b(v: Any) -> bytes:
    return v.encode() if isinstance(v, str) else bytes(v)


class FakePipeline:
    def __init__(self, client: "FakeRedis") -> None:
        self._client = client
        self._cmds: list[bytes] = []

    def hgetall(self, name: Any) -> "FakePipeline":
        self._cmds.append(_b(name))
        return self

    def execute(self) -> list[dict[bytes, bytes]]:
        return [self._client.hgetall(n) for n in self._cmds]


class FakeRedis:
    """Minimal dict-backed stand-in for the redis-py commands we use."""

    def __init__(self) -> None:
        self.hashes: dict[bytes, dict[bytes, bytes]] = {}
        self.sets: dict[bytes, set[bytes]] = {}

    def hset(self, name: Any, mapping: dict[Any, Any]) -> int:
        h = self.hashes.setdefault(_b(name), {})
        for k, v in mapping.items():
            h[_b(k)] = _b(v)
        return len(mapping)

    def hgetall(self, name: Any) -> dict[bytes, bytes]:
        return dict(self.hashes.get(_b(name), {}))

    def expire(self, name: Any, ttl: int) -> bool:
        return True

    def sadd(self, name: Any, *members: Any) -> int:
        s = self.sets.setdefault(_b(name), set())
        before = len(s)
        s.update(_b(m) for m in members)
        return len(s) - before

    def smembers(self, name: Any) -> set[bytes]:
        return set(self.sets.get(_b(name), set()))

    def srem(self, name: Any, *members: Any) -> int:
        s = self.sets.get(_b(name), set())
        removed = 0
        for m in members:
            if _b(m) in s:
                s.discard(_b(m))
                removed += 1
        return removed

    def scard(self, name: Any) -> int:
        return len(self.sets.get(_b(name), set()))

    def delete(self, *names: Any) -> int:
        n = 0
        for name in names:
            key = _b(name)
            if key in self.hashes:
                del self.hashes[key]
                n += 1
            if key in self.sets:
                del self.sets[key]
                n += 1
        return n

    def pipeline(self) -> FakePipeline:
        return FakePipeline(self)

    def ping(self) -> bool:
        return True


def make_embedder(mapping: dict[str, list[float]], default=(0.0, 0.0, 1.0)):
    """Stub embedder: fixed vectors per prompt, so similarity is deterministic."""

    def embed(prompt: str) -> list[float]:
        return list(mapping.get(prompt, default))

    return embed
