"""Tests for the bounded LRU cache with an injected clock."""

from __future__ import annotations

import math

import pytest

from repo_ready.lru_cache_explicit_clock_a23p1 import LRUCache


class FakeClock:
    def __init__(self, now: float = 0.0) -> None:
        self.now = now

    def __call__(self) -> float:
        return self.now


@pytest.fixture
def clock() -> FakeClock:
    return FakeClock()


def test_put_get_and_default(clock: FakeClock) -> None:
    cache: LRUCache[str, object] = LRUCache(2, clock)
    cache.put("a", 1)
    cache.put("none", None)
    assert cache.get("a") == 1
    assert cache.get("none", "fallback") is None
    assert cache.get("missing") is None
    assert cache.get("missing", "fallback") == "fallback"
    assert cache.capacity == 2
    assert len(cache) == 2


def test_evicts_least_recently_used(clock: FakeClock) -> None:
    cache: LRUCache[str, int] = LRUCache(2, clock)
    cache.put("a", 1)
    cache.put("b", 2)
    cache.put("c", 3)
    assert "a" not in cache
    assert cache.get("b") == 2
    assert cache.get("c") == 3
    assert len(cache) == 2


def test_get_refreshes_recency(clock: FakeClock) -> None:
    cache: LRUCache[str, int] = LRUCache(2, clock)
    cache.put("a", 1)
    cache.put("b", 2)
    cache.get("a")
    cache.put("c", 3)
    assert "a" in cache
    assert "b" not in cache


def test_contains_does_not_refresh_recency(clock: FakeClock) -> None:
    cache: LRUCache[str, int] = LRUCache(2, clock)
    cache.put("a", 1)
    cache.put("b", 2)
    assert "a" in cache
    cache.put("c", 3)
    assert "a" not in cache


def test_overwrite_refreshes_recency_without_eviction(clock: FakeClock) -> None:
    cache: LRUCache[str, int] = LRUCache(2, clock)
    cache.put("a", 1)
    cache.put("b", 2)
    cache.put("a", 10)
    assert len(cache) == 2
    cache.put("c", 3)
    assert cache.get("a") == 10
    assert "b" not in cache


def test_capacity_one(clock: FakeClock) -> None:
    cache: LRUCache[str, int] = LRUCache(1, clock)
    cache.put("a", 1)
    cache.put("b", 2)
    assert cache.get("a") is None
    assert cache.get("b") == 2


def test_ttl_expires_at_exact_boundary(clock: FakeClock) -> None:
    clock.now = 10.0
    cache: LRUCache[str, int] = LRUCache(2, clock)
    cache.put("a", 1, ttl=5)
    clock.now = 14.5
    assert cache.get("a") == 1
    clock.now = 15.0
    assert cache.get("a", -1) == -1
    assert len(cache) == 0


def test_access_does_not_extend_ttl(clock: FakeClock) -> None:
    cache: LRUCache[str, int] = LRUCache(1, clock)
    cache.put("a", 1, ttl=2)
    clock.now = 1
    assert cache.get("a") == 1
    clock.now = 2
    assert "a" not in cache


def test_overwrite_replaces_or_clears_ttl(clock: FakeClock) -> None:
    cache: LRUCache[str, int] = LRUCache(2, clock)
    cache.put("reset", 1, ttl=5)
    cache.put("clear", 2, ttl=5)
    clock.now = 4
    cache.put("reset", 3, ttl=5)
    cache.put("clear", 4)
    clock.now = 8
    assert cache.get("reset") == 3
    clock.now = 1000
    assert cache.get("reset") is None
    assert cache.get("clear") == 4


def test_unaccessed_expired_entry_occupies_slot(clock: FakeClock) -> None:
    cache: LRUCache[str, int] = LRUCache(2, clock)
    cache.put("live", 1)
    cache.put("dead", 2, ttl=1)
    clock.now = 1
    assert len(cache) == 2
    cache.put("new", 3)
    assert "live" not in cache
    assert "dead" not in cache
    assert cache.get("new") == 3


def test_delete(clock: FakeClock) -> None:
    cache: LRUCache[str, int] = LRUCache(3, clock)
    cache.put("a", 1)
    cache.put("b", 2, ttl=1)
    assert cache.delete("a") is True
    assert cache.delete("a") is False
    clock.now = 1
    assert cache.delete("b") is False
    assert len(cache) == 0


def test_purge_expired(clock: FakeClock) -> None:
    cache: LRUCache[str, int] = LRUCache(3, clock)
    assert cache.purge_expired() == 0
    cache.put("a", 1, ttl=1)
    cache.put("b", 2, ttl=2)
    cache.put("c", 3)
    clock.now = 1
    assert cache.purge_expired() == 1
    assert len(cache) == 2
    assert cache.get("b") == 2
    assert cache.get("c") == 3


@pytest.mark.parametrize("capacity", [0, -1])
def test_rejects_non_positive_capacity(capacity: int, clock: FakeClock) -> None:
    with pytest.raises(ValueError, match="capacity"):
        LRUCache(capacity, clock)


@pytest.mark.parametrize("capacity", [True, 1.5, "2", None])
def test_rejects_non_int_capacity(capacity: object, clock: FakeClock) -> None:
    with pytest.raises(TypeError, match="capacity"):
        LRUCache(capacity, clock)  # type: ignore[arg-type]


def test_rejects_non_callable_clock() -> None:
    with pytest.raises(TypeError, match="clock"):
        LRUCache(1, 0.0)  # type: ignore[arg-type]


@pytest.mark.parametrize(
    ("ttl", "error"),
    [
        (0, ValueError),
        (-1.0, ValueError),
        (math.inf, ValueError),
        (math.nan, ValueError),
        (10**400, ValueError),
        (True, TypeError),
        ("5", TypeError),
    ],
)
def test_invalid_ttl_leaves_cache_unchanged(
    ttl: object, error: type[Exception], clock: FakeClock
) -> None:
    cache: LRUCache[str, int] = LRUCache(1, clock)
    cache.put("a", 1)
    with pytest.raises(error, match="ttl"):
        cache.put("b", 2, ttl=ttl)  # type: ignore[arg-type]
    assert cache.get("a") == 1
    assert len(cache) == 1


@pytest.mark.parametrize(
    ("reading", "error"),
    [(math.nan, ValueError), (math.inf, ValueError), (None, TypeError)],
)
def test_rejects_invalid_clock_reading(
    reading: object, error: type[Exception]
) -> None:
    cache: LRUCache[str, int] = LRUCache(1, lambda: reading)  # type: ignore[arg-type,return-value]
    with pytest.raises(error, match="clock reading"):
        cache.put("a", 1)
    assert len(cache) == 0


def test_rejects_clock_going_backwards(clock: FakeClock) -> None:
    clock.now = 5
    cache: LRUCache[str, int] = LRUCache(1, clock)
    cache.put("a", 1)
    clock.now = 4
    with pytest.raises(ValueError, match="backwards"):
        cache.get("a")
    clock.now = 5
    assert cache.get("a") == 1


def test_unhashable_key_raises(clock: FakeClock) -> None:
    cache: LRUCache[object, int] = LRUCache(1, clock)
    cache.put("a", 1)
    with pytest.raises(TypeError):
        cache.put([], 2)
    with pytest.raises(TypeError):
        cache.get([])
    with pytest.raises(TypeError):
        cache.delete([])
    with pytest.raises(TypeError):
        [] in cache
    assert cache.get("a") == 1
