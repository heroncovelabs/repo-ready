from __future__ import annotations

import math

import pytest

from repo_ready.d28d_cache_ttl_081 import CacheStats, TTLCache, cache_from_records


class FakeClock:
    def __init__(self, now: float = 0.0) -> None:
        self.now = now

    def __call__(self) -> float:
        return self.now

    def advance(self, seconds: float) -> None:
        self.now += seconds


@pytest.fixture
def clock() -> FakeClock:
    return FakeClock(100.0)


def test_set_and_get_counts_hits_and_misses(clock: FakeClock) -> None:
    cache = TTLCache(2, clock=clock)
    cache.set("a", 1)
    assert cache.get("a") == 1
    assert cache.get("missing") is None
    assert cache.get("missing", "fallback") == "fallback"
    stats = cache.stats()
    assert stats == CacheStats(hits=1, misses=2, evictions=0, expirations=0, size=1, max_size=2)
    assert stats.hit_ratio == pytest.approx(1 / 3)


def test_empty_cache(clock: FakeClock) -> None:
    cache = TTLCache(1, clock=clock)
    assert len(cache) == 0
    assert cache.keys() == []
    assert "a" not in cache
    assert cache.delete("a") is False
    assert cache.purge_expired() == 0
    assert cache.stats().hit_ratio == 0.0


def test_lru_eviction_order(clock: FakeClock) -> None:
    cache = TTLCache(2, clock=clock)
    cache.set("a", 1)
    cache.set("b", 2)
    cache.get("a")
    cache.set("c", 3)
    assert cache.keys() == ["a", "c"]
    assert cache.stats().evictions == 1


def test_overwrite_refreshes_recency_without_eviction(clock: FakeClock) -> None:
    cache = TTLCache(2, clock=clock)
    cache.set("a", 1)
    cache.set("b", 2)
    cache.set("a", 10)
    assert cache.keys() == ["b", "a"]
    assert cache.get("a") == 10
    assert cache.stats().evictions == 0


def test_max_size_one(clock: FakeClock) -> None:
    cache = TTLCache(1, clock=clock)
    cache.set("a", 1)
    cache.set("b", 2)
    assert cache.keys() == ["b"]
    assert cache.get("a") is None


def test_ttl_expires_exactly_at_boundary(clock: FakeClock) -> None:
    cache = TTLCache(2, clock=clock)
    cache.set("a", 1, ttl=5)
    clock.advance(4.999)
    assert cache.get("a") == 1
    clock.advance(0.001)
    assert "a" not in cache
    assert cache.get("a") is None
    stats = cache.stats()
    assert (stats.hits, stats.misses, stats.expirations, stats.size) == (1, 1, 1, 0)


def test_default_ttl_and_override(clock: FakeClock) -> None:
    cache = TTLCache(3, default_ttl=10, clock=clock)
    cache.set("default", 1)
    cache.set("short", 2, ttl=1)
    clock.advance(1)
    assert cache.keys() == ["default"]
    clock.advance(9)
    assert cache.keys() == []
    assert cache.stats().expirations == 2


def test_no_ttl_never_expires(clock: FakeClock) -> None:
    cache = TTLCache(1, clock=clock)
    cache.set("a", 1)
    clock.advance(1e9)
    assert cache.get("a") == 1


def test_full_cache_purges_expired_before_evicting(clock: FakeClock) -> None:
    cache = TTLCache(2, clock=clock)
    cache.set("old", 1)
    cache.set("temp", 2, ttl=1)
    clock.advance(1)
    cache.set("new", 3)
    assert cache.keys() == ["old", "new"]
    stats = cache.stats()
    assert (stats.evictions, stats.expirations) == (0, 1)


def test_overwrite_resets_ttl(clock: FakeClock) -> None:
    cache = TTLCache(1, clock=clock)
    cache.set("a", 1, ttl=2)
    clock.advance(1)
    cache.set("a", 2, ttl=2)
    clock.advance(1.5)
    assert cache.get("a") == 2


def test_contains_does_not_touch_order_or_stats(clock: FakeClock) -> None:
    cache = TTLCache(2, clock=clock)
    cache.set("a", 1)
    cache.set("b", 2)
    assert "a" in cache
    assert 42 not in cache
    assert cache.keys() == ["a", "b"]
    assert (cache.stats().hits, cache.stats().misses) == (0, 0)


def test_delete_and_clear(clock: FakeClock) -> None:
    cache = TTLCache(3, clock=clock)
    cache.set("a", 1)
    cache.set("b", 2, ttl=1)
    assert cache.delete("a") is True
    assert cache.delete("a") is False
    clock.advance(1)
    assert cache.delete("b") is False
    assert cache.stats().expirations == 1
    cache.set("c", 3)
    cache.get("c")
    cache.clear()
    assert len(cache) == 0
    assert cache.stats().hits == 1


def test_stores_falsy_values(clock: FakeClock) -> None:
    cache = TTLCache(2, clock=clock)
    cache.set("none", None)
    assert cache.get("none", "fallback") is None
    assert cache.stats().hits == 1


def test_max_size_property() -> None:
    assert TTLCache(7).max_size == 7


@pytest.mark.parametrize("max_size", [True, 1.0, "2", None])
def test_max_size_type_errors(max_size: object) -> None:
    with pytest.raises(TypeError, match="max_size"):
        TTLCache(max_size)  # type: ignore[arg-type]


@pytest.mark.parametrize("max_size", [0, -1])
def test_max_size_value_errors(max_size: int) -> None:
    with pytest.raises(ValueError, match="max_size"):
        TTLCache(max_size)


def test_clock_must_be_callable() -> None:
    with pytest.raises(TypeError, match="clock"):
        TTLCache(1, clock=5)  # type: ignore[arg-type]


@pytest.mark.parametrize("bad", [True, "1", [1]])
def test_ttl_type_errors(clock: FakeClock, bad: object) -> None:
    with pytest.raises(TypeError, match="default_ttl"):
        TTLCache(1, default_ttl=bad, clock=clock)  # type: ignore[arg-type]
    with pytest.raises(TypeError, match="ttl"):
        TTLCache(1, clock=clock).set("a", 1, ttl=bad)  # type: ignore[arg-type]


@pytest.mark.parametrize("bad", [0, -1, math.inf, math.nan])
def test_ttl_value_errors(clock: FakeClock, bad: float) -> None:
    with pytest.raises(ValueError, match="default_ttl"):
        TTLCache(1, default_ttl=bad, clock=clock)
    with pytest.raises(ValueError, match="ttl"):
        TTLCache(1, clock=clock).set("a", 1, ttl=bad)


@pytest.mark.parametrize("method", ["get", "delete"])
def test_key_validation(clock: FakeClock, method: str) -> None:
    cache = TTLCache(1, clock=clock)
    with pytest.raises(TypeError, match="key"):
        getattr(cache, method)(1)
    with pytest.raises(ValueError, match="key"):
        getattr(cache, method)("")
    with pytest.raises(TypeError, match="key"):
        cache.set(("a",), 1)  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="key"):
        cache.set("", 1)


@pytest.mark.parametrize(
    ("value", "error"),
    [("now", TypeError), (True, TypeError), (math.nan, ValueError), (math.inf, ValueError)],
)
def test_bad_clock_values(value: object, error: type[Exception]) -> None:
    cache = TTLCache(1, clock=lambda: value)  # type: ignore[arg-type, return-value]
    with pytest.raises(error, match="clock"):
        cache.set("a", 1)


def test_cache_from_records_preserves_input_order(clock: FakeClock) -> None:
    records = [
        {"key": "a", "value": 1},
        {"key": "b", "value": 2, "ttl": 1},
        {"key": "c", "value": 3, "ttl": None},
        {"key": "a", "value": 4},
    ]
    cache = cache_from_records(records, 3, clock=clock)
    assert cache.keys() == ["b", "c", "a"]
    assert cache.get("a") == 4
    clock.advance(1)
    assert cache.keys() == ["c", "a"]


def test_cache_from_records_empty_and_size_limit(clock: FakeClock) -> None:
    assert cache_from_records([], 1, clock=clock).keys() == []
    records = ({"key": k, "value": k} for k in "abc")
    cache = cache_from_records(records, 2, clock=clock)
    assert cache.keys() == ["b", "c"]
    assert cache.stats().evictions == 1


@pytest.mark.parametrize("records", ["ab", b"ab", {"key": "a", "value": 1}, 5])
def test_cache_from_records_rejects_non_iterables(clock: FakeClock, records: object) -> None:
    with pytest.raises(TypeError):
        cache_from_records(records, 1, clock=clock)  # type: ignore[arg-type]


@pytest.mark.parametrize(
    ("record", "error", "message"),
    [
        (["a", 1], TypeError, "record 1 must be a mapping"),
        ({"key": "a"}, ValueError, "record 1 must have"),
        ({"value": 1}, ValueError, "record 1 must have"),
        ({"key": "a", "value": 1, "extra": 2}, ValueError, r"record 1 has unknown fields: \['extra'\]"),
        ({"key": 1, "value": 1}, TypeError, "record 1: key must be a str"),
        ({"key": "", "value": 1}, ValueError, "record 1: key must be non-empty"),
        ({"key": "a", "value": 1, "ttl": "5"}, TypeError, "record 1: ttl"),
        ({"key": "a", "value": 1, "ttl": 0}, ValueError, "record 1: ttl"),
    ],
)
def test_cache_from_records_malformed(
    clock: FakeClock, record: object, error: type[Exception], message: str
) -> None:
    with pytest.raises(error, match=message):
        cache_from_records([{"key": "ok", "value": 0}, record], 2, clock=clock)  # type: ignore[list-item]
