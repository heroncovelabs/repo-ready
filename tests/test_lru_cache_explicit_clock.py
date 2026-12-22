from __future__ import annotations

import math

import pytest

from repo_ready.lru_cache_explicit_clock import USE_DEFAULT, ClockError, LRUCache


class FakeClock:
    def __init__(self, start: float = 0.0) -> None:
        self.now: object = start
        self.calls = 0

    def __call__(self) -> float:
        self.calls += 1
        return self.now  # type: ignore[return-value]

    def advance(self, seconds: float) -> None:
        self.now = self.now + seconds  # type: ignore[operator]


@pytest.fixture
def clock() -> FakeClock:
    return FakeClock(100.0)


def test_set_and_get_round_trip(clock: FakeClock) -> None:
    cache: LRUCache[str, int] = LRUCache(2, clock)
    cache.set("a", 1)
    assert cache.get("a") == 1
    assert "a" in cache
    assert len(cache) == 1


def test_get_missing_returns_default(clock: FakeClock) -> None:
    cache: LRUCache[str, int] = LRUCache(2, clock)
    assert cache.get("missing") is None
    assert cache.get("missing", 7) == 7
    assert "missing" not in cache


def test_none_value_is_stored_and_distinguished_by_default(clock: FakeClock) -> None:
    cache: LRUCache[str, None] = LRUCache(1, clock)
    cache.set("a", None)
    assert "a" in cache
    assert cache.get("a", "sentinel") is None  # type: ignore[arg-type]


def test_evicts_least_recently_used_when_full(clock: FakeClock) -> None:
    cache: LRUCache[str, int] = LRUCache(2, clock)
    cache.set("a", 1)
    cache.set("b", 2)
    cache.set("c", 3)
    assert cache.keys() == ("b", "c")
    assert cache.get("a") is None


def test_get_refreshes_recency(clock: FakeClock) -> None:
    cache: LRUCache[str, int] = LRUCache(2, clock)
    cache.set("a", 1)
    cache.set("b", 2)
    assert cache.get("a") == 1
    cache.set("c", 3)
    assert cache.keys() == ("a", "c")


def test_set_existing_key_updates_value_and_recency_without_eviction(clock: FakeClock) -> None:
    cache: LRUCache[str, int] = LRUCache(2, clock)
    cache.set("a", 1)
    cache.set("b", 2)
    cache.set("a", 10)
    assert len(cache) == 2
    assert cache.keys() == ("b", "a")
    cache.set("c", 3)
    assert cache.keys() == ("a", "c")
    assert cache.get("a") == 10


def test_contains_does_not_refresh_recency(clock: FakeClock) -> None:
    cache: LRUCache[str, int] = LRUCache(2, clock)
    cache.set("a", 1)
    cache.set("b", 2)
    assert "a" in cache
    cache.set("c", 3)
    assert cache.keys() == ("b", "c")


def test_capacity_one(clock: FakeClock) -> None:
    cache: LRUCache[int, str] = LRUCache(1, clock)
    cache.set(1, "x")
    cache.set(2, "y")
    assert cache.keys() == (2,)
    assert cache.capacity == 1


def test_entry_without_ttl_never_expires(clock: FakeClock) -> None:
    cache: LRUCache[str, int] = LRUCache(2, clock)
    cache.set("a", 1)
    clock.advance(1e9)
    assert cache.get("a") == 1


def test_per_entry_ttl_expires_exactly_at_deadline(clock: FakeClock) -> None:
    cache: LRUCache[str, int] = LRUCache(2, clock)
    cache.set("a", 1, ttl=5)
    clock.advance(4.999)
    assert cache.get("a") == 1
    clock.advance(0.001)
    assert cache.get("a") is None
    assert len(cache) == 0


def test_expired_entry_not_contained_and_removed(clock: FakeClock) -> None:
    cache: LRUCache[str, int] = LRUCache(2, clock)
    cache.set("a", 1, ttl=1)
    clock.advance(1)
    assert len(cache) == 1
    assert "a" not in cache
    assert len(cache) == 0


def test_default_ttl_applies_and_can_be_overridden(clock: FakeClock) -> None:
    cache: LRUCache[str, int] = LRUCache(4, clock, default_ttl=10)
    assert cache.default_ttl == 10.0
    cache.set("default", 1)
    cache.set("explicit_default", 2, ttl=USE_DEFAULT)
    cache.set("short", 3, ttl=2)
    cache.set("forever", 4, ttl=None)
    clock.advance(2)
    assert cache.keys() == ("default", "explicit_default", "forever")
    clock.advance(8)
    assert cache.keys() == ("forever",)


def test_resetting_key_restarts_ttl(clock: FakeClock) -> None:
    cache: LRUCache[str, int] = LRUCache(2, clock)
    cache.set("a", 1, ttl=5)
    clock.advance(4)
    cache.set("a", 2, ttl=5)
    clock.advance(4)
    assert cache.get("a") == 2


def test_get_does_not_extend_ttl(clock: FakeClock) -> None:
    cache: LRUCache[str, int] = LRUCache(2, clock)
    cache.set("a", 1, ttl=5)
    clock.advance(3)
    assert cache.get("a") == 1
    clock.advance(2)
    assert cache.get("a") is None


def test_set_with_ttl_none_clears_previous_ttl(clock: FakeClock) -> None:
    cache: LRUCache[str, int] = LRUCache(2, clock)
    cache.set("a", 1, ttl=1)
    cache.set("a", 2, ttl=None)
    clock.advance(100)
    assert cache.get("a") == 2


def test_lazy_expiry_does_not_protect_live_entries_from_lru_eviction(clock: FakeClock) -> None:
    cache: LRUCache[str, int] = LRUCache(2, clock)
    cache.set("live", 1)
    cache.set("stale", 2, ttl=1)
    clock.advance(1)
    cache.set("new", 3)
    assert cache.keys() == ("new",)


def test_purge_expired(clock: FakeClock) -> None:
    cache: LRUCache[str, int] = LRUCache(4, clock)
    cache.set("a", 1, ttl=1)
    cache.set("b", 2, ttl=3)
    cache.set("c", 3)
    clock.advance(2)
    assert cache.purge_expired() == 1
    assert len(cache) == 2
    assert cache.purge_expired() == 0
    clock.advance(1)
    assert cache.purge_expired() == 1
    assert cache.keys() == ("c",)


def test_delete(clock: FakeClock) -> None:
    cache: LRUCache[str, int] = LRUCache(2, clock)
    cache.set("a", 1)
    cache.set("b", 2, ttl=1)
    assert cache.delete("a") is True
    assert cache.delete("a") is False
    assert cache.delete("missing") is False
    clock.advance(1)
    assert cache.delete("b") is False
    assert len(cache) == 0


def test_clear(clock: FakeClock) -> None:
    cache: LRUCache[str, int] = LRUCache(2, clock)
    cache.set("a", 1)
    cache.set("b", 2)
    cache.clear()
    assert len(cache) == 0
    assert cache.keys() == ()


def test_keys_excludes_expired_without_refreshing(clock: FakeClock) -> None:
    cache: LRUCache[str, int] = LRUCache(3, clock)
    cache.set("a", 1)
    cache.set("b", 2, ttl=1)
    cache.set("c", 3)
    clock.advance(1)
    assert cache.keys() == ("a", "c")
    assert len(cache) == 3


def test_integer_clock_values_accepted() -> None:
    clock = FakeClock(0)
    cache: LRUCache[str, int] = LRUCache(1, clock, default_ttl=2)
    cache.set("a", 1)
    clock.advance(1)
    assert cache.get("a") == 1
    clock.advance(1)
    assert cache.get("a") is None


def test_clock_equal_reading_is_allowed(clock: FakeClock) -> None:
    cache: LRUCache[str, int] = LRUCache(1, clock)
    cache.set("a", 1)
    assert cache.get("a") == 1
    assert clock.calls == 2


def test_clock_going_backwards_raises(clock: FakeClock) -> None:
    cache: LRUCache[str, int] = LRUCache(1, clock)
    cache.set("a", 1)
    clock.now = 99.0
    with pytest.raises(ClockError, match="backwards"):
        cache.get("a")


@pytest.mark.parametrize("bad", [math.nan, math.inf, -math.inf])
def test_clock_non_finite_raises(bad: float) -> None:
    cache: LRUCache[str, int] = LRUCache(1, FakeClock(bad))
    with pytest.raises(ClockError, match="finite"):
        cache.get("a")


@pytest.mark.parametrize("bad", ["1", None, True])
def test_clock_non_number_raises(bad: object) -> None:
    clock = FakeClock()
    clock.now = bad
    cache: LRUCache[str, int] = LRUCache(1, clock)
    with pytest.raises(ClockError, match="number"):
        cache.set("a", 1)


def test_failed_clock_reading_does_not_mutate_cache(clock: FakeClock) -> None:
    cache: LRUCache[str, int] = LRUCache(1, clock)
    cache.set("a", 1)
    clock.now = 50.0
    with pytest.raises(ClockError):
        cache.set("b", 2)
    clock.now = 100.0
    assert cache.keys() == ("a",)


@pytest.mark.parametrize("capacity", [0, -1])
def test_non_positive_capacity_rejected(clock: FakeClock, capacity: int) -> None:
    with pytest.raises(ValueError, match="capacity"):
        LRUCache(capacity, clock)


@pytest.mark.parametrize("capacity", [1.0, "2", None, True])
def test_non_int_capacity_rejected(clock: FakeClock, capacity: object) -> None:
    with pytest.raises(TypeError, match="capacity"):
        LRUCache(capacity, clock)  # type: ignore[arg-type]


def test_non_callable_clock_rejected() -> None:
    with pytest.raises(TypeError, match="clock"):
        LRUCache(1, 0.0)  # type: ignore[arg-type]


@pytest.mark.parametrize("ttl", [0, -1, math.nan, math.inf])
def test_invalid_ttl_values_rejected(clock: FakeClock, ttl: float) -> None:
    with pytest.raises(ValueError, match="default_ttl"):
        LRUCache(1, clock, default_ttl=ttl)
    cache: LRUCache[str, int] = LRUCache(1, clock)
    with pytest.raises(ValueError, match="ttl"):
        cache.set("a", 1, ttl=ttl)
    assert len(cache) == 0


@pytest.mark.parametrize("ttl", ["5", True, [1]])
def test_invalid_ttl_types_rejected(clock: FakeClock, ttl: object) -> None:
    with pytest.raises(TypeError, match="default_ttl"):
        LRUCache(1, clock, default_ttl=ttl)  # type: ignore[arg-type]
    cache: LRUCache[str, int] = LRUCache(1, clock)
    with pytest.raises(TypeError, match="ttl"):
        cache.set("a", 1, ttl=ttl)  # type: ignore[arg-type]


def test_unhashable_key_rejected(clock: FakeClock) -> None:
    cache: LRUCache[object, int] = LRUCache(1, clock)
    with pytest.raises(TypeError):
        cache.set([1], 1)
    with pytest.raises(TypeError):
        cache.get([1])


def test_large_workload_keeps_bound_and_order(clock: FakeClock) -> None:
    cache: LRUCache[int, int] = LRUCache(100, clock)
    for i in range(10_000):
        cache.set(i, i * i)
    assert len(cache) == 100
    assert cache.keys() == tuple(range(9_900, 10_000))
    assert cache.get(9_999) == 9_999 * 9_999
