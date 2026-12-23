import math

import pytest

from repo_ready.lru_cache_explicit_clock_n23p1 import LRUCache


class FakeClock:
    """Deterministic monotonic clock controlled by the test."""

    def __init__(self, start: float = 0.0) -> None:
        self.now = start

    def __call__(self) -> float:
        return self.now

    def advance(self, seconds: float) -> None:
        self.now += seconds


def make(capacity: int = 3, default_ttl: float | None = None) -> tuple[LRUCache, FakeClock]:
    clock = FakeClock()
    return LRUCache(capacity, clock, default_ttl=default_ttl), clock


# --- happy paths -----------------------------------------------------------


def test_put_and_get_roundtrip() -> None:
    cache, _ = make()
    cache.put("a", 1)
    assert cache.get("a") == 1
    assert len(cache) == 1


def test_get_missing_returns_default() -> None:
    cache, _ = make()
    assert cache.get("missing") is None
    assert cache.get("missing", "fallback") == "fallback"


def test_put_overwrites_value_without_growing() -> None:
    cache, _ = make(capacity=2)
    cache.put("a", 1)
    cache.put("a", 2)
    assert cache.get("a") == 2
    assert len(cache) == 1


def test_evicts_least_recently_used() -> None:
    cache, _ = make(capacity=2)
    cache.put("a", 1)
    cache.put("b", 2)
    cache.put("c", 3)
    assert "a" not in cache
    assert cache.get("b") == 2
    assert cache.get("c") == 3
    assert len(cache) == 2


def test_get_refreshes_recency() -> None:
    cache, _ = make(capacity=2)
    cache.put("a", 1)
    cache.put("b", 2)
    assert cache.get("a") == 1  # a is now most recent
    cache.put("c", 3)  # evicts b
    assert "b" not in cache
    assert cache.get("a") == 1


def test_put_existing_key_refreshes_recency() -> None:
    cache, _ = make(capacity=2)
    cache.put("a", 1)
    cache.put("b", 2)
    cache.put("a", 10)  # a becomes most recent
    cache.put("c", 3)  # evicts b
    assert "b" not in cache
    assert cache.get("a") == 10


def test_contains_does_not_refresh_recency() -> None:
    cache, _ = make(capacity=2)
    cache.put("a", 1)
    cache.put("b", 2)
    assert "a" in cache
    cache.put("c", 3)  # a is still LRU, so it is evicted
    assert "a" not in cache
    assert "b" in cache


def test_delete_existing_and_missing() -> None:
    cache, _ = make()
    cache.put("a", 1)
    assert cache.delete("a") is True
    assert cache.delete("a") is False
    assert len(cache) == 0


def test_clear_removes_all_entries() -> None:
    cache, _ = make()
    cache.put("a", 1)
    cache.put("b", 2)
    cache.clear()
    assert len(cache) == 0
    assert "a" not in cache


def test_properties_report_configuration() -> None:
    cache, _ = make(capacity=5, default_ttl=2.5)
    assert cache.capacity == 5
    assert cache.default_ttl == 2.5


def test_none_is_a_valid_value() -> None:
    cache, _ = make()
    cache.put("a", None)
    assert "a" in cache
    assert cache.get("a", "default") is None


def test_falsy_keys_and_values_work() -> None:
    cache, _ = make()
    cache.put(0, 0)
    cache.put("", "")
    assert cache.get(0) == 0
    assert cache.get("") == ""


def test_capacity_one_keeps_only_latest() -> None:
    cache, _ = make(capacity=1)
    cache.put("a", 1)
    cache.put("b", 2)
    assert "a" not in cache
    assert cache.get("b") == 2
    assert len(cache) == 1


# --- TTL behaviour ----------------------------------------------------------


def test_entry_is_live_before_ttl_elapses() -> None:
    cache, clock = make()
    cache.put("a", 1, ttl=10)
    clock.advance(9.999)
    assert cache.get("a") == 1


def test_entry_expires_exactly_at_deadline() -> None:
    cache, clock = make()
    cache.put("a", 1, ttl=10)
    clock.advance(10)
    assert "a" not in cache
    assert cache.get("a", "gone") == "gone"


def test_expired_get_removes_entry() -> None:
    cache, clock = make()
    cache.put("a", 1, ttl=1)
    clock.advance(5)
    cache.get("a")
    assert len(cache) == 0


def test_contains_expired_entry_is_false() -> None:
    cache, clock = make()
    cache.put("a", 1, ttl=1)
    clock.advance(1)
    assert "a" not in cache


def test_entries_without_ttl_never_expire() -> None:
    cache, clock = make()
    cache.put("a", 1)
    clock.advance(10**9)
    assert cache.get("a") == 1


def test_default_ttl_applies_when_no_ttl_given() -> None:
    cache, clock = make(default_ttl=5)
    cache.put("a", 1)
    clock.advance(4.5)
    assert cache.get("a") == 1
    clock.advance(0.5)
    assert cache.get("a") is None


def test_per_entry_ttl_overrides_default() -> None:
    cache, clock = make(default_ttl=5)
    cache.put("a", 1, ttl=100)
    clock.advance(50)
    assert cache.get("a") == 1


def test_ttl_is_measured_from_each_put() -> None:
    cache, clock = make()
    cache.put("a", 1, ttl=10)
    clock.advance(6)
    cache.put("a", 2, ttl=10)  # re-arms the deadline to t=16
    clock.advance(6)  # t=12, original deadline passed
    assert cache.get("a") == 2


def test_put_without_ttl_clears_previous_deadline_when_no_default() -> None:
    cache, clock = make()
    cache.put("a", 1, ttl=1)
    cache.put("a", 2)  # no ttl, no default: never expires
    clock.advance(100)
    assert cache.get("a") == 2


def test_expired_entry_is_not_counted_as_hit_for_recency() -> None:
    cache, clock = make(capacity=2)
    cache.put("a", 1, ttl=1)
    cache.put("b", 2)
    clock.advance(2)
    assert cache.get("a") is None  # expired and removed
    cache.put("c", 3)
    assert cache.get("b") == 2
    assert cache.get("c") == 3


def test_purge_expired_removes_only_expired() -> None:
    cache, clock = make(capacity=5)
    cache.put("short", 1, ttl=1)
    cache.put("long", 2, ttl=100)
    cache.put("forever", 3)
    clock.advance(10)
    assert cache.purge_expired() == 1
    assert len(cache) == 2
    assert cache.get("long") == 2
    assert cache.get("forever") == 3


def test_purge_expired_on_empty_cache() -> None:
    cache, _ = make()
    assert cache.purge_expired() == 0


def test_len_includes_expired_until_reaped() -> None:
    cache, clock = make()
    cache.put("a", 1, ttl=1)
    clock.advance(2)
    assert len(cache) == 1
    assert cache.purge_expired() == 1
    assert len(cache) == 0


def test_clock_is_read_once_per_operation() -> None:
    calls = []

    def clock() -> float:
        calls.append(1)
        return 0.0

    cache: LRUCache[str, int] = LRUCache(2, clock)
    cache.put("a", 1)
    assert len(calls) == 1
    cache.get("a")
    assert len(calls) == 2
    cache.purge_expired()
    assert len(calls) == 3


def test_integer_clock_and_ttl_are_accepted() -> None:
    clock_value = [0]
    cache: LRUCache[str, int] = LRUCache(2, lambda: clock_value[0])
    cache.put("a", 1, ttl=3)
    clock_value[0] = 3
    assert "a" not in cache


def test_clock_ticking_without_change_keeps_entries() -> None:
    cache, clock = make()
    cache.put("a", 1, ttl=5)
    clock.now = 0.0  # equal time is allowed (not backwards)
    assert cache.get("a") == 1


# --- constructor validation -------------------------------------------------


@pytest.mark.parametrize("capacity", [0, -1, -100])
def test_capacity_below_one_rejected(capacity: int) -> None:
    with pytest.raises(ValueError):
        LRUCache(capacity, FakeClock())


@pytest.mark.parametrize("capacity", [1.0, "3", None, True, False])
def test_capacity_non_int_rejected(capacity: object) -> None:
    with pytest.raises(TypeError):
        LRUCache(capacity, FakeClock())  # type: ignore[arg-type]


def test_clock_must_be_callable() -> None:
    with pytest.raises(TypeError):
        LRUCache(1, 0.0)  # type: ignore[arg-type]


@pytest.mark.parametrize("ttl", ["1", True, [1]])
def test_default_ttl_non_number_rejected(ttl: object) -> None:
    with pytest.raises(TypeError):
        LRUCache(1, FakeClock(), default_ttl=ttl)  # type: ignore[arg-type]


@pytest.mark.parametrize("ttl", [0, -1, -0.5])
def test_default_ttl_non_positive_rejected(ttl: float) -> None:
    with pytest.raises(ValueError):
        LRUCache(1, FakeClock(), default_ttl=ttl)


@pytest.mark.parametrize("ttl", [math.nan, math.inf, -math.inf])
def test_default_ttl_non_finite_rejected(ttl: float) -> None:
    with pytest.raises(ValueError):
        LRUCache(1, FakeClock(), default_ttl=ttl)


# --- put validation ---------------------------------------------------------


@pytest.mark.parametrize("ttl", ["1", True, [1], object()])
def test_put_ttl_non_number_rejected(ttl: object) -> None:
    cache, _ = make()
    with pytest.raises(TypeError):
        cache.put("a", 1, ttl=ttl)  # type: ignore[arg-type]
    assert len(cache) == 0


@pytest.mark.parametrize("ttl", [0, -1, -0.001])
def test_put_ttl_non_positive_rejected(ttl: float) -> None:
    cache, _ = make()
    with pytest.raises(ValueError):
        cache.put("a", 1, ttl=ttl)
    assert len(cache) == 0


@pytest.mark.parametrize("ttl", [math.nan, math.inf])
def test_put_ttl_non_finite_rejected(ttl: float) -> None:
    cache, _ = make()
    with pytest.raises(ValueError):
        cache.put("a", 1, ttl=ttl)


def test_put_unhashable_key_rejected() -> None:
    cache, _ = make()
    with pytest.raises(TypeError):
        cache.put(["not", "hashable"], 1)  # type: ignore[arg-type]
    assert len(cache) == 0


def test_rejected_put_does_not_evict() -> None:
    cache, _ = make(capacity=1)
    cache.put("a", 1)
    with pytest.raises(ValueError):
        cache.put("b", 2, ttl=0)
    assert cache.get("a") == 1


# --- clock validation -------------------------------------------------------


def test_clock_returning_non_number_rejected() -> None:
    cache: LRUCache[str, int] = LRUCache(2, lambda: "now")  # type: ignore[arg-type,return-value]
    with pytest.raises(TypeError):
        cache.put("a", 1)


def test_clock_returning_bool_rejected() -> None:
    cache: LRUCache[str, int] = LRUCache(2, lambda: True)  # type: ignore[arg-type,return-value]
    with pytest.raises(TypeError):
        cache.get("a")


@pytest.mark.parametrize("value", [math.nan, math.inf, -math.inf])
def test_clock_returning_non_finite_rejected(value: float) -> None:
    cache: LRUCache[str, int] = LRUCache(2, lambda: value)
    with pytest.raises(ValueError):
        cache.get("a")


def test_clock_moving_backwards_rejected() -> None:
    cache, clock = make()
    clock.now = 10.0
    cache.put("a", 1, ttl=5)
    clock.now = 9.0
    with pytest.raises(ValueError):
        cache.get("a")


def test_clock_going_backwards_is_detected_on_any_operation() -> None:
    cache, clock = make()
    clock.now = 5.0
    cache.put("a", 1)
    clock.now = 4.0
    with pytest.raises(ValueError):
        _ = "a" in cache
    with pytest.raises(ValueError):
        cache.get("a")
    with pytest.raises(ValueError):
        cache.put("b", 2)
    with pytest.raises(ValueError):
        cache.purge_expired()


def test_delete_does_not_read_clock() -> None:
    cache, clock = make()
    cache.put("a", 1)
    clock.now = -100.0  # would be rejected if delete read the clock
    assert cache.delete("a") is True


def test_clock_failure_propagates() -> None:
    def broken() -> float:
        raise RuntimeError("clock unavailable")

    cache: LRUCache[str, int] = LRUCache(2, broken)
    with pytest.raises(RuntimeError):
        cache.put("a", 1)


# --- eviction edge cases ----------------------------------------------------


def test_many_inserts_keep_size_bounded() -> None:
    cache, _ = make(capacity=4)
    for i in range(100):
        cache.put(i, i)
    assert len(cache) == 4
    assert [cache.get(i) for i in range(96, 100)] == [96, 97, 98, 99]
    assert cache.get(95) is None


def test_eviction_order_follows_access_pattern() -> None:
    cache, _ = make(capacity=3)
    for key in ["a", "b", "c"]:
        cache.put(key, key)
    cache.get("a")
    cache.get("b")
    cache.put("d", "d")  # evicts c
    cache.put("e", "e")  # evicts a
    assert "c" not in cache
    assert "a" not in cache
    assert "b" in cache
    assert "d" in cache
    assert "e" in cache


def test_expired_entries_are_still_evicted_by_lru_when_full() -> None:
    cache, clock = make(capacity=2)
    cache.put("a", 1, ttl=1)
    cache.put("b", 2)
    clock.advance(5)
    cache.put("c", 3)  # a is LRU and expired; evicted as usual
    assert len(cache) == 2
    assert cache.get("b") == 2
    assert cache.get("c") == 3
