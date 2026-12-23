from __future__ import annotations

import math

import pytest

from repo_ready.lru_cache_explicit_clock_c23p1 import LRUCache


class FakeClock:
    def __init__(self, start: float = 0.0) -> None:
        self.now = start

    def __call__(self) -> float:
        return self.now

    def advance(self, seconds: float) -> None:
        self.now += seconds


def make(capacity: int = 2) -> tuple[LRUCache[str, int], FakeClock]:
    clock = FakeClock()
    return LRUCache(capacity, clock), clock


# --- basic behaviour -------------------------------------------------------


def test_put_and_get_return_value() -> None:
    cache, _ = make()
    cache.put("a", 1)
    assert cache.get("a") == 1
    assert len(cache) == 1


def test_missing_key_returns_default() -> None:
    cache, _ = make()
    assert cache.get("missing") is None
    assert cache.get("missing", 42) == 42


def test_capacity_property() -> None:
    cache, _ = make(5)
    assert cache.capacity == 5


def test_update_existing_key_replaces_value_without_growing() -> None:
    cache, _ = make()
    cache.put("a", 1)
    cache.put("a", 2)
    assert cache.get("a") == 2
    assert len(cache) == 1


def test_update_existing_key_when_full_does_not_evict() -> None:
    cache, _ = make(2)
    cache.put("a", 1)
    cache.put("b", 2)
    cache.put("a", 10)
    assert len(cache) == 2
    assert cache.get("a") == 10
    assert cache.get("b") == 2


def test_falsy_values_are_stored_and_returned() -> None:
    cache: LRUCache[str, object] = LRUCache(3, FakeClock())
    cache.put("zero", 0)
    cache.put("empty", "")
    cache.put("none", None)
    assert cache.get("zero", "sentinel") == 0
    assert cache.get("empty", "sentinel") == ""
    assert cache.get("none", "sentinel") is None
    assert "none" in cache


# --- LRU eviction ----------------------------------------------------------


def test_least_recently_used_is_evicted_when_full() -> None:
    cache, _ = make(2)
    cache.put("a", 1)
    cache.put("b", 2)
    cache.put("c", 3)
    assert cache.get("a") is None
    assert cache.get("b") == 2
    assert cache.get("c") == 3
    assert len(cache) == 2


def test_get_refreshes_recency() -> None:
    cache, _ = make(2)
    cache.put("a", 1)
    cache.put("b", 2)
    assert cache.get("a") == 1  # "b" is now least recently used
    cache.put("c", 3)
    assert cache.get("b") is None
    assert cache.get("a") == 1
    assert cache.get("c") == 3


def test_put_refreshes_recency_of_existing_key() -> None:
    cache, _ = make(2)
    cache.put("a", 1)
    cache.put("b", 2)
    cache.put("a", 3)  # "a" becomes most recently used
    cache.put("c", 4)
    assert cache.get("b") is None
    assert cache.get("a") == 3


def test_capacity_one_keeps_only_latest() -> None:
    cache, _ = make(1)
    cache.put("a", 1)
    cache.put("b", 2)
    assert len(cache) == 1
    assert cache.get("a") is None
    assert cache.get("b") == 2


def test_length_never_exceeds_capacity() -> None:
    cache, _ = make(3)
    for i in range(100):
        cache.put(str(i), i)
        assert len(cache) <= 3
    assert len(cache) == 3
    assert cache.get("99") == 99
    assert cache.get("96") is None


def test_eviction_order_after_mixed_operations() -> None:
    cache: LRUCache[int, int] = LRUCache(3, FakeClock())
    for k in (1, 2, 3):
        cache.put(k, k)
    cache.get(1)
    cache.put(4, 4)  # evicts 2
    assert 2 not in cache
    assert {k for k in (1, 3, 4) if k in cache} == {1, 3, 4}
    cache.delete(3)
    cache.put(5, 5)  # no eviction needed: 3 was deleted
    assert len(cache) == 3
    assert {k for k in (1, 4, 5) if k in cache} == {1, 4, 5}


# --- TTL -------------------------------------------------------------------


def test_entry_without_ttl_never_expires() -> None:
    cache, clock = make()
    cache.put("a", 1)
    clock.advance(1e9)
    assert cache.get("a") == 1


def test_entry_is_live_before_ttl_elapses() -> None:
    cache, clock = make()
    cache.put("a", 1, ttl=10)
    clock.advance(9.999)
    assert cache.get("a") == 1


def test_entry_expires_exactly_at_ttl_boundary() -> None:
    cache, clock = make()
    cache.put("a", 1, ttl=10)
    clock.advance(10)
    assert cache.get("a") is None
    assert len(cache) == 0


def test_expired_entry_is_removed_on_get() -> None:
    cache, clock = make()
    cache.put("a", 1, ttl=1)
    cache.put("b", 2)
    clock.advance(5)
    assert cache.get("a") is None
    assert len(cache) == 1


def test_get_does_not_extend_ttl() -> None:
    cache, clock = make()
    cache.put("a", 1, ttl=10)
    clock.advance(5)
    assert cache.get("a") == 1
    clock.advance(5)
    assert cache.get("a") is None


def test_put_resets_ttl_on_existing_key() -> None:
    cache, clock = make()
    cache.put("a", 1, ttl=10)
    clock.advance(8)
    cache.put("a", 2, ttl=10)
    clock.advance(8)
    assert cache.get("a") == 2


def test_put_without_ttl_clears_previous_expiry() -> None:
    cache, clock = make()
    cache.put("a", 1, ttl=5)
    cache.put("a", 2)
    clock.advance(100)
    assert cache.get("a") == 2


def test_put_with_ttl_replaces_no_expiry_entry() -> None:
    cache, clock = make()
    cache.put("a", 1)
    cache.put("a", 2, ttl=5)
    clock.advance(5)
    assert cache.get("a") is None


def test_expired_entry_can_be_reinserted() -> None:
    cache, clock = make()
    cache.put("a", 1, ttl=1)
    clock.advance(2)
    assert cache.get("a") is None
    cache.put("a", 3, ttl=1)
    assert cache.get("a") == 3


def test_fractional_ttl_is_accepted() -> None:
    cache, clock = make()
    cache.put("a", 1, ttl=0.5)
    clock.advance(0.49)
    assert cache.get("a") == 1
    clock.advance(0.01)
    assert cache.get("a") is None


def test_integer_ttl_is_accepted() -> None:
    cache, clock = make()
    cache.put("a", 1, ttl=3)
    clock.advance(3)
    assert cache.get("a") is None


def test_expired_entries_are_evicted_as_lru_when_full() -> None:
    cache, clock = make(2)
    cache.put("a", 1, ttl=1)
    cache.put("b", 2)
    clock.advance(5)
    cache.put("c", 3)  # "a" is LRU and evicted
    assert len(cache) == 2
    assert cache.get("b") == 2
    assert cache.get("c") == 3


def test_contains_is_false_for_expired_and_removes_entry() -> None:
    cache, clock = make()
    cache.put("a", 1, ttl=1)
    clock.advance(1)
    assert "a" not in cache
    assert len(cache) == 0


def test_contains_true_for_live_entry() -> None:
    cache, clock = make()
    cache.put("a", 1, ttl=1)
    assert "a" in cache


def test_contains_does_not_refresh_recency() -> None:
    cache, _ = make(2)
    cache.put("a", 1)
    cache.put("b", 2)
    assert "a" in cache
    cache.put("c", 3)
    assert "a" not in cache
    assert "b" in cache


def test_contains_missing_key_is_false() -> None:
    cache, _ = make()
    assert "nope" not in cache


def test_len_counts_expired_entry_until_observed() -> None:
    cache, clock = make()
    cache.put("a", 1, ttl=1)
    clock.advance(10)
    assert len(cache) == 1
    assert cache.get("a") is None
    assert len(cache) == 0


# --- delete ----------------------------------------------------------------


def test_delete_live_entry_returns_true() -> None:
    cache, _ = make()
    cache.put("a", 1)
    assert cache.delete("a") is True
    assert cache.get("a") is None
    assert len(cache) == 0


def test_delete_missing_key_returns_false() -> None:
    cache, _ = make()
    assert cache.delete("a") is False


def test_delete_expired_entry_returns_false_and_removes_it() -> None:
    cache, clock = make()
    cache.put("a", 1, ttl=1)
    clock.advance(1)
    assert cache.delete("a") is False
    assert len(cache) == 0


def test_delete_twice_returns_false_second_time() -> None:
    cache, _ = make()
    cache.put("a", 1)
    assert cache.delete("a") is True
    assert cache.delete("a") is False


# --- clock handling --------------------------------------------------------


def test_clock_is_called_with_no_arguments_and_injected_value_used() -> None:
    calls: list[int] = []

    def clock() -> float:
        calls.append(1)
        return 100.0

    cache: LRUCache[str, int] = LRUCache(2, clock)
    cache.put("a", 1, ttl=5)
    assert cache.get("a") == 1
    assert calls


def test_clock_equal_values_are_allowed() -> None:
    cache, _ = make()
    cache.put("a", 1, ttl=1)
    assert cache.get("a") == 1
    assert cache.get("a") == 1


def test_clock_returning_int_is_accepted() -> None:
    ticks = iter([0, 5, 10])
    cache: LRUCache[str, int] = LRUCache(2, lambda: next(ticks))
    cache.put("a", 1, ttl=5)  # now=0, expires at 5
    assert cache.get("a") is None  # now=5 -> expired


def test_clock_going_backwards_raises_runtime_error() -> None:
    values = iter([10.0, 5.0])
    cache: LRUCache[str, int] = LRUCache(2, lambda: next(values))
    cache.put("a", 1)
    with pytest.raises(RuntimeError, match="monotonic"):
        cache.get("a")


def test_clock_returning_non_number_raises_type_error() -> None:
    cache: LRUCache[str, int] = LRUCache(2, lambda: "now")  # type: ignore[arg-type,return-value]
    with pytest.raises(TypeError, match="real number"):
        cache.put("a", 1)


def test_clock_returning_bool_raises_type_error() -> None:
    cache: LRUCache[str, int] = LRUCache(2, lambda: True)  # type: ignore[arg-type,return-value]
    with pytest.raises(TypeError, match="real number"):
        cache.get("a")


def test_clock_returning_none_raises_type_error() -> None:
    cache: LRUCache[str, int] = LRUCache(2, lambda: None)  # type: ignore[arg-type,return-value]
    with pytest.raises(TypeError):
        cache.get("a")


@pytest.mark.parametrize("value", [math.nan, math.inf, -math.inf])
def test_clock_returning_non_finite_raises_value_error(value: float) -> None:
    cache: LRUCache[str, int] = LRUCache(2, lambda: value)
    with pytest.raises(ValueError, match="finite"):
        cache.put("a", 1)


def test_clock_failure_propagates() -> None:
    def clock() -> float:
        raise OSError("clock broke")

    cache: LRUCache[str, int] = LRUCache(2, clock)
    with pytest.raises(OSError, match="clock broke"):
        cache.get("a")


# --- constructor validation ------------------------------------------------


@pytest.mark.parametrize("capacity", [0, -1, -100])
def test_non_positive_capacity_raises_value_error(capacity: int) -> None:
    with pytest.raises(ValueError, match="capacity"):
        LRUCache(capacity, FakeClock())


@pytest.mark.parametrize("capacity", [True, False, 1.5, 2.0, "3", None])
def test_non_int_capacity_raises_type_error(capacity: object) -> None:
    with pytest.raises(TypeError, match="capacity"):
        LRUCache(capacity, FakeClock())  # type: ignore[arg-type]


def test_non_callable_clock_raises_type_error() -> None:
    with pytest.raises(TypeError, match="clock"):
        LRUCache(2, 123)  # type: ignore[arg-type]


def test_none_clock_raises_type_error() -> None:
    with pytest.raises(TypeError, match="clock"):
        LRUCache(2, None)  # type: ignore[arg-type]


# --- ttl validation --------------------------------------------------------


@pytest.mark.parametrize("ttl", [0, -1, -0.5])
def test_non_positive_ttl_raises_value_error(ttl: float) -> None:
    cache, _ = make()
    with pytest.raises(ValueError, match="ttl"):
        cache.put("a", 1, ttl=ttl)
    assert "a" not in cache


@pytest.mark.parametrize("ttl", [math.nan, math.inf, -math.inf])
def test_non_finite_ttl_raises_value_error(ttl: float) -> None:
    cache, _ = make()
    with pytest.raises(ValueError, match="ttl"):
        cache.put("a", 1, ttl=ttl)


@pytest.mark.parametrize("ttl", [True, "1", [1], object()])
def test_non_numeric_ttl_raises_type_error(ttl: object) -> None:
    cache, _ = make()
    with pytest.raises(TypeError, match="ttl"):
        cache.put("a", 1, ttl=ttl)  # type: ignore[arg-type]


def test_invalid_ttl_does_not_modify_cache() -> None:
    cache, _ = make(2)
    cache.put("a", 1)
    with pytest.raises(ValueError):
        cache.put("b", 2, ttl=0)
    assert len(cache) == 1
    assert cache.get("a") == 1
    assert "b" not in cache


def test_invalid_ttl_on_full_cache_does_not_evict() -> None:
    cache, _ = make(1)
    cache.put("a", 1)
    with pytest.raises(ValueError):
        cache.put("b", 2, ttl=-1)
    assert cache.get("a") == 1


# --- key handling ----------------------------------------------------------


def test_unhashable_key_raises_type_error_on_put() -> None:
    cache: LRUCache[object, int] = LRUCache(2, FakeClock())
    with pytest.raises(TypeError):
        cache.put([1, 2], 1)  # type: ignore[index]


def test_unhashable_key_raises_type_error_on_get() -> None:
    cache: LRUCache[object, int] = LRUCache(2, FakeClock())
    with pytest.raises(TypeError):
        cache.get([1, 2])  # type: ignore[index]


def test_unhashable_key_raises_type_error_on_contains() -> None:
    cache: LRUCache[object, int] = LRUCache(2, FakeClock())
    with pytest.raises(TypeError):
        [1] in cache  # noqa: B015


def test_tuple_keys_work() -> None:
    cache: LRUCache[tuple[int, int], str] = LRUCache(2, FakeClock())
    cache.put((1, 2), "x")
    assert cache.get((1, 2)) == "x"
