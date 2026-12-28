from __future__ import annotations

import math

import pytest

from repo_ready.d28d_cache_ttl_101 import CacheStats, ManualClock, TTLCache, load_records


@pytest.fixture
def clock() -> ManualClock:
    return ManualClock()


def make_cache(clock: ManualClock, max_size: int = 3, default_ttl: float | None = 10) -> TTLCache:
    return TTLCache(max_size, default_ttl=default_ttl, clock=clock)


# --- happy paths -----------------------------------------------------------


def test_set_and_get_counts_hits_and_misses(clock):
    cache = make_cache(clock)
    cache.set("a", 1)

    assert cache.get("a") == 1
    assert cache.get("missing") is None
    assert cache.get("missing", "fallback") == "fallback"
    stats = cache.stats()
    assert (stats.hits, stats.misses) == (1, 2)
    assert stats.lookups == 3
    assert stats.hit_ratio == pytest.approx(1 / 3)


def test_falsy_values_are_cached(clock):
    cache = make_cache(clock)
    cache.set("none", None)
    cache.set("zero", 0)

    assert cache.get("none", "default") is None
    assert cache.get("zero") == 0
    assert cache.stats().hits == 2


def test_overwrite_replaces_value_without_eviction(clock):
    cache = make_cache(clock, max_size=2)
    cache.set("a", 1)
    cache.set("b", 2)
    cache.set("a", 3)

    assert cache.get("a") == 3
    assert cache.keys() == ["b", "a"]
    assert cache.stats().evictions == 0


def test_lru_eviction_removes_least_recently_used(clock):
    cache = make_cache(clock, max_size=2)
    cache.set("a", 1)
    cache.set("b", 2)
    cache.get("a")
    cache.set("c", 3)

    assert cache.keys() == ["a", "c"]
    assert "b" not in cache
    assert cache.stats().evictions == 1


def test_keys_ordered_least_to_most_recent(clock):
    cache = make_cache(clock, max_size=5)
    for key in ("x", "y", "z"):
        cache.set(key, key)
    cache.get("x")

    assert cache.keys() == ["y", "z", "x"]


def test_entry_expires_after_ttl(clock):
    cache = make_cache(clock, default_ttl=5)
    cache.set("a", 1)

    clock.advance(4.999)
    assert cache.get("a") == 1
    clock.advance(0.001)
    assert cache.get("a") is None
    stats = cache.stats()
    assert (stats.hits, stats.misses, stats.expirations) == (1, 1, 1)


def test_per_entry_ttl_overrides_default(clock):
    cache = make_cache(clock, default_ttl=10)
    cache.set("short", 1, ttl=1)
    cache.set("forever", 2, ttl=None)
    cache.set("default", 3)

    clock.advance(5)
    assert cache.keys() == ["forever", "default"]
    clock.advance(1000)
    assert cache.keys() == ["forever"]


def test_no_default_ttl_never_expires(clock):
    cache = make_cache(clock, default_ttl=None)
    cache.set("a", 1)
    clock.advance(1e9)

    assert cache.get("a") == 1


def test_overwrite_refreshes_ttl(clock):
    cache = make_cache(clock, default_ttl=5)
    cache.set("a", 1)
    clock.advance(4)
    cache.set("a", 2)
    clock.advance(4)

    assert cache.get("a") == 2


def test_get_does_not_extend_ttl(clock):
    cache = make_cache(clock, default_ttl=5)
    cache.set("a", 1)
    clock.advance(3)
    cache.get("a")
    clock.advance(2)

    assert cache.get("a") is None


def test_expired_entries_are_purged_before_eviction(clock):
    cache = make_cache(clock, max_size=2)
    cache.set("old", 1, ttl=1)
    cache.set("live", 2)
    clock.advance(1)
    cache.set("new", 3)

    assert cache.keys() == ["live", "new"]
    stats = cache.stats()
    assert (stats.evictions, stats.expirations) == (0, 1)


def test_delete_live_expired_and_missing(clock):
    cache = make_cache(clock)
    cache.set("live", 1)
    cache.set("old", 2, ttl=1)
    clock.advance(1)

    assert cache.delete("live") is True
    assert cache.delete("old") is False
    assert cache.delete("missing") is False
    assert len(cache) == 0
    assert cache.stats().expirations == 1


def test_contains_does_not_touch_recency_or_counters(clock):
    cache = make_cache(clock, max_size=2)
    cache.set("a", 1)
    cache.set("b", 2)

    assert "a" in cache
    assert "zzz" not in cache
    cache.set("c", 3)
    assert cache.keys() == ["b", "c"]
    stats = cache.stats()
    assert (stats.hits, stats.misses) == (0, 0)


def test_purge_expired_returns_count(clock):
    cache = make_cache(clock, max_size=5)
    cache.set("a", 1, ttl=1)
    cache.set("b", 2, ttl=2)
    cache.set("c", 3, ttl=None)
    clock.advance(2)

    assert cache.purge_expired() == 2
    assert cache.purge_expired() == 0
    assert cache.keys() == ["c"]


def test_clear_keeps_counters(clock):
    cache = make_cache(clock)
    cache.set("a", 1)
    cache.get("a")
    cache.clear()

    assert len(cache) == 0
    assert cache.get("a") is None
    assert cache.stats() == CacheStats(
        hits=1, misses=1, evictions=0, expirations=0, size=0, max_size=3
    )


def test_stats_snapshot_is_immutable(clock):
    stats = make_cache(clock).stats()

    with pytest.raises(AttributeError):
        stats.hits = 5  # type: ignore[misc]


def test_properties_expose_configuration(clock):
    cache = TTLCache(4, default_ttl=2, clock=clock)

    assert cache.max_size == 4
    assert cache.default_ttl == 2.0


def test_default_clock_is_usable():
    cache = TTLCache(1, default_ttl=60)
    cache.set("a", 1)

    assert cache.get("a") == 1


# --- empty inputs and boundaries -------------------------------------------


def test_empty_cache(clock):
    cache = make_cache(clock)

    assert len(cache) == 0
    assert cache.keys() == []
    assert cache.purge_expired() == 0
    assert cache.delete("a") is False
    assert cache.stats().hit_ratio == 0.0


def test_max_size_one(clock):
    cache = make_cache(clock, max_size=1)
    cache.set("a", 1)
    cache.set("b", 2)

    assert cache.keys() == ["b"]
    assert cache.stats().evictions == 1


def test_tiny_ttl_expires_at_exact_boundary(clock):
    cache = make_cache(clock)
    cache.set("a", 1, ttl=1e-9)

    assert "a" in cache
    clock.advance(1e-9)
    assert "a" not in cache


def test_len_excludes_expired_entries(clock):
    cache = make_cache(clock)
    cache.set("a", 1, ttl=1)
    cache.set("b", 2)
    clock.advance(1)

    assert len(cache) == 1
    assert cache.stats().size == 1


def test_manual_clock_advance():
    clock = ManualClock(start=100)

    assert clock() == 100.0
    assert clock.advance(0) == 100.0
    assert clock.advance(2.5) == 102.5


# --- invalid inputs --------------------------------------------------------


@pytest.mark.parametrize("max_size", [1.5, "3", True, None])
def test_max_size_wrong_type(max_size):
    with pytest.raises(TypeError):
        TTLCache(max_size)  # type: ignore[arg-type]


@pytest.mark.parametrize("max_size", [0, -1])
def test_max_size_out_of_range(max_size):
    with pytest.raises(ValueError):
        TTLCache(max_size)


@pytest.mark.parametrize("ttl", [0, -1, math.inf, math.nan])
def test_invalid_ttl_values(clock, ttl):
    with pytest.raises(ValueError):
        TTLCache(1, default_ttl=ttl, clock=clock)
    with pytest.raises(ValueError):
        make_cache(clock).set("a", 1, ttl=ttl)


@pytest.mark.parametrize("ttl", ["5", True, [1]])
def test_invalid_ttl_types(clock, ttl):
    with pytest.raises(TypeError):
        TTLCache(1, default_ttl=ttl, clock=clock)  # type: ignore[arg-type]
    with pytest.raises(TypeError):
        make_cache(clock).set("a", 1, ttl=ttl)


def test_clock_must_be_callable():
    with pytest.raises(TypeError):
        TTLCache(1, clock=5)  # type: ignore[arg-type]


@pytest.mark.parametrize("reading", ["now", None, math.nan, True])
def test_clock_must_return_finite_number(reading):
    cache = TTLCache(1, clock=lambda: reading)  # type: ignore[arg-type,return-value]

    with pytest.raises(ValueError):
        cache.set("a", 1)


def test_unhashable_keys_rejected(clock):
    cache = make_cache(clock)

    for call in (
        lambda: cache.set(["k"], 1),
        lambda: cache.get(["k"]),
        lambda: cache.delete(["k"]),
        lambda: ["k"] in cache,
    ):
        with pytest.raises(TypeError):
            call()
    assert cache.stats().misses == 0


@pytest.mark.parametrize(
    ("start", "error"), [("0", TypeError), (math.inf, ValueError), (math.nan, ValueError)]
)
def test_manual_clock_invalid_start(start, error):
    with pytest.raises(error):
        ManualClock(start)


@pytest.mark.parametrize(
    ("seconds", "error"), [(-1, ValueError), (math.inf, ValueError), ("1", TypeError), (False, TypeError)]
)
def test_manual_clock_invalid_advance(seconds, error):
    with pytest.raises(error):
        ManualClock().advance(seconds)


# --- load_records ----------------------------------------------------------


def test_load_records_in_order(clock):
    cache = make_cache(clock, max_size=2)
    loaded = load_records(
        cache,
        [
            {"key": "a", "value": 1},
            {"key": "b", "value": 2, "ttl": 1},
            {"key": "c", "value": 3, "ttl": None},
        ],
    )

    assert loaded == 3
    assert cache.keys() == ["b", "c"]
    clock.advance(1)
    assert cache.keys() == ["c"]


def test_load_records_empty(clock):
    cache = make_cache(clock)

    assert load_records(cache, []) == 0
    assert load_records(cache, iter(())) == 0
    assert len(cache) == 0


@pytest.mark.parametrize(
    ("record", "error"),
    [
        ("not a mapping", TypeError),
        (("a", 1), TypeError),
        ({"value": 1}, ValueError),
        ({"key": "a"}, ValueError),
        ({"key": "a", "value": 1, "extra": True}, ValueError),
        ({"key": ["a"], "value": 1}, TypeError),
        ({"key": "a", "value": 1, "ttl": 0}, ValueError),
        ({"key": "a", "value": 1, "ttl": "1"}, TypeError),
    ],
)
def test_load_records_malformed_leaves_cache_untouched(clock, record, error):
    cache = make_cache(clock)

    with pytest.raises(error, match="record 1"):
        load_records(cache, [{"key": "ok", "value": 0}, record])
    assert len(cache) == 0


@pytest.mark.parametrize("records", ["abc", b"abc", {"key": "a", "value": 1}])
def test_load_records_rejects_non_sequence_inputs(clock, records):
    with pytest.raises(TypeError):
        load_records(make_cache(clock), records)  # type: ignore[arg-type]


def test_load_records_requires_cache():
    with pytest.raises(TypeError):
        load_records({}, [])  # type: ignore[arg-type]
