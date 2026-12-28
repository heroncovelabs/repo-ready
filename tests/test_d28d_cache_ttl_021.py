import math
import unittest

from repo_ready.d28d_cache_ttl_021 import (
    CacheRecord,
    CacheStats,
    TTLCache,
    load_records,
)


class FakeClock:
    def __init__(self, now: float = 0.0) -> None:
        self.now = now

    def __call__(self) -> float:
        return self.now

    def advance(self, seconds: float) -> None:
        self.now += seconds


def make_cache(max_size: int = 3, default_ttl: float | None = None) -> tuple[TTLCache, FakeClock]:
    clock = FakeClock()
    return TTLCache(max_size, default_ttl=default_ttl, clock=clock), clock


class TestBasicOperations(unittest.TestCase):
    def test_empty_cache(self) -> None:
        cache, _ = make_cache()
        self.assertEqual(len(cache), 0)
        self.assertEqual(cache.keys(), [])
        self.assertIsNone(cache.get("missing"))
        self.assertEqual(cache.get("missing", "fallback"), "fallback")
        self.assertFalse(cache.delete("missing"))
        self.assertNotIn("missing", cache)

    def test_set_and_get(self) -> None:
        cache, _ = make_cache()
        cache.set("a", 1)
        self.assertEqual(cache.get("a"), 1)
        self.assertIn("a", cache)
        self.assertEqual(len(cache), 1)

    def test_falsy_values_are_hits(self) -> None:
        cache, _ = make_cache()
        cache.set("none", None)
        cache.set("zero", 0)
        self.assertIsNone(cache.get("none", "fallback"))
        self.assertEqual(cache.get("zero", "fallback"), 0)
        self.assertEqual(cache.stats().hits, 2)

    def test_overwrite_replaces_value_without_eviction(self) -> None:
        cache, _ = make_cache(max_size=2)
        cache.set("a", 1)
        cache.set("b", 2)
        cache.set("a", 10)
        self.assertEqual(cache.get("a"), 10)
        self.assertEqual(cache.keys(), ["b", "a"])
        self.assertEqual(cache.stats().evictions, 0)

    def test_delete(self) -> None:
        cache, _ = make_cache()
        cache.set("a", 1)
        self.assertTrue(cache.delete("a"))
        self.assertFalse(cache.delete("a"))
        self.assertNotIn("a", cache)

    def test_clear_keeps_counters(self) -> None:
        cache, _ = make_cache()
        cache.set("a", 1)
        cache.get("a")
        cache.clear()
        self.assertEqual(len(cache), 0)
        self.assertEqual(cache.stats().hits, 1)

    def test_tuple_keys(self) -> None:
        cache, _ = make_cache()
        cache.set(("x", 1), "tuple")
        self.assertEqual(cache.get(("x", 1)), "tuple")


class TestLRUOrdering(unittest.TestCase):
    def test_evicts_least_recently_used(self) -> None:
        cache, _ = make_cache(max_size=2)
        cache.set("a", 1)
        cache.set("b", 2)
        cache.get("a")
        cache.set("c", 3)
        self.assertEqual(cache.keys(), ["a", "c"])
        self.assertIsNone(cache.get("b"))
        self.assertEqual(cache.stats().evictions, 1)

    def test_insertion_order_is_deterministic(self) -> None:
        cache, _ = make_cache(max_size=5)
        for key in ["e", "b", "d", "a", "c"]:
            cache.set(key, key.upper())
        self.assertEqual(cache.keys(), ["e", "b", "d", "a", "c"])

    def test_contains_does_not_change_order_or_counters(self) -> None:
        cache, _ = make_cache(max_size=2)
        cache.set("a", 1)
        cache.set("b", 2)
        self.assertIn("a", cache)
        cache.set("c", 3)
        self.assertEqual(cache.keys(), ["b", "c"])
        stats = cache.stats()
        self.assertEqual((stats.hits, stats.misses), (0, 0))

    def test_max_size_one(self) -> None:
        cache, _ = make_cache(max_size=1)
        cache.set("a", 1)
        cache.set("b", 2)
        self.assertEqual(cache.keys(), ["b"])
        self.assertEqual(cache.stats().evictions, 1)

    def test_size_never_exceeds_limit(self) -> None:
        cache, _ = make_cache(max_size=3)
        for i in range(10):
            cache.set(i, i)
            self.assertLessEqual(len(cache), 3)
        self.assertEqual(cache.keys(), [7, 8, 9])
        self.assertEqual(cache.stats().evictions, 7)


class TestTTL(unittest.TestCase):
    def test_entry_alive_before_expiry(self) -> None:
        cache, clock = make_cache()
        cache.set("a", 1, ttl=10)
        clock.advance(9.999)
        self.assertEqual(cache.get("a"), 1)

    def test_entry_expires_exactly_at_ttl(self) -> None:
        cache, clock = make_cache()
        cache.set("a", 1, ttl=10)
        clock.advance(10)
        self.assertIsNone(cache.get("a"))
        stats = cache.stats()
        self.assertEqual((stats.misses, stats.expirations), (1, 1))

    def test_default_ttl_applies(self) -> None:
        cache, clock = make_cache(default_ttl=5)
        cache.set("a", 1)
        clock.advance(5)
        self.assertNotIn("a", cache)

    def test_explicit_none_ttl_overrides_default(self) -> None:
        cache, clock = make_cache(default_ttl=5)
        cache.set("a", 1, ttl=None)
        clock.advance(1_000_000)
        self.assertEqual(cache.get("a"), 1)

    def test_overwrite_refreshes_ttl(self) -> None:
        cache, clock = make_cache()
        cache.set("a", 1, ttl=10)
        clock.advance(8)
        cache.set("a", 2, ttl=10)
        clock.advance(8)
        self.assertEqual(cache.get("a"), 2)

    def test_get_does_not_extend_ttl(self) -> None:
        cache, clock = make_cache()
        cache.set("a", 1, ttl=10)
        clock.advance(5)
        cache.get("a")
        clock.advance(5)
        self.assertIsNone(cache.get("a"))

    def test_expired_entries_freed_before_lru_eviction(self) -> None:
        cache, clock = make_cache(max_size=2)
        cache.set("old", 1)
        cache.set("short", 2, ttl=1)
        clock.advance(1)
        cache.set("new", 3)
        self.assertEqual(cache.keys(), ["old", "new"])
        stats = cache.stats()
        self.assertEqual((stats.evictions, stats.expirations), (0, 1))

    def test_purge_expired(self) -> None:
        cache, clock = make_cache(max_size=5)
        cache.set("a", 1, ttl=1)
        cache.set("b", 2, ttl=2)
        cache.set("c", 3)
        self.assertEqual(cache.purge_expired(), 0)
        clock.advance(2)
        self.assertEqual(cache.purge_expired(), 2)
        self.assertEqual(cache.keys(), ["c"])

    def test_delete_expired_returns_false(self) -> None:
        cache, clock = make_cache()
        cache.set("a", 1, ttl=1)
        clock.advance(1)
        self.assertFalse(cache.delete("a"))

    def test_fractional_ttl(self) -> None:
        cache, clock = make_cache()
        cache.set("a", 1, ttl=0.5)
        clock.advance(0.25)
        self.assertIn("a", cache)
        clock.advance(0.25)
        self.assertNotIn("a", cache)


class TestStats(unittest.TestCase):
    def test_counters(self) -> None:
        cache, _ = make_cache(max_size=2)
        cache.set("a", 1)
        cache.get("a")
        cache.get("a")
        cache.get("b")
        self.assertEqual(
            cache.stats(),
            CacheStats(hits=2, misses=1, evictions=0, expirations=0, size=1, max_size=2),
        )
        self.assertAlmostEqual(cache.stats().hit_ratio, 2 / 3)

    def test_hit_ratio_without_lookups(self) -> None:
        cache, _ = make_cache()
        self.assertEqual(cache.stats().hit_ratio, 0.0)

    def test_properties(self) -> None:
        cache, _ = make_cache(max_size=4, default_ttl=3)
        self.assertEqual(cache.max_size, 4)
        self.assertEqual(cache.default_ttl, 3.0)


class TestValidation(unittest.TestCase):
    def test_invalid_max_size(self) -> None:
        for bad in (0, -1):
            with self.assertRaises(ValueError):
                TTLCache(bad)
        for bad in (1.5, "3", None, True):
            with self.assertRaises(TypeError):
                TTLCache(bad)  # type: ignore[arg-type]

    def test_invalid_default_ttl(self) -> None:
        for bad in (0, -1, math.inf, math.nan):
            with self.assertRaises(ValueError):
                TTLCache(1, default_ttl=bad)
        for bad in ("5", True):
            with self.assertRaises(TypeError):
                TTLCache(1, default_ttl=bad)  # type: ignore[arg-type]

    def test_invalid_set_ttl(self) -> None:
        cache, _ = make_cache()
        with self.assertRaises(ValueError):
            cache.set("a", 1, ttl=0)
        with self.assertRaises(TypeError):
            cache.set("a", 1, ttl="1")  # type: ignore[arg-type]
        self.assertEqual(len(cache), 0)

    def test_unhashable_keys(self) -> None:
        cache, _ = make_cache()
        for operation in (
            lambda: cache.set([1], 1),
            lambda: cache.get({}),
            lambda: cache.delete({1}),
            lambda: [1] in cache,
            lambda: cache.set((1, [2]), 1),
        ):
            with self.assertRaises(TypeError):
                operation()

    def test_non_callable_clock(self) -> None:
        with self.assertRaises(TypeError):
            TTLCache(1, clock=42)  # type: ignore[arg-type]

    def test_clock_returning_non_number(self) -> None:
        cache = TTLCache(1, clock=lambda: "now")  # type: ignore[arg-type, return-value]
        with self.assertRaises(TypeError):
            cache.get("a")

    def test_clock_returning_nan(self) -> None:
        cache = TTLCache(1, clock=lambda: math.nan)
        with self.assertRaises(ValueError):
            cache.set("a", 1)

    def test_clock_going_backwards(self) -> None:
        clock = FakeClock(10.0)
        cache = TTLCache(1, clock=clock)
        cache.set("a", 1)
        clock.now = 5.0
        with self.assertRaises(ValueError):
            cache.get("a")


class TestLoadRecords(unittest.TestCase):
    def test_loads_in_order(self) -> None:
        cache, clock = make_cache(max_size=2)
        count = load_records(
            cache,
            [CacheRecord("a", 1), CacheRecord("b", 2, ttl=1), CacheRecord("c", 3)],
        )
        self.assertEqual(count, 3)
        self.assertEqual(cache.keys(), ["b", "c"])
        clock.advance(1)
        self.assertEqual(cache.keys(), ["c"])

    def test_empty_records(self) -> None:
        cache, _ = make_cache()
        self.assertEqual(load_records(cache, []), 0)
        self.assertEqual(len(cache), 0)

    def test_accepts_generator(self) -> None:
        cache, _ = make_cache()
        self.assertEqual(load_records(cache, (CacheRecord(i, i) for i in range(2))), 2)

    def test_malformed_record_leaves_cache_untouched(self) -> None:
        malformed = [
            ("a", 1),
            {"key": "a", "value": 1},
            None,
            CacheRecord(["unhashable"], 1),
            CacheRecord("a", 1, ttl=-1),
            CacheRecord("a", 1, ttl="soon"),
        ]
        for bad in malformed:
            cache, _ = make_cache()
            with self.subTest(record=bad):
                with self.assertRaises((TypeError, ValueError)):
                    load_records(cache, [CacheRecord("ok", 1), bad])  # type: ignore[list-item]
                self.assertEqual(len(cache), 0)

    def test_string_records_rejected(self) -> None:
        cache, _ = make_cache()
        with self.assertRaises(TypeError):
            load_records(cache, "abc")  # type: ignore[arg-type]


if __name__ == "__main__":
    unittest.main()
