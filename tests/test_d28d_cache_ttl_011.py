import math
import unittest
from dataclasses import FrozenInstanceError

from repo_ready.d28d_cache_ttl_011 import (
    CacheEntry,
    CacheStats,
    ManualClock,
    TTLCache,
    build_cache,
)


class TestManualClock(unittest.TestCase):
    def test_advance_moves_time_forward(self) -> None:
        clock = ManualClock(10)
        self.assertEqual(clock(), 10.0)
        self.assertEqual(clock.advance(2.5), 12.5)
        self.assertEqual(clock.advance(0), 12.5)

    def test_rejects_invalid_values(self) -> None:
        with self.assertRaises(TypeError):
            ManualClock("0")  # type: ignore[arg-type]
        with self.assertRaises(ValueError):
            ManualClock(math.nan)
        clock = ManualClock()
        with self.assertRaises(ValueError):
            clock.advance(-1)
        with self.assertRaises(TypeError):
            clock.advance(True)  # type: ignore[arg-type]


class TestTTLCacheBasics(unittest.TestCase):
    def setUp(self) -> None:
        self.clock = ManualClock()
        self.cache = TTLCache(max_size=3, default_ttl=10, clock=self.clock)

    def test_empty_cache(self) -> None:
        self.assertEqual(len(self.cache), 0)
        self.assertEqual(self.cache.keys(), [])
        self.assertIsNone(self.cache.get("missing"))
        self.assertEqual(self.cache.get("missing", "fallback"), "fallback")
        self.assertEqual(self.cache.stats().hit_rate, 0.0)
        self.assertEqual(self.cache.purge_expired(), 0)

    def test_set_and_get_counts_hits_and_misses(self) -> None:
        self.cache.set("a", 1)
        self.assertEqual(self.cache.get("a"), 1)
        self.assertEqual(self.cache.get("a"), 1)
        self.assertIsNone(self.cache.get("b"))
        stats = self.cache.stats()
        self.assertEqual((stats.hits, stats.misses, stats.lookups), (2, 1, 3))
        self.assertAlmostEqual(stats.hit_rate, 2 / 3)

    def test_stored_none_is_a_hit(self) -> None:
        self.cache.set("a", None)
        self.assertEqual(self.cache.get("a", "fallback"), None)
        self.assertEqual(self.cache.stats().hits, 1)

    def test_overwrite_replaces_value_and_refreshes_ttl(self) -> None:
        self.cache.set("a", 1)
        self.clock.advance(8)
        self.cache.set("a", 2)
        self.clock.advance(8)
        self.assertEqual(self.cache.get("a"), 2)
        self.assertEqual(len(self.cache), 1)

    def test_contains_does_not_touch_counters_or_order(self) -> None:
        self.cache.set("a", 1)
        self.cache.set("b", 2)
        self.assertIn("a", self.cache)
        self.assertNotIn("z", self.cache)
        self.assertNotIn(42, self.cache)
        self.assertNotIn("", self.cache)
        self.assertEqual(self.cache.keys(), ["a", "b"])
        stats = self.cache.stats()
        self.assertEqual((stats.hits, stats.misses), (0, 0))

    def test_delete(self) -> None:
        self.cache.set("a", 1)
        self.assertTrue(self.cache.delete("a"))
        self.assertFalse(self.cache.delete("a"))
        self.assertNotIn("a", self.cache)

    def test_clear_keeps_counters(self) -> None:
        self.cache.set("a", 1)
        self.cache.get("a")
        self.cache.clear()
        self.assertEqual(len(self.cache), 0)
        self.assertEqual(self.cache.stats().hits, 1)

    def test_properties(self) -> None:
        self.assertEqual(self.cache.max_size, 3)
        self.assertEqual(self.cache.default_ttl, 10.0)


class TestTTLExpiry(unittest.TestCase):
    def setUp(self) -> None:
        self.clock = ManualClock()
        self.cache = TTLCache(max_size=5, default_ttl=10, clock=self.clock)

    def test_entry_live_just_before_ttl_and_expired_at_boundary(self) -> None:
        self.cache.set("a", 1)
        self.clock.advance(9.999)
        self.assertEqual(self.cache.get("a"), 1)
        self.clock.advance(0.001)
        self.assertIsNone(self.cache.get("a"))
        stats = self.cache.stats()
        self.assertEqual((stats.hits, stats.misses, stats.expirations), (1, 1, 1))

    def test_per_entry_ttl_overrides_default(self) -> None:
        self.cache.set("short", 1, ttl=1)
        self.cache.set("default", 2)
        self.clock.advance(5)
        self.assertEqual(self.cache.keys(), ["default"])

    def test_no_default_ttl_never_expires(self) -> None:
        cache = TTLCache(max_size=2, clock=self.clock)
        cache.set("a", 1)
        self.clock.advance(1e9)
        self.assertEqual(cache.get("a"), 1)

    def test_purge_expired_counts_and_preserves_order(self) -> None:
        self.cache.set("a", 1, ttl=1)
        self.cache.set("b", 2)
        self.cache.set("c", 3, ttl=2)
        self.cache.set("d", 4)
        self.clock.advance(3)
        self.assertEqual(self.cache.purge_expired(), 2)
        self.assertEqual(self.cache.keys(), ["b", "d"])
        self.assertEqual(self.cache.stats().expirations, 2)

    def test_delete_expired_returns_false(self) -> None:
        self.cache.set("a", 1, ttl=1)
        self.clock.advance(1)
        self.assertFalse(self.cache.delete("a"))
        self.assertNotIn("a", self.cache)


class TestLRUEviction(unittest.TestCase):
    def setUp(self) -> None:
        self.clock = ManualClock()
        self.cache = TTLCache(max_size=2, clock=self.clock)

    def test_evicts_least_recently_used(self) -> None:
        self.cache.set("a", 1)
        self.cache.set("b", 2)
        self.cache.get("a")
        self.cache.set("c", 3)
        self.assertEqual(self.cache.keys(), ["a", "c"])
        self.assertEqual(self.cache.stats().evictions, 1)

    def test_overwrite_at_capacity_does_not_evict(self) -> None:
        self.cache.set("a", 1)
        self.cache.set("b", 2)
        self.cache.set("a", 10)
        self.assertEqual(self.cache.keys(), ["b", "a"])
        self.assertEqual(self.cache.stats().evictions, 0)

    def test_expired_entries_are_dropped_before_evicting(self) -> None:
        self.cache.set("old", 1, ttl=1)
        self.cache.set("keep", 2)
        self.clock.advance(1)
        self.cache.set("new", 3)
        self.assertEqual(self.cache.keys(), ["keep", "new"])
        stats = self.cache.stats()
        self.assertEqual((stats.evictions, stats.expirations), (0, 1))

    def test_size_one_cache(self) -> None:
        cache = TTLCache(max_size=1, clock=self.clock)
        cache.set("a", 1)
        cache.set("b", 2)
        self.assertEqual(cache.keys(), ["b"])
        self.assertEqual(cache.stats(), CacheStats(0, 0, 1, 0, 1, 1))


class TestValidation(unittest.TestCase):
    def test_invalid_max_size(self) -> None:
        for bad in (0, -1):
            with self.assertRaises(ValueError):
                TTLCache(max_size=bad)
        for bad in (True, 1.5, "2", None):
            with self.assertRaises(TypeError):
                TTLCache(max_size=bad)  # type: ignore[arg-type]

    def test_invalid_default_ttl(self) -> None:
        for bad in (0, -5, math.inf, math.nan):
            with self.assertRaises(ValueError):
                TTLCache(max_size=1, default_ttl=bad)
        for bad in ("10", False):
            with self.assertRaises(TypeError):
                TTLCache(max_size=1, default_ttl=bad)  # type: ignore[arg-type]

    def test_invalid_clock(self) -> None:
        with self.assertRaises(TypeError):
            TTLCache(max_size=1, clock=5)  # type: ignore[arg-type]
        cache = TTLCache(max_size=1, clock=lambda: "now")  # type: ignore[arg-type,return-value]
        with self.assertRaises(TypeError):
            cache.get("a")

    def test_invalid_keys(self) -> None:
        cache = TTLCache(max_size=1, clock=ManualClock())
        for method in (cache.get, cache.delete):
            with self.assertRaises(TypeError):
                method(1)  # type: ignore[arg-type]
            with self.assertRaises(ValueError):
                method("")
        with self.assertRaises(TypeError):
            cache.set(None, 1)  # type: ignore[arg-type]
        with self.assertRaises(ValueError):
            cache.set("", 1)

    def test_invalid_entry_ttl(self) -> None:
        cache = TTLCache(max_size=1, clock=ManualClock())
        with self.assertRaises(ValueError):
            cache.set("a", 1, ttl=0)
        with self.assertRaises(TypeError):
            cache.set("a", 1, ttl="1")  # type: ignore[arg-type]
        self.assertEqual(cache.keys(), [])


class TestDataclasses(unittest.TestCase):
    def test_frozen(self) -> None:
        entry = CacheEntry(value=1, expires_at=5.0)
        with self.assertRaises(FrozenInstanceError):
            entry.value = 2  # type: ignore[misc]
        stats = CacheStats(1, 1, 0, 0, 0, 1)
        with self.assertRaises(FrozenInstanceError):
            stats.hits = 3  # type: ignore[misc]

    def test_entry_expiry(self) -> None:
        self.assertFalse(CacheEntry(1, None).is_expired(1e12))
        self.assertFalse(CacheEntry(1, 5.0).is_expired(4.99))
        self.assertTrue(CacheEntry(1, 5.0).is_expired(5.0))


class TestBuildCache(unittest.TestCase):
    def test_loads_records_in_order(self) -> None:
        clock = ManualClock()
        cache = build_cache(
            [
                {"key": "a", "value": 1},
                {"key": "b", "value": 2, "ttl": 1},
                {"key": "c", "value": 3},
            ],
            max_size=2,
            default_ttl=10,
            clock=clock,
        )
        self.assertEqual(cache.keys(), ["b", "c"])
        clock.advance(1)
        self.assertEqual(cache.keys(), ["c"])

    def test_empty_records(self) -> None:
        cache = build_cache([], max_size=1, clock=ManualClock())
        self.assertEqual(len(cache), 0)

    def test_rejects_non_iterable_of_mappings(self) -> None:
        for bad in ("abc", b"abc", {"key": "a", "value": 1}):
            with self.assertRaises(TypeError):
                build_cache(bad, max_size=1)  # type: ignore[arg-type]

    def test_malformed_records(self) -> None:
        cases = [
            ([["a", 1]], TypeError, "record 0 must be a mapping"),
            ([{"key": "a"}], ValueError, "record 0 is missing fields: ['value']"),
            ([{"key": "a", "value": 1, "extra": 0}], ValueError, "record 0 has unknown fields"),
            ([{"key": "a", "value": 1}, {"key": 2, "value": 1}], TypeError, "record 1: key"),
            ([{"key": "a", "value": 1, "ttl": -1}], ValueError, "record 0: ttl"),
        ]
        for records, exc_type, message in cases:
            with self.subTest(records=records):
                with self.assertRaises(exc_type) as ctx:
                    build_cache(records, max_size=2, clock=ManualClock())
                self.assertIn(message, str(ctx.exception))


if __name__ == "__main__":
    unittest.main()
