import math
import unittest
from dataclasses import FrozenInstanceError

from repo_ready.d28d_cache_ttl_131 import CacheStats, TTLCache, load_records


class FakeClock:
    def __init__(self, now: float = 0.0) -> None:
        self.now = now

    def __call__(self) -> float:
        return self.now

    def advance(self, seconds: float) -> None:
        self.now += seconds


class TestConstruction(unittest.TestCase):
    def test_empty_cache(self) -> None:
        cache = TTLCache(3, clock=FakeClock())
        self.assertEqual(len(cache), 0)
        self.assertEqual(cache.keys(), [])
        self.assertEqual(
            cache.stats(),
            CacheStats(hits=0, misses=0, evictions=0, expirations=0, size=0, max_entries=3),
        )
        self.assertEqual(cache.stats().hit_ratio, 0.0)

    def test_rejects_invalid_max_entries(self) -> None:
        for bad in (0, -1):
            with self.assertRaises(ValueError):
                TTLCache(bad)
        for bad in (True, 2.0, "3", None):
            with self.assertRaises(TypeError):
                TTLCache(bad)  # type: ignore[arg-type]

    def test_rejects_invalid_default_ttl(self) -> None:
        for bad in (0, -5, math.inf, math.nan):
            with self.assertRaises(ValueError):
                TTLCache(1, default_ttl=bad)
        for bad in (True, "10"):
            with self.assertRaises(TypeError):
                TTLCache(1, default_ttl=bad)  # type: ignore[arg-type]

    def test_rejects_non_callable_clock(self) -> None:
        with self.assertRaises(TypeError):
            TTLCache(1, clock=5)  # type: ignore[arg-type]

    def test_stats_are_frozen(self) -> None:
        stats = TTLCache(1, clock=FakeClock()).stats()
        with self.assertRaises(FrozenInstanceError):
            stats.hits = 1  # type: ignore[misc]


class TestGetSet(unittest.TestCase):
    def setUp(self) -> None:
        self.clock = FakeClock()
        self.cache = TTLCache(3, clock=self.clock)

    def test_set_then_get_counts_hit(self) -> None:
        self.cache.set("a", 1)
        self.assertEqual(self.cache.get("a"), 1)
        stats = self.cache.stats()
        self.assertEqual((stats.hits, stats.misses, stats.size), (1, 0, 1))

    def test_missing_key_counts_miss_and_returns_default(self) -> None:
        self.assertIsNone(self.cache.get("nope"))
        self.assertEqual(self.cache.get("nope", "fallback"), "fallback")
        self.assertEqual(self.cache.stats().misses, 2)

    def test_stores_falsy_values(self) -> None:
        self.cache.set("zero", 0)
        self.cache.set("none", None)
        self.assertEqual(self.cache.get("zero", "d"), 0)
        self.assertIsNone(self.cache.get("none", "d"))
        self.assertEqual(self.cache.stats().hits, 2)

    def test_overwrite_replaces_value_without_eviction(self) -> None:
        self.cache.set("a", 1)
        self.cache.set("a", 2)
        self.assertEqual(self.cache.get("a"), 2)
        self.assertEqual(len(self.cache), 1)
        self.assertEqual(self.cache.stats().evictions, 0)

    def test_hit_ratio(self) -> None:
        self.cache.set("a", 1)
        self.cache.get("a")
        self.cache.get("a")
        self.cache.get("b")
        self.assertAlmostEqual(self.cache.stats().hit_ratio, 2 / 3)

    def test_rejects_invalid_keys(self) -> None:
        with self.assertRaises(ValueError):
            self.cache.set("", 1)
        with self.assertRaises(ValueError):
            self.cache.get("")
        for bad in (1, None, ("a",)):
            with self.assertRaises(TypeError):
                self.cache.set(bad, 1)  # type: ignore[arg-type]
            with self.assertRaises(TypeError):
                self.cache.get(bad)  # type: ignore[arg-type]
            with self.assertRaises(TypeError):
                self.cache.delete(bad)  # type: ignore[arg-type]

    def test_rejects_invalid_ttl_on_set(self) -> None:
        with self.assertRaises(ValueError):
            self.cache.set("a", 1, ttl=0)
        with self.assertRaises(TypeError):
            self.cache.set("a", 1, ttl="5")  # type: ignore[arg-type]
        self.assertEqual(len(self.cache), 0)

    def test_rejects_bad_clock_values(self) -> None:
        self.clock.now = math.nan
        with self.assertRaises(ValueError):
            self.cache.get("a")
        cache = TTLCache(1, clock=lambda: "now")  # type: ignore[arg-type,return-value]
        with self.assertRaises(TypeError):
            cache.set("a", 1)


class TestExpiry(unittest.TestCase):
    def setUp(self) -> None:
        self.clock = FakeClock(100.0)
        self.cache = TTLCache(5, default_ttl=10, clock=self.clock)

    def test_entry_live_just_before_ttl_and_expired_at_ttl(self) -> None:
        self.cache.set("a", 1)
        self.clock.advance(9.999)
        self.assertEqual(self.cache.get("a"), 1)
        self.clock.advance(0.001)
        self.assertIsNone(self.cache.get("a"))
        stats = self.cache.stats()
        self.assertEqual((stats.hits, stats.misses, stats.expirations), (1, 1, 1))
        self.assertEqual(stats.size, 0)

    def test_explicit_ttl_overrides_default(self) -> None:
        self.cache.set("short", 1, ttl=1)
        self.cache.set("forever", 2, ttl=None)
        self.clock.advance(1_000_000)
        self.assertNotIn("short", self.cache)
        self.assertEqual(self.cache.get("forever"), 2)

    def test_no_default_ttl_never_expires(self) -> None:
        cache = TTLCache(1, clock=self.clock)
        cache.set("a", 1)
        self.clock.advance(1e12)
        self.assertEqual(cache.get("a"), 1)

    def test_overwrite_refreshes_ttl(self) -> None:
        self.cache.set("a", 1)
        self.clock.advance(8)
        self.cache.set("a", 2)
        self.clock.advance(8)
        self.assertEqual(self.cache.get("a"), 2)

    def test_contains_does_not_touch_counters_or_order(self) -> None:
        self.cache.set("a", 1)
        self.cache.set("b", 2)
        self.assertIn("a", self.cache)
        self.assertNotIn("zzz", self.cache)
        self.assertNotIn(42, self.cache)
        self.assertEqual(self.cache.keys(), ["a", "b"])
        stats = self.cache.stats()
        self.assertEqual((stats.hits, stats.misses), (0, 0))

    def test_purge_expired(self) -> None:
        self.cache.set("a", 1, ttl=1)
        self.cache.set("b", 2, ttl=5)
        self.cache.set("c", 3, ttl=None)
        self.clock.advance(5)
        self.assertEqual(self.cache.purge_expired(), 2)
        self.assertEqual(self.cache.keys(), ["c"])
        self.assertEqual(self.cache.stats().expirations, 2)
        self.assertEqual(self.cache.purge_expired(), 0)

    def test_keys_skip_expired_entries(self) -> None:
        self.cache.set("a", 1, ttl=1)
        self.cache.set("b", 2)
        self.clock.advance(1)
        self.assertEqual(self.cache.keys(), ["b"])

    def test_delete(self) -> None:
        self.cache.set("a", 1)
        self.assertTrue(self.cache.delete("a"))
        self.assertFalse(self.cache.delete("a"))
        self.cache.set("b", 2, ttl=1)
        self.clock.advance(1)
        self.assertFalse(self.cache.delete("b"))
        self.assertEqual(len(self.cache), 0)


class TestLRUEviction(unittest.TestCase):
    def setUp(self) -> None:
        self.clock = FakeClock()
        self.cache = TTLCache(2, clock=self.clock)

    def test_evicts_least_recently_used(self) -> None:
        self.cache.set("a", 1)
        self.cache.set("b", 2)
        self.cache.get("a")
        self.cache.set("c", 3)
        self.assertEqual(self.cache.keys(), ["a", "c"])
        self.assertEqual(self.cache.stats().evictions, 1)

    def test_overwrite_marks_key_most_recent(self) -> None:
        self.cache.set("a", 1)
        self.cache.set("b", 2)
        self.cache.set("a", 10)
        self.cache.set("c", 3)
        self.assertEqual(self.cache.keys(), ["a", "c"])

    def test_expired_entries_are_purged_before_evicting(self) -> None:
        self.cache.set("old", 1, ttl=1)
        self.cache.set("keep", 2)
        self.clock.advance(1)
        self.cache.set("new", 3)
        self.assertEqual(self.cache.keys(), ["keep", "new"])
        stats = self.cache.stats()
        self.assertEqual((stats.evictions, stats.expirations), (0, 1))

    def test_capacity_one(self) -> None:
        cache = TTLCache(1, clock=self.clock)
        cache.set("a", 1)
        cache.set("b", 2)
        self.assertEqual(cache.keys(), ["b"])
        self.assertIsNone(cache.get("a"))
        self.assertEqual(cache.stats().evictions, 1)

    def test_size_never_exceeds_limit(self) -> None:
        for i in range(10):
            self.cache.set(f"k{i}", i)
            self.assertLessEqual(len(self.cache), 2)
        self.assertEqual(self.cache.keys(), ["k8", "k9"])
        self.assertEqual(self.cache.stats().evictions, 8)

    def test_clear_keeps_counters(self) -> None:
        self.cache.set("a", 1)
        self.cache.get("a")
        self.cache.clear()
        self.assertEqual(len(self.cache), 0)
        self.assertEqual(self.cache.stats().hits, 1)


class TestLoadRecords(unittest.TestCase):
    def setUp(self) -> None:
        self.clock = FakeClock()
        self.cache = TTLCache(3, default_ttl=10, clock=self.clock)

    def test_loads_records_in_order(self) -> None:
        records = [
            {"key": "a", "value": 1},
            {"key": "b", "value": 2, "ttl": 1},
            {"key": "c", "value": 3, "ttl": None},
        ]
        self.assertEqual(load_records(self.cache, records), 3)
        self.assertEqual(self.cache.keys(), ["a", "b", "c"])
        self.clock.advance(1)
        self.assertEqual(self.cache.keys(), ["a", "c"])
        self.clock.advance(9)
        self.assertEqual(self.cache.keys(), ["c"])

    def test_empty_records(self) -> None:
        self.assertEqual(load_records(self.cache, []), 0)
        self.assertEqual(len(self.cache), 0)

    def test_malformed_records_leave_cache_unchanged(self) -> None:
        malformed = [
            ("not a mapping", TypeError),
            ({"value": 1}, ValueError),
            ({"key": "x"}, ValueError),
            ({"key": "x", "value": 1, "extra": True}, ValueError),
            ({"key": "", "value": 1}, ValueError),
            ({"key": 5, "value": 1}, TypeError),
            ({"key": "x", "value": 1, "ttl": -1}, ValueError),
            ({"key": "x", "value": 1, "ttl": "1"}, TypeError),
        ]
        for record, error in malformed:
            with self.subTest(record=record):
                with self.assertRaises(error):
                    load_records(self.cache, [{"key": "ok", "value": 0}, record])
                self.assertEqual(len(self.cache), 0)

    def test_error_names_record_index(self) -> None:
        with self.assertRaisesRegex(ValueError, "record 1 is missing 'value'"):
            load_records(self.cache, [{"key": "a", "value": 1}, {"key": "b"}])

    def test_rejects_non_cache(self) -> None:
        with self.assertRaises(TypeError):
            load_records({}, [])  # type: ignore[arg-type]


if __name__ == "__main__":
    unittest.main()
