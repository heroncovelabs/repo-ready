import unittest
from dataclasses import FrozenInstanceError

from repo_ready.d28d_cache_ttl_031 import CacheStats, TTLCache, load_records


class FakeClock:
    def __init__(self, now: float = 0.0) -> None:
        self.now = now

    def __call__(self) -> float:
        return self.now

    def advance(self, seconds: float) -> None:
        self.now += seconds


class TestTTLCacheBasics(unittest.TestCase):
    def setUp(self) -> None:
        self.clock = FakeClock(100.0)
        self.cache = TTLCache(3, clock=self.clock)

    def test_empty_cache(self) -> None:
        self.assertEqual(len(self.cache), 0)
        self.assertEqual(self.cache.keys(), [])
        self.assertIsNone(self.cache.get("missing"))
        self.assertEqual(self.cache.get("missing", "fallback"), "fallback")
        self.assertEqual(self.cache.purge_expired(), 0)
        self.assertEqual(self.cache.stats().hit_rate, 0.0)

    def test_set_and_get(self) -> None:
        self.cache.set("a", 1)
        self.assertEqual(self.cache.get("a"), 1)
        self.assertIn("a", self.cache)
        self.assertEqual(len(self.cache), 1)

    def test_overwrite_replaces_value_without_eviction(self) -> None:
        for key in ("a", "b", "c"):
            self.cache.set(key, key)
        self.cache.set("a", "new")
        self.assertEqual(self.cache.peek("a"), "new")
        self.assertEqual(self.cache.keys(), ["b", "c", "a"])
        self.assertEqual(self.cache.stats().evictions, 0)

    def test_falsy_values_are_cached(self) -> None:
        self.cache.set("none", None)
        self.cache.set("zero", 0)
        self.assertIsNone(self.cache.get("none", "default"))
        self.assertEqual(self.cache.get("zero", "default"), 0)
        self.assertEqual(self.cache.stats().hits, 2)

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

    def test_contains_rejects_non_keys_quietly(self) -> None:
        self.assertNotIn(1, self.cache)
        self.assertNotIn("", self.cache)


class TestLRU(unittest.TestCase):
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

    def test_peek_and_contains_do_not_touch_recency_or_counters(self) -> None:
        self.cache.set("a", 1)
        self.cache.set("b", 2)
        self.assertEqual(self.cache.peek("a"), 1)
        self.assertIn("a", self.cache)
        self.cache.set("c", 3)
        self.assertEqual(self.cache.keys(), ["b", "c"])
        stats = self.cache.stats()
        self.assertEqual((stats.hits, stats.misses), (0, 0))

    def test_max_size_one(self) -> None:
        cache = TTLCache(1, clock=self.clock)
        cache.set("a", 1)
        cache.set("b", 2)
        self.assertEqual(cache.keys(), ["b"])
        self.assertIsNone(cache.get("a"))

    def test_expired_entries_are_purged_before_evicting_live_ones(self) -> None:
        self.cache.set("live", 1)
        self.cache.set("short", 2, ttl=5)
        self.clock.advance(5)
        self.cache.set("new", 3)
        self.assertEqual(self.cache.keys(), ["live", "new"])
        stats = self.cache.stats()
        self.assertEqual((stats.evictions, stats.expirations), (0, 1))


class TestTTL(unittest.TestCase):
    def setUp(self) -> None:
        self.clock = FakeClock()
        self.cache = TTLCache(4, clock=self.clock, default_ttl=10)

    def test_entry_live_until_boundary(self) -> None:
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
        self.clock.advance(1)
        self.assertEqual(self.cache.keys(), ["default"])
        self.assertNotIn("short", self.cache)
        self.assertIsNone(self.cache.peek("short"))

    def test_no_ttl_never_expires(self) -> None:
        cache = TTLCache(2, clock=self.clock)
        cache.set("a", 1)
        self.clock.advance(1e9)
        self.assertEqual(cache.get("a"), 1)

    def test_set_refreshes_ttl(self) -> None:
        self.cache.set("a", 1)
        self.clock.advance(8)
        self.cache.set("a", 2)
        self.clock.advance(8)
        self.assertEqual(self.cache.get("a"), 2)

    def test_get_does_not_refresh_ttl(self) -> None:
        self.cache.set("a", 1)
        self.clock.advance(8)
        self.cache.get("a")
        self.clock.advance(2)
        self.assertNotIn("a", self.cache)

    def test_purge_expired_counts(self) -> None:
        self.cache.set("a", 1, ttl=1)
        self.cache.set("b", 2, ttl=2)
        self.cache.set("c", 3)
        self.clock.advance(2)
        self.assertEqual(self.cache.purge_expired(), 2)
        self.assertEqual(self.cache.keys(), ["c"])
        self.assertEqual(self.cache.stats().expirations, 2)

    def test_delete_expired_returns_false(self) -> None:
        self.cache.set("a", 1, ttl=1)
        self.clock.advance(1)
        self.assertFalse(self.cache.delete("a"))

    def test_len_and_stats_exclude_expired(self) -> None:
        self.cache.set("a", 1, ttl=1)
        self.cache.set("b", 2)
        self.clock.advance(1)
        self.assertEqual(len(self.cache), 1)
        self.assertEqual(self.cache.stats().size, 1)


class TestStats(unittest.TestCase):
    def test_counters_and_hit_rate(self) -> None:
        cache = TTLCache(2, clock=FakeClock())
        cache.set("a", 1)
        cache.get("a")
        cache.get("a")
        cache.get("b")
        cache.get("c")
        stats = cache.stats()
        self.assertEqual(
            stats,
            CacheStats(hits=2, misses=2, evictions=0, expirations=0, size=1, max_size=2),
        )
        self.assertEqual(stats.lookups, 4)
        self.assertEqual(stats.hit_rate, 0.5)

    def test_stats_is_frozen(self) -> None:
        stats = TTLCache(1, clock=FakeClock()).stats()
        with self.assertRaises(FrozenInstanceError):
            stats.hits = 5  # type: ignore[misc]


class TestValidation(unittest.TestCase):
    def test_invalid_max_size(self) -> None:
        clock = FakeClock()
        for bad in (0, -1):
            with self.assertRaises(ValueError):
                TTLCache(bad, clock=clock)
        for bad in (True, 1.5, "2", None):
            with self.assertRaises(TypeError):
                TTLCache(bad, clock=clock)  # type: ignore[arg-type]

    def test_invalid_clock(self) -> None:
        with self.assertRaises(TypeError):
            TTLCache(1, clock=5)  # type: ignore[arg-type]

    def test_clock_returning_non_number(self) -> None:
        for bad in ("now", None, float("nan"), float("inf"), True):
            cache = TTLCache(1, clock=lambda bad=bad: bad)
            with self.assertRaises(ValueError):
                cache.get("a")

    def test_invalid_ttl(self) -> None:
        clock = FakeClock()
        cache = TTLCache(1, clock=clock)
        for bad in (0, -1, float("inf"), float("nan")):
            with self.assertRaises(ValueError):
                cache.set("a", 1, ttl=bad)
            with self.assertRaises(ValueError):
                TTLCache(1, clock=clock, default_ttl=bad)
        for bad in ("5", True):
            with self.assertRaises(TypeError):
                cache.set("a", 1, ttl=bad)  # type: ignore[arg-type]
        self.assertEqual(len(cache), 0)

    def test_invalid_keys(self) -> None:
        cache = TTLCache(1, clock=FakeClock())
        with self.assertRaises(ValueError):
            cache.set("", 1)
        for method in (cache.get, cache.peek, cache.delete):
            with self.assertRaises(TypeError):
                method(1)  # type: ignore[arg-type]
        with self.assertRaises(TypeError):
            cache.set(None, 1)  # type: ignore[arg-type]


class TestLoadRecords(unittest.TestCase):
    def setUp(self) -> None:
        self.clock = FakeClock()
        self.cache = TTLCache(2, clock=self.clock)

    def test_loads_in_order_with_eviction(self) -> None:
        records = [
            {"key": "a", "value": 1},
            {"key": "b", "value": 2, "ttl": 5},
            {"key": "c", "value": 3, "ttl": None},
        ]
        self.assertEqual(load_records(self.cache, records), 3)
        self.assertEqual(self.cache.keys(), ["b", "c"])
        self.clock.advance(5)
        self.assertEqual(self.cache.keys(), ["c"])

    def test_empty_records(self) -> None:
        self.assertEqual(load_records(self.cache, []), 0)
        self.assertEqual(len(self.cache), 0)

    def test_malformed_records_leave_cache_unchanged(self) -> None:
        malformed = [
            "not a mapping",
            {"value": 1},
            {"key": "a"},
            {"key": "", "value": 1},
            {"key": 7, "value": 1},
            {"key": "a", "value": 1, "ttl": 0},
            {"key": "a", "value": 1, "ttl": "5"},
            {"key": "a", "value": 1, "extra": True},
        ]
        for bad in malformed:
            with self.subTest(record=bad):
                with self.assertRaises(ValueError):
                    load_records(self.cache, [{"key": "ok", "value": 0}, bad])
                self.assertEqual(len(self.cache), 0)

    def test_rejects_non_cache(self) -> None:
        with self.assertRaises(TypeError):
            load_records({}, [])  # type: ignore[arg-type]


if __name__ == "__main__":
    unittest.main()
