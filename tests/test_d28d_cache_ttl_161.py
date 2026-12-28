import dataclasses
import unittest

from repo_ready.d28d_cache_ttl_161 import CacheStats, TTLCache


class FakeClock:
    """Manually advanced clock for deterministic expiry."""

    def __init__(self, now: float = 0.0) -> None:
        self.now = now

    def __call__(self) -> float:
        return self.now

    def advance(self, seconds: float) -> None:
        self.now += seconds


class HappyPathTests(unittest.TestCase):
    def setUp(self) -> None:
        self.clock = FakeClock()
        self.cache = TTLCache(3, clock=self.clock)

    def test_set_and_get(self) -> None:
        self.cache.set("a", 1)
        self.assertEqual(self.cache.get("a"), 1)
        self.assertIn("a", self.cache)
        self.assertEqual(len(self.cache), 1)

    def test_missing_key_returns_default(self) -> None:
        self.assertIsNone(self.cache.get("nope"))
        self.assertEqual(self.cache.get("nope", 42), 42)

    def test_overwrite_replaces_value_without_growing(self) -> None:
        self.cache.set("a", 1)
        self.cache.set("a", 2)
        self.assertEqual(self.cache.get("a"), 2)
        self.assertEqual(len(self.cache), 1)

    def test_falsy_values_are_stored(self) -> None:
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

    def test_set_many(self) -> None:
        self.cache.set_many([("a", 1), ("b", 2, 5)])
        self.assertEqual(self.cache.items(), [("a", 1), ("b", 2)])
        self.clock.advance(5)
        self.assertEqual(self.cache.keys(), ["a"])

    def test_set_many_empty_is_noop(self) -> None:
        self.cache.set_many([])
        self.assertEqual(self.cache.keys(), [])
        self.assertEqual(self.cache.stats(), CacheStats(max_size=3))

    def test_properties(self) -> None:
        cache = TTLCache(2, 1.5, clock=self.clock)
        self.assertEqual(cache.max_size, 2)
        self.assertEqual(cache.default_ttl, 1.5)
        self.assertIsNone(self.cache.default_ttl)


class LruOrderTests(unittest.TestCase):
    def setUp(self) -> None:
        self.clock = FakeClock()
        self.cache = TTLCache(3, clock=self.clock)
        for key in "abc":
            self.cache.set(key, key.upper())

    def test_keys_are_least_to_most_recent(self) -> None:
        self.assertEqual(self.cache.keys(), ["a", "b", "c"])

    def test_get_refreshes_recency(self) -> None:
        self.cache.get("a")
        self.assertEqual(self.cache.keys(), ["b", "c", "a"])

    def test_set_existing_refreshes_recency(self) -> None:
        self.cache.set("a", "A2")
        self.assertEqual(self.cache.keys(), ["b", "c", "a"])

    def test_contains_and_listing_do_not_touch_order_or_stats(self) -> None:
        self.assertIn("a", self.cache)
        self.cache.items()
        len(self.cache)
        self.assertEqual(self.cache.keys(), ["a", "b", "c"])
        stats = self.cache.stats()
        self.assertEqual((stats.hits, stats.misses), (0, 0))

    def test_evicts_least_recently_used(self) -> None:
        self.cache.get("a")
        self.cache.set("d", "D")
        self.assertEqual(self.cache.keys(), ["c", "a", "d"])
        self.assertNotIn("b", self.cache)
        self.assertEqual(self.cache.stats().evictions, 1)

    def test_size_never_exceeds_max(self) -> None:
        for index in range(10):
            self.cache.set(index, index)
            self.assertLessEqual(len(self.cache), 3)
        self.assertEqual(self.cache.keys(), [7, 8, 9])
        self.assertEqual(self.cache.stats().evictions, 10)

    def test_max_size_one(self) -> None:
        cache = TTLCache(1, clock=self.clock)
        cache.set("a", 1)
        cache.set("b", 2)
        self.assertEqual(cache.items(), [("b", 2)])
        self.assertEqual(cache.stats().evictions, 1)


class TtlTests(unittest.TestCase):
    def setUp(self) -> None:
        self.clock = FakeClock(100.0)
        self.cache = TTLCache(3, default_ttl=10, clock=self.clock)

    def test_entry_live_until_boundary(self) -> None:
        self.cache.set("a", 1)
        self.clock.advance(9.999)
        self.assertEqual(self.cache.get("a"), 1)
        self.clock.advance(0.001)
        self.assertIsNone(self.cache.get("a"))
        stats = self.cache.stats()
        self.assertEqual((stats.hits, stats.misses, stats.expirations), (1, 1, 1))

    def test_explicit_ttl_overrides_default(self) -> None:
        self.cache.set("short", 1, ttl=1)
        self.cache.set("default", 2)
        self.clock.advance(1)
        self.assertEqual(self.cache.keys(), ["default"])

    def test_no_default_ttl_never_expires(self) -> None:
        cache = TTLCache(2, clock=self.clock)
        cache.set("a", 1)
        self.clock.advance(1e9)
        self.assertEqual(cache.get("a"), 1)

    def test_get_does_not_extend_ttl(self) -> None:
        self.cache.set("a", 1)
        self.clock.advance(5)
        self.cache.get("a")
        self.clock.advance(5)
        self.assertNotIn("a", self.cache)

    def test_reset_overwrite_restarts_ttl(self) -> None:
        self.cache.set("a", 1)
        self.clock.advance(5)
        self.cache.set("a", 2)
        self.clock.advance(5)
        self.assertEqual(self.cache.get("a"), 2)

    def test_expired_entries_excluded_from_len_and_listing(self) -> None:
        self.cache.set("a", 1, ttl=1)
        self.cache.set("b", 2)
        self.clock.advance(1)
        self.assertEqual(len(self.cache), 1)
        self.assertEqual(self.cache.items(), [("b", 2)])
        self.assertNotIn("a", self.cache)

    def test_delete_expired_returns_false(self) -> None:
        self.cache.set("a", 1, ttl=1)
        self.clock.advance(1)
        self.assertFalse(self.cache.delete("a"))
        self.assertEqual(self.cache.stats().expirations, 1)

    def test_purge_expired(self) -> None:
        self.cache.set("a", 1, ttl=1)
        self.cache.set("b", 2, ttl=2)
        self.cache.set("c", 3)
        self.clock.advance(2)
        self.assertEqual(self.cache.purge_expired(), 2)
        self.assertEqual(self.cache.purge_expired(), 0)
        self.assertEqual(self.cache.keys(), ["c"])
        self.assertEqual(self.cache.stats().expirations, 2)

    def test_full_cache_purges_expired_before_evicting(self) -> None:
        self.cache.set("a", 1)
        self.cache.set("b", 2, ttl=1)
        self.cache.set("c", 3)
        self.clock.advance(1)
        self.cache.set("d", 4)
        self.assertEqual(self.cache.keys(), ["a", "c", "d"])
        stats = self.cache.stats()
        self.assertEqual((stats.evictions, stats.expirations), (0, 1))


class StatsTests(unittest.TestCase):
    def test_initial_stats(self) -> None:
        stats = TTLCache(4, clock=FakeClock()).stats()
        self.assertEqual(stats, CacheStats(max_size=4))
        self.assertEqual(stats.lookups, 0)
        self.assertEqual(stats.hit_rate, 0.0)

    def test_hit_rate(self) -> None:
        cache = TTLCache(4, clock=FakeClock())
        cache.set("a", 1)
        cache.get("a")
        cache.get("a")
        cache.get("a")
        cache.get("b")
        stats = cache.stats()
        self.assertEqual((stats.hits, stats.misses, stats.lookups), (3, 1, 4))
        self.assertEqual(stats.hit_rate, 0.75)
        self.assertEqual(stats.size, 1)

    def test_stats_snapshot_is_frozen(self) -> None:
        stats = TTLCache(1, clock=FakeClock()).stats()
        with self.assertRaises(dataclasses.FrozenInstanceError):
            stats.hits = 5  # type: ignore[misc]

    def test_reset_stats(self) -> None:
        cache = TTLCache(1, clock=FakeClock())
        cache.set("a", 1)
        cache.set("b", 2)
        cache.get("b")
        cache.get("a")
        cache.reset_stats()
        self.assertEqual(cache.stats(), CacheStats(size=1, max_size=1))


class ValidationTests(unittest.TestCase):
    def setUp(self) -> None:
        self.cache = TTLCache(2, clock=FakeClock())

    def test_max_size_type(self) -> None:
        for bad in (2.0, "2", None, True):
            with self.subTest(bad=bad), self.assertRaises(TypeError):
                TTLCache(bad)  # type: ignore[arg-type]

    def test_max_size_range(self) -> None:
        for bad in (0, -1):
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                TTLCache(bad)

    def test_ttl_type(self) -> None:
        for bad in ("1", True, [1]):
            with self.subTest(bad=bad):
                with self.assertRaises(TypeError):
                    TTLCache(1, bad)  # type: ignore[arg-type]
                with self.assertRaises(TypeError):
                    self.cache.set("a", 1, ttl=bad)  # type: ignore[arg-type]

    def test_ttl_range(self) -> None:
        for bad in (0, -1, float("inf"), float("nan")):
            with self.subTest(bad=bad):
                with self.assertRaises(ValueError):
                    TTLCache(1, bad)
                with self.assertRaises(ValueError):
                    self.cache.set("a", 1, ttl=bad)
        self.assertEqual(self.cache.keys(), [])

    def test_clock_must_be_callable(self) -> None:
        with self.assertRaises(TypeError):
            TTLCache(1, clock=5)  # type: ignore[arg-type]

    def test_clock_must_return_number(self) -> None:
        cache = TTLCache(1, clock=lambda: "now")  # type: ignore[arg-type,return-value]
        with self.assertRaises(TypeError):
            cache.set("a", 1)

    def test_unhashable_key(self) -> None:
        with self.assertRaises(TypeError):
            self.cache.set([1], 1)  # type: ignore[arg-type]
        with self.assertRaises(TypeError):
            self.cache.get({})  # type: ignore[arg-type]
        with self.assertRaises(TypeError):
            [] in self.cache  # noqa: B015
        with self.assertRaises(TypeError):
            self.cache.delete(set())  # type: ignore[arg-type]

    def test_set_many_rejects_non_iterables(self) -> None:
        for bad in (None, 5, "ab", b"ab"):
            with self.subTest(bad=bad), self.assertRaises(TypeError):
                self.cache.set_many(bad)  # type: ignore[arg-type]

    def test_set_many_malformed_record_is_atomic(self) -> None:
        malformed = [
            [("a", 1), ["b", 2]],
            [("a", 1), ("b",)],
            [("a", 1), ("b", 2, 3, 4)],
            [("a", 1), "b"],
        ]
        for records in malformed:
            with self.subTest(records=records), self.assertRaises(ValueError):
                self.cache.set_many(records)  # type: ignore[arg-type]
        with self.assertRaises(TypeError):
            self.cache.set_many([("a", 1), ([], 2)])
        with self.assertRaises(ValueError):
            self.cache.set_many([("a", 1), ("b", 2, -1)])
        self.assertEqual(self.cache.keys(), [])


if __name__ == "__main__":
    unittest.main()
