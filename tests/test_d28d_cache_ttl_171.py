import unittest

from repo_ready.d28d_cache_ttl_171 import CacheStats, TTLLRUCache


class FakeClock:
    def __init__(self, now: float = 0) -> None:
        self.now = now

    def __call__(self) -> float:
        return self.now


def make(max_size: int = 3, default_ttl=None, now=0) -> tuple[TTLLRUCache, FakeClock]:
    clock = FakeClock(now)
    return TTLLRUCache(max_size, default_ttl=default_ttl, clock=clock), clock


class TestConstruction(unittest.TestCase):
    def test_defaults(self) -> None:
        cache = TTLLRUCache(4)
        self.assertEqual(cache.max_size, 4)
        self.assertIsNone(cache.default_ttl)
        self.assertEqual(len(cache), 0)

    def test_max_size_must_be_int(self) -> None:
        for bad in (0, -1):
            with self.subTest(value=bad), self.assertRaises(ValueError):
                TTLLRUCache(bad)
        for bad in (True, 2.0, "3", None):
            with self.subTest(value=bad), self.assertRaises(TypeError):
                TTLLRUCache(bad)

    def test_default_ttl_validated(self) -> None:
        with self.assertRaises(ValueError):
            TTLLRUCache(1, default_ttl=0)
        with self.assertRaises(ValueError):
            TTLLRUCache(1, default_ttl=-1.5)
        with self.assertRaises(ValueError):
            TTLLRUCache(1, default_ttl=float("nan"))
        with self.assertRaises(ValueError):
            TTLLRUCache(1, default_ttl=float("inf"))
        with self.assertRaises(TypeError):
            TTLLRUCache(1, default_ttl="5")
        with self.assertRaises(TypeError):
            TTLLRUCache(1, default_ttl=True)

    def test_clock_must_be_callable(self) -> None:
        with self.assertRaises(TypeError):
            TTLLRUCache(1, clock=42)

    def test_default_clock_is_monotonic_and_usable(self) -> None:
        cache = TTLLRUCache(2)
        cache.set("a", 1)
        self.assertEqual(cache.get("a"), 1)


class TestBasicOperations(unittest.TestCase):
    def test_set_get_and_default(self) -> None:
        cache, _ = make()
        cache.set("a", 1)
        self.assertEqual(cache.get("a"), 1)
        self.assertIsNone(cache.get("missing"))
        self.assertEqual(cache.get("missing", "fallback"), "fallback")

    def test_none_and_falsy_values_are_stored(self) -> None:
        cache, _ = make()
        cache.set("none", None)
        cache.set("zero", 0)
        cache.set("empty", "")
        self.assertIn("none", cache)
        self.assertEqual(cache.get("zero", "x"), 0)
        self.assertEqual(cache.get("empty", "x"), "")

    def test_overwrite_replaces_value(self) -> None:
        cache, _ = make()
        cache.set("a", 1)
        cache.set("a", 2)
        self.assertEqual(len(cache), 1)
        self.assertEqual(cache.get("a"), 2)

    def test_delete(self) -> None:
        cache, _ = make()
        cache.set("a", 1)
        self.assertTrue(cache.delete("a"))
        self.assertFalse(cache.delete("a"))
        self.assertNotIn("a", cache)

    def test_clear_keeps_counters(self) -> None:
        cache, _ = make()
        cache.set("a", 1)
        cache.get("a")
        cache.clear()
        self.assertEqual(len(cache), 0)
        self.assertEqual(cache.stats().hits, 1)

    def test_contains_and_iter(self) -> None:
        cache, _ = make()
        cache.set("a", 1)
        cache.set("b", 2)
        self.assertIn("a", cache)
        self.assertNotIn("z", cache)
        self.assertEqual(list(cache), ["a", "b"])

    def test_tuple_keys_are_supported(self) -> None:
        cache, _ = make()
        cache.set(("x", 1), "v")
        self.assertEqual(cache.get(("x", 1)), "v")


class TestLRUEviction(unittest.TestCase):
    def test_evicts_least_recently_used(self) -> None:
        cache, _ = make(max_size=2)
        cache.set("a", 1)
        cache.set("b", 2)
        cache.set("c", 3)
        self.assertNotIn("a", cache)
        self.assertEqual(cache.keys(), ["b", "c"])
        self.assertEqual(cache.stats().evictions, 1)

    def test_get_refreshes_recency(self) -> None:
        cache, _ = make(max_size=2)
        cache.set("a", 1)
        cache.set("b", 2)
        cache.get("a")
        cache.set("c", 3)
        self.assertNotIn("b", cache)
        self.assertEqual(cache.keys(), ["a", "c"])

    def test_overwrite_refreshes_recency(self) -> None:
        cache, _ = make(max_size=2)
        cache.set("a", 1)
        cache.set("b", 2)
        cache.set("a", 10)
        cache.set("c", 3)
        self.assertEqual(cache.keys(), ["a", "c"])
        self.assertEqual(cache.stats().evictions, 1)

    def test_contains_does_not_refresh_recency(self) -> None:
        cache, _ = make(max_size=2)
        cache.set("a", 1)
        cache.set("b", 2)
        self.assertIn("a", cache)
        cache.set("c", 3)
        self.assertNotIn("a", cache)

    def test_size_one_cache(self) -> None:
        cache, _ = make(max_size=1)
        cache.set("a", 1)
        cache.set("b", 2)
        self.assertEqual(cache.keys(), ["b"])
        self.assertEqual(cache.stats().evictions, 1)

    def test_keys_order_is_deterministic(self) -> None:
        cache, _ = make(max_size=5)
        for k in "edcba":
            cache.set(k, k)
        cache.get("c")
        self.assertEqual(cache.keys(), ["e", "d", "b", "a", "c"])


class TestTTL(unittest.TestCase):
    def test_entry_alive_before_deadline(self) -> None:
        cache, clock = make(default_ttl=10)
        cache.set("a", 1)
        clock.now = 9.999
        self.assertEqual(cache.get("a"), 1)

    def test_boundary_counts_as_expired(self) -> None:
        cache, clock = make(default_ttl=10)
        cache.set("a", 1)
        clock.now = 10
        self.assertNotIn("a", cache)
        self.assertIsNone(cache.get("a"))

    def test_per_entry_ttl_overrides_default(self) -> None:
        cache, clock = make(default_ttl=10)
        cache.set("short", 1, ttl=2)
        cache.set("long", 2, ttl=100)
        clock.now = 5
        self.assertNotIn("short", cache)
        self.assertEqual(cache.get("long"), 2)

    def test_no_ttl_never_expires(self) -> None:
        cache, clock = make()
        cache.set("a", 1)
        clock.now = 10**12
        self.assertEqual(cache.get("a"), 1)

    def test_int_ttl_and_large_int_clock(self) -> None:
        cache, clock = make(now=10**30)
        cache.set("a", 1, ttl=5)
        clock.now = 10**30 + 4
        self.assertEqual(cache.get("a"), 1)
        clock.now = 10**30 + 5
        self.assertIsNone(cache.get("a"))

    def test_overwrite_resets_deadline(self) -> None:
        cache, clock = make(default_ttl=10)
        cache.set("a", 1)
        clock.now = 8
        cache.set("a", 2)
        clock.now = 12
        self.assertEqual(cache.get("a"), 2)

    def test_expired_get_counts_as_expiration_and_miss(self) -> None:
        cache, clock = make(default_ttl=1)
        cache.set("a", 1)
        clock.now = 1
        cache.get("a")
        stats = cache.stats()
        self.assertEqual((stats.expirations, stats.misses, stats.hits), (1, 1, 0))
        self.assertEqual(len(cache), 0)

    def test_delete_of_expired_entry_returns_false(self) -> None:
        cache, clock = make(default_ttl=1)
        cache.set("a", 1)
        clock.now = 2
        self.assertFalse(cache.delete("a"))
        self.assertEqual(cache.stats().expirations, 1)

    def test_purge_expired_returns_count(self) -> None:
        cache, clock = make(max_size=5)
        cache.set("a", 1, ttl=1)
        cache.set("b", 2, ttl=3)
        cache.set("c", 3)
        clock.now = 2
        self.assertEqual(cache.purge_expired(), 1)
        self.assertEqual(cache.keys(), ["b", "c"])
        self.assertEqual(cache.purge_expired(), 0)

    def test_expired_entries_purged_before_lru_eviction(self) -> None:
        cache, clock = make(max_size=2)
        cache.set("a", 1, ttl=1)
        cache.set("b", 2)
        clock.now = 5
        cache.set("c", 3)
        stats = cache.stats()
        self.assertEqual((stats.expirations, stats.evictions), (1, 0))
        self.assertEqual(cache.keys(), ["b", "c"])

    def test_keys_skips_expired_without_mutating(self) -> None:
        cache, clock = make()
        cache.set("a", 1, ttl=1)
        clock.now = 1
        self.assertEqual(cache.keys(), [])
        self.assertEqual(len(cache), 1)
        self.assertEqual(cache.stats().expirations, 0)

    def test_invalid_per_entry_ttl(self) -> None:
        cache, _ = make()
        for bad in (0, -1, float("nan"), float("inf")):
            with self.subTest(ttl=bad), self.assertRaises(ValueError):
                cache.set("a", 1, ttl=bad)
        for bad in (True, "1", [1]):
            with self.subTest(ttl=bad), self.assertRaises(TypeError):
                cache.set("a", 1, ttl=bad)

    def test_huge_int_ttl_is_accepted(self) -> None:
        cache, _ = make()
        cache.set("a", 1, ttl=10**400)
        self.assertEqual(cache.get("a"), 1)


class TestClockValidation(unittest.TestCase):
    def test_clock_returning_non_number(self) -> None:
        cache = TTLLRUCache(2, clock=lambda: "now")
        with self.assertRaises(TypeError):
            cache.get("a")

    def test_clock_returning_bool(self) -> None:
        cache = TTLLRUCache(2, clock=lambda: True)
        with self.assertRaises(TypeError):
            cache.set("a", 1)

    def test_clock_returning_non_finite(self) -> None:
        cache = TTLLRUCache(2, clock=lambda: float("nan"))
        with self.assertRaises(ValueError):
            cache.set("a", 1)

    def test_clock_returning_none(self) -> None:
        cache = TTLLRUCache(2, clock=lambda: None)
        with self.assertRaises(TypeError):
            cache.keys()


class TestKeyValidation(unittest.TestCase):
    def test_unhashable_keys_rejected(self) -> None:
        cache, _ = make()
        bad_keys = [[1], {"a": 1}, {1}, ("x", [1])]
        for bad in bad_keys:
            with self.subTest(key=bad):
                with self.assertRaises(TypeError):
                    cache.set(bad, 1)
                with self.assertRaises(TypeError):
                    cache.get(bad)
                with self.assertRaises(TypeError):
                    cache.delete(bad)
                with self.assertRaises(TypeError):
                    _ = bad in cache

    def test_failed_validation_leaves_state_unchanged(self) -> None:
        cache, _ = make(max_size=1)
        cache.set("a", 1)
        with self.assertRaises(TypeError):
            cache.set([1], 2)
        with self.assertRaises(ValueError):
            cache.set("b", 2, ttl=0)
        self.assertEqual(cache.keys(), ["a"])
        self.assertEqual(cache.stats().evictions, 0)


class TestStats(unittest.TestCase):
    def test_counters_track_hits_and_misses(self) -> None:
        cache, _ = make()
        cache.set("a", 1)
        cache.get("a")
        cache.get("a")
        cache.get("b")
        stats = cache.stats()
        self.assertEqual((stats.hits, stats.misses), (2, 1))
        self.assertEqual(stats.lookups, 3)
        self.assertAlmostEqual(stats.hit_rate, 2 / 3)

    def test_hit_rate_before_lookup_is_zero(self) -> None:
        cache, _ = make()
        self.assertEqual(cache.stats().hit_rate, 0.0)

    def test_contains_does_not_change_counters(self) -> None:
        cache, _ = make()
        cache.set("a", 1)
        _ = "a" in cache
        _ = "b" in cache
        stats = cache.stats()
        self.assertEqual((stats.hits, stats.misses), (0, 0))

    def test_stats_snapshot_fields(self) -> None:
        cache, _ = make(max_size=7)
        cache.set("a", 1)
        stats = cache.stats()
        self.assertIsInstance(stats, CacheStats)
        self.assertEqual((stats.size, stats.max_size), (1, 7))

    def test_stats_is_frozen(self) -> None:
        stats = make()[0].stats()
        with self.assertRaises(AttributeError):
            stats.hits = 5  # type: ignore[misc]

    def test_cache_stats_validates_fields(self) -> None:
        with self.assertRaises(TypeError):
            CacheStats(hits=True, misses=0, expirations=0, evictions=0, size=0, max_size=1)
        with self.assertRaises(ValueError):
            CacheStats(hits=-1, misses=0, expirations=0, evictions=0, size=0, max_size=1)
        with self.assertRaises(ValueError):
            CacheStats(hits=0, misses=0, expirations=0, evictions=0, size=0, max_size=0)


if __name__ == "__main__":
    unittest.main()
