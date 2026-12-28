import unittest
from dataclasses import FrozenInstanceError

from repo_ready.d28d_cache_ttl_001 import CacheStats, LRUTTLCache


class FakeClock:
    def __init__(self, now: float = 0.0) -> None:
        self.now = now

    def __call__(self) -> float:
        return self.now


class TestConstruction(unittest.TestCase):
    def test_valid_construction(self) -> None:
        cache = LRUTTLCache(3, clock=FakeClock())
        self.assertEqual(cache.max_size, 3)
        self.assertEqual(len(cache), 0)

    def test_rejects_invalid_max_size(self) -> None:
        for size in (0, -1, 2.0, True, "3", None):
            with self.subTest(size=size):
                with self.assertRaises(ValueError):
                    LRUTTLCache(size, clock=FakeClock())  # type: ignore[arg-type]

    def test_rejects_invalid_default_ttl(self) -> None:
        for ttl in (-1, True, "5", float("nan")):
            with self.subTest(ttl=ttl):
                with self.assertRaises(ValueError):
                    LRUTTLCache(2, default_ttl=ttl, clock=FakeClock())  # type: ignore[arg-type]

    def test_rejects_non_callable_clock(self) -> None:
        with self.assertRaises(ValueError):
            LRUTTLCache(2, clock=5)  # type: ignore[arg-type]

    def test_clock_is_keyword_only(self) -> None:
        with self.assertRaises(TypeError):
            LRUTTLCache(2, None, FakeClock())  # type: ignore[misc]

    def test_clock_must_return_number(self) -> None:
        cache = LRUTTLCache(2, clock=lambda: "now")  # type: ignore[arg-type,return-value]
        with self.assertRaises(ValueError):
            cache.get("a")


class TestGetAndPut(unittest.TestCase):
    def test_put_then_get_is_hit(self) -> None:
        cache = LRUTTLCache(2, clock=FakeClock())
        cache.put("a", 1)
        self.assertEqual(cache.get("a"), 1)
        self.assertEqual(cache.stats().hits, 1)
        self.assertEqual(cache.stats().misses, 0)

    def test_missing_key_returns_default_and_counts_miss(self) -> None:
        cache = LRUTTLCache(2, clock=FakeClock())
        self.assertIsNone(cache.get("x"))
        self.assertEqual(cache.get("x", "fallback"), "fallback")
        self.assertEqual(cache.stats().misses, 2)
        self.assertEqual(cache.stats().hits, 0)

    def test_overwrite_updates_value_without_growing(self) -> None:
        cache = LRUTTLCache(2, clock=FakeClock())
        cache.put("a", 1)
        cache.put("a", 2)
        self.assertEqual(cache.get("a"), 2)
        self.assertEqual(len(cache), 1)
        self.assertEqual(cache.stats().evictions, 0)

    def test_falsy_values_are_hits(self) -> None:
        cache = LRUTTLCache(3, clock=FakeClock())
        cache.put("zero", 0)
        cache.put("none", None)
        self.assertEqual(cache.get("zero", "d"), 0)
        self.assertIsNone(cache.get("none", "d"))
        self.assertEqual(cache.stats().hits, 2)

    def test_rejects_unhashable_key(self) -> None:
        cache = LRUTTLCache(2, clock=FakeClock())
        with self.assertRaises(ValueError):
            cache.put([1], "v")  # type: ignore[arg-type]
        with self.assertRaises(ValueError):
            cache.get({})  # type: ignore[arg-type]

    def test_valid_get_after_refused_put_is_unaffected(self) -> None:
        cache = LRUTTLCache(2, clock=FakeClock())
        cache.put("a", 1)
        with self.assertRaises(ValueError):
            cache.put([1], "bad")  # type: ignore[arg-type]
        self.assertEqual(cache.get("a"), 1)
        self.assertEqual(len(cache), 1)
        self.assertEqual(cache.stats().evictions, 0)
        self.assertEqual(cache.stats().hits, 1)

    def test_rejects_invalid_per_entry_ttl(self) -> None:
        cache = LRUTTLCache(2, clock=FakeClock())
        for ttl in (-0.5, False, "1"):
            with self.subTest(ttl=ttl):
                with self.assertRaises(ValueError):
                    cache.put("a", 1, ttl=ttl)  # type: ignore[arg-type]


class TestLRUEviction(unittest.TestCase):
    def test_evicts_least_recently_used(self) -> None:
        cache = LRUTTLCache(2, clock=FakeClock())
        cache.put("a", 1)
        cache.put("b", 2)
        cache.put("c", 3)
        self.assertNotIn("a", cache)
        self.assertIn("b", cache)
        self.assertIn("c", cache)
        self.assertEqual(cache.stats().evictions, 1)

    def test_get_refreshes_recency(self) -> None:
        cache = LRUTTLCache(2, clock=FakeClock())
        cache.put("a", 1)
        cache.put("b", 2)
        cache.get("a")
        cache.put("c", 3)
        self.assertIn("a", cache)
        self.assertNotIn("b", cache)

    def test_put_refreshes_recency(self) -> None:
        cache = LRUTTLCache(2, clock=FakeClock())
        cache.put("a", 1)
        cache.put("b", 2)
        cache.put("a", 10)
        cache.put("c", 3)
        self.assertEqual(cache.get("a"), 10)
        self.assertNotIn("b", cache)

    def test_size_never_exceeds_max(self) -> None:
        cache = LRUTTLCache(3, clock=FakeClock())
        for i in range(10):
            cache.put(i, i)
        self.assertEqual(len(cache), 3)
        self.assertEqual(cache.stats().evictions, 7)
        self.assertEqual([k for k in range(10) if k in cache], [7, 8, 9])

    def test_max_size_one(self) -> None:
        cache = LRUTTLCache(1, clock=FakeClock())
        cache.put("a", 1)
        cache.put("b", 2)
        self.assertNotIn("a", cache)
        self.assertEqual(cache.get("b"), 2)
        self.assertEqual(cache.stats().evictions, 1)

    def test_expired_entries_freed_before_evicting_live_ones(self) -> None:
        clock = FakeClock()
        cache = LRUTTLCache(2, clock=clock)
        cache.put("short", 1, ttl=5)
        cache.put("long", 2)
        clock.now = 10
        cache.put("new", 3)
        self.assertIn("long", cache)
        self.assertIn("new", cache)
        self.assertEqual(cache.stats().evictions, 0)
        self.assertEqual(cache.stats().expirations, 1)


class TestTTL(unittest.TestCase):
    def test_entry_alive_before_expiry(self) -> None:
        clock = FakeClock(100)
        cache = LRUTTLCache(2, default_ttl=10, clock=clock)
        cache.put("a", 1)
        clock.now = 109.5
        self.assertEqual(cache.get("a"), 1)

    def test_entry_expires_exactly_at_boundary(self) -> None:
        clock = FakeClock(100)
        cache = LRUTTLCache(2, default_ttl=10, clock=clock)
        cache.put("a", 1)
        clock.now = 110
        self.assertIsNone(cache.get("a"))
        self.assertEqual(cache.stats().expirations, 1)
        self.assertEqual(cache.stats().misses, 1)
        self.assertEqual(len(cache), 0)

    def test_zero_ttl_expires_immediately(self) -> None:
        clock = FakeClock(5)
        cache = LRUTTLCache(2, clock=clock)
        cache.put("a", 1, ttl=0)
        self.assertIsNone(cache.get("a"))
        self.assertEqual(cache.stats().expirations, 1)

    def test_per_entry_ttl_overrides_default(self) -> None:
        clock = FakeClock(0)
        cache = LRUTTLCache(3, default_ttl=100, clock=clock)
        cache.put("a", 1, ttl=5)
        cache.put("b", 2)
        clock.now = 50
        self.assertIsNone(cache.get("a"))
        self.assertEqual(cache.get("b"), 2)

    def test_none_ttl_means_no_expiry(self) -> None:
        clock = FakeClock(0)
        cache = LRUTTLCache(2, clock=clock)
        cache.put("a", 1)
        clock.now = 10**9
        self.assertEqual(cache.get("a"), 1)
        self.assertEqual(cache.stats().expirations, 0)

    def test_overwrite_resets_ttl(self) -> None:
        clock = FakeClock(0)
        cache = LRUTTLCache(2, default_ttl=10, clock=clock)
        cache.put("a", 1)
        clock.now = 8
        cache.put("a", 2)
        clock.now = 15
        self.assertEqual(cache.get("a"), 2)

    def test_float_ttl_supported(self) -> None:
        clock = FakeClock(0)
        cache = LRUTTLCache(2, clock=clock)
        cache.put("a", 1, ttl=0.5)
        clock.now = 0.49
        self.assertEqual(cache.get("a"), 1)
        clock.now = 0.5
        self.assertIsNone(cache.get("a"))

    def test_contains_respects_expiry_without_counting(self) -> None:
        clock = FakeClock(0)
        cache = LRUTTLCache(2, clock=clock)
        cache.put("a", 1, ttl=3)
        self.assertIn("a", cache)
        clock.now = 3
        self.assertNotIn("a", cache)
        self.assertEqual(cache.stats().hits, 0)
        self.assertEqual(cache.stats().misses, 0)

    def test_expired_entry_not_counted_as_eviction(self) -> None:
        clock = FakeClock(0)
        cache = LRUTTLCache(1, clock=clock)
        cache.put("a", 1, ttl=1)
        clock.now = 2
        cache.put("b", 2)
        self.assertEqual(cache.stats().evictions, 0)
        self.assertEqual(cache.stats().expirations, 1)


class TestDeleteClearStats(unittest.TestCase):
    def test_delete_existing_and_missing(self) -> None:
        cache = LRUTTLCache(2, clock=FakeClock())
        cache.put("a", 1)
        self.assertTrue(cache.delete("a"))
        self.assertFalse(cache.delete("a"))
        self.assertEqual(len(cache), 0)

    def test_delete_rejects_unhashable_key(self) -> None:
        cache = LRUTTLCache(2, clock=FakeClock())
        with self.assertRaises(ValueError):
            cache.delete(["x"])  # type: ignore[arg-type]

    def test_clear_keeps_counters(self) -> None:
        cache = LRUTTLCache(2, clock=FakeClock())
        cache.put("a", 1)
        cache.get("a")
        cache.get("missing")
        cache.clear()
        stats = cache.stats()
        self.assertEqual(len(cache), 0)
        self.assertEqual((stats.hits, stats.misses), (1, 1))

    def test_stats_snapshot(self) -> None:
        clock = FakeClock(0)
        cache = LRUTTLCache(2, clock=clock)
        cache.put("a", 1)
        cache.put("b", 2, ttl=1)
        cache.put("c", 3)
        cache.get("a")
        cache.get("b")
        clock.now = 1
        cache.get("b")
        # "a" was evicted by "c" (LRU), so get("a") misses; "b" hits at t=0
        # and expires at t=1, which is a second miss; only "c" remains.
        self.assertEqual(
            cache.stats(),
            CacheStats(hits=1, misses=2, evictions=1, expirations=1, size=1, max_size=2),
        )

    def test_stats_is_frozen(self) -> None:
        stats = LRUTTLCache(2, clock=FakeClock()).stats()
        with self.assertRaises(FrozenInstanceError):
            stats.hits = 5  # type: ignore[misc]

    def test_len_counts_unpurged_expired_entries(self) -> None:
        clock = FakeClock(0)
        cache = LRUTTLCache(3, clock=clock)
        cache.put("a", 1, ttl=1)
        clock.now = 5
        self.assertEqual(len(cache), 1)
        self.assertEqual(cache.stats().size, 1)


if __name__ == "__main__":
    unittest.main()
