import unittest
from dataclasses import FrozenInstanceError

from repo_ready.d28d_cache_ttl_111 import CacheStats, LRUTTLCache


class FakeClock:
    def __init__(self, now: float = 0.0) -> None:
        self.now = now

    def __call__(self) -> float:
        return self.now

    def advance(self, seconds: float) -> None:
        self.now += seconds


class TestConstruction(unittest.TestCase):
    def test_defaults(self) -> None:
        cache = LRUTTLCache(3, clock=FakeClock())
        self.assertEqual(cache.max_size, 3)
        self.assertIsNone(cache.default_ttl)
        self.assertEqual(len(cache), 0)

    def test_rejects_bad_max_size(self) -> None:
        for bad in (0, -1, 1.5, "3", True, None):
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                LRUTTLCache(bad, clock=FakeClock())  # type: ignore[arg-type]

    def test_rejects_bad_default_ttl(self) -> None:
        for bad in (0, -2.0, float("inf"), float("nan"), "5", True):
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                LRUTTLCache(2, default_ttl=bad, clock=FakeClock())  # type: ignore[arg-type]

    def test_rejects_non_callable_clock(self) -> None:
        with self.assertRaises(ValueError):
            LRUTTLCache(2, clock=None)  # type: ignore[arg-type]

    def test_clock_is_keyword_only(self) -> None:
        with self.assertRaises(TypeError):
            LRUTTLCache(2, None, FakeClock())  # type: ignore[misc]


class TestBasicOperations(unittest.TestCase):
    def test_put_then_get_counts_hit(self) -> None:
        cache = LRUTTLCache(2, clock=FakeClock())
        cache.put("a", 1)
        self.assertEqual(cache.get("a"), 1)
        self.assertEqual((cache.hits, cache.misses), (1, 0))

    def test_miss_returns_default_and_counts(self) -> None:
        cache = LRUTTLCache(2, clock=FakeClock())
        self.assertIsNone(cache.get("nope"))
        self.assertEqual(cache.get("nope", "fallback"), "fallback")
        self.assertEqual((cache.hits, cache.misses), (0, 2))

    def test_overwrite_replaces_value_without_growing(self) -> None:
        cache = LRUTTLCache(2, clock=FakeClock())
        cache.put("a", 1)
        cache.put("a", 2)
        self.assertEqual(len(cache), 1)
        self.assertEqual(cache.get("a"), 2)

    def test_contains_does_not_count(self) -> None:
        cache = LRUTTLCache(2, clock=FakeClock())
        cache.put("a", 1)
        self.assertIn("a", cache)
        self.assertNotIn("b", cache)
        self.assertEqual((cache.hits, cache.misses), (0, 0))

    def test_delete(self) -> None:
        cache = LRUTTLCache(2, clock=FakeClock())
        cache.put("a", 1)
        self.assertTrue(cache.delete("a"))
        self.assertFalse(cache.delete("a"))
        self.assertEqual(len(cache), 0)

    def test_clear_keeps_counters(self) -> None:
        cache = LRUTTLCache(2, clock=FakeClock())
        cache.put("a", 1)
        cache.get("a")
        cache.clear()
        self.assertEqual(len(cache), 0)
        self.assertEqual(cache.hits, 1)

    def test_unhashable_key_rejected(self) -> None:
        cache = LRUTTLCache(2, clock=FakeClock())
        with self.assertRaises(ValueError):
            cache.put(["list"], 1)
        with self.assertRaises(ValueError):
            cache.get({"d": 1})
        with self.assertRaises(ValueError):
            cache.delete([1])


class TestAwkwardInputs(unittest.TestCase):
    def test_tuple_key_containing_list_rejected(self) -> None:
        cache = LRUTTLCache(2, clock=FakeClock())
        with self.assertRaises(ValueError):
            cache.put(("a", ["b"]), 1)

    def test_tuple_key_of_hashables_accepted(self) -> None:
        cache = LRUTTLCache(2, clock=FakeClock())
        cache.put(("a", 1), "x")
        self.assertEqual(cache.get(("a", 1)), "x")

    def test_falsy_stored_value_is_a_hit(self) -> None:
        cache = LRUTTLCache(2, clock=FakeClock())
        cache.put("zero", 0)
        cache.put("none", None)
        self.assertEqual(cache.get("zero", "default"), 0)
        self.assertIsNone(cache.get("none", "default"))
        self.assertEqual((cache.hits, cache.misses), (2, 0))

    def test_refused_put_leaves_cache_unchanged(self) -> None:
        cache = LRUTTLCache(1, clock=FakeClock())
        cache.put("a", 1)
        with self.assertRaises(ValueError):
            cache.put("b", 2, ttl=-1)
        self.assertEqual(cache.get("a"), 1)
        self.assertNotIn("b", cache)
        self.assertEqual(cache.evictions, 0)

    def test_failed_clock_read_then_recovery(self) -> None:
        state = {"value": float("nan")}
        cache = LRUTTLCache(2, clock=lambda: state["value"])
        with self.assertRaises(ValueError):
            cache.put("a", 1)
        self.assertEqual(len(cache), 0)
        state["value"] = 5.0
        cache.put("a", 1)
        self.assertEqual(cache.get("a"), 1)

    def test_integer_ttl_and_clock_values_work(self) -> None:
        clock = FakeClock(0)
        cache = LRUTTLCache(2, default_ttl=3, clock=clock)
        cache.put("a", 1)
        clock.now = 3
        self.assertNotIn("a", cache)


class TestTTL(unittest.TestCase):
    def test_entry_alive_before_expiry_and_expired_at_boundary(self) -> None:
        clock = FakeClock(100.0)
        cache = LRUTTLCache(4, default_ttl=10, clock=clock)
        cache.put("a", "v")
        clock.advance(9.999)
        self.assertEqual(cache.get("a"), "v")
        clock.now = 110.0  # exactly stored_at + ttl
        self.assertIsNone(cache.get("a"))
        self.assertEqual(cache.expirations, 1)
        self.assertEqual(cache.misses, 1)
        self.assertEqual(len(cache), 0)

    def test_per_entry_ttl_overrides_default(self) -> None:
        clock = FakeClock()
        cache = LRUTTLCache(4, default_ttl=100, clock=clock)
        cache.put("short", 1, ttl=5)
        cache.put("long", 2)
        clock.now = 5
        self.assertNotIn("short", cache)
        self.assertIn("long", cache)

    def test_ttl_none_means_default_and_no_default_means_forever(self) -> None:
        clock = FakeClock()
        cache = LRUTTLCache(4, clock=clock)
        cache.put("forever", 1)
        clock.now = 1e12
        self.assertEqual(cache.get("forever"), 1)

    def test_rejects_bad_put_ttl(self) -> None:
        cache = LRUTTLCache(4, clock=FakeClock())
        for bad in (0, -1, float("inf"), "1", False):
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                cache.put("a", 1, ttl=bad)  # type: ignore[arg-type]

    def test_put_refreshes_expiry(self) -> None:
        clock = FakeClock()
        cache = LRUTTLCache(4, default_ttl=10, clock=clock)
        cache.put("a", 1)
        clock.now = 8
        cache.put("a", 2)
        clock.now = 15
        self.assertEqual(cache.get("a"), 2)

    def test_purge_removes_only_expired(self) -> None:
        clock = FakeClock()
        cache = LRUTTLCache(4, clock=clock)
        cache.put("a", 1, ttl=5)
        cache.put("b", 2, ttl=50)
        cache.put("c", 3)
        clock.now = 10
        self.assertEqual(cache.purge(), 1)
        self.assertEqual(len(cache), 2)
        self.assertEqual(cache.expirations, 1)

    def test_invalid_clock_value_rejected(self) -> None:
        cache = LRUTTLCache(2, clock=lambda: float("nan"))
        with self.assertRaises(ValueError):
            cache.put("a", 1)
        cache2 = LRUTTLCache(2, clock=lambda: "now")  # type: ignore[arg-type,return-value]
        with self.assertRaises(ValueError):
            cache2.get("a")


class TestLRUEviction(unittest.TestCase):
    def test_evicts_least_recently_used(self) -> None:
        cache = LRUTTLCache(2, clock=FakeClock())
        cache.put("a", 1)
        cache.put("b", 2)
        cache.get("a")  # a becomes most recent
        cache.put("c", 3)  # evicts b
        self.assertIn("a", cache)
        self.assertNotIn("b", cache)
        self.assertIn("c", cache)
        self.assertEqual(cache.evictions, 1)
        self.assertEqual(len(cache), 2)

    def test_eviction_order_is_insertion_order_without_access(self) -> None:
        cache = LRUTTLCache(2, clock=FakeClock())
        cache.put("a", 1)
        cache.put("b", 2)
        cache.put("c", 3)
        cache.put("d", 4)
        self.assertEqual([k for k in ("a", "b", "c", "d") if k in cache], ["c", "d"])
        self.assertEqual(cache.evictions, 2)

    def test_overwrite_does_not_evict(self) -> None:
        cache = LRUTTLCache(2, clock=FakeClock())
        cache.put("a", 1)
        cache.put("b", 2)
        cache.put("a", 10)
        self.assertEqual(cache.evictions, 0)
        self.assertEqual(cache.get("a"), 10)

    def test_expired_entries_purged_before_live_eviction(self) -> None:
        clock = FakeClock()
        cache = LRUTTLCache(2, clock=clock)
        cache.put("old", 1, ttl=5)
        cache.put("live", 2)
        clock.now = 10
        cache.put("new", 3)
        self.assertIn("live", cache)
        self.assertIn("new", cache)
        self.assertEqual(cache.evictions, 0)
        self.assertEqual(cache.expirations, 1)

    def test_max_size_one(self) -> None:
        cache = LRUTTLCache(1, clock=FakeClock())
        cache.put("a", 1)
        cache.put("b", 2)
        self.assertEqual(list(k for k in ("a", "b") if k in cache), ["b"])
        self.assertEqual(cache.evictions, 1)


class TestStats(unittest.TestCase):
    def test_counters_snapshot(self) -> None:
        clock = FakeClock()
        cache = LRUTTLCache(2, default_ttl=10, clock=clock)
        cache.put("a", 1)
        cache.put("b", 2)
        cache.get("a")  # hit
        cache.get("zzz")  # miss
        cache.put("c", 3)  # evicts b
        clock.now = 10
        cache.get("a")  # expired: miss + expiration
        self.assertEqual(
            cache.stats(),
            CacheStats(size=1, max_size=2, hits=1, misses=2, expirations=1, evictions=1),
        )

    def test_stats_is_frozen(self) -> None:
        stats = LRUTTLCache(2, clock=FakeClock()).stats()
        with self.assertRaises(FrozenInstanceError):
            stats.hits = 5  # type: ignore[misc]

    def test_empty_cache_stats(self) -> None:
        self.assertEqual(
            LRUTTLCache(3, clock=FakeClock()).stats(),
            CacheStats(size=0, max_size=3, hits=0, misses=0, expirations=0, evictions=0),
        )


if __name__ == "__main__":
    unittest.main()
