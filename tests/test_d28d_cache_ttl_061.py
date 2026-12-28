import unittest

from repo_ready.d28d_cache_ttl_061 import (
    CacheStats,
    TtlLruCache,
    validate_max_size,
    validate_ttl,
)


class FakeClock:
    def __init__(self, now: float = 0.0) -> None:
        self.now = now

    def __call__(self) -> float:
        return self.now

    def advance(self, seconds: float) -> None:
        self.now += seconds


class TestValidators(unittest.TestCase):
    def test_validate_max_size_accepts_positive_ints(self) -> None:
        self.assertEqual(validate_max_size(1), 1)
        self.assertEqual(validate_max_size(128), 128)

    def test_validate_max_size_rejects_invalid(self) -> None:
        for value in (0, -1, 1.0, True, "3", None):
            with self.subTest(value=value):
                with self.assertRaises(ValueError):
                    validate_max_size(value)

    def test_validate_ttl_accepts_positive_numbers(self) -> None:
        self.assertEqual(validate_ttl(5), 5.0)
        self.assertEqual(validate_ttl(0.5), 0.5)

    def test_validate_ttl_rejects_invalid(self) -> None:
        for value in (0, -1, 0.0, float("nan"), float("inf"), True, "5", None):
            with self.subTest(value=value):
                with self.assertRaises(ValueError):
                    validate_ttl(value)


class TestConstruction(unittest.TestCase):
    def test_rejects_invalid_max_size(self) -> None:
        for value in (0, -3, True, 2.0):
            with self.subTest(value=value):
                with self.assertRaises(ValueError):
                    TtlLruCache(value, FakeClock())

    def test_rejects_non_callable_clock(self) -> None:
        with self.assertRaises(ValueError):
            TtlLruCache(3, 42)  # type: ignore[arg-type]

    def test_rejects_invalid_default_ttl(self) -> None:
        for value in (0, -1, float("nan"), True):
            with self.subTest(value=value):
                with self.assertRaises(ValueError):
                    TtlLruCache(3, FakeClock(), default_ttl=value)

    def test_max_size_property(self) -> None:
        self.assertEqual(TtlLruCache(4, FakeClock()).max_size, 4)

    def test_rejects_non_numeric_clock_result(self) -> None:
        cache: TtlLruCache[str, int] = TtlLruCache(2, lambda: "now")  # type: ignore[arg-type,return-value]
        with self.assertRaises(ValueError):
            cache.get("a")

    def test_rejects_nan_clock_result(self) -> None:
        cache: TtlLruCache[str, int] = TtlLruCache(2, lambda: float("nan"))
        with self.assertRaises(ValueError):
            cache.set("a", 1)


class TestBasicOperations(unittest.TestCase):
    def setUp(self) -> None:
        self.clock = FakeClock()
        self.cache: TtlLruCache[str, int] = TtlLruCache(3, self.clock)

    def test_empty_cache(self) -> None:
        self.assertEqual(len(self.cache), 0)
        self.assertEqual(self.cache.keys(), [])
        self.assertIsNone(self.cache.get("missing"))

    def test_set_and_get(self) -> None:
        self.cache.set("a", 1)
        self.assertEqual(self.cache.get("a"), 1)
        self.assertIn("a", self.cache)
        self.assertEqual(len(self.cache), 1)

    def test_get_returns_default_on_miss(self) -> None:
        self.assertEqual(self.cache.get("nope", "fallback"), "fallback")

    def test_overwrite_replaces_value_without_growing(self) -> None:
        self.cache.set("a", 1)
        self.cache.set("a", 2)
        self.assertEqual(self.cache.get("a"), 2)
        self.assertEqual(len(self.cache), 1)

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

    def test_unhashable_key_rejected(self) -> None:
        with self.assertRaises(ValueError):
            self.cache.set(["x"], 1)  # type: ignore[arg-type]
        with self.assertRaises(ValueError):
            self.cache.get({"x": 1})  # type: ignore[arg-type]
        with self.assertRaises(ValueError):
            self.cache.delete(["x"])  # type: ignore[arg-type]

    def test_invalid_ttl_on_set_rejected(self) -> None:
        for ttl in (0, -2, float("inf"), True):
            with self.subTest(ttl=ttl):
                with self.assertRaises(ValueError):
                    self.cache.set("a", 1, ttl=ttl)  # type: ignore[arg-type]


class TestLruEviction(unittest.TestCase):
    def test_evicts_least_recently_used(self) -> None:
        cache: TtlLruCache[str, int] = TtlLruCache(2, FakeClock())
        cache.set("a", 1)
        cache.set("b", 2)
        cache.set("c", 3)
        self.assertNotIn("a", cache)
        self.assertEqual(cache.keys(), ["b", "c"])
        self.assertEqual(cache.stats().evictions, 1)

    def test_get_refreshes_recency(self) -> None:
        cache: TtlLruCache[str, int] = TtlLruCache(2, FakeClock())
        cache.set("a", 1)
        cache.set("b", 2)
        cache.get("a")
        cache.set("c", 3)
        self.assertIn("a", cache)
        self.assertNotIn("b", cache)

    def test_overwrite_refreshes_recency(self) -> None:
        cache: TtlLruCache[str, int] = TtlLruCache(2, FakeClock())
        cache.set("a", 1)
        cache.set("b", 2)
        cache.set("a", 10)
        cache.set("c", 3)
        self.assertEqual(cache.keys(), ["a", "c"])

    def test_size_one_cache(self) -> None:
        cache: TtlLruCache[str, int] = TtlLruCache(1, FakeClock())
        cache.set("a", 1)
        cache.set("b", 2)
        self.assertEqual(cache.keys(), ["b"])
        self.assertEqual(cache.stats().evictions, 1)

    def test_keys_ordered_least_to_most_recent(self) -> None:
        cache: TtlLruCache[str, int] = TtlLruCache(3, FakeClock())
        for key in ("x", "y", "z"):
            cache.set(key, 0)
        cache.get("x")
        self.assertEqual(cache.keys(), ["y", "z", "x"])

    def test_never_exceeds_max_size(self) -> None:
        cache: TtlLruCache[int, int] = TtlLruCache(5, FakeClock())
        for i in range(50):
            cache.set(i, i)
            self.assertLessEqual(len(cache), 5)
        self.assertEqual(cache.keys(), [45, 46, 47, 48, 49])
        self.assertEqual(cache.stats().evictions, 45)


class TestTtl(unittest.TestCase):
    def test_entry_expires_at_deadline_boundary(self) -> None:
        clock = FakeClock(100)
        cache: TtlLruCache[str, int] = TtlLruCache(4, clock)
        cache.set("a", 1, ttl=10)
        clock.advance(9)
        self.assertEqual(cache.get("a"), 1)
        clock.advance(1)
        self.assertIsNone(cache.get("a"))

    def test_expired_get_counts_miss_and_expiration(self) -> None:
        clock = FakeClock()
        cache: TtlLruCache[str, int] = TtlLruCache(4, clock)
        cache.set("a", 1, ttl=1)
        clock.advance(2)
        self.assertIsNone(cache.get("a"))
        stats = cache.stats()
        self.assertEqual((stats.hits, stats.misses, stats.expirations), (0, 1, 1))
        self.assertEqual(stats.size, 0)

    def test_contains_respects_expiry(self) -> None:
        clock = FakeClock()
        cache: TtlLruCache[str, int] = TtlLruCache(4, clock)
        cache.set("a", 1, ttl=5)
        clock.advance(5)
        self.assertNotIn("a", cache)

    def test_keys_excludes_expired(self) -> None:
        clock = FakeClock()
        cache: TtlLruCache[str, int] = TtlLruCache(4, clock)
        cache.set("short", 1, ttl=1)
        cache.set("long", 2, ttl=100)
        cache.set("forever", 3)
        clock.advance(2)
        self.assertEqual(cache.keys(), ["long", "forever"])

    def test_len_purges_expired(self) -> None:
        clock = FakeClock()
        cache: TtlLruCache[str, int] = TtlLruCache(4, clock)
        cache.set("a", 1, ttl=1)
        cache.set("b", 2, ttl=1)
        cache.set("c", 3)
        clock.advance(1)
        self.assertEqual(len(cache), 1)
        self.assertEqual(cache.stats().expirations, 2)

    def test_default_ttl_applies_when_ttl_omitted(self) -> None:
        clock = FakeClock()
        cache: TtlLruCache[str, int] = TtlLruCache(4, clock, default_ttl=3)
        cache.set("a", 1)
        cache.set("b", 2, ttl=10)
        clock.advance(3)
        self.assertNotIn("a", cache)
        self.assertIn("b", cache)

    def test_no_ttl_never_expires(self) -> None:
        clock = FakeClock()
        cache: TtlLruCache[str, int] = TtlLruCache(4, clock)
        cache.set("a", 1)
        clock.advance(1e12)
        self.assertEqual(cache.get("a"), 1)

    def test_overwrite_resets_deadline(self) -> None:
        clock = FakeClock()
        cache: TtlLruCache[str, int] = TtlLruCache(4, clock)
        cache.set("a", 1, ttl=5)
        clock.advance(4)
        cache.set("a", 2, ttl=5)
        clock.advance(4)
        self.assertEqual(cache.get("a"), 2)

    def test_overwrite_without_ttl_clears_deadline(self) -> None:
        clock = FakeClock()
        cache: TtlLruCache[str, int] = TtlLruCache(4, clock, default_ttl=None)
        cache.set("a", 1, ttl=5)
        cache.set("a", 2)
        clock.advance(100)
        self.assertEqual(cache.get("a"), 2)

    def test_expired_entries_free_room_before_eviction(self) -> None:
        clock = FakeClock()
        cache: TtlLruCache[str, int] = TtlLruCache(2, clock)
        cache.set("a", 1, ttl=1)
        cache.set("b", 2)
        clock.advance(1)
        cache.set("c", 3)
        self.assertEqual(cache.keys(), ["b", "c"])
        self.assertEqual(cache.stats().evictions, 0)
        self.assertEqual(cache.stats().expirations, 1)


class TestStats(unittest.TestCase):
    def test_hit_and_miss_counters(self) -> None:
        cache: TtlLruCache[str, int] = TtlLruCache(4, FakeClock())
        cache.set("a", 1)
        cache.get("a")
        cache.get("a")
        cache.get("b")
        stats = cache.stats()
        self.assertEqual((stats.hits, stats.misses), (2, 1))

    def test_contains_does_not_count_as_hit_or_miss(self) -> None:
        cache: TtlLruCache[str, int] = TtlLruCache(4, FakeClock())
        cache.set("a", 1)
        _ = "a" in cache
        _ = "b" in cache
        stats = cache.stats()
        self.assertEqual((stats.hits, stats.misses), (0, 0))

    def test_stats_snapshot_is_frozen(self) -> None:
        cache: TtlLruCache[str, int] = TtlLruCache(4, FakeClock())
        stats = cache.stats()
        self.assertIsInstance(stats, CacheStats)
        with self.assertRaises(AttributeError):
            stats.hits = 9  # type: ignore[misc]

    def test_stats_reports_size_and_max_size(self) -> None:
        cache: TtlLruCache[str, int] = TtlLruCache(3, FakeClock())
        cache.set("a", 1)
        stats = cache.stats()
        self.assertEqual(stats.size, 1)
        self.assertEqual(stats.max_size, 3)

    def test_empty_stats(self) -> None:
        stats = TtlLruCache(2, FakeClock()).stats()
        self.assertEqual(
            stats,
            CacheStats(hits=0, misses=0, evictions=0, expirations=0, size=0, max_size=2),
        )


class TestDeterminism(unittest.TestCase):
    def test_same_script_yields_same_stats(self) -> None:
        def run() -> CacheStats:
            clock = FakeClock()
            cache: TtlLruCache[int, int] = TtlLruCache(3, clock, default_ttl=5)
            for i in range(10):
                cache.set(i % 4, i)
                cache.get(i % 3)
                clock.advance(1)
            return cache.stats()

        self.assertEqual(run(), run())


if __name__ == "__main__":
    unittest.main()
