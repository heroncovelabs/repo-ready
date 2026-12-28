import unittest

from repo_ready.d28d_cache_ttl_041 import CacheStats, TTLCache, build_cache


class FakeClock:
    """Deterministic clock advanced by hand."""

    def __init__(self, now: float = 0.0) -> None:
        self.now = now

    def __call__(self) -> float:
        return self.now

    def advance(self, delta: float) -> None:
        self.now += delta


def make_cache(max_size: int = 3, **kwargs) -> tuple[TTLCache, FakeClock]:
    clock = FakeClock()
    return TTLCache(max_size, clock=clock, **kwargs), clock


class HappyPathTests(unittest.TestCase):
    def test_set_and_get(self) -> None:
        cache, _ = make_cache()
        cache.set("a", 1)
        self.assertEqual(cache.get("a"), 1)
        self.assertIn("a", cache)
        self.assertEqual(len(cache), 1)

    def test_missing_key_returns_default(self) -> None:
        cache, _ = make_cache()
        self.assertIsNone(cache.get("x"))
        self.assertEqual(cache.get("x", "fallback"), "fallback")

    def test_overwrite_replaces_value_without_growing(self) -> None:
        cache, _ = make_cache()
        cache.set("a", 1)
        cache.set("a", 2)
        self.assertEqual(cache.get("a"), 2)
        self.assertEqual(len(cache), 1)

    def test_falsy_values_are_hits(self) -> None:
        cache, _ = make_cache()
        cache.set("none", None)
        cache.set("zero", 0)
        self.assertIsNone(cache.get("none", "default"))
        self.assertEqual(cache.get("zero", "default"), 0)
        self.assertEqual(cache.stats().hits, 2)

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

    def test_properties(self) -> None:
        cache, _ = make_cache(5, default_ttl=10)
        self.assertEqual(cache.max_size, 5)
        self.assertEqual(cache.default_ttl, 10.0)

    def test_default_clock_works(self) -> None:
        cache = TTLCache(2, default_ttl=3600)
        cache.set("a", 1)
        self.assertEqual(cache.get("a"), 1)


class LruTests(unittest.TestCase):
    def test_evicts_least_recently_used(self) -> None:
        cache, _ = make_cache(2)
        cache.set("a", 1)
        cache.set("b", 2)
        cache.set("c", 3)
        self.assertEqual(cache.keys(), ["b", "c"])
        self.assertEqual(cache.stats().evictions, 1)

    def test_get_refreshes_recency(self) -> None:
        cache, _ = make_cache(2)
        cache.set("a", 1)
        cache.set("b", 2)
        cache.get("a")
        cache.set("c", 3)
        self.assertEqual(cache.keys(), ["a", "c"])

    def test_overwrite_refreshes_recency(self) -> None:
        cache, _ = make_cache(2)
        cache.set("a", 1)
        cache.set("b", 2)
        cache.set("a", 10)
        cache.set("c", 3)
        self.assertEqual(cache.keys(), ["a", "c"])

    def test_contains_and_keys_do_not_touch_recency(self) -> None:
        cache, _ = make_cache(2)
        cache.set("a", 1)
        cache.set("b", 2)
        self.assertIn("a", cache)
        cache.keys()
        cache.set("c", 3)
        self.assertEqual(cache.keys(), ["b", "c"])
        self.assertEqual(cache.stats().lookups, 0)

    def test_max_size_one(self) -> None:
        cache, _ = make_cache(1)
        cache.set("a", 1)
        cache.set("b", 2)
        self.assertEqual(cache.keys(), ["b"])
        self.assertIsNone(cache.get("a"))

    def test_keys_order_is_deterministic(self) -> None:
        cache, _ = make_cache(5)
        for key in ["e", "c", "a", "d", "b"]:
            cache.set(key, key)
        self.assertEqual(cache.keys(), ["e", "c", "a", "d", "b"])

    def test_expired_entries_freed_before_eviction(self) -> None:
        cache, clock = make_cache(2)
        cache.set("short", 1, ttl=1)
        cache.set("long", 2)
        clock.advance(1)
        cache.set("new", 3)
        self.assertEqual(cache.keys(), ["long", "new"])
        stats = cache.stats()
        self.assertEqual(stats.evictions, 0)
        self.assertEqual(stats.expirations, 1)


class TtlTests(unittest.TestCase):
    def test_entry_expires_exactly_at_deadline(self) -> None:
        cache, clock = make_cache(default_ttl=5)
        cache.set("a", 1)
        clock.advance(4.999)
        self.assertEqual(cache.get("a"), 1)
        clock.advance(0.001)
        self.assertIsNone(cache.get("a"))
        self.assertEqual(cache.stats().expirations, 1)

    def test_per_entry_ttl_overrides_default(self) -> None:
        cache, clock = make_cache(default_ttl=100)
        cache.set("short", 1, ttl=1)
        cache.set("long", 2)
        clock.advance(1)
        self.assertNotIn("short", cache)
        self.assertIn("long", cache)

    def test_no_ttl_never_expires(self) -> None:
        cache, clock = make_cache()
        cache.set("a", 1)
        clock.advance(10**9)
        self.assertEqual(cache.get("a"), 1)

    def test_get_does_not_extend_ttl(self) -> None:
        cache, clock = make_cache(default_ttl=2)
        cache.set("a", 1)
        clock.advance(1)
        cache.get("a")
        clock.advance(1)
        self.assertIsNone(cache.get("a"))

    def test_overwrite_resets_ttl(self) -> None:
        cache, clock = make_cache(default_ttl=2)
        cache.set("a", 1)
        clock.advance(1)
        cache.set("a", 2)
        clock.advance(1.5)
        self.assertEqual(cache.get("a"), 2)

    def test_purge_expired_and_len(self) -> None:
        cache, clock = make_cache(3)
        cache.set("a", 1, ttl=1)
        cache.set("b", 2, ttl=2)
        cache.set("c", 3)
        clock.advance(2)
        self.assertEqual(cache.purge_expired(), 2)
        self.assertEqual(cache.purge_expired(), 0)
        self.assertEqual(len(cache), 1)

    def test_delete_expired_returns_false(self) -> None:
        cache, clock = make_cache()
        cache.set("a", 1, ttl=1)
        clock.advance(1)
        self.assertFalse(cache.delete("a"))

    def test_clock_standing_still_is_allowed(self) -> None:
        cache, _ = make_cache(default_ttl=1)
        cache.set("a", 1)
        self.assertEqual(cache.get("a"), 1)
        self.assertEqual(cache.get("a"), 1)


class StatsTests(unittest.TestCase):
    def test_empty_cache_stats(self) -> None:
        cache, _ = make_cache()
        self.assertEqual(
            cache.stats(),
            CacheStats(hits=0, misses=0, evictions=0, expirations=0, size=0, max_size=3),
        )
        self.assertEqual(cache.stats().hit_ratio, 0.0)
        self.assertEqual(cache.keys(), [])

    def test_counters(self) -> None:
        cache, clock = make_cache(2)
        cache.set("a", 1, ttl=1)
        cache.get("a")
        cache.get("missing")
        clock.advance(1)
        cache.get("a")
        stats = cache.stats()
        self.assertEqual((stats.hits, stats.misses, stats.expirations), (1, 2, 1))
        self.assertEqual(stats.lookups, 3)
        self.assertAlmostEqual(stats.hit_ratio, 1 / 3)

    def test_stats_is_frozen_snapshot(self) -> None:
        cache, _ = make_cache()
        stats = cache.stats()
        cache.set("a", 1)
        self.assertEqual(stats.size, 0)
        with self.assertRaises(AttributeError):
            stats.hits = 5  # type: ignore[misc]


class ValidationTests(unittest.TestCase):
    def test_invalid_max_size(self) -> None:
        for bad in (0, -1):
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                TTLCache(bad)
        for bad in (True, 1.5, "3", None):
            with self.subTest(bad=bad), self.assertRaises(TypeError):
                TTLCache(bad)  # type: ignore[arg-type]

    def test_invalid_ttl(self) -> None:
        cache, _ = make_cache()
        for bad in (0, -1, float("inf"), float("nan")):
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                cache.set("a", 1, ttl=bad)
            with self.subTest(default=bad), self.assertRaises(ValueError):
                TTLCache(1, default_ttl=bad)
        for bad in (True, "5", [1]):
            with self.subTest(bad=bad), self.assertRaises(TypeError):
                cache.set("a", 1, ttl=bad)  # type: ignore[arg-type]
        self.assertEqual(len(cache), 0)

    def test_unhashable_keys(self) -> None:
        cache, _ = make_cache()
        for bad in ([1], {"a": 1}, ("ok", [1])):
            with self.subTest(bad=bad):
                with self.assertRaises(TypeError):
                    cache.set(bad, 1)
                with self.assertRaises(TypeError):
                    cache.get(bad)
                with self.assertRaises(TypeError):
                    cache.delete(bad)
                with self.assertRaises(TypeError):
                    bad in cache  # noqa: B015

    def test_non_callable_clock(self) -> None:
        with self.assertRaises(TypeError):
            TTLCache(1, clock=5)  # type: ignore[arg-type]

    def test_bad_clock_values(self) -> None:
        for bad, error in (("now", TypeError), (True, TypeError), (float("nan"), ValueError)):
            with self.subTest(bad=bad):
                cache = TTLCache(1, clock=lambda bad=bad: bad)
                with self.assertRaises(error):
                    cache.get("a")

    def test_clock_moving_backwards(self) -> None:
        cache, clock = make_cache()
        cache.set("a", 1)
        clock.now = -1
        with self.assertRaises(ValueError):
            cache.get("a")


class BuildCacheTests(unittest.TestCase):
    def test_builds_in_order(self) -> None:
        clock = FakeClock()
        cache = build_cache(
            [("a", 1), ("b", 2, 5), ("c", 3, None)],
            max_size=2,
            clock=clock,
        )
        self.assertEqual(cache.keys(), ["b", "c"])
        clock.advance(5)
        self.assertEqual(cache.keys(), ["c"])

    def test_duplicate_keys_last_wins(self) -> None:
        cache = build_cache([("a", 1), ("b", 2), ("a", 3)], max_size=5, clock=FakeClock())
        self.assertEqual(cache.keys(), ["b", "a"])
        self.assertEqual(cache.get("a"), 3)

    def test_empty_records(self) -> None:
        cache = build_cache([], max_size=1, clock=FakeClock())
        self.assertEqual(len(cache), 0)

    def test_malformed_records(self) -> None:
        cases = [
            (["a"], TypeError, "record 0"),
            ([("a", 1), ["b", 2]], TypeError, "record 1"),
            ([("a",)], ValueError, "record 0"),
            ([("a", 1, 2, 3)], ValueError, "record 0"),
            ([("a", 1, 0)], ValueError, "record 0"),
            ([("a", 1), ([1], 2)], TypeError, "record 1"),
        ]
        for records, error, message in cases:
            with self.subTest(records=records):
                with self.assertRaisesRegex(error, message):
                    build_cache(records, max_size=2, clock=FakeClock())

    def test_invalid_options(self) -> None:
        with self.assertRaises(ValueError):
            build_cache([], max_size=0)


if __name__ == "__main__":
    unittest.main()
