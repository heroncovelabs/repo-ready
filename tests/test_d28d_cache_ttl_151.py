import dataclasses
import math
import unittest

from repo_ready.d28d_cache_ttl_151 import CacheStats, TTLCache, build_cache


class FakeClock:
    """Manually advanced clock for deterministic expiry."""

    def __init__(self, now: float = 0.0) -> None:
        self.now = now

    def __call__(self) -> float:
        return self.now

    def advance(self, seconds: float) -> None:
        self.now += seconds


class TestBasics(unittest.TestCase):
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
        self.assertEqual(self.cache.get("nope", "fallback"), "fallback")

    def test_none_value_is_a_hit(self) -> None:
        self.cache.set("a", None)
        self.assertIsNone(self.cache.get("a", "fallback"))
        self.assertEqual(self.cache.stats().hits, 1)

    def test_overwrite_replaces_value_without_eviction(self) -> None:
        self.cache.set("a", 1)
        self.cache.set("a", 2)
        self.assertEqual(self.cache.get("a"), 2)
        self.assertEqual(len(self.cache), 1)
        self.assertEqual(self.cache.stats().evictions, 0)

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

    def test_empty_cache(self) -> None:
        self.assertEqual(self.cache.keys(), [])
        self.assertEqual(len(self.cache), 0)
        self.assertEqual(self.cache.purge_expired(), 0)
        self.assertEqual(self.cache.stats(), CacheStats(0, 0, 0, 0, 0, 3))

    def test_properties(self) -> None:
        cache = TTLCache(5, default_ttl=2, clock=self.clock)
        self.assertEqual(cache.max_size, 5)
        self.assertEqual(cache.default_ttl, 2.0)
        self.assertIsNone(self.cache.default_ttl)

    def test_default_clock_is_usable(self) -> None:
        cache = TTLCache(1, default_ttl=60)
        cache.set("a", 1)
        self.assertEqual(cache.get("a"), 1)


class TestLru(unittest.TestCase):
    def setUp(self) -> None:
        self.cache = TTLCache(2, clock=FakeClock())

    def test_evicts_least_recently_used(self) -> None:
        self.cache.set("a", 1)
        self.cache.set("b", 2)
        self.cache.set("c", 3)
        self.assertEqual(self.cache.keys(), ["b", "c"])
        self.assertEqual(self.cache.stats().evictions, 1)

    def test_get_refreshes_recency(self) -> None:
        self.cache.set("a", 1)
        self.cache.set("b", 2)
        self.cache.get("a")
        self.cache.set("c", 3)
        self.assertEqual(self.cache.keys(), ["a", "c"])

    def test_set_refreshes_recency(self) -> None:
        self.cache.set("a", 1)
        self.cache.set("b", 2)
        self.cache.set("a", 10)
        self.cache.set("c", 3)
        self.assertEqual(self.cache.keys(), ["a", "c"])

    def test_contains_does_not_refresh_recency_or_count(self) -> None:
        self.cache.set("a", 1)
        self.cache.set("b", 2)
        self.assertIn("a", self.cache)
        self.cache.set("c", 3)
        self.assertEqual(self.cache.keys(), ["b", "c"])
        stats = self.cache.stats()
        self.assertEqual((stats.hits, stats.misses), (0, 0))

    def test_size_one_boundary(self) -> None:
        cache = TTLCache(1, clock=FakeClock())
        cache.set("a", 1)
        cache.set("b", 2)
        self.assertEqual(cache.keys(), ["b"])
        self.assertIsNone(cache.get("a"))

    def test_size_never_exceeds_limit(self) -> None:
        for i in range(10):
            self.cache.set(f"k{i}", i)
            self.assertLessEqual(len(self.cache), 2)
        self.assertEqual(self.cache.keys(), ["k8", "k9"])
        self.assertEqual(self.cache.stats().evictions, 8)


class TestTtl(unittest.TestCase):
    def setUp(self) -> None:
        self.clock = FakeClock(100.0)
        self.cache = TTLCache(3, default_ttl=10, clock=self.clock)

    def test_live_just_before_expiry(self) -> None:
        self.cache.set("a", 1)
        self.clock.advance(9.999)
        self.assertEqual(self.cache.get("a"), 1)

    def test_expires_exactly_at_boundary(self) -> None:
        self.cache.set("a", 1)
        self.clock.advance(10)
        self.assertIsNone(self.cache.get("a"))
        stats = self.cache.stats()
        self.assertEqual((stats.misses, stats.expirations, stats.size), (1, 1, 0))

    def test_per_entry_ttl_overrides_default(self) -> None:
        self.cache.set("short", 1, ttl=1)
        self.cache.set("long", 2, ttl=50)
        self.cache.set("default", 3)
        self.clock.advance(20)
        self.assertEqual(self.cache.keys(), ["long"])

    def test_no_ttl_never_expires(self) -> None:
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

    def test_overwrite_resets_ttl(self) -> None:
        self.cache.set("a", 1)
        self.clock.advance(5)
        self.cache.set("a", 2)
        self.clock.advance(9)
        self.assertEqual(self.cache.get("a"), 2)

    def test_expired_entries_are_purged_before_evicting_live_ones(self) -> None:
        self.cache.set("old", 1, ttl=1)
        self.cache.set("b", 2)
        self.cache.set("c", 3)
        self.clock.advance(1)
        self.cache.set("d", 4)
        self.assertEqual(self.cache.keys(), ["b", "c", "d"])
        stats = self.cache.stats()
        self.assertEqual((stats.evictions, stats.expirations), (0, 1))

    def test_purge_expired_counts(self) -> None:
        self.cache.set("a", 1, ttl=1)
        self.cache.set("b", 2, ttl=2)
        self.cache.set("c", 3)
        self.clock.advance(2)
        self.assertEqual(self.cache.purge_expired(), 2)
        self.assertEqual(self.cache.purge_expired(), 0)
        self.assertEqual(self.cache.keys(), ["c"])

    def test_delete_expired_entry_returns_false(self) -> None:
        self.cache.set("a", 1, ttl=1)
        self.clock.advance(1)
        self.assertFalse(self.cache.delete("a"))

    def test_clock_going_backwards_raises(self) -> None:
        self.cache.set("a", 1)
        self.clock.now = 50.0
        with self.assertRaisesRegex(ValueError, "backwards"):
            self.cache.get("a")

    def test_clock_returning_bad_value_raises(self) -> None:
        for bad in ("now", None, math.nan, math.inf, True):
            with self.subTest(bad=bad):
                cache = TTLCache(1, clock=lambda bad=bad: bad)
                with self.assertRaisesRegex(ValueError, "finite number"):
                    cache.get("a")


class TestStats(unittest.TestCase):
    def test_counters_and_hit_rate(self) -> None:
        cache = TTLCache(2, clock=FakeClock())
        cache.set("a", 1)
        cache.get("a")
        cache.get("a")
        cache.get("b")
        stats = cache.stats()
        self.assertEqual(stats, CacheStats(hits=2, misses=1, evictions=0, expirations=0, size=1, max_size=2))
        self.assertAlmostEqual(stats.hit_rate, 2 / 3)

    def test_hit_rate_without_lookups_is_zero(self) -> None:
        self.assertEqual(CacheStats(0, 0, 0, 0, 0, 1).hit_rate, 0.0)

    def test_stats_is_frozen_snapshot(self) -> None:
        cache = TTLCache(1, clock=FakeClock())
        stats = cache.stats()
        cache.get("a")
        self.assertEqual(stats.misses, 0)
        with self.assertRaises(dataclasses.FrozenInstanceError):
            stats.hits = 5  # type: ignore[misc]


class TestValidation(unittest.TestCase):
    def test_invalid_max_size(self) -> None:
        for bad, error in ((0, ValueError), (-1, ValueError), (1.5, TypeError), (True, TypeError), ("3", TypeError)):
            with self.subTest(bad=bad):
                with self.assertRaises(error):
                    TTLCache(bad)  # type: ignore[arg-type]

    def test_invalid_ttl(self) -> None:
        for bad, error in (
            (0, ValueError),
            (-1, ValueError),
            (math.inf, ValueError),
            (math.nan, ValueError),
            ("5", TypeError),
            (False, TypeError),
        ):
            with self.subTest(bad=bad):
                with self.assertRaises(error):
                    TTLCache(1, default_ttl=bad)  # type: ignore[arg-type]
                with self.assertRaises(error):
                    TTLCache(1, clock=FakeClock()).set("a", 1, ttl=bad)  # type: ignore[arg-type]

    def test_invalid_clock(self) -> None:
        with self.assertRaises(TypeError):
            TTLCache(1, clock=5)  # type: ignore[arg-type]

    def test_invalid_keys(self) -> None:
        cache = TTLCache(1, clock=FakeClock())
        for bad, error in ((1, TypeError), (None, TypeError), (("a",), TypeError), ("", ValueError)):
            with self.subTest(bad=bad):
                with self.assertRaises(error):
                    cache.set(bad, 1)  # type: ignore[arg-type]
                with self.assertRaises(error):
                    cache.get(bad)  # type: ignore[arg-type]
                with self.assertRaises(error):
                    cache.delete(bad)  # type: ignore[arg-type]
                self.assertNotIn(bad, cache)

    def test_failed_set_leaves_cache_unchanged(self) -> None:
        cache = TTLCache(1, clock=FakeClock())
        cache.set("a", 1)
        with self.assertRaises(ValueError):
            cache.set("b", 2, ttl=-1)
        self.assertEqual(cache.keys(), ["a"])


class TestBuildCache(unittest.TestCase):
    def test_builds_in_record_order(self) -> None:
        clock = FakeClock()
        cache = build_cache(
            [{"key": "a", "value": 1}, {"key": "b", "value": 2, "ttl": 5}, {"key": "c", "value": 3, "ttl": None}],
            max_size=2,
            default_ttl=10,
            clock=clock,
        )
        self.assertEqual(cache.keys(), ["b", "c"])
        clock.advance(5)
        self.assertEqual(cache.keys(), ["c"])
        clock.advance(5)
        self.assertEqual(cache.keys(), [])

    def test_empty_records(self) -> None:
        cache = build_cache([], max_size=1, clock=FakeClock())
        self.assertEqual(cache.keys(), [])

    def test_accepts_generator(self) -> None:
        cache = build_cache(({"key": k, "value": k} for k in "xyz"), max_size=3, clock=FakeClock())
        self.assertEqual(cache.keys(), ["x", "y", "z"])

    def test_rejects_non_iterable_of_mappings(self) -> None:
        for bad in ("ab", b"ab", {"key": "a", "value": 1}):
            with self.subTest(bad=bad):
                with self.assertRaises(TypeError):
                    build_cache(bad, max_size=1)  # type: ignore[arg-type]

    def test_malformed_records(self) -> None:
        cases = [
            (["a"], TypeError, "record 0 must be a mapping"),
            ([{"value": 1}], ValueError, "'key' and 'value'"),
            ([{"key": "a"}], ValueError, "'key' and 'value'"),
            ([{"key": "a", "value": 1, "extra": 2}], ValueError, "unknown fields"),
            ([{"key": 5, "value": 1}], TypeError, "key must be a str"),
            ([{"key": "", "value": 1}], ValueError, "non-empty"),
            ([{"key": "a", "value": 1, "ttl": 0}], ValueError, "record 0 ttl"),
            ([{"key": "a", "value": 1}, {"key": "b", "value": 2, "ttl": "x"}], TypeError, "record 1 ttl"),
        ]
        for records, error, message in cases:
            with self.subTest(records=records):
                with self.assertRaisesRegex(error, message):
                    build_cache(records, max_size=2, clock=FakeClock())  # type: ignore[arg-type]

    def test_invalid_cache_options(self) -> None:
        with self.assertRaises(ValueError):
            build_cache([], max_size=0)


if __name__ == "__main__":
    unittest.main()
