import dataclasses
import math
import unittest

from repo_ready.d28d_cache_ttl_121 import CacheStats, TTLCache, cache_from_records


class FakeClock:
    """A manually advanced clock for deterministic expiry."""

    def __init__(self, now: float = 0.0) -> None:
        self.now = now

    def __call__(self) -> float:
        return self.now

    def advance(self, seconds: float) -> None:
        self.now += seconds


class HappyPathTests(unittest.TestCase):
    def setUp(self) -> None:
        self.clock = FakeClock()

    def test_set_and_get(self) -> None:
        cache = TTLCache(3, clock=self.clock)
        cache.set("a", 1)
        self.assertEqual(cache.get("a"), 1)
        self.assertIn("a", cache)
        self.assertEqual(len(cache), 1)

    def test_missing_key_returns_default(self) -> None:
        cache = TTLCache(3, clock=self.clock)
        self.assertIsNone(cache.get("nope"))
        self.assertEqual(cache.get("nope", "fallback"), "fallback")

    def test_overwrite_replaces_value_without_eviction(self) -> None:
        cache = TTLCache(2, clock=self.clock)
        cache.set("a", 1)
        cache.set("b", 2)
        cache.set("a", 10)
        self.assertEqual(cache.get("a"), 10)
        self.assertEqual(cache.keys(), ["b", "a"])
        self.assertEqual(cache.stats().evictions, 0)

    def test_falsy_values_are_hits(self) -> None:
        cache = TTLCache(3, clock=self.clock)
        cache.set("none", None)
        cache.set("zero", 0)
        self.assertIsNone(cache.get("none", "default"))
        self.assertEqual(cache.get("zero", "default"), 0)
        self.assertEqual(cache.stats().hits, 2)

    def test_delete(self) -> None:
        cache = TTLCache(3, clock=self.clock)
        cache.set("a", 1)
        self.assertTrue(cache.delete("a"))
        self.assertFalse(cache.delete("a"))
        self.assertNotIn("a", cache)

    def test_clear_keeps_counters(self) -> None:
        cache = TTLCache(3, clock=self.clock)
        cache.set("a", 1)
        cache.get("a")
        cache.clear()
        self.assertEqual(len(cache), 0)
        self.assertEqual(cache.stats().hits, 1)

    def test_properties(self) -> None:
        cache = TTLCache(5, 2, clock=self.clock)
        self.assertEqual(cache.max_size, 5)
        self.assertEqual(cache.default_ttl, 2.0)


class LruTests(unittest.TestCase):
    def setUp(self) -> None:
        self.clock = FakeClock()

    def test_evicts_least_recently_used(self) -> None:
        cache = TTLCache(2, clock=self.clock)
        cache.set("a", 1)
        cache.set("b", 2)
        cache.set("c", 3)
        self.assertEqual(cache.keys(), ["b", "c"])
        self.assertEqual(cache.stats().evictions, 1)

    def test_get_refreshes_recency(self) -> None:
        cache = TTLCache(2, clock=self.clock)
        cache.set("a", 1)
        cache.set("b", 2)
        cache.get("a")
        cache.set("c", 3)
        self.assertEqual(cache.keys(), ["a", "c"])

    def test_contains_does_not_refresh_recency(self) -> None:
        cache = TTLCache(2, clock=self.clock)
        cache.set("a", 1)
        cache.set("b", 2)
        self.assertIn("a", cache)
        cache.set("c", 3)
        self.assertEqual(cache.keys(), ["b", "c"])
        stats = cache.stats()
        self.assertEqual((stats.hits, stats.misses), (0, 0))

    def test_size_one_boundary(self) -> None:
        cache = TTLCache(1, clock=self.clock)
        cache.set("a", 1)
        cache.set("b", 2)
        self.assertEqual(cache.keys(), ["b"])
        self.assertEqual(cache.get("a"), None)
        self.assertEqual(cache.get("b"), 2)

    def test_never_exceeds_max_size(self) -> None:
        cache = TTLCache(3, clock=self.clock)
        for i in range(10):
            cache.set(i, i)
            self.assertLessEqual(len(cache), 3)
        self.assertEqual(cache.keys(), [7, 8, 9])
        self.assertEqual(cache.stats().evictions, 7)

    def test_expired_entries_freed_before_lru_eviction(self) -> None:
        cache = TTLCache(2, clock=self.clock)
        cache.set("keep", 1)
        cache.set("short", 2, ttl=1)
        self.clock.advance(1)
        cache.set("new", 3)
        self.assertEqual(cache.keys(), ["keep", "new"])
        stats = cache.stats()
        self.assertEqual((stats.evictions, stats.expirations), (0, 1))


class TtlTests(unittest.TestCase):
    def setUp(self) -> None:
        self.clock = FakeClock(100.0)

    def test_entry_live_until_ttl_boundary(self) -> None:
        cache = TTLCache(3, default_ttl=10, clock=self.clock)
        cache.set("a", 1)
        self.clock.advance(9.5)
        self.assertEqual(cache.get("a"), 1)
        self.clock.advance(0.5)
        self.assertIsNone(cache.get("a"))
        stats = cache.stats()
        self.assertEqual((stats.hits, stats.misses, stats.expirations), (1, 1, 1))

    def test_per_entry_ttl_overrides_default(self) -> None:
        cache = TTLCache(3, default_ttl=10, clock=self.clock)
        cache.set("short", 1, ttl=1)
        cache.set("default", 2)
        self.clock.advance(5)
        self.assertEqual(cache.keys(), ["default"])

    def test_no_ttl_never_expires(self) -> None:
        cache = TTLCache(3, clock=self.clock)
        cache.set("a", 1)
        self.clock.advance(1e9)
        self.assertEqual(cache.get("a"), 1)

    def test_rewrite_resets_ttl(self) -> None:
        cache = TTLCache(3, default_ttl=10, clock=self.clock)
        cache.set("a", 1)
        self.clock.advance(8)
        cache.set("a", 2)
        self.clock.advance(8)
        self.assertEqual(cache.get("a"), 2)

    def test_purge_expired(self) -> None:
        cache = TTLCache(5, clock=self.clock)
        cache.set("a", 1, ttl=1)
        cache.set("b", 2, ttl=2)
        cache.set("c", 3)
        self.clock.advance(2)
        self.assertEqual(cache.purge_expired(), 2)
        self.assertEqual(cache.purge_expired(), 0)
        self.assertEqual(cache.keys(), ["c"])

    def test_expired_entries_hidden_from_views(self) -> None:
        cache = TTLCache(3, clock=self.clock)
        cache.set("a", 1, ttl=1)
        self.clock.advance(1)
        self.assertNotIn("a", cache)
        self.assertEqual(len(cache), 0)
        self.assertEqual(cache.keys(), [])
        self.assertFalse(cache.delete("a"))

    def test_fractional_ttl(self) -> None:
        cache = TTLCache(3, clock=self.clock)
        cache.set("a", 1, ttl=0.5)
        self.clock.advance(0.25)
        self.assertIn("a", cache)
        self.clock.advance(0.25)
        self.assertNotIn("a", cache)


class StatsTests(unittest.TestCase):
    def test_empty_cache_stats(self) -> None:
        cache = TTLCache(4, clock=FakeClock())
        self.assertEqual(
            cache.stats(),
            CacheStats(hits=0, misses=0, evictions=0, expirations=0, size=0, max_size=4),
        )
        self.assertEqual(cache.stats().hit_ratio, 0.0)

    def test_hit_ratio(self) -> None:
        cache = TTLCache(4, clock=FakeClock())
        cache.set("a", 1)
        cache.get("a")
        cache.get("a")
        cache.get("a")
        cache.get("b")
        self.assertEqual(cache.stats().hit_ratio, 0.75)

    def test_stats_is_frozen(self) -> None:
        stats = TTLCache(1, clock=FakeClock()).stats()
        with self.assertRaises(dataclasses.FrozenInstanceError):
            stats.hits = 5  # type: ignore[misc]


class ValidationTests(unittest.TestCase):
    def test_bad_max_size(self) -> None:
        for value in (0, -1):
            with self.assertRaises(ValueError):
                TTLCache(value)
        for value in (1.5, "3", None, True):
            with self.assertRaises(TypeError):
                TTLCache(value)  # type: ignore[arg-type]

    def test_bad_default_ttl(self) -> None:
        for value in (0, -1, math.inf, math.nan):
            with self.assertRaises(ValueError):
                TTLCache(1, value)
        for value in ("5", True):
            with self.assertRaises(TypeError):
                TTLCache(1, value)  # type: ignore[arg-type]

    def test_bad_entry_ttl(self) -> None:
        cache = TTLCache(2, clock=FakeClock())
        with self.assertRaises(ValueError):
            cache.set("a", 1, ttl=0)
        with self.assertRaises(TypeError):
            cache.set("a", 1, ttl="1")  # type: ignore[arg-type]
        self.assertEqual(cache.keys(), [])

    def test_unhashable_keys(self) -> None:
        cache = TTLCache(2, clock=FakeClock())
        for key in ([1], {"a": 1}, (1, [2])):
            with self.assertRaises(TypeError):
                cache.set(key, 1)
            with self.assertRaises(TypeError):
                cache.get(key)
            with self.assertRaises(TypeError):
                cache.delete(key)
            with self.assertRaises(TypeError):
                key in cache

    def test_clock_must_be_callable(self) -> None:
        with self.assertRaises(TypeError):
            TTLCache(1, clock=5)  # type: ignore[arg-type]

    def test_clock_must_return_finite_number(self) -> None:
        with self.assertRaises(TypeError):
            TTLCache(1, clock=lambda: "now").get("a")  # type: ignore[arg-type,return-value]
        with self.assertRaises(ValueError):
            TTLCache(1, clock=lambda: math.nan).get("a")

    def test_clock_going_backwards(self) -> None:
        clock = FakeClock(10)
        cache = TTLCache(1, clock=clock)
        cache.set("a", 1)
        clock.now = 9
        with self.assertRaises(ValueError):
            cache.get("a")

    def test_default_clock(self) -> None:
        cache = TTLCache(1, default_ttl=60)
        cache.set("a", 1)
        self.assertEqual(cache.get("a"), 1)


class CacheFromRecordsTests(unittest.TestCase):
    def test_empty_records(self) -> None:
        cache = cache_from_records([], max_size=2, clock=FakeClock())
        self.assertEqual(cache.keys(), [])
        self.assertEqual(cache.stats().size, 0)

    def test_records_inserted_in_order(self) -> None:
        clock = FakeClock()
        cache = cache_from_records(
            [("a", 1), ["b", 2, 5], ("a", 3)], max_size=3, default_ttl=10, clock=clock
        )
        self.assertEqual(cache.keys(), ["b", "a"])
        self.assertEqual(cache.get("a"), 3)
        clock.advance(5)
        self.assertEqual(cache.keys(), ["a"])

    def test_records_respect_max_size(self) -> None:
        cache = cache_from_records(
            ((i, str(i)) for i in range(5)), max_size=2, clock=FakeClock()
        )
        self.assertEqual(cache.keys(), [3, 4])

    def test_malformed_records(self) -> None:
        cases = [
            ([("a",)], ValueError),
            ([("a", 1, 2, 3)], ValueError),
            ([("a", 1), "ab"], TypeError),
            ([None], TypeError),
            ([([1], 1)], TypeError),
            ([("a", 1, -1)], ValueError),
            ([("a", 1, "x")], TypeError),
        ]
        for records, error in cases:
            with self.subTest(records=records):
                with self.assertRaises(error):
                    cache_from_records(records, max_size=2, clock=FakeClock())

    def test_error_names_record_index(self) -> None:
        with self.assertRaisesRegex(ValueError, r"record 1"):
            cache_from_records([("a", 1), ("b",)], max_size=2, clock=FakeClock())

    def test_records_must_be_iterable(self) -> None:
        for records in (None, 5, "ab", b"ab"):
            with self.assertRaises(TypeError):
                cache_from_records(records, max_size=2)  # type: ignore[arg-type]


if __name__ == "__main__":
    unittest.main()
