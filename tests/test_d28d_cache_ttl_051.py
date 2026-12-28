import dataclasses
import math
import unittest

from repo_ready.d28d_cache_ttl_051 import CacheStats, ManualClock, TTLCache


def make_cache(max_size: int = 3, **kwargs) -> tuple[TTLCache, ManualClock]:
    clock = ManualClock()
    return TTLCache(max_size, clock=clock, **kwargs), clock


class ManualClockTests(unittest.TestCase):
    def test_starts_at_given_time_and_advances(self) -> None:
        clock = ManualClock(10)
        self.assertEqual(clock(), 10.0)
        self.assertEqual(clock.advance(2.5), 12.5)
        self.assertEqual(clock.advance(0), 12.5)
        self.assertEqual(clock(), 12.5)

    def test_rejects_invalid_values(self) -> None:
        for bad in ("0", None, True):
            with self.assertRaises(TypeError):
                ManualClock(bad)
        with self.assertRaises(ValueError):
            ManualClock(math.inf)
        clock = ManualClock()
        with self.assertRaises(ValueError):
            clock.advance(-1)
        with self.assertRaises(ValueError):
            clock.advance(math.nan)
        with self.assertRaises(TypeError):
            clock.advance("1")


class ConstructionTests(unittest.TestCase):
    def test_defaults(self) -> None:
        cache = TTLCache(2)
        self.assertEqual(cache.max_size, 2)
        self.assertIsNone(cache.default_ttl)
        self.assertEqual(len(cache), 0)
        self.assertEqual(cache.keys(), [])

    def test_rejects_bad_max_size(self) -> None:
        for bad in (1.0, "3", None, True):
            with self.assertRaises(TypeError):
                TTLCache(bad)
        for bad in (0, -1):
            with self.assertRaises(ValueError):
                TTLCache(bad)

    def test_rejects_bad_default_ttl(self) -> None:
        for bad in (0, -5, math.inf, math.nan):
            with self.assertRaises(ValueError):
                TTLCache(1, default_ttl=bad)
        for bad in ("5", False):
            with self.assertRaises(TypeError):
                TTLCache(1, default_ttl=bad)

    def test_rejects_non_callable_clock(self) -> None:
        with self.assertRaises(TypeError):
            TTLCache(1, clock=5)

    def test_rejects_clock_returning_non_number(self) -> None:
        cache = TTLCache(1, clock=lambda: "now")
        with self.assertRaises(ValueError):
            cache.set("a", 1)
        cache = TTLCache(1, clock=lambda: math.nan)
        with self.assertRaises(ValueError):
            cache.get("a")


class GetSetTests(unittest.TestCase):
    def test_hit_and_miss(self) -> None:
        cache, _ = make_cache()
        cache.set("a", 1)
        self.assertEqual(cache.get("a"), 1)
        self.assertIsNone(cache.get("b"))
        self.assertEqual(cache.get("b", "fallback"), "fallback")
        stats = cache.stats()
        self.assertEqual((stats.hits, stats.misses), (1, 2))

    def test_falsy_values_are_hits(self) -> None:
        cache, _ = make_cache()
        cache.set("none", None)
        cache.set("zero", 0)
        self.assertIsNone(cache.get("none", "default"))
        self.assertEqual(cache.get("zero", "default"), 0)
        self.assertEqual(cache.stats().hits, 2)

    def test_overwrite_replaces_value_without_eviction(self) -> None:
        cache, _ = make_cache(max_size=2)
        cache.set("a", 1)
        cache.set("b", 2)
        cache.set("a", 3)
        self.assertEqual(cache.keys(), ["b", "a"])
        self.assertEqual(cache.peek("a"), 3)
        self.assertEqual(cache.stats().evictions, 0)

    def test_rejects_unhashable_key(self) -> None:
        cache, _ = make_cache()
        for method in (cache.get, cache.peek, cache.delete, cache.ttl_remaining):
            with self.assertRaises(TypeError):
                method(["list"])
        with self.assertRaises(TypeError):
            cache.set({"a": 1}, "value")

    def test_rejects_bad_ttl_on_set(self) -> None:
        cache, _ = make_cache()
        for bad in (0, -1, math.inf):
            with self.assertRaises(ValueError):
                cache.set("a", 1, ttl=bad)
        with self.assertRaises(TypeError):
            cache.set("a", 1, ttl="10")
        self.assertEqual(len(cache), 0)


class ExpirationTests(unittest.TestCase):
    def test_entry_expires_exactly_at_ttl_boundary(self) -> None:
        cache, clock = make_cache()
        cache.set("a", 1, ttl=10)
        clock.advance(9.999)
        self.assertEqual(cache.get("a"), 1)
        clock.advance(0.001)
        self.assertIsNone(cache.get("a"))
        stats = cache.stats()
        self.assertEqual((stats.hits, stats.misses, stats.expirations), (1, 1, 1))

    def test_default_ttl_applies_and_none_overrides_it(self) -> None:
        cache, clock = make_cache(default_ttl=5)
        cache.set("short", 1)
        cache.set("forever", 2, ttl=None)
        clock.advance(1000)
        self.assertNotIn("short", cache)
        self.assertIn("forever", cache)
        self.assertIsNone(cache.ttl_remaining("forever"))

    def test_overwrite_refreshes_ttl(self) -> None:
        cache, clock = make_cache()
        cache.set("a", 1, ttl=10)
        clock.advance(8)
        cache.set("a", 2, ttl=10)
        clock.advance(8)
        self.assertEqual(cache.get("a"), 2)

    def test_ttl_remaining(self) -> None:
        cache, clock = make_cache()
        cache.set("a", 1, ttl=10)
        clock.advance(4)
        self.assertEqual(cache.ttl_remaining("a"), 6)
        clock.advance(6)
        with self.assertRaises(KeyError):
            cache.ttl_remaining("a")
        with self.assertRaises(KeyError):
            cache.ttl_remaining("missing")

    def test_purge_expired(self) -> None:
        cache, clock = make_cache(max_size=4)
        cache.set("a", 1, ttl=1)
        cache.set("b", 2, ttl=2)
        cache.set("c", 3)
        self.assertEqual(cache.purge_expired(), 0)
        clock.advance(2)
        self.assertEqual(cache.purge_expired(), 2)
        self.assertEqual(cache.keys(), ["c"])
        self.assertEqual(cache.stats().expirations, 2)

    def test_expired_entries_hidden_from_len_keys_and_peek(self) -> None:
        cache, clock = make_cache()
        cache.set("a", 1, ttl=1)
        cache.set("b", 2)
        clock.advance(1)
        self.assertEqual(len(cache), 1)
        self.assertEqual(cache.keys(), ["b"])
        self.assertEqual(cache.peek("a", "gone"), "gone")
        self.assertEqual(cache.stats().size, 1)


class LruTests(unittest.TestCase):
    def test_evicts_least_recently_used(self) -> None:
        cache, _ = make_cache(max_size=2)
        cache.set("a", 1)
        cache.set("b", 2)
        cache.get("a")
        cache.set("c", 3)
        self.assertEqual(cache.keys(), ["a", "c"])
        self.assertEqual(cache.stats().evictions, 1)

    def test_peek_and_contains_do_not_change_order(self) -> None:
        cache, _ = make_cache(max_size=2)
        cache.set("a", 1)
        cache.set("b", 2)
        self.assertEqual(cache.peek("a"), 1)
        self.assertIn("a", cache)
        cache.set("c", 3)
        self.assertEqual(cache.keys(), ["b", "c"])
        self.assertEqual(cache.stats().lookups, 0)

    def test_expired_entries_are_dropped_before_evicting_live_ones(self) -> None:
        cache, clock = make_cache(max_size=2)
        cache.set("old", 1)
        cache.set("brief", 2, ttl=1)
        clock.advance(1)
        cache.set("new", 3)
        self.assertEqual(cache.keys(), ["old", "new"])
        stats = cache.stats()
        self.assertEqual((stats.evictions, stats.expirations), (0, 1))

    def test_size_one_cache(self) -> None:
        cache, _ = make_cache(max_size=1)
        for index, key in enumerate("abc"):
            cache.set(key, index)
        self.assertEqual(cache.keys(), ["c"])
        self.assertEqual(cache.stats().evictions, 2)


class DeleteClearStatsTests(unittest.TestCase):
    def test_delete(self) -> None:
        cache, clock = make_cache()
        cache.set("a", 1)
        cache.set("b", 2, ttl=1)
        self.assertTrue(cache.delete("a"))
        self.assertFalse(cache.delete("a"))
        clock.advance(1)
        self.assertFalse(cache.delete("b"))
        self.assertEqual(cache.keys(), [])

    def test_clear_keeps_counters_and_reset_stats_zeroes_them(self) -> None:
        cache, _ = make_cache()
        cache.set("a", 1)
        cache.get("a")
        cache.get("x")
        cache.clear()
        self.assertEqual(len(cache), 0)
        self.assertEqual(cache.stats().lookups, 2)
        cache.reset_stats()
        self.assertEqual(cache.stats(), CacheStats(0, 0, 0, 0, 0, 3))

    def test_stats_snapshot_is_frozen(self) -> None:
        cache, _ = make_cache()
        stats = cache.stats()
        with self.assertRaises(dataclasses.FrozenInstanceError):
            stats.hits = 5  # type: ignore[misc]
        cache.get("a")
        self.assertEqual(stats.misses, 0)

    def test_hit_rate(self) -> None:
        cache, _ = make_cache()
        self.assertEqual(cache.stats().hit_rate, 0.0)
        cache.set("a", 1)
        cache.get("a")
        cache.get("a")
        cache.get("a")
        cache.get("b")
        self.assertEqual(cache.stats().hit_rate, 0.75)


class FromRecordsTests(unittest.TestCase):
    def test_builds_cache_in_record_order(self) -> None:
        clock = ManualClock()
        cache = TTLCache.from_records(
            [
                {"key": "a", "value": 1},
                {"key": "b", "value": 2, "ttl": 5},
                {"key": "c", "value": 3, "ttl": None},
                {"key": "a", "value": 4},
            ],
            max_size=3,
            default_ttl=10,
            clock=clock,
        )
        self.assertEqual(cache.keys(), ["b", "c", "a"])
        self.assertEqual(cache.peek("a"), 4)
        self.assertEqual(cache.ttl_remaining("a"), 10)
        self.assertEqual(cache.ttl_remaining("b"), 5)
        self.assertIsNone(cache.ttl_remaining("c"))

    def test_empty_records(self) -> None:
        cache = TTLCache.from_records([], max_size=1)
        self.assertEqual(cache.keys(), [])
        self.assertEqual(cache.stats(), CacheStats(0, 0, 0, 0, 0, 1))

    def test_overflowing_records_evict_oldest(self) -> None:
        records = [{"key": index, "value": index} for index in range(5)]
        cache = TTLCache.from_records(records, max_size=2)
        self.assertEqual(cache.keys(), [3, 4])
        self.assertEqual(cache.stats().evictions, 3)

    def test_rejects_non_iterable_of_mappings(self) -> None:
        for bad in ("ab", {"key": "a", "value": 1}):
            with self.assertRaises(TypeError):
                TTLCache.from_records(bad, max_size=1)

    def test_malformed_records_name_their_index(self) -> None:
        cases = [
            ([("a", 1)], TypeError, "record 0 must be a mapping"),
            ([{"key": "a", "value": 1}, {"value": 2}], ValueError, "record 1 is missing key"),
            ([{}], ValueError, "record 0 is missing key, value"),
            ([{"key": "a", "value": 1, "extra": 0}], ValueError, "record 0 has unknown fields: extra"),
            ([{"key": "a", "value": 1, "ttl": -1}], ValueError, "record 0: ttl must be"),
            ([{"key": ["a"], "value": 1}], TypeError, "record 0: cache key must be hashable"),
        ]
        for records, error, message in cases:
            with self.subTest(records=records):
                with self.assertRaises(error) as caught:
                    TTLCache.from_records(records, max_size=2)
                self.assertIn(message, str(caught.exception))


if __name__ == "__main__":
    unittest.main()
