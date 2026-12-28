import math
import unittest

from repo_ready.d28d_cache_ttl_141 import CacheStats, ManualClock, TTLLRUCache


class TestManualClock(unittest.TestCase):
    def test_starts_at_given_time_and_advances(self) -> None:
        clock = ManualClock(5)
        self.assertEqual(clock(), 5)
        clock.advance(2.5)
        self.assertEqual(clock(), 7.5)

    def test_defaults_to_zero(self) -> None:
        self.assertEqual(ManualClock()(), 0)

    def test_time_does_not_move_on_its_own(self) -> None:
        clock = ManualClock()
        self.assertEqual(clock(), clock())

    def test_rejects_negative_advance(self) -> None:
        with self.assertRaises(ValueError):
            ManualClock().advance(-1)

    def test_rejects_bad_start_type(self) -> None:
        for value in ("0", None, True, [1]):
            with self.subTest(value=value):
                with self.assertRaises(TypeError):
                    ManualClock(value)

    def test_rejects_non_finite_start(self) -> None:
        for value in (math.nan, math.inf, -math.inf):
            with self.subTest(value=value):
                with self.assertRaises(ValueError):
                    ManualClock(value)

    def test_rejects_bad_advance_type(self) -> None:
        for value in ("1", None, False):
            with self.subTest(value=value):
                with self.assertRaises(TypeError):
                    ManualClock().advance(value)

    def test_rejects_non_finite_advance(self) -> None:
        with self.assertRaises(ValueError):
            ManualClock().advance(math.inf)

    def test_advance_overflow_is_value_error(self) -> None:
        clock = ManualClock(1e308)
        with self.assertRaises(ValueError):
            clock.advance(1e308)

    def test_huge_int_advance_does_not_overflow(self) -> None:
        clock = ManualClock(10**400)
        clock.advance(1)
        self.assertEqual(clock(), 10**400 + 1)


class TestConstruction(unittest.TestCase):
    def test_defaults(self) -> None:
        cache = TTLLRUCache(3)
        self.assertEqual(cache.max_size, 3)
        self.assertIsNone(cache.ttl)
        self.assertEqual(len(cache), 0)

    def test_rejects_non_int_max_size(self) -> None:
        for value in (2.0, "2", None, True):
            with self.subTest(value=value):
                with self.assertRaises(TypeError):
                    TTLLRUCache(value)

    def test_rejects_small_max_size(self) -> None:
        for value in (0, -1):
            with self.subTest(value=value):
                with self.assertRaises(ValueError):
                    TTLLRUCache(value)

    def test_rejects_bad_ttl_type(self) -> None:
        for value in ("1", [1], True):
            with self.subTest(value=value):
                with self.assertRaises(TypeError):
                    TTLLRUCache(1, ttl=value)

    def test_rejects_non_positive_ttl(self) -> None:
        for value in (0, -0.5):
            with self.subTest(value=value):
                with self.assertRaises(ValueError):
                    TTLLRUCache(1, ttl=value)

    def test_rejects_non_finite_ttl(self) -> None:
        for value in (math.nan, math.inf):
            with self.subTest(value=value):
                with self.assertRaises(ValueError):
                    TTLLRUCache(1, ttl=value)

    def test_rejects_non_callable_clock(self) -> None:
        with self.assertRaises(TypeError):
            TTLLRUCache(1, clock=5)

    def test_clock_returning_bad_value_is_rejected(self) -> None:
        cache = TTLLRUCache(1, clock=lambda: "now")
        with self.assertRaises(TypeError):
            cache.get("a")
        cache = TTLLRUCache(1, clock=lambda: math.nan)
        with self.assertRaises(ValueError):
            cache.put("a", 1)

    def test_clock_returning_bool_is_rejected(self) -> None:
        cache = TTLLRUCache(1, clock=lambda: True)
        with self.assertRaises(TypeError):
            cache.put("a", 1)


class TestBasicOperations(unittest.TestCase):
    def test_put_then_get(self) -> None:
        cache = TTLLRUCache(2)
        cache.put("a", 1)
        self.assertEqual(cache.get("a"), 1)

    def test_missing_key_returns_default(self) -> None:
        cache = TTLLRUCache(2)
        self.assertIsNone(cache.get("x"))
        self.assertEqual(cache.get("x", "dflt"), "dflt")

    def test_falsy_values_are_stored_and_returned(self) -> None:
        cache = TTLLRUCache(5)
        for i, value in enumerate([0, "", [], False, None]):
            cache.put(i, value)
        self.assertEqual(cache.get(0, "miss"), 0)
        self.assertEqual(cache.get(1, "miss"), "")
        self.assertEqual(cache.get(2, "miss"), [])
        self.assertIs(cache.get(3, "miss"), False)
        self.assertIsNone(cache.get(4, "miss"))

    def test_put_replaces_value(self) -> None:
        cache = TTLLRUCache(2)
        cache.put("a", 1)
        cache.put("a", 2)
        self.assertEqual(cache.get("a"), 2)
        self.assertEqual(len(cache), 1)

    def test_delete(self) -> None:
        cache = TTLLRUCache(2)
        cache.put("a", 1)
        self.assertTrue(cache.delete("a"))
        self.assertFalse(cache.delete("a"))
        self.assertIsNone(cache.get("a"))

    def test_contains_does_not_count_or_refresh(self) -> None:
        cache = TTLLRUCache(2)
        cache.put("a", 1)
        cache.put("b", 2)
        self.assertIn("a", cache)
        self.assertNotIn("zz", cache)
        self.assertEqual(cache.keys(), ["a", "b"])
        self.assertEqual(cache.stats().hits, 0)
        self.assertEqual(cache.stats().misses, 0)

    def test_clear_keeps_counters(self) -> None:
        cache = TTLLRUCache(2)
        cache.put("a", 1)
        cache.get("a")
        cache.clear()
        self.assertEqual(len(cache), 0)
        self.assertEqual(cache.stats().hits, 1)

    def test_reset_stats(self) -> None:
        cache = TTLLRUCache(1)
        cache.get("a")
        cache.put("a", 1)
        cache.put("b", 2)
        cache.reset_stats()
        self.assertEqual(cache.stats(), CacheStats(0, 0, 0, 0, 1, 1))

    def test_unhashable_keys_raise_type_error(self) -> None:
        cache = TTLLRUCache(2)
        bad_keys = [[1], {"k": 1}, {1}, ([1],)]
        for key in bad_keys:
            with self.subTest(key=key):
                with self.assertRaises(TypeError):
                    cache.put(key, 1)
                with self.assertRaises(TypeError):
                    cache.get(key)
                with self.assertRaises(TypeError):
                    cache.delete(key)
                with self.assertRaises(TypeError):
                    key in cache  # noqa: B015
        self.assertEqual(len(cache), 0)

    def test_tuple_keys_work(self) -> None:
        cache = TTLLRUCache(2)
        cache.put((1, "a"), "v")
        self.assertEqual(cache.get((1, "a")), "v")


class TestLRUEviction(unittest.TestCase):
    def test_evicts_least_recently_used(self) -> None:
        cache = TTLLRUCache(2)
        cache.put("a", 1)
        cache.put("b", 2)
        cache.put("c", 3)
        self.assertIsNone(cache.get("a"))
        self.assertEqual(cache.get("b"), 2)
        self.assertEqual(cache.get("c"), 3)
        self.assertEqual(cache.stats().evictions, 1)

    def test_get_refreshes_recency(self) -> None:
        cache = TTLLRUCache(2)
        cache.put("a", 1)
        cache.put("b", 2)
        cache.get("a")
        cache.put("c", 3)
        self.assertEqual(cache.keys(), ["a", "c"])
        self.assertIsNone(cache.get("b"))

    def test_put_refreshes_recency(self) -> None:
        cache = TTLLRUCache(2)
        cache.put("a", 1)
        cache.put("b", 2)
        cache.put("a", 10)
        cache.put("c", 3)
        self.assertEqual(cache.keys(), ["a", "c"])

    def test_replacing_existing_key_does_not_evict(self) -> None:
        cache = TTLLRUCache(2)
        cache.put("a", 1)
        cache.put("b", 2)
        cache.put("a", 3)
        self.assertEqual(cache.stats().evictions, 0)
        self.assertEqual(len(cache), 2)

    def test_max_size_one(self) -> None:
        cache = TTLLRUCache(1)
        cache.put("a", 1)
        cache.put("b", 2)
        self.assertEqual(cache.keys(), ["b"])
        self.assertEqual(cache.stats().evictions, 1)

    def test_size_never_exceeds_max(self) -> None:
        cache = TTLLRUCache(3)
        for i in range(50):
            cache.put(i, i)
            self.assertLessEqual(len(cache), 3)
        self.assertEqual(cache.keys(), [47, 48, 49])
        self.assertEqual(cache.stats().evictions, 47)


class TestTTL(unittest.TestCase):
    def test_entry_alive_before_ttl(self) -> None:
        clock = ManualClock()
        cache = TTLLRUCache(2, ttl=10, clock=clock)
        cache.put("a", 1)
        clock.advance(9.999)
        self.assertEqual(cache.get("a"), 1)

    def test_entry_expires_exactly_at_ttl(self) -> None:
        clock = ManualClock()
        cache = TTLLRUCache(2, ttl=10, clock=clock)
        cache.put("a", 1)
        clock.advance(10)
        self.assertIsNone(cache.get("a"))
        self.assertEqual(cache.stats().expirations, 1)
        self.assertEqual(cache.stats().misses, 1)

    def test_expired_entry_is_removed_on_get(self) -> None:
        clock = ManualClock()
        cache = TTLLRUCache(2, ttl=1, clock=clock)
        cache.put("a", 1)
        clock.advance(5)
        cache.get("a")
        self.assertEqual(len(cache), 0)

    def test_contains_respects_expiry(self) -> None:
        clock = ManualClock()
        cache = TTLLRUCache(2, ttl=1, clock=clock)
        cache.put("a", 1)
        self.assertIn("a", cache)
        clock.advance(1)
        self.assertNotIn("a", cache)

    def test_keys_skip_expired(self) -> None:
        clock = ManualClock()
        cache = TTLLRUCache(3, ttl=5, clock=clock)
        cache.put("a", 1)
        clock.advance(3)
        cache.put("b", 2)
        clock.advance(3)
        self.assertEqual(cache.keys(), ["b"])
        self.assertEqual(list(cache), ["b"])

    def test_reput_restarts_ttl(self) -> None:
        clock = ManualClock()
        cache = TTLLRUCache(2, ttl=10, clock=clock)
        cache.put("a", 1)
        clock.advance(8)
        cache.put("a", 2)
        clock.advance(8)
        self.assertEqual(cache.get("a"), 2)

    def test_no_ttl_never_expires(self) -> None:
        clock = ManualClock()
        cache = TTLLRUCache(2, clock=clock)
        cache.put("a", 1)
        clock.advance(10**9)
        self.assertEqual(cache.get("a"), 1)

    def test_purge_expired_returns_count(self) -> None:
        clock = ManualClock()
        cache = TTLLRUCache(5, ttl=2, clock=clock)
        cache.put("a", 1)
        cache.put("b", 2)
        clock.advance(1)
        cache.put("c", 3)
        clock.advance(1)
        self.assertEqual(cache.purge_expired(), 2)
        self.assertEqual(len(cache), 1)
        self.assertEqual(cache.purge_expired(), 0)
        self.assertEqual(cache.stats().expirations, 2)

    def test_expired_entries_free_room_before_lru_eviction(self) -> None:
        clock = ManualClock()
        cache = TTLLRUCache(2, ttl=5, clock=clock)
        cache.put("a", 1)
        clock.advance(3)
        cache.put("b", 2)
        clock.advance(3)  # a expired, b alive
        cache.put("c", 3)
        self.assertEqual(cache.keys(), ["b", "c"])
        self.assertEqual(cache.stats().evictions, 0)
        self.assertEqual(cache.stats().expirations, 1)

    def test_tiny_float_ttl(self) -> None:
        clock = ManualClock()
        cache = TTLLRUCache(1, ttl=1e-9, clock=clock)
        cache.put("a", 1)
        clock.advance(1e-9)
        self.assertIsNone(cache.get("a"))

    def test_huge_int_ttl_does_not_overflow(self) -> None:
        clock = ManualClock()
        cache = TTLLRUCache(1, ttl=10**400, clock=clock)
        cache.put("a", 1)
        clock.advance(10**399)
        self.assertEqual(cache.get("a"), 1)


class TestStats(unittest.TestCase):
    def test_counts_hits_and_misses(self) -> None:
        cache = TTLLRUCache(2)
        cache.put("a", 1)
        cache.get("a")
        cache.get("a")
        cache.get("b")
        stats = cache.stats()
        self.assertEqual((stats.hits, stats.misses), (2, 1))
        self.assertEqual(stats.size, 1)
        self.assertEqual(stats.max_size, 2)

    def test_stats_is_frozen_snapshot(self) -> None:
        cache = TTLLRUCache(2)
        snap = cache.stats()
        cache.get("a")
        self.assertEqual(snap.misses, 0)
        with self.assertRaises(AttributeError):
            snap.hits = 5  # type: ignore[misc]

    def test_stats_equality_is_value_based(self) -> None:
        self.assertEqual(CacheStats(1, 2, 3, 4, 5, 6), CacheStats(1, 2, 3, 4, 5, 6))


class TestDeterminism(unittest.TestCase):
    def test_identical_sequences_yield_identical_state(self) -> None:
        def run() -> tuple[list, CacheStats]:
            clock = ManualClock()
            cache = TTLLRUCache(3, ttl=4, clock=clock)
            for step in range(20):
                cache.put(step % 5, step)
                cache.get((step * 3) % 5)
                clock.advance(1)
            return cache.keys(), cache.stats()

        self.assertEqual(run(), run())


if __name__ == "__main__":
    unittest.main()
