import unittest

from repo_ready.d28d_cache_ttl_091 import (
    CacheStats,
    TTLLRUCache,
    validate_max_size,
    validate_ttl,
)


class FakeClock:
    def __init__(self, now=0.0):
        self.now = now

    def __call__(self):
        return self.now


def make(max_size=3, default_ttl=None, now=0.0):
    clock = FakeClock(now)
    return TTLLRUCache(max_size, default_ttl=default_ttl, clock=clock), clock


class TestBasicOperations(unittest.TestCase):
    def test_set_and_get(self):
        cache, _ = make()
        cache.set("a", 1)
        self.assertEqual(cache.get("a"), 1)
        self.assertEqual(len(cache), 1)

    def test_missing_key_returns_default(self):
        cache, _ = make()
        self.assertIsNone(cache.get("nope"))
        self.assertEqual(cache.get("nope", "fallback"), "fallback")

    def test_falsy_values_are_stored_and_returned(self):
        cache, _ = make(max_size=5)
        for i, value in enumerate([0, "", [], False, None]):
            cache.set(f"k{i}", value)
        self.assertEqual(cache.get("k0"), 0)
        self.assertEqual(cache.get("k1"), "")
        self.assertEqual(cache.get("k2"), [])
        self.assertIs(cache.get("k3"), False)
        self.assertIsNone(cache.get("k4", "default"))

    def test_overwrite_replaces_value(self):
        cache, _ = make()
        cache.set("a", 1)
        cache.set("a", 2)
        self.assertEqual(cache.get("a"), 2)
        self.assertEqual(len(cache), 1)

    def test_delete(self):
        cache, _ = make()
        cache.set("a", 1)
        self.assertTrue(cache.delete("a"))
        self.assertFalse(cache.delete("a"))
        self.assertIsNone(cache.get("a"))

    def test_contains(self):
        cache, _ = make()
        cache.set("a", 1)
        self.assertTrue(cache.contains("a"))
        self.assertFalse(cache.contains("b"))

    def test_clear_keeps_counters(self):
        cache, _ = make()
        cache.set("a", 1)
        cache.get("a")
        cache.clear()
        stats = cache.stats()
        self.assertEqual(stats.size, 0)
        self.assertEqual(stats.hits, 1)

    def test_properties(self):
        cache, _ = make(max_size=5, default_ttl=2)
        self.assertEqual(cache.max_size, 5)
        self.assertEqual(cache.default_ttl, 2.0)
        self.assertIsNone(make()[0].default_ttl)


class TestLRUEviction(unittest.TestCase):
    def test_least_recently_used_is_evicted(self):
        cache, _ = make(max_size=2)
        cache.set("a", 1)
        cache.set("b", 2)
        cache.get("a")  # b is now LRU
        cache.set("c", 3)
        self.assertEqual(cache.keys(), ("a", "c"))
        self.assertIsNone(cache.get("b"))

    def test_eviction_counter(self):
        cache, _ = make(max_size=1)
        cache.set("a", 1)
        cache.set("b", 2)
        cache.set("c", 3)
        self.assertEqual(cache.stats().evictions, 2)

    def test_overwrite_does_not_evict(self):
        cache, _ = make(max_size=2)
        cache.set("a", 1)
        cache.set("b", 2)
        cache.set("a", 3)
        self.assertEqual(cache.stats().evictions, 0)
        self.assertEqual(cache.keys(), ("b", "a"))

    def test_size_never_exceeds_max_size(self):
        cache, _ = make(max_size=3)
        for i in range(10):
            cache.set(f"k{i}", i)
        self.assertEqual(len(cache), 3)
        self.assertEqual(cache.keys(), ("k7", "k8", "k9"))

    def test_max_size_one(self):
        cache, _ = make(max_size=1)
        cache.set("a", 1)
        cache.set("b", 2)
        self.assertEqual(cache.keys(), ("b",))


class TestTTL(unittest.TestCase):
    def test_entry_alive_before_expiry(self):
        cache, clock = make(default_ttl=10)
        cache.set("a", 1)
        clock.now = 9.999
        self.assertEqual(cache.get("a"), 1)

    def test_entry_expires_at_exact_boundary(self):
        cache, clock = make(default_ttl=10)
        cache.set("a", 1)
        clock.now = 10
        self.assertIsNone(cache.get("a"))

    def test_per_entry_ttl_overrides_default(self):
        cache, clock = make(default_ttl=10)
        cache.set("short", 1, ttl=1)
        cache.set("long", 2, ttl=100)
        clock.now = 5
        self.assertFalse(cache.contains("short"))
        self.assertTrue(cache.contains("long"))

    def test_no_ttl_means_never_expires(self):
        cache, clock = make()
        cache.set("a", 1)
        clock.now = 10**9
        self.assertEqual(cache.get("a"), 1)

    def test_expired_get_counts_miss_and_expiration(self):
        cache, clock = make(default_ttl=1)
        cache.set("a", 1)
        clock.now = 2
        self.assertIsNone(cache.get("a"))
        stats = cache.stats()
        self.assertEqual((stats.misses, stats.expirations, stats.size), (1, 1, 0))

    def test_expired_entries_are_purged_before_lru_eviction(self):
        cache, clock = make(max_size=2)
        cache.set("a", 1, ttl=1)
        cache.set("b", 2)
        clock.now = 5
        cache.set("c", 3)
        stats = cache.stats()
        self.assertEqual(stats.evictions, 0)
        self.assertEqual(stats.expirations, 1)
        self.assertEqual(cache.keys(), ("b", "c"))

    def test_purge_expired_returns_count(self):
        cache, clock = make()
        cache.set("a", 1, ttl=1)
        cache.set("b", 2, ttl=1)
        cache.set("c", 3, ttl=9)
        clock.now = 1
        self.assertEqual(cache.purge_expired(), 2)
        self.assertEqual(cache.purge_expired(), 0)
        self.assertEqual(cache.keys(), ("c",))

    def test_set_refreshes_ttl(self):
        cache, clock = make(default_ttl=10)
        cache.set("a", 1)
        clock.now = 8
        cache.set("a", 2)
        clock.now = 15
        self.assertEqual(cache.get("a"), 2)

    def test_float_ttl(self):
        cache, clock = make()
        cache.set("a", 1, ttl=0.5)
        clock.now = 0.49
        self.assertTrue(cache.contains("a"))
        clock.now = 0.5
        self.assertFalse(cache.contains("a"))

    def test_contains_expired_counts_expiration_not_miss(self):
        cache, clock = make()
        cache.set("a", 1, ttl=1)
        clock.now = 1
        self.assertFalse(cache.contains("a"))
        stats = cache.stats()
        self.assertEqual((stats.hits, stats.misses, stats.expirations), (0, 0, 1))


class TestCounters(unittest.TestCase):
    def test_hits_and_misses(self):
        cache, _ = make()
        cache.set("a", 1)
        cache.get("a")
        cache.get("a")
        cache.get("b")
        stats = cache.stats()
        self.assertEqual((stats.hits, stats.misses), (2, 1))

    def test_contains_and_set_do_not_count(self):
        cache, _ = make()
        cache.set("a", 1)
        cache.contains("a")
        cache.contains("b")
        stats = cache.stats()
        self.assertEqual((stats.hits, stats.misses), (0, 0))

    def test_stats_snapshot_is_frozen(self):
        cache, _ = make(max_size=4)
        stats = cache.stats()
        self.assertIsInstance(stats, CacheStats)
        self.assertEqual(stats.max_size, 4)
        with self.assertRaises(AttributeError):
            stats.hits = 5  # type: ignore[misc]


class TestDeterministicOrdering(unittest.TestCase):
    def test_keys_are_lru_ordered(self):
        cache, _ = make(max_size=5)
        for k in ["c", "a", "b"]:
            cache.set(k, k)
        cache.get("a")
        self.assertEqual(cache.keys(), ("c", "b", "a"))

    def test_same_operations_give_same_state(self):
        def run():
            cache, clock = make(max_size=3, default_ttl=5)
            for i in range(6):
                cache.set(f"k{i}", i)
                clock.now += 1
                cache.get(f"k{i // 2}")
            return cache.keys(), cache.stats()

        self.assertEqual(run(), run())

    def test_keys_empty_cache(self):
        cache, _ = make()
        self.assertEqual(cache.keys(), ())


class TestValidation(unittest.TestCase):
    def test_max_size_rejects_wrong_types(self):
        for bad in ["3", 3.0, None, [3], True]:
            with self.subTest(bad=bad), self.assertRaises(TypeError):
                TTLLRUCache(bad)

    def test_max_size_rejects_small_values(self):
        for bad in [0, -1]:
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                TTLLRUCache(bad)

    def test_max_size_huge_int_is_accepted(self):
        self.assertEqual(TTLLRUCache(10**30).max_size, 10**30)

    def test_validate_max_size_returns_value(self):
        self.assertEqual(validate_max_size(7), 7)

    def test_default_ttl_rejects_wrong_types(self):
        for bad in ["1", [1], True, object()]:
            with self.subTest(bad=bad), self.assertRaises(TypeError):
                TTLLRUCache(1, default_ttl=bad)

    def test_default_ttl_rejects_non_positive_and_non_finite(self):
        for bad in [0, -1, 0.0, float("nan"), float("inf"), -float("inf")]:
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                TTLLRUCache(1, default_ttl=bad)

    def test_ttl_huge_int_raises_value_error_not_overflow(self):
        cache, _ = make()
        with self.assertRaises(ValueError):
            cache.set("a", 1, ttl=10**400)
        with self.assertRaises(ValueError):
            validate_ttl(10**400)

    def test_ttl_sum_overflow_raises_value_error(self):
        cache, clock = make()
        clock.now = 1e308
        with self.assertRaises(ValueError):
            cache.set("a", 1, ttl=1e308)

    def test_validate_ttl_rejects_bad_values(self):
        for bad in ["5", None, True, [5]]:
            with self.subTest(bad=bad), self.assertRaises(TypeError):
                validate_ttl(bad)
        for bad in [0, -2, float("nan"), float("inf")]:
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                validate_ttl(bad)

    def test_set_rejects_invalid_ttl_argument(self):
        cache, _ = make()
        with self.assertRaises(TypeError):
            cache.set("a", 1, ttl="10")
        with self.assertRaises(ValueError):
            cache.set("a", 1, ttl=0)
        with self.assertRaises(ValueError):
            cache.set("a", 1, ttl=float("nan"))
        self.assertEqual(len(cache), 0)

    def test_keys_must_be_non_empty_str(self):
        cache, _ = make()
        for bad in [1, None, b"a", ["a"], ("a",), {"a": 1}]:
            with self.subTest(bad=bad):
                with self.assertRaises(TypeError):
                    cache.get(bad)
                with self.assertRaises(TypeError):
                    cache.set(bad, 1)
                with self.assertRaises(TypeError):
                    cache.delete(bad)
                with self.assertRaises(TypeError):
                    cache.contains(bad)
        with self.assertRaises(ValueError):
            cache.set("", 1)
        self.assertEqual(len(cache), 0)

    def test_clock_must_be_callable(self):
        with self.assertRaises(TypeError):
            TTLLRUCache(1, clock=5)

    def test_clock_return_type_is_validated(self):
        for bad in ["1", None, True, [1]]:
            with self.subTest(bad=bad):
                cache = TTLLRUCache(1, clock=lambda bad=bad: bad)
                with self.assertRaises(TypeError):
                    cache.set("a", 1)

    def test_clock_non_finite_is_rejected(self):
        for bad in [float("nan"), float("inf")]:
            with self.subTest(bad=bad):
                cache = TTLLRUCache(1, clock=lambda bad=bad: bad)
                with self.assertRaises(ValueError):
                    cache.get("a")

    def test_clock_huge_int_is_rejected_as_value_error(self):
        cache = TTLLRUCache(1, clock=lambda: 10**400)
        with self.assertRaises(ValueError):
            cache.get("a")

    def test_validate_helpers_return_values(self):
        self.assertEqual(validate_ttl(2), 2.0)
        self.assertEqual(validate_ttl(0.25), 0.25)

    def test_failed_get_does_not_change_counters(self):
        cache, _ = make()
        with self.assertRaises(TypeError):
            cache.get(1)
        stats = cache.stats()
        self.assertEqual((stats.hits, stats.misses), (0, 0))


class TestDefaultClock(unittest.TestCase):
    def test_default_clock_works_without_injection(self):
        cache = TTLLRUCache(2, default_ttl=3600)
        cache.set("a", 1)
        self.assertEqual(cache.get("a"), 1)


if __name__ == "__main__":
    unittest.main()
