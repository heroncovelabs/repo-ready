import math
import unittest

from repo_ready.lru_cache_explicit_clock_a23p1_d23m2_032 import USE_DEFAULT_TTL, LRUCache


class FakeClock:
    def __init__(self, now: float = 0.0) -> None:
        self.now = now
        self.calls = 0

    def __call__(self) -> float:
        self.calls += 1
        return self.now

    def advance(self, seconds: float) -> None:
        self.now += seconds


class TestConstruction(unittest.TestCase):
    def test_properties(self) -> None:
        cache: LRUCache[str, int] = LRUCache(3, FakeClock(), default_ttl=5)
        self.assertEqual(cache.capacity, 3)
        self.assertEqual(cache.default_ttl, 5.0)
        self.assertEqual(len(cache), 0)
        self.assertEqual(repr(USE_DEFAULT_TTL), "USE_DEFAULT_TTL")

    def test_construction_does_not_read_clock(self) -> None:
        clock = FakeClock()
        LRUCache(1, clock)
        self.assertEqual(clock.calls, 0)

    def test_invalid_capacity_type(self) -> None:
        for capacity in (1.0, "2", None, True):
            with self.subTest(capacity=capacity), self.assertRaises(TypeError):
                LRUCache(capacity, FakeClock())  # type: ignore[arg-type]

    def test_invalid_capacity_value(self) -> None:
        for capacity in (0, -1):
            with self.subTest(capacity=capacity), self.assertRaises(ValueError):
                LRUCache(capacity, FakeClock())

    def test_clock_must_be_callable(self) -> None:
        with self.assertRaises(TypeError):
            LRUCache(1, 0.0)  # type: ignore[arg-type]

    def test_invalid_default_ttl(self) -> None:
        for ttl in ("1", True, [1]):
            with self.subTest(ttl=ttl), self.assertRaises(TypeError):
                LRUCache(1, FakeClock(), default_ttl=ttl)  # type: ignore[arg-type]
        for ttl in (0, -1, -0.5, math.inf, math.nan):
            with self.subTest(ttl=ttl), self.assertRaises(ValueError):
                LRUCache(1, FakeClock(), default_ttl=ttl)


class TestLRUBehaviour(unittest.TestCase):
    def setUp(self) -> None:
        self.clock = FakeClock()
        self.cache: LRUCache[str, int] = LRUCache(2, self.clock)

    def test_put_and_get(self) -> None:
        self.cache.put("a", 1)
        self.assertEqual(self.cache.get("a"), 1)
        self.assertIn("a", self.cache)
        self.assertEqual(len(self.cache), 1)

    def test_missing_key_returns_default(self) -> None:
        self.assertIsNone(self.cache.get("missing"))
        self.assertEqual(self.cache.get("missing", -1), -1)
        self.assertEqual(self.cache.peek("missing", -2), -2)
        self.assertNotIn("missing", self.cache)

    def test_stores_falsy_values(self) -> None:
        self.cache.put("zero", 0)
        self.assertEqual(self.cache.get("zero", 99), 0)

    def test_evicts_least_recently_used(self) -> None:
        self.cache.put("a", 1)
        self.cache.put("b", 2)
        self.cache.put("c", 3)
        self.assertNotIn("a", self.cache)
        self.assertEqual(self.cache.keys(), ["b", "c"])
        self.assertEqual(len(self.cache), 2)

    def test_get_refreshes_recency(self) -> None:
        self.cache.put("a", 1)
        self.cache.put("b", 2)
        self.cache.get("a")
        self.cache.put("c", 3)
        self.assertEqual(self.cache.keys(), ["a", "c"])

    def test_peek_and_contains_do_not_refresh_recency(self) -> None:
        self.cache.put("a", 1)
        self.cache.put("b", 2)
        self.assertEqual(self.cache.peek("a"), 1)
        self.assertIn("a", self.cache)
        self.cache.put("c", 3)
        self.assertEqual(self.cache.keys(), ["b", "c"])

    def test_overwrite_updates_value_and_recency_without_eviction(self) -> None:
        self.cache.put("a", 1)
        self.cache.put("b", 2)
        self.cache.put("a", 10)
        self.assertEqual(len(self.cache), 2)
        self.assertEqual(self.cache.keys(), ["b", "a"])
        self.cache.put("c", 3)
        self.assertEqual(self.cache.keys(), ["a", "c"])
        self.assertEqual(self.cache.get("a"), 10)

    def test_capacity_one(self) -> None:
        cache: LRUCache[str, int] = LRUCache(1, self.clock)
        cache.put("a", 1)
        cache.put("b", 2)
        self.assertEqual(cache.keys(), ["b"])

    def test_delete(self) -> None:
        self.cache.put("a", 1)
        self.assertTrue(self.cache.delete("a"))
        self.assertFalse(self.cache.delete("a"))
        self.assertNotIn("a", self.cache)
        self.assertEqual(len(self.cache), 0)

    def test_clear(self) -> None:
        self.cache.put("a", 1)
        self.cache.put("b", 2)
        self.cache.clear()
        self.assertEqual(len(self.cache), 0)
        self.assertEqual(self.cache.keys(), [])

    def test_unhashable_key_raises(self) -> None:
        with self.assertRaises(TypeError):
            self.cache.put([1], 1)  # type: ignore[arg-type]
        with self.assertRaises(TypeError):
            self.cache.get([1])  # type: ignore[arg-type]

    def test_remaining_ttl_without_expiry(self) -> None:
        self.cache.put("a", 1)
        self.assertIsNone(self.cache.remaining_ttl("a"))
        with self.assertRaises(KeyError):
            self.cache.remaining_ttl("missing")


class TestTTL(unittest.TestCase):
    def setUp(self) -> None:
        self.clock = FakeClock(100.0)
        self.cache: LRUCache[str, str] = LRUCache(3, self.clock)

    def test_entry_live_until_exact_expiry_instant(self) -> None:
        self.cache.put("a", "x", ttl=10)
        self.clock.advance(9.5)
        self.assertEqual(self.cache.get("a"), "x")
        self.assertEqual(self.cache.remaining_ttl("a"), 0.5)
        self.clock.advance(0.5)
        self.assertIsNone(self.cache.get("a"))
        self.assertEqual(len(self.cache), 0)

    def test_get_does_not_extend_ttl(self) -> None:
        self.cache.put("a", "x", ttl=10)
        self.clock.advance(5)
        self.cache.get("a")
        self.clock.advance(5)
        self.assertNotIn("a", self.cache)

    def test_overwrite_resets_ttl(self) -> None:
        self.cache.put("a", "x", ttl=10)
        self.clock.advance(8)
        self.cache.put("a", "y", ttl=10)
        self.clock.advance(8)
        self.assertEqual(self.cache.get("a"), "y")

    def test_overwrite_can_remove_ttl(self) -> None:
        self.cache.put("a", "x", ttl=1)
        self.cache.put("a", "y", ttl=None)
        self.clock.advance(1000)
        self.assertEqual(self.cache.get("a"), "y")

    def test_default_ttl_applies_and_can_be_overridden(self) -> None:
        cache: LRUCache[str, str] = LRUCache(3, self.clock, default_ttl=5)
        cache.put("default", "d")
        cache.put("explicit_default", "e", ttl=USE_DEFAULT_TTL)
        cache.put("longer", "l", ttl=20)
        cache.put("forever", "f", ttl=None)
        self.clock.advance(5)
        self.assertNotIn("default", cache)
        self.assertNotIn("explicit_default", cache)
        self.assertIn("longer", cache)
        self.assertIn("forever", cache)
        self.assertEqual(cache.remaining_ttl("longer"), 15)
        self.assertIsNone(cache.remaining_ttl("forever"))

    def test_peek_and_delete_ignore_expired_entries(self) -> None:
        self.cache.put("a", "x", ttl=1)
        self.clock.advance(1)
        self.assertEqual(self.cache.peek("a", "gone"), "gone")
        self.cache.put("b", "y", ttl=1)
        self.clock.advance(1)
        self.assertFalse(self.cache.delete("b"))

    def test_remaining_ttl_of_expired_entry_raises(self) -> None:
        self.cache.put("a", "x", ttl=1)
        self.clock.advance(2)
        with self.assertRaises(KeyError):
            self.cache.remaining_ttl("a")

    def test_len_counts_unpurged_expired_entries_until_purge(self) -> None:
        self.cache.put("a", "x", ttl=1)
        self.cache.put("b", "y", ttl=5)
        self.cache.put("c", "z")
        self.clock.advance(2)
        self.assertEqual(len(self.cache), 3)
        self.assertEqual(self.cache.purge_expired(), 1)
        self.assertEqual(len(self.cache), 2)
        self.assertEqual(self.cache.purge_expired(), 0)

    def test_keys_excludes_expired_and_preserves_order(self) -> None:
        self.cache.put("a", "x")
        self.cache.put("b", "y", ttl=1)
        self.cache.put("c", "z")
        self.cache.get("a")
        self.clock.advance(1)
        self.assertEqual(self.cache.keys(), ["c", "a"])

    def test_full_cache_evicts_lru_even_if_others_expired(self) -> None:
        self.cache.put("a", "x")
        self.cache.put("b", "y", ttl=1)
        self.cache.put("c", "z")
        self.clock.advance(1)
        self.cache.put("d", "w")
        self.assertEqual(self.cache.keys(), ["c", "d"])

    def test_invalid_ttl(self) -> None:
        for ttl in ("1", True):
            with self.subTest(ttl=ttl), self.assertRaises(TypeError):
                self.cache.put("a", "x", ttl=ttl)  # type: ignore[arg-type]
        for ttl in (0, -3, math.inf, math.nan):
            with self.subTest(ttl=ttl), self.assertRaises(ValueError):
                self.cache.put("a", "x", ttl=ttl)
        self.assertEqual(len(self.cache), 0)


class TestClock(unittest.TestCase):
    def test_clock_going_backwards_raises(self) -> None:
        clock = FakeClock(10.0)
        cache: LRUCache[str, int] = LRUCache(2, clock)
        cache.put("a", 1)
        clock.now = 9.0
        with self.assertRaises(ValueError):
            cache.get("a")
        clock.now = 10.0
        self.assertEqual(cache.get("a"), 1)

    def test_equal_readings_are_allowed(self) -> None:
        clock = FakeClock(3.0)
        cache: LRUCache[str, int] = LRUCache(2, clock)
        cache.put("a", 1)
        self.assertEqual(cache.get("a"), 1)

    def test_invalid_clock_readings(self) -> None:
        for reading in (math.nan, math.inf, "1", None, True):
            with self.subTest(reading=reading):
                cache: LRUCache[str, int] = LRUCache(1, lambda r=reading: r)  # type: ignore[misc]
                with self.assertRaises(ValueError):
                    cache.put("a", 1)
                self.assertEqual(len(cache), 0)

    def test_integer_clock_supported(self) -> None:
        ticks = iter([0, 4, 5])
        cache: LRUCache[str, int] = LRUCache(1, lambda: next(ticks), default_ttl=5)
        cache.put("a", 1)
        self.assertEqual(cache.get("a"), 1)
        self.assertIsNone(cache.get("a"))

    def test_each_operation_reads_clock_once(self) -> None:
        clock = FakeClock()
        cache: LRUCache[str, int] = LRUCache(2, clock)
        cache.put("a", 1)
        cache.get("a")
        cache.peek("a")
        _ = "a" in cache
        cache.remaining_ttl("a")
        cache.delete("a")
        self.assertEqual(clock.calls, 6)


if __name__ == "__main__":
    unittest.main()
