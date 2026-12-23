import unittest

from repo_ready.lru_cache_explicit_clock_m23p1 import ClockError, LRUCache


class FakeClock:
    def __init__(self, start: float = 0.0) -> None:
        self.now: object = start
        self.calls = 0

    def __call__(self) -> object:
        self.calls += 1
        return self.now

    def advance(self, delta: float) -> None:
        self.now = self.now + delta  # type: ignore[operator]


class TestConstruction(unittest.TestCase):
    def test_valid_construction(self) -> None:
        cache: LRUCache[str, int] = LRUCache(3, FakeClock(), default_ttl=5)
        self.assertEqual(cache.capacity, 3)
        self.assertEqual(cache.default_ttl, 5.0)
        self.assertEqual(len(cache), 0)

    def test_construction_does_not_read_clock(self) -> None:
        clock = FakeClock()
        LRUCache(1, clock)
        self.assertEqual(clock.calls, 0)

    def test_invalid_capacity_type(self) -> None:
        for bad in (1.5, "3", None, True):
            with self.subTest(capacity=bad):
                with self.assertRaises(TypeError):
                    LRUCache(bad, FakeClock())  # type: ignore[arg-type]

    def test_non_positive_capacity(self) -> None:
        for bad in (0, -1):
            with self.subTest(capacity=bad):
                with self.assertRaises(ValueError):
                    LRUCache(bad, FakeClock())

    def test_clock_must_be_callable(self) -> None:
        with self.assertRaises(TypeError):
            LRUCache(1, 42)  # type: ignore[arg-type]

    def test_invalid_default_ttl(self) -> None:
        for bad in (0, -1, float("inf"), float("nan")):
            with self.subTest(ttl=bad):
                with self.assertRaises(ValueError):
                    LRUCache(1, FakeClock(), default_ttl=bad)
        for bad in ("5", True):
            with self.subTest(ttl=bad):
                with self.assertRaises(TypeError):
                    LRUCache(1, FakeClock(), default_ttl=bad)  # type: ignore[arg-type]


class TestLRUBehaviour(unittest.TestCase):
    def setUp(self) -> None:
        self.clock = FakeClock()
        self.cache: LRUCache[str, int] = LRUCache(2, self.clock)

    def test_put_and_get(self) -> None:
        self.assertIsNone(self.cache.put("a", 1))
        self.assertEqual(self.cache.get("a"), 1)
        self.assertIn("a", self.cache)
        self.assertEqual(len(self.cache), 1)

    def test_get_missing_returns_default(self) -> None:
        self.assertIsNone(self.cache.get("missing"))
        self.assertEqual(self.cache.get("missing", -1), -1)

    def test_falsy_values_are_stored(self) -> None:
        self.cache.put("zero", 0)
        self.assertEqual(self.cache.get("zero", -1), 0)

    def test_evicts_least_recently_used(self) -> None:
        self.cache.put("a", 1)
        self.cache.put("b", 2)
        self.assertEqual(self.cache.put("c", 3), "a")
        self.assertNotIn("a", self.cache)
        self.assertEqual(self.cache.keys(), ["b", "c"])

    def test_get_refreshes_recency(self) -> None:
        self.cache.put("a", 1)
        self.cache.put("b", 2)
        self.cache.get("a")
        self.assertEqual(self.cache.put("c", 3), "b")
        self.assertEqual(self.cache.keys(), ["a", "c"])

    def test_peek_does_not_refresh_recency(self) -> None:
        self.cache.put("a", 1)
        self.cache.put("b", 2)
        self.assertEqual(self.cache.peek("a"), 1)
        self.assertEqual(self.cache.peek("zzz", 7), 7)
        self.assertEqual(self.cache.put("c", 3), "a")

    def test_contains_does_not_refresh_recency(self) -> None:
        self.cache.put("a", 1)
        self.cache.put("b", 2)
        self.assertIn("a", self.cache)
        self.assertEqual(self.cache.put("c", 3), "a")

    def test_overwrite_updates_value_and_recency_without_eviction(self) -> None:
        self.cache.put("a", 1)
        self.cache.put("b", 2)
        self.assertIsNone(self.cache.put("a", 10))
        self.assertEqual(len(self.cache), 2)
        self.assertEqual(self.cache.get("a"), 10)
        self.assertEqual(self.cache.put("c", 3), "b")

    def test_capacity_one(self) -> None:
        cache: LRUCache[str, int] = LRUCache(1, self.clock)
        cache.put("a", 1)
        self.assertEqual(cache.put("b", 2), "a")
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

    def test_unhashable_key(self) -> None:
        with self.assertRaises(TypeError):
            self.cache.put([1], 1)  # type: ignore[arg-type]
        with self.assertRaises(TypeError):
            self.cache.get([1])  # type: ignore[arg-type]
        self.assertNotIn([1], self.cache)

    def test_deterministic_order_across_runs(self) -> None:
        def run() -> list[str]:
            cache: LRUCache[str, int] = LRUCache(3, FakeClock())
            for i, key in enumerate("abcdeab"):
                cache.put(key, i)
            cache.get("e")
            return cache.keys()

        self.assertEqual(run(), run())
        self.assertEqual(run(), ["a", "b", "e"])


class TestTTL(unittest.TestCase):
    def setUp(self) -> None:
        self.clock = FakeClock(100.0)
        self.cache: LRUCache[str, int] = LRUCache(3, self.clock)

    def test_entry_without_ttl_never_expires(self) -> None:
        self.cache.put("a", 1)
        self.clock.advance(1e9)
        self.assertEqual(self.cache.get("a"), 1)

    def test_entry_expires_at_exact_boundary(self) -> None:
        self.cache.put("a", 1, ttl=10)
        self.clock.advance(9.999)
        self.assertEqual(self.cache.get("a"), 1)
        self.clock.advance(0.001)
        self.assertIsNone(self.cache.get("a"))
        self.assertEqual(len(self.cache), 0)

    def test_default_ttl_applies_and_can_be_overridden(self) -> None:
        cache: LRUCache[str, int] = LRUCache(3, self.clock, default_ttl=5)
        cache.put("short", 1)
        cache.put("long", 2, ttl=50)
        self.clock.advance(5)
        self.assertNotIn("short", cache)
        self.assertIn("long", cache)

    def test_get_does_not_extend_ttl(self) -> None:
        self.cache.put("a", 1, ttl=10)
        self.clock.advance(6)
        self.assertEqual(self.cache.get("a"), 1)
        self.clock.advance(4)
        self.assertIsNone(self.cache.get("a"))

    def test_overwrite_resets_ttl(self) -> None:
        self.cache.put("a", 1, ttl=10)
        self.clock.advance(8)
        self.cache.put("a", 2, ttl=10)
        self.clock.advance(8)
        self.assertEqual(self.cache.get("a"), 2)

    def test_overwrite_without_ttl_clears_expiry(self) -> None:
        self.cache.put("a", 1, ttl=1)
        self.cache.put("a", 2)
        self.clock.advance(100)
        self.assertEqual(self.cache.get("a"), 2)

    def test_expired_entries_are_lazy_until_touched(self) -> None:
        self.cache.put("a", 1, ttl=1)
        self.cache.put("b", 2)
        self.clock.advance(1)
        self.assertEqual(len(self.cache), 2)
        self.assertEqual(self.cache.peek("a", -1), -1)
        self.assertEqual(len(self.cache), 1)

    def test_purge_expired(self) -> None:
        self.cache.put("a", 1, ttl=1)
        self.cache.put("b", 2, ttl=2)
        self.cache.put("c", 3)
        self.clock.advance(2)
        self.assertEqual(self.cache.purge_expired(), 2)
        self.assertEqual(self.cache.keys(), ["c"])
        self.assertEqual(self.cache.purge_expired(), 0)

    def test_keys_excludes_expired(self) -> None:
        self.cache.put("a", 1, ttl=1)
        self.cache.put("b", 2)
        self.clock.advance(1)
        self.assertEqual(self.cache.keys(), ["b"])

    def test_delete_expired_returns_false(self) -> None:
        self.cache.put("a", 1, ttl=1)
        self.clock.advance(1)
        self.assertFalse(self.cache.delete("a"))
        self.assertEqual(len(self.cache), 0)

    def test_expired_slot_reused_without_eviction(self) -> None:
        self.cache.put("a", 1, ttl=1)
        self.cache.put("b", 2)
        self.cache.put("c", 3)
        self.clock.advance(1)
        self.assertNotIn("a", self.cache)
        self.assertIsNone(self.cache.put("d", 4))
        self.assertEqual(self.cache.keys(), ["b", "c", "d"])

    def test_full_cache_evicts_lru_even_if_expired(self) -> None:
        self.cache.put("a", 1, ttl=1)
        self.cache.put("b", 2)
        self.cache.put("c", 3)
        self.clock.advance(1)
        self.assertEqual(self.cache.put("d", 4), "a")

    def test_integer_clock_values(self) -> None:
        clock = FakeClock(0)
        cache: LRUCache[str, int] = LRUCache(1, clock)
        cache.put("a", 1, ttl=3)
        clock.now = 2
        self.assertEqual(cache.get("a"), 1)
        clock.now = 3
        self.assertIsNone(cache.get("a"))

    def test_invalid_per_entry_ttl(self) -> None:
        for bad in (0, -0.5, float("inf"), float("nan")):
            with self.subTest(ttl=bad):
                with self.assertRaises(ValueError):
                    self.cache.put("a", 1, ttl=bad)
        for bad in ("1", False):
            with self.subTest(ttl=bad):
                with self.assertRaises(TypeError):
                    self.cache.put("a", 1, ttl=bad)  # type: ignore[arg-type]
        self.assertEqual(len(self.cache), 0)


class TestClockValidation(unittest.TestCase):
    def test_clock_going_backwards_raises(self) -> None:
        clock = FakeClock(10.0)
        cache: LRUCache[str, int] = LRUCache(2, clock)
        cache.put("a", 1)
        clock.now = 9.0
        with self.assertRaises(ClockError):
            cache.get("a")

    def test_clock_standing_still_is_allowed(self) -> None:
        clock = FakeClock(10.0)
        cache: LRUCache[str, int] = LRUCache(2, clock)
        cache.put("a", 1)
        self.assertEqual(cache.get("a"), 1)
        self.assertEqual(cache.get("a"), 1)

    def test_non_numeric_clock_value_raises(self) -> None:
        for bad in ("10", None, True):
            with self.subTest(value=bad):
                clock = FakeClock()
                clock.now = bad
                cache: LRUCache[str, int] = LRUCache(1, clock)
                with self.assertRaises(ClockError):
                    cache.put("a", 1)

    def test_non_finite_clock_value_raises(self) -> None:
        for bad in (float("nan"), float("inf")):
            with self.subTest(value=bad):
                clock = FakeClock()
                clock.now = bad
                cache: LRUCache[str, int] = LRUCache(1, clock)
                with self.assertRaises(ClockError):
                    cache.get("a")

    def test_clock_error_is_value_error(self) -> None:
        self.assertTrue(issubclass(ClockError, ValueError))

    def test_failed_put_leaves_cache_unchanged(self) -> None:
        clock = FakeClock(5.0)
        cache: LRUCache[str, int] = LRUCache(1, clock)
        cache.put("a", 1)
        clock.now = 4.0
        with self.assertRaises(ClockError):
            cache.put("b", 2)
        clock.now = 5.0
        self.assertEqual(cache.keys(), ["a"])

    def test_clock_read_once_per_operation(self) -> None:
        clock = FakeClock()
        cache: LRUCache[str, int] = LRUCache(2, clock)
        cache.put("a", 1)
        cache.get("a")
        cache.peek("a")
        _ = "a" in cache
        cache.delete("a")
        self.assertEqual(clock.calls, 5)


if __name__ == "__main__":
    unittest.main()
