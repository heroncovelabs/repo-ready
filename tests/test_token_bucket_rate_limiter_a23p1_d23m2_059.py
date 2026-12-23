import unittest

from repo_ready.token_bucket_rate_limiter_a23p1_d23m2_059 import TokenBucket


class TestTokenBucket(unittest.TestCase):
    def test_starts_full_and_drains(self) -> None:
        b = TokenBucket(2, 1.0)
        self.assertTrue(b.try_acquire(0.0))
        self.assertTrue(b.try_acquire(0.0))
        self.assertFalse(b.try_acquire(0.0))

    def test_refill(self) -> None:
        b = TokenBucket(2, 2.0)
        b.try_acquire(0.0, 2)
        self.assertEqual(b.available(0.25), 0.5)
        self.assertFalse(b.try_acquire(0.25))
        self.assertTrue(b.try_acquire(0.5))

    def test_cap(self) -> None:
        b = TokenBucket(3, 1.0)
        self.assertEqual(b.available(100.0), 3.0)

    def test_time_until(self) -> None:
        b = TokenBucket(4, 2.0, start=10.0)
        b.try_acquire(10.0, 4)
        self.assertEqual(b.time_until_available(10.0, 2), 1.0)
        self.assertEqual(b.time_until_available(11.0, 2), 0.0)

    def test_failed_acquire_keeps_tokens(self) -> None:
        b = TokenBucket(2, 1.0)
        b.try_acquire(0.0, 2)
        self.assertFalse(b.try_acquire(0.5, 1))
        self.assertEqual(b.available(0.5), 0.5)

    def test_backwards_time(self) -> None:
        b = TokenBucket(1, 1.0, start=5.0)
        with self.assertRaises(ValueError):
            b.available(4.0)

    def test_invalid_construction(self) -> None:
        for args in [(0, 1), (-1, 1), (1, 0), (1, float("nan")), (float("inf"), 1)]:
            with self.assertRaises(ValueError):
                TokenBucket(*args)
        with self.assertRaises(TypeError):
            TokenBucket("1", 1)  # type: ignore[arg-type]
        with self.assertRaises(TypeError):
            TokenBucket(True, 1)
        with self.assertRaises(ValueError):
            TokenBucket(1, 1, start=float("nan"))

    def test_invalid_tokens_and_now(self) -> None:
        b = TokenBucket(2, 1.0)
        for t in (0, -1, 3, float("nan")):
            with self.assertRaises(ValueError):
                b.try_acquire(0.0, t)
            with self.assertRaises(ValueError):
                b.time_until_available(0.0, t)
        with self.assertRaises(TypeError):
            b.try_acquire(None)  # type: ignore[arg-type]
        with self.assertRaises(ValueError):
            b.available(float("inf"))

    def test_properties(self) -> None:
        b = TokenBucket(5, 2)
        self.assertEqual((b.capacity, b.refill_rate), (5.0, 2.0))


if __name__ == "__main__":
    unittest.main()
