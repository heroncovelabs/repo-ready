import unittest

from repo_ready.token_bucket_rate_limiter_c23p1 import TokenBucket


class TestTokenBucket(unittest.TestCase):
    def test_starts_full(self) -> None:
        b = TokenBucket(5, 1.0)
        self.assertEqual(b.available(0.0), 5.0)
        self.assertEqual(b.capacity, 5.0)
        self.assertEqual(b.refill_rate, 1.0)

    def test_consume_and_deny(self) -> None:
        b = TokenBucket(2, 1.0)
        self.assertTrue(b.try_acquire(0.0))
        self.assertTrue(b.try_acquire(0.0))
        self.assertFalse(b.try_acquire(0.0))

    def test_refill(self) -> None:
        b = TokenBucket(2, 1.0)
        b.try_acquire(0.0, 2)
        self.assertFalse(b.try_acquire(0.5))
        self.assertTrue(b.try_acquire(1.0))

    def test_refill_caps_at_capacity(self) -> None:
        b = TokenBucket(2, 1.0)
        b.try_acquire(0.0, 2)
        self.assertEqual(b.available(100.0), 2.0)

    def test_failed_acquire_keeps_tokens(self) -> None:
        b = TokenBucket(3, 1.0)
        b.try_acquire(0.0, 3)
        self.assertFalse(b.try_acquire(1.0, 2))
        self.assertEqual(b.available(1.0), 1.0)

    def test_time_until_available(self) -> None:
        b = TokenBucket(4, 2.0, start=10.0)
        self.assertEqual(b.time_until_available(10.0, 1), 0.0)
        b.try_acquire(10.0, 4)
        self.assertEqual(b.time_until_available(10.0, 2), 1.0)
        self.assertEqual(b.time_until_available(10.5, 2), 0.5)

    def test_same_timestamp_allowed(self) -> None:
        b = TokenBucket(1, 1.0, start=5.0)
        self.assertEqual(b.available(5.0), 1.0)

    def test_backwards_time_rejected(self) -> None:
        b = TokenBucket(1, 1.0, start=5.0)
        with self.assertRaises(ValueError):
            b.try_acquire(4.0)

    def test_invalid_construction(self) -> None:
        for args in [(0, 1), (-1, 1), (1, 0), (1, -1),
                     (float("nan"), 1), (1, float("inf"))]:
            with self.assertRaises(ValueError):
                TokenBucket(*args)
        with self.assertRaises(ValueError):
            TokenBucket(1, 1, start=float("nan"))
        for args in [("1", 1), (1, None), (True, 1)]:
            with self.assertRaises(TypeError):
                TokenBucket(*args)  # type: ignore[arg-type]

    def test_invalid_tokens(self) -> None:
        b = TokenBucket(2, 1.0)
        for t in (0, -1, float("nan"), 3):
            with self.assertRaises(ValueError):
                b.try_acquire(0.0, t)
            with self.assertRaises(ValueError):
                b.time_until_available(0.0, t)
        with self.assertRaises(TypeError):
            b.try_acquire(0.0, "1")  # type: ignore[arg-type]

    def test_invalid_now(self) -> None:
        b = TokenBucket(2, 1.0)
        with self.assertRaises(ValueError):
            b.available(float("inf"))
        with self.assertRaises(TypeError):
            b.available(None)  # type: ignore[arg-type]


if __name__ == "__main__":
    unittest.main()
