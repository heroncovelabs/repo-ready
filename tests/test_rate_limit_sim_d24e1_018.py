import unittest

from repo_ready.rate_limit_sim_d24e1_018 import (
    SlidingWindowCounter,
    TokenBucket,
    simulate,
)


class TestTokenBucket(unittest.TestCase):
    def test_burst_absorption_then_reject(self) -> None:
        res = simulate(TokenBucket(3, 1.0), [0.0] * 5)
        self.assertEqual([d.allowed for d in res.decisions], [True] * 3 + [False] * 2)
        self.assertEqual(res.stats.rejected, 2)
        self.assertAlmostEqual(res.stats.rejection_rate, 0.4)

    def test_refill_precision_and_retry_after(self) -> None:
        b = TokenBucket(2, 4.0)
        b.request(0.0)
        b.request(0.0)
        d = b.request(0.0)
        self.assertFalse(d.allowed)
        self.assertAlmostEqual(d.retry_after_s, 0.25)
        d = b.request(0.25)
        self.assertTrue(d.allowed)
        self.assertAlmostEqual(d.remaining, 0.0)

    def test_refill_caps_at_capacity(self) -> None:
        b = TokenBucket(2, 1.0)
        b.request(0.0)
        d = b.request(100.0)
        self.assertEqual(d.remaining, 1.0)


class TestSlidingWindow(unittest.TestCase):
    def test_limit_and_retry_after(self) -> None:
        w = SlidingWindowCounter(2, 10.0)
        self.assertTrue(w.request(0.0).allowed)
        self.assertTrue(w.request(3.0).allowed)
        d = w.request(4.0)
        self.assertFalse(d.allowed)
        self.assertAlmostEqual(d.retry_after_s, 6.0)
        self.assertTrue(w.request(10.0).allowed)

    def test_remaining(self) -> None:
        w = SlidingWindowCounter(3, 5.0)
        self.assertEqual(w.request(0.0).remaining, 2.0)


class TestValidation(unittest.TestCase):
    def test_invalid_parameters(self) -> None:
        for args in [(0, 1), (1, 0), (-1, 1), (float("nan"), 1)]:
            with self.assertRaises(ValueError):
                TokenBucket(*args)
        with self.assertRaises(ValueError):
            SlidingWindowCounter(0, 1.0)
        with self.assertRaises(ValueError):
            SlidingWindowCounter(1, -1.0)

    def test_non_monotonic_trace(self) -> None:
        with self.assertRaises(ValueError):
            simulate(TokenBucket(1, 1), [1.0, 0.5])
        b = TokenBucket(1, 1)
        b.request(1.0)
        with self.assertRaises(ValueError):
            b.request(0.0)

    def test_cost_validation(self) -> None:
        with self.assertRaises(ValueError):
            TokenBucket(1, 1).request(0.0, 2.0)
        with self.assertRaises(ValueError):
            simulate(TokenBucket(1, 1), [0.0], costs=[1, 1])


if __name__ == "__main__":
    unittest.main()
