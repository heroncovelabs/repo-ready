import unittest

from repo_ready.rate_limit_sim_d26o8b_148 import (
    SlidingWindowCounter,
    TokenBucket,
    simulate,
)


class TestTokenBucket(unittest.TestCase):
    def test_burst_absorption(self) -> None:
        res = simulate(TokenBucket(rate=1.0, capacity=5), [0.0] * 8)
        self.assertEqual([d.allowed for d in res.decisions], [True] * 5 + [False] * 3)
        self.assertEqual(res.stats.rejected, 3)
        self.assertAlmostEqual(res.stats.rejection_rate, 3 / 8)

    def test_refill_precision(self) -> None:
        b = TokenBucket(rate=2.0, capacity=4)
        for _ in range(4):
            self.assertTrue(b.request(0.0).allowed)
        self.assertAlmostEqual(b.tokens(0.25), 0.5)
        self.assertFalse(b.request(0.25).allowed)
        d = b.request(0.5)
        self.assertTrue(d.allowed)
        self.assertAlmostEqual(d.remaining, 0.0)
        self.assertAlmostEqual(b.tokens(100.0), 4.0)

    def test_retry_after(self) -> None:
        b = TokenBucket(rate=2.0, capacity=2)
        b.request(0.0)
        b.request(0.0)
        d = b.request(0.0)
        self.assertFalse(d.allowed)
        self.assertAlmostEqual(d.retry_after_s, 0.5)
        self.assertTrue(b.request(0.5).allowed)

    def test_invalid(self) -> None:
        for args in [(0, 1), (1, 0), (-1, 1), (float("nan"), 1), (1, float("inf"))]:
            with self.assertRaises(ValueError):
                TokenBucket(*args)
        b = TokenBucket(1, 1)
        with self.assertRaises(ValueError):
            b.request(1.0, cost=2)
        b.request(5.0)
        with self.assertRaises(ValueError):
            b.request(4.0)
        with self.assertRaises(ValueError):
            simulate(TokenBucket(1, 1), [1.0, 0.5])


class TestSlidingWindowCounter(unittest.TestCase):
    def test_burst_absorption(self) -> None:
        res = simulate(SlidingWindowCounter(limit=3, window_s=10), [0.0] * 5)
        self.assertEqual([d.allowed for d in res.decisions], [True] * 3 + [False] * 2)
        self.assertEqual(res.decisions[2].remaining, 0.0)

    def test_weighted_previous_window(self) -> None:
        w = SlidingWindowCounter(limit=4, window_s=10)
        for _ in range(4):
            self.assertTrue(w.request(5.0).allowed)
        self.assertAlmostEqual(w.remaining(15.0), 2.0)
        self.assertTrue(w.request(15.0).allowed)
        self.assertTrue(w.request(15.0).allowed)
        self.assertFalse(w.request(15.0).allowed)

    def test_retry_after(self) -> None:
        w = SlidingWindowCounter(limit=2, window_s=10)
        w.request(0.0)
        w.request(0.0)
        d = w.request(4.0)
        self.assertFalse(d.allowed)
        self.assertGreater(d.retry_after_s, 0.0)
        self.assertTrue(w.request(4.0 + d.retry_after_s + 1e-6).allowed)

    def test_idle_gap_resets(self) -> None:
        w = SlidingWindowCounter(limit=2, window_s=1)
        w.request(0.0)
        w.request(0.0)
        self.assertAlmostEqual(w.remaining(5.0), 2.0)

    def test_invalid(self) -> None:
        for args in [(0, 1), (1, 0), (-1, 1), (1, -2)]:
            with self.assertRaises(ValueError):
                SlidingWindowCounter(*args)
        w = SlidingWindowCounter(1, 1)
        w.request(3.0)
        with self.assertRaises(ValueError):
            w.request(2.0)
        with self.assertRaises(ValueError):
            simulate(w, [(5.0, 1), (4.0, 1)])


if __name__ == "__main__":
    unittest.main()
