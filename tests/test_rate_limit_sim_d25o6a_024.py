import unittest

from repo_ready.rate_limit_sim_d25o6a_024 import (
    SlidingWindowCounter,
    TokenBucket,
    simulate,
)


class TestTokenBucket(unittest.TestCase):
    def test_burst_absorption(self) -> None:
        r = simulate(TokenBucket(5, 1), [0.0] * 7)
        self.assertEqual([d.allowed for d in r.decisions], [True] * 5 + [False] * 2)
        self.assertEqual(r.stats.rejected, 2)
        self.assertAlmostEqual(r.stats.rejection_rate, 2 / 7)
        self.assertEqual(r.decisions[4].remaining, 0.0)

    def test_refill_precision(self) -> None:
        b = TokenBucket(2, 4.0)
        b.request(0.0)
        b.request(0.0)
        d = b.request(0.25)
        self.assertTrue(d.allowed)
        self.assertAlmostEqual(d.remaining, 0.0)
        self.assertFalse(b.request(0.3).allowed)

    def test_refill_capped(self) -> None:
        b = TokenBucket(2, 1.0)
        b.request(0.0)
        self.assertEqual(b.request(100.0).remaining, 1.0)

    def test_retry_after(self) -> None:
        b = TokenBucket(1, 2.0)
        b.request(0.0)
        d = b.request(0.1)
        self.assertFalse(d.allowed)
        self.assertAlmostEqual(d.retry_after_s, 0.4)
        self.assertTrue(b.request(0.1 + d.retry_after_s + 1e-9).allowed)

    def test_invalid(self) -> None:
        for args in [(0, 1), (1, 0), (-1, 1), (1, float("nan")), (True, 1)]:
            with self.assertRaises(ValueError):
                TokenBucket(*args)
        with self.assertRaises(ValueError):
            TokenBucket(1, 1).request(0.0, cost=2)
        with self.assertRaises(ValueError):
            TokenBucket(1, 1).request(0.0, cost=0)

    def test_non_monotonic(self) -> None:
        with self.assertRaises(ValueError):
            simulate(TokenBucket(1, 1), [1.0, 0.5])
        b = TokenBucket(1, 1)
        b.request(1.0)
        with self.assertRaises(ValueError):
            b.request(0.0)


class TestSlidingWindowCounter(unittest.TestCase):
    def test_burst_and_reject(self) -> None:
        r = simulate(SlidingWindowCounter(3, 10.0), [0.0, 1.0, 2.0, 3.0])
        self.assertEqual([d.allowed for d in r.decisions], [True, True, True, False])
        self.assertEqual(r.decisions[2].remaining, 0.0)
        self.assertEqual(r.stats.rejected, 1)

    def test_previous_window_weighting(self) -> None:
        w = SlidingWindowCounter(2, 10.0)
        w.request(0.0)
        w.request(1.0)
        # at t=15, previous weight 0.5 -> estimate 1, one slot left
        self.assertTrue(w.request(15.0).allowed)
        self.assertFalse(w.request(15.0).allowed)

    def test_retry_after_is_sufficient(self) -> None:
        w = SlidingWindowCounter(2, 10.0)
        w.request(0.0)
        w.request(1.0)
        d = w.request(2.0)
        self.assertFalse(d.allowed)
        self.assertGreater(d.retry_after_s, 0.0)
        self.assertTrue(w.request(2.0 + d.retry_after_s + 1e-9).allowed)

    def test_idle_resets(self) -> None:
        w = SlidingWindowCounter(1, 5.0)
        w.request(0.0)
        self.assertTrue(w.request(100.0).allowed)

    def test_invalid(self) -> None:
        for args in [(0, 1.0), (1, 0.0), (1, -2.0), (-1, 1.0)]:
            with self.assertRaises(ValueError):
                SlidingWindowCounter(*args)
        with self.assertRaises(ValueError):
            simulate(SlidingWindowCounter(1, 1.0), [2.0, 1.0])

    def test_empty_trace(self) -> None:
        r = simulate(SlidingWindowCounter(1, 1.0), [])
        self.assertEqual(r.stats.total, 0)
        self.assertEqual(r.stats.rejection_rate, 0.0)


if __name__ == "__main__":
    unittest.main()
