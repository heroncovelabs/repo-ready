import unittest

from repo_ready.rate_limit_sim_d25o1_168 import (
    SlidingWindowCounter,
    TokenBucket,
    simulate_sliding_window,
    simulate_token_bucket,
)


class TestTokenBucket(unittest.TestCase):
    def test_burst_absorption(self) -> None:
        r = simulate_token_bucket(5, 1.0, [0.0] * 7)
        self.assertEqual([d.allowed for d in r.decisions], [True] * 5 + [False] * 2)
        self.assertEqual(r.stats.rejected, 2)
        self.assertAlmostEqual(r.stats.rejection_rate, 2 / 7)

    def test_refill_precision(self) -> None:
        b = TokenBucket(2, 4.0)
        b.request(0.0)
        b.request(0.0)
        d = b.request(0.25)
        self.assertTrue(d.allowed)
        self.assertAlmostEqual(d.remaining, 0.0)
        self.assertFalse(b.request(0.25).allowed)

    def test_refill_capped(self) -> None:
        b = TokenBucket(2, 1.0)
        d = b.request(100.0)
        self.assertAlmostEqual(d.remaining, 1.0)

    def test_retry_after(self) -> None:
        b = TokenBucket(1, 2.0)
        b.request(0.0)
        d = b.request(0.0)
        self.assertFalse(d.allowed)
        self.assertAlmostEqual(d.retry_after_s, 0.5)
        self.assertTrue(b.request(0.5).allowed)

    def test_invalid(self) -> None:
        for args in [(0, 1), (1, 0), (-1, 1), (1, float("nan")), (1, float("inf"))]:
            with self.assertRaises(ValueError):
                TokenBucket(*args)
        b = TokenBucket(1, 1)
        with self.assertRaises(ValueError):
            b.request(0.0, cost=2)
        b.request(5.0)
        with self.assertRaises(ValueError):
            b.request(4.0)
        with self.assertRaises(ValueError):
            simulate_token_bucket(1, 1, [1.0, 0.5])


class TestSlidingWindow(unittest.TestCase):
    def test_burst_and_reject(self) -> None:
        r = simulate_sliding_window(3, 10.0, [0.0, 1.0, 2.0, 3.0])
        self.assertEqual([d.allowed for d in r.decisions], [True, True, True, False])
        self.assertEqual(r.decisions[0].remaining, 2.0)
        self.assertEqual(r.stats.allowed, 3)

    def test_retry_after_next_window(self) -> None:
        s = SlidingWindowCounter(2, 10.0)
        s.request(1.0)
        s.request(2.0)
        d = s.request(3.0)
        self.assertFalse(d.allowed)
        # window ends at 10 (7s); then estimate = 2*(1-f) <= 1 needs f=0.5 (5s)
        self.assertAlmostEqual(d.retry_after_s, 12.0)
        self.assertTrue(s.request(3.0 + d.retry_after_s).allowed)

    def test_weighted_previous_window(self) -> None:
        s = SlidingWindowCounter(4, 10.0)
        for t in (5.0, 6.0, 7.0, 8.0):
            self.assertTrue(s.request(t).allowed)
        d = s.request(15.0)  # estimate 4*0.5=2 -> allowed
        self.assertTrue(d.allowed)
        self.assertAlmostEqual(d.remaining, 1.0)

    def test_gap_resets(self) -> None:
        s = SlidingWindowCounter(1, 1.0)
        self.assertTrue(s.request(0.0).allowed)
        self.assertTrue(s.request(5.0).allowed)

    def test_invalid(self) -> None:
        for args in [(0, 1.0), (-1, 1.0), (1, 0.0), (1.5, 1.0), (1, -2.0)]:
            with self.assertRaises(ValueError):
                SlidingWindowCounter(*args)
        s = SlidingWindowCounter(1, 1.0)
        s.request(2.0)
        with self.assertRaises(ValueError):
            s.request(1.0)
        with self.assertRaises(ValueError):
            simulate_sliding_window(1, 1.0, [2.0, 1.0])


if __name__ == "__main__":
    unittest.main()
