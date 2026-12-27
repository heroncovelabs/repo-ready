import unittest

from repo_ready.rate_limit_sim_d27o9b_036 import (
    SlidingWindowCounter,
    TokenBucket,
    simulate,
    simulate_sliding_window,
    simulate_token_bucket,
)


class TokenBucketTests(unittest.TestCase):
    def test_burst_absorption(self) -> None:
        r = simulate_token_bucket(5, 1, [0.0] * 7)
        self.assertEqual([d.allowed for d in r.decisions], [True] * 5 + [False] * 2)
        self.assertEqual(r.stats.rejected, 2)
        self.assertAlmostEqual(r.stats.rejection_rate, 2 / 7)
        self.assertEqual(r.decisions[0].remaining, 4)

    def test_refill_precision(self) -> None:
        b = TokenBucket(2, 0.5)
        self.assertTrue(b.request(0.0, 2).allowed)
        self.assertAlmostEqual(b.tokens(1.0), 0.5)
        self.assertFalse(b.request(1.0).allowed)
        self.assertTrue(b.request(2.0).allowed)
        self.assertAlmostEqual(b.tokens(1000.0), 2.0)

    def test_retry_after(self) -> None:
        b = TokenBucket(1, 4)
        self.assertTrue(b.request(0.0).allowed)
        d = b.request(0.1)
        self.assertFalse(d.allowed)
        self.assertAlmostEqual(d.retry_after_s, 0.15)
        self.assertTrue(b.request(0.1 + d.retry_after_s).allowed)

    def test_invalid(self) -> None:
        for args in [(0, 1), (1, 0), (-1, 1), (1, float("nan")), (True, 1)]:
            with self.assertRaises(ValueError):
                TokenBucket(*args)
        b = TokenBucket(2, 1)
        with self.assertRaises(ValueError):
            b.request(0.0, 3)
        with self.assertRaises(ValueError):
            b.request(0.0, 0)
        b.request(5.0)
        with self.assertRaises(ValueError):
            b.request(4.0)
        with self.assertRaises(ValueError):
            simulate(TokenBucket(1, 1), [1.0, 0.5])
        with self.assertRaises(ValueError):
            simulate(TokenBucket(1, 1), [float("inf")])


class SlidingWindowTests(unittest.TestCase):
    def test_burst_absorption(self) -> None:
        r = simulate_sliding_window(3, 10, [0, 0, 0, 0, 1])
        self.assertEqual([d.allowed for d in r.decisions], [True] * 3 + [False] * 2)
        self.assertEqual(r.decisions[2].remaining, 0)
        self.assertEqual(r.stats.allowed, 3)

    def test_weighted_previous_window(self) -> None:
        w = SlidingWindowCounter(4, 10)
        for _ in range(4):
            self.assertTrue(w.request(0.0).allowed)
        # at t=15 the previous window weighs 0.5 -> 2 used, 2 free
        self.assertTrue(w.request(15.0).allowed)
        self.assertTrue(w.request(15.0).allowed)
        self.assertFalse(w.request(15.0).allowed)

    def test_retry_after(self) -> None:
        w = SlidingWindowCounter(2, 10)
        w.request(0.0)
        w.request(0.0)
        d = w.request(5.0)
        self.assertFalse(d.allowed)
        # window rolls at t=10 (prev=2, cur=0); need 2*(1-f)+1 <= 2 -> f=0.5 -> t=15
        self.assertAlmostEqual(d.retry_after_s, 10.0)
        self.assertTrue(w.request(5.0 + d.retry_after_s).allowed)

    def test_idle_gap_resets(self) -> None:
        w = SlidingWindowCounter(1, 1)
        self.assertTrue(w.request(0.0).allowed)
        self.assertTrue(w.request(10.0).allowed)

    def test_invalid(self) -> None:
        for args in [(0, 1), (1, 0), (1, -2), (float("inf"), 1)]:
            with self.assertRaises(ValueError):
                SlidingWindowCounter(*args)
        w = SlidingWindowCounter(2, 1)
        w.request(3.0)
        with self.assertRaises(ValueError):
            w.request(2.0)
        with self.assertRaises(ValueError):
            simulate_sliding_window(1, 1, [(0.0, 1), (1.0, 0)])
        with self.assertRaises(ValueError):
            simulate_sliding_window(1, 1, [(0.0, 1, 2)])


if __name__ == "__main__":
    unittest.main()
