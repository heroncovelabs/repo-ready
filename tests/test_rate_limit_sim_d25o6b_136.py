import unittest

from repo_ready.rate_limit_sim_d25o6b_136 import (
    SlidingWindowCounter,
    TokenBucket,
    simulate,
)


class TokenBucketTests(unittest.TestCase):
    def test_burst_absorption(self):
        res = simulate(TokenBucket(5, 1), [0.0] * 8)
        self.assertEqual([d.allowed for d in res.decisions], [True] * 5 + [False] * 3)
        self.assertEqual(res.stats.rejected, 3)
        self.assertEqual(res.stats.allowed, 5)
        self.assertAlmostEqual(res.stats.rejection_rate, 3 / 8)
        self.assertEqual(res.decisions[0].remaining, 4)

    def test_refill_precision(self):
        b = TokenBucket(2, 4.0)
        b.allow(0.0)
        b.allow(0.0)
        self.assertFalse(b.allow(0.0).allowed)
        d = b.allow(0.25)
        self.assertTrue(d.allowed)
        self.assertAlmostEqual(d.remaining, 0.0)
        self.assertFalse(b.allow(0.4).allowed)

    def test_refill_caps_at_capacity(self):
        b = TokenBucket(3, 10)
        self.assertEqual(b.allow(100.0).remaining, 2)

    def test_retry_after(self):
        b = TokenBucket(1, 2.0)
        b.allow(0.0)
        d = b.allow(0.1)
        self.assertFalse(d.allowed)
        self.assertAlmostEqual(d.retry_after_s, 0.4)
        self.assertTrue(b.allow(0.1 + d.retry_after_s + 1e-9).allowed)

    def test_initial_tokens(self):
        self.assertFalse(TokenBucket(2, 1, initial_tokens=0).allow(0.0).allowed)

    def test_invalid(self):
        for args in [(0, 1), (1, 0), (-1, 1), (1, float("nan")), (1, float("inf"))]:
            with self.assertRaises(ValueError):
                TokenBucket(*args)
        with self.assertRaises(ValueError):
            TokenBucket(2, 1, initial_tokens=3)
        b = TokenBucket(2, 1)
        with self.assertRaises(ValueError):
            b.allow(0.0, cost=0)
        with self.assertRaises(ValueError):
            b.allow(0.0, cost=3)
        b.allow(5.0)
        with self.assertRaises(ValueError):
            b.allow(4.0)


class SlidingWindowTests(unittest.TestCase):
    def test_burst_absorption(self):
        res = simulate(SlidingWindowCounter(3, 10), [0.0, 0.0, 0.0, 0.0])
        self.assertEqual([d.allowed for d in res.decisions], [True, True, True, False])
        self.assertEqual(res.decisions[2].remaining, 0)

    def test_weighted_previous_window(self):
        w = SlidingWindowCounter(4, 10)
        for _ in range(4):
            self.assertTrue(w.allow(5.0).allowed)
        # at t=15 previous weight is 0.5 -> estimate 2, room for 2 more
        self.assertTrue(w.allow(15.0).allowed)
        self.assertTrue(w.allow(15.0).allowed)
        self.assertFalse(w.allow(15.0).allowed)

    def test_retry_after(self):
        w = SlidingWindowCounter(4, 10)
        for _ in range(4):
            w.allow(5.0)
        d = w.allow(10.0)
        self.assertFalse(d.allowed)
        self.assertAlmostEqual(d.retry_after_s, 2.5)
        self.assertTrue(w.allow(10.0 + d.retry_after_s + 1e-9).allowed)

    def test_retry_after_next_window(self):
        w = SlidingWindowCounter(2, 10)
        w.allow(1.0)
        w.allow(2.0)
        d = w.allow(3.0)
        self.assertFalse(d.allowed)
        self.assertAlmostEqual(d.retry_after_s, 10.0 - 3.0 + 10.0 * (1 - 1 / 2))

    def test_idle_gap_resets(self):
        w = SlidingWindowCounter(1, 5)
        self.assertTrue(w.allow(0.0).allowed)
        self.assertTrue(w.allow(100.0).allowed)

    def test_invalid(self):
        for args in [(0, 1), (1, 0), (-2, 1), (1, -1), (1, float("inf"))]:
            with self.assertRaises(ValueError):
                SlidingWindowCounter(*args)
        w = SlidingWindowCounter(1, 1)
        with self.assertRaises(ValueError):
            w.allow(2.0, cost=2)
        w.allow(2.0)
        with self.assertRaises(ValueError):
            w.allow(1.0)


class SimulateTests(unittest.TestCase):
    def test_non_monotonic_trace(self):
        with self.assertRaises(ValueError):
            simulate(TokenBucket(1, 1), [0.0, 2.0, 1.0])

    def test_bad_timestamp(self):
        with self.assertRaises(ValueError):
            simulate(TokenBucket(1, 1), [float("nan")])

    def test_empty_trace(self):
        res = simulate(TokenBucket(1, 1), [])
        self.assertEqual(res.stats.total, 0)
        self.assertEqual(res.stats.rejection_rate, 0.0)

    def test_deterministic(self):
        trace = [0.0, 0.1, 0.2, 1.5, 1.6, 4.0]
        self.assertEqual(
            simulate(TokenBucket(2, 1), trace), simulate(TokenBucket(2, 1), trace)
        )


if __name__ == "__main__":
    unittest.main()
