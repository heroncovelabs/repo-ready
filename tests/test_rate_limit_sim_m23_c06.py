import unittest

from repo_ready.rate_limit_sim_m23_c06 import (
    SlidingWindowCounter,
    TokenBucket,
    simulate,
)


class TestTokenBucket(unittest.TestCase):
    def test_burst_absorption_then_reject(self) -> None:
        r = simulate(TokenBucket(1.0, 3.0), [0.0] * 5)
        self.assertEqual([d.allowed for d in r.decisions], [True] * 3 + [False] * 2)
        self.assertEqual(r.stats.rejected, 2)
        self.assertAlmostEqual(r.stats.rejection_rate, 0.4)
        self.assertEqual(r.decisions[0].remaining, 2.0)

    def test_retry_after_and_refill(self) -> None:
        b = TokenBucket(2.0, 1.0)
        self.assertTrue(b.request(0.0).allowed)
        d = b.request(0.1)
        self.assertFalse(d.allowed)
        self.assertAlmostEqual(d.retry_after_s, 0.4)
        self.assertTrue(b.request(0.1 + d.retry_after_s).allowed)

    def test_refill_capped(self) -> None:
        b = TokenBucket(1.0, 2.0)
        b.request(0.0)
        self.assertEqual(b.request(100.0).remaining, 1.0)


class TestSlidingWindow(unittest.TestCase):
    def test_limit_and_retry(self) -> None:
        w = SlidingWindowCounter(2, 10.0)
        self.assertTrue(w.request(0.0).allowed)
        self.assertTrue(w.request(1.0).allowed)
        d = w.request(2.0)
        self.assertFalse(d.allowed)
        self.assertEqual(d.remaining, 0.0)
        self.assertTrue(w.request(2.0 + d.retry_after_s + 1e-6).allowed)

    def test_weighted_previous_window(self) -> None:
        w = SlidingWindowCounter(2, 10.0)
        w.request(1.0)
        w.request(2.0)
        # at t=15 estimate = 2*0.5 = 1 -> one more allowed
        self.assertTrue(w.request(15.0).allowed)
        self.assertFalse(w.request(15.0).allowed)

    def test_gap_resets(self) -> None:
        w = SlidingWindowCounter(1, 5.0)
        w.request(0.0)
        self.assertTrue(w.request(100.0).allowed)


class TestValidation(unittest.TestCase):
    def test_invalid_params(self) -> None:
        for args in [(0, 1), (1, 0), (-1, 1), (float("nan"), 1), (True, 1)]:
            with self.assertRaises(ValueError):
                TokenBucket(*args)
        for args in [(0, 1.0), (1, 0.0), (1.5, 1.0), (1, float("inf"))]:
            with self.assertRaises(ValueError):
                SlidingWindowCounter(*args)

    def test_non_monotonic(self) -> None:
        with self.assertRaises(ValueError):
            simulate(TokenBucket(1, 1), [1.0, 0.5])
        with self.assertRaises(ValueError):
            simulate(SlidingWindowCounter(1, 1.0), [2.0, 1.0])
        b = TokenBucket(1, 1)
        b.request(5.0)
        with self.assertRaises(ValueError):
            b.request(4.0)

    def test_bad_timestamp_and_cost(self) -> None:
        with self.assertRaises(ValueError):
            simulate(TokenBucket(1, 1), [float("nan")])
        with self.assertRaises(ValueError):
            TokenBucket(1, 1).request(0.0, cost=2.0)

    def test_empty_trace(self) -> None:
        r = simulate(TokenBucket(1, 1), [])
        self.assertEqual(r.stats.total, 0)
        self.assertEqual(r.stats.rejection_rate, 0.0)


if __name__ == "__main__":
    unittest.main()
