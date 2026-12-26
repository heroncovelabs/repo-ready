import unittest

from repo_ready.rate_limit_sim_d26o8b_136 import (
    SlidingWindowCounter,
    TokenBucket,
    simulate,
)


class TestTokenBucket(unittest.TestCase):
    def test_burst_absorption(self) -> None:
        r = simulate(TokenBucket(1.0, 3), [0.0] * 5)
        self.assertEqual([d.allowed for d in r.decisions],
                         [True, True, True, False, False])
        self.assertEqual(r.stats.rejected, 2)
        self.assertAlmostEqual(r.stats.rejection_rate, 0.4)

    def test_retry_after_and_remaining(self) -> None:
        r = simulate(TokenBucket(2.0, 1), [0.0, 0.0])
        self.assertEqual(r.decisions[0].remaining, 0.0)
        self.assertAlmostEqual(r.decisions[1].retry_after_s, 0.5)

    def test_refill_precision(self) -> None:
        b = TokenBucket(0.1, 1, initial_tokens=0)
        self.assertFalse(b.request(0.0).allowed)
        self.assertTrue(b.request(10.0).allowed)
        self.assertFalse(b.request(10.0).allowed)
        d = b.request(15.0)
        self.assertFalse(d.allowed)
        self.assertAlmostEqual(d.retry_after_s, 5.0)

    def test_capacity_cap(self) -> None:
        b = TokenBucket(1.0, 2)
        b.request(0.0)
        d = b.request(100.0)
        self.assertAlmostEqual(d.remaining, 1.0)


class TestSlidingWindow(unittest.TestCase):
    def test_burst_and_retry(self) -> None:
        r = simulate(SlidingWindowCounter(2, 10.0), [0.0, 1.0, 2.0])
        self.assertEqual([d.allowed for d in r.decisions], [True, True, False])
        self.assertAlmostEqual(r.decisions[2].retry_after_s, 13.0)

    def test_retry_is_accurate(self) -> None:
        w = SlidingWindowCounter(2, 10.0)
        w.request(0.0)
        w.request(1.0)
        d = w.request(2.0)
        self.assertTrue(w.request(2.0 + d.retry_after_s + 1e-6).allowed)

    def test_weighted_previous_window(self) -> None:
        w = SlidingWindowCounter(2, 10.0)
        w.request(5.0)
        w.request(6.0)
        d = w.request(10.0)
        self.assertFalse(d.allowed)
        self.assertGreater(d.retry_after_s, 0.0)
        self.assertTrue(w.request(10.0 + d.retry_after_s + 1e-6).allowed)


class TestInvalid(unittest.TestCase):
    def test_bad_params(self) -> None:
        for args in [(0, 1), (-1, 1), (1, 0), (float("nan"), 1), (True, 1)]:
            with self.assertRaises(ValueError):
                TokenBucket(*args)
        for args in [(0, 1.0), (1, 0), (1.5, 1.0), (1, float("inf"))]:
            with self.assertRaises(ValueError):
                SlidingWindowCounter(*args)

    def test_non_monotonic(self) -> None:
        with self.assertRaises(ValueError):
            simulate(TokenBucket(1, 1), [1.0, 0.5])
        b = SlidingWindowCounter(1, 1.0)
        b.request(5.0)
        with self.assertRaises(ValueError):
            b.request(4.0)

    def test_bad_timestamp_and_cost(self) -> None:
        with self.assertRaises(ValueError):
            simulate(TokenBucket(1, 1), [float("nan")])
        with self.assertRaises(ValueError):
            TokenBucket(1, 1).request(0.0, cost=2)


if __name__ == "__main__":
    unittest.main()
