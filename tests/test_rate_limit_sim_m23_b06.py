import unittest

from repo_ready.rate_limit_sim_m23_b06 import (
    SlidingWindowCounter,
    TokenBucket,
    simulate,
    simulate_sliding_window,
    simulate_token_bucket,
)


class TestTokenBucket(unittest.TestCase):
    def test_burst_absorption(self) -> None:
        r = simulate_token_bucket(3, 1.0, [0.0] * 5)
        self.assertEqual([d.allowed for d in r.decisions], [True] * 3 + [False] * 2)
        self.assertEqual(r.stats.rejected, 2)
        self.assertEqual(r.stats.allowed, 3)
        self.assertAlmostEqual(r.stats.rejection_rate, 0.4)
        self.assertEqual(r.decisions[2].remaining, 0.0)

    def test_retry_after_and_refill(self) -> None:
        b = TokenBucket(1, 2.0)
        self.assertTrue(b.request(0.0).allowed)
        d = b.request(0.1)
        self.assertFalse(d.allowed)
        self.assertAlmostEqual(d.retry_after_s, 0.4)
        self.assertFalse(b.request(0.4).allowed)
        self.assertTrue(b.request(0.6).allowed)

    def test_refill_caps_at_capacity(self) -> None:
        b = TokenBucket(2, 1.0)
        b.request(0.0)
        d = b.request(100.0)
        self.assertEqual(d.remaining, 1.0)


class TestSlidingWindow(unittest.TestCase):
    def test_limit_and_retry(self) -> None:
        r = simulate_sliding_window(2, 10.0, [0.0, 1.0, 2.0])
        self.assertEqual([d.allowed for d in r.decisions], [True, True, False])
        self.assertAlmostEqual(r.decisions[2].retry_after_s, 13.0)  # 8s to next window + 5s decay
        later = SlidingWindowCounter(2, 10.0)
        for t in (0.0, 1.0, 2.0):
            later.request(t)
        self.assertTrue(later.request(2.0 + 13.0 + 1e-9).allowed)

    def test_weighted_previous_window(self) -> None:
        s = SlidingWindowCounter(2, 10.0)
        s.request(0.0)
        s.request(1.0)
        d = s.request(15.0)  # estimate 2*0.5 = 1 -> allowed
        self.assertTrue(d.allowed)
        d = s.request(15.0)  # estimate 2 -> denied
        self.assertFalse(d.allowed)
        # cur=1, prev=2, elapsed=5: need 2*(1-x/10)+1<=1.. room=0 -> wait to next window
        self.assertAlmostEqual(d.retry_after_s, 5.0 + 10.0 * (1 - 1.0 / 1.0))
        later = s.request(15.0 + d.retry_after_s + 1e-9)
        self.assertTrue(later.allowed)


class TestValidation(unittest.TestCase):
    def test_invalid_params(self) -> None:
        for args in [(0, 1), (-1, 1), (1, 0), (1, float("nan")), (True, 1), ("a", 1), (0.5, 1)]:
            with self.assertRaises(ValueError):
                TokenBucket(*args)
        for args in [(0, 1), (1, 0), (1, -2.0), (1, float("inf"))]:
            with self.assertRaises(ValueError):
                SlidingWindowCounter(*args)

    def test_non_monotonic_trace(self) -> None:
        with self.assertRaises(ValueError):
            simulate_token_bucket(1, 1.0, [1.0, 0.5])
        with self.assertRaises(ValueError):
            simulate_sliding_window(1, 1.0, [1.0, 0.5])
        with self.assertRaises(ValueError):
            simulate_token_bucket(1, 1.0, [0.0, float("nan")])
        with self.assertRaises(ValueError):
            simulate_token_bucket(1, 1.0, ["x"])  # type: ignore[list-item]
        with self.assertRaises(ValueError):
            simulate(object(), [0.0])  # type: ignore[arg-type]

    def test_empty_trace(self) -> None:
        r = simulate_token_bucket(1, 1.0, [])
        self.assertEqual(r.stats.total, 0)


if __name__ == "__main__":
    unittest.main()
