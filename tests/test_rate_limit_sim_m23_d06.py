import unittest

from repo_ready.rate_limit_sim_m23_d06 import (
    SlidingWindowCounter,
    TokenBucket,
    simulate,
)


class TestTokenBucket(unittest.TestCase):
    def test_burst_absorption(self) -> None:
        res = simulate(TokenBucket(1.0, 3.0), [0.0] * 5)
        self.assertEqual([d.allowed for d in res.decisions], [True] * 3 + [False] * 2)
        self.assertEqual(res.stats.rejected, 2)
        self.assertAlmostEqual(res.stats.rejection_rate, 0.4)
        self.assertEqual(res.decisions[2].remaining, 0.0)

    def test_retry_after(self) -> None:
        res = simulate(TokenBucket(2.0, 1.0), [0.0, 0.1])
        self.assertFalse(res.decisions[1].allowed)
        self.assertAlmostEqual(res.decisions[1].retry_after_s, 0.4)
        self.assertAlmostEqual(res.stats.max_retry_after_s, 0.4)

    def test_refill_precision(self) -> None:
        tb = TokenBucket(0.1, 1.0, initial_tokens=0.0)
        self.assertFalse(tb.allow(0.0).allowed)
        self.assertFalse(tb.allow(9.0).allowed)
        self.assertTrue(tb.allow(10.0).allowed)
        tb2 = TokenBucket(10.0, 5.0)
        for _ in range(5):
            tb2.allow(0.0)
        d = tb2.allow(0.25)
        self.assertTrue(d.allowed)
        self.assertAlmostEqual(d.remaining, 1.5)

    def test_capacity_cap(self) -> None:
        tb = TokenBucket(1.0, 2.0)
        d = tb.allow(1000.0)
        self.assertAlmostEqual(d.remaining, 1.0)

    def test_invalid(self) -> None:
        for args in [(0, 1), (-1, 1), (1, 0), (1, -2), (float("nan"), 1), (1, float("inf"))]:
            with self.assertRaises(ValueError):
                TokenBucket(*args)
        with self.assertRaises(ValueError):
            TokenBucket(1, 1, initial_tokens=2)
        tb = TokenBucket(1, 1)
        with self.assertRaises(ValueError):
            tb.allow(0.0, cost=2.0)
        tb.allow(5.0)
        with self.assertRaises(ValueError):
            tb.allow(4.0)
        with self.assertRaises(ValueError):
            simulate(TokenBucket(1, 1), [1.0, 0.5])
        with self.assertRaises(ValueError):
            simulate(TokenBucket(1, 1), [float("nan")])


class TestSlidingWindowCounter(unittest.TestCase):
    def test_burst_and_retry(self) -> None:
        res = simulate(SlidingWindowCounter(3, 10.0), [0.0, 0.0, 0.0, 1.0])
        self.assertEqual([d.allowed for d in res.decisions], [True, True, True, False])
        self.assertAlmostEqual(res.decisions[3].retry_after_s, 9.0 + 10.0 * (1 - 2 / 3))
        self.assertEqual(res.stats.allowed, 3)

    def test_retry_after_is_accurate(self) -> None:
        sw = SlidingWindowCounter(2, 10.0)
        sw.allow(0.0)
        sw.allow(0.0)
        d = sw.allow(12.0)
        self.assertFalse(d.allowed)
        again = SlidingWindowCounter(2, 10.0)
        again.allow(0.0)
        again.allow(0.0)
        self.assertFalse(again.allow(12.0 + d.retry_after_s - 1e-3).allowed)
        self.assertTrue(again.allow(12.0 + d.retry_after_s + 1e-6).allowed)

    def test_weighted_previous_window(self) -> None:
        sw = SlidingWindowCounter(4, 10.0)
        for _ in range(4):
            sw.allow(5.0)
        # at t=15, prev weight 0.5 -> estimate 2, two slots free
        self.assertTrue(sw.allow(15.0).allowed)
        d = sw.allow(15.0)
        self.assertTrue(d.allowed)
        self.assertFalse(sw.allow(15.0).allowed)

    def test_remaining(self) -> None:
        sw = SlidingWindowCounter(3, 1.0)
        self.assertAlmostEqual(sw.allow(0.0).remaining, 2.0)

    def test_invalid(self) -> None:
        for args in [(0, 1.0), (-1, 1.0), (1, 0.0), (1, -1.0), (1.5, 1.0), (1, float("nan"))]:
            with self.assertRaises(ValueError):
                SlidingWindowCounter(*args)
        sw = SlidingWindowCounter(1, 1.0)
        sw.allow(2.0)
        with self.assertRaises(ValueError):
            sw.allow(1.0)
        with self.assertRaises(ValueError):
            simulate(object(), [0.0])  # type: ignore[arg-type]


if __name__ == "__main__":
    unittest.main()
