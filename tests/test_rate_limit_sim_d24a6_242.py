import json
import math
import random
import unittest

from repo_ready.rate_limit_sim_d24a6_242 import (
    Request,
    SlidingWindowCounter,
    TokenBucket,
    simulate,
)


def allowed_flags(report) -> list[bool]:
    return [d.allowed for d in report.decisions]


class TestTokenBucket(unittest.TestCase):
    def test_absorbs_burst_then_rejects(self) -> None:
        report = simulate(TokenBucket(3, 1), [0.0] * 5)
        self.assertEqual(allowed_flags(report), [True, True, True, False, False])
        self.assertEqual([d.remaining for d in report.decisions], [2.0, 1.0, 0.0, 0.0, 0.0])
        self.assertEqual([d.retry_after_s for d in report.decisions], [0.0, 0.0, 0.0, 1.0, 1.0])

    def test_refill_does_not_drift(self) -> None:
        bucket = TokenBucket(1, 10)
        report = simulate(bucket, [i / 10 for i in range(1000)])
        self.assertEqual(report.rejected, 0)

    def test_partial_refill_and_retry_after(self) -> None:
        bucket = TokenBucket(2, 4)
        bucket.request(0.0, 2)
        denied = bucket.request(0.125)
        self.assertFalse(denied.allowed)
        self.assertEqual(denied.remaining, 0.5)
        self.assertEqual(denied.retry_after_s, 0.125)
        self.assertTrue(bucket.request(0.25).allowed)

    def test_refill_is_capped_at_capacity(self) -> None:
        bucket = TokenBucket(2, 5)
        bucket.request(0.0, 2)
        self.assertEqual(bucket.request(100.0).remaining, 1.0)

    def test_weighted_cost(self) -> None:
        bucket = TokenBucket(10, 2)
        bucket.request(0.0, 8)
        denied = bucket.request(0.0, 5)
        self.assertEqual(denied.retry_after_s, 1.5)
        self.assertTrue(bucket.request(1.5, 5).allowed)


class TestSlidingWindowCounter(unittest.TestCase):
    def test_absorbs_burst_then_rejects(self) -> None:
        report = simulate(SlidingWindowCounter(3, 10), [1.0] * 4)
        self.assertEqual(allowed_flags(report), [True, True, True, False])
        self.assertEqual([d.remaining for d in report.decisions], [2, 1, 0, 0])

    def test_retry_after_reaches_into_next_window(self) -> None:
        limiter = SlidingWindowCounter(4, 10)
        simulate(limiter, [2.0] * 4)
        denied = limiter.request(2.0)
        # 4 * (1 - e / 10) + 1 <= 4 first holds 2.5 s into the next window.
        self.assertEqual(denied.retry_after_s, 10.5)
        self.assertFalse(limiter.request(12.4).allowed)
        self.assertTrue(limiter.request(12.5).allowed)

    def test_retry_after_within_current_window(self) -> None:
        limiter = SlidingWindowCounter(4, 10)
        simulate(limiter, [0.0] * 4)
        self.assertTrue(limiter.request(15.0).allowed)
        self.assertTrue(limiter.request(15.0).allowed)
        denied = limiter.request(15.0)
        self.assertFalse(denied.allowed)
        self.assertEqual(denied.retry_after_s, 2.5)
        self.assertTrue(limiter.request(17.5).allowed)

    def test_previous_window_is_weighted(self) -> None:
        limiter = SlidingWindowCounter(10, 1)
        limiter.request(0.0, 10)
        self.assertEqual(limiter.request(1.5).remaining, 4)

    def test_idle_windows_reset_quota(self) -> None:
        limiter = SlidingWindowCounter(2, 1)
        limiter.request(0.0, 2)
        self.assertEqual(limiter.request(2.0, 2).remaining, 0)


class TestRetryContract(unittest.TestCase):
    def test_retry_at_reported_time_is_allowed(self) -> None:
        factories = (
            lambda: TokenBucket(3, 0.7),
            lambda: TokenBucket(2.5, 3),
            lambda: SlidingWindowCounter(3, 0.7),
            lambda: SlidingWindowCounter(7, 60),
        )
        rng = random.Random(242)
        for index, build in enumerate(factories):
            for base in (0.0, 1_700_000_000.0):
                with self.subTest(factory=index, base=base):
                    limiter = build()
                    now = base
                    for _ in range(200):
                        now += rng.random() / 4
                        decision = limiter.request(now, rng.choice((1, 2)))
                        if not decision.allowed:
                            self.assertGreater(decision.retry_after_s, 0.0)
                            now += decision.retry_after_s
                            self.assertTrue(limiter.request(now, int(decision.cost)).allowed)


class TestSimulate(unittest.TestCase):
    def test_aggregate_stats_and_input_forms(self) -> None:
        report = simulate(TokenBucket(3, 1), [0.0, (0.0, 2), Request(0.0, 2), 0.5])
        self.assertEqual((report.total, report.allowed, report.rejected), (4, 2, 2))
        self.assertEqual(report.rejection_rate, 0.5)
        self.assertEqual((report.allowed_cost, report.rejected_cost), (3.0, 3.0))
        self.assertEqual(report.max_retry_after_s, 2.0)
        data = json.loads(json.dumps(report.to_dict()))
        self.assertEqual(len(data["decisions"]), 4)

    def test_empty_trace(self) -> None:
        report = simulate(SlidingWindowCounter(1, 1), [])
        self.assertEqual((report.total, report.rejection_rate), (0, 0.0))

    def test_is_deterministic(self) -> None:
        trace = [i * 0.3 for i in range(50)]
        self.assertEqual(
            simulate(SlidingWindowCounter(2, 1), trace),
            simulate(SlidingWindowCounter(2, 1), iter(trace)),
        )


class TestValidation(unittest.TestCase):
    def test_rejects_invalid_parameters(self) -> None:
        for bad in (0, -1, math.nan, math.inf, True, "1", None):
            for build in (
                lambda: TokenBucket(bad, 1),
                lambda: TokenBucket(1, bad),
                lambda: SlidingWindowCounter(bad, 1),
                lambda: SlidingWindowCounter(1, bad),
            ):
                with self.subTest(value=bad), self.assertRaises(ValueError):
                    build()
        with self.assertRaises(ValueError):
            SlidingWindowCounter(1.5, 1)

    def test_rejects_invalid_requests(self) -> None:
        for limiter in (TokenBucket(2, 1), SlidingWindowCounter(2, 1)):
            for args in ((math.nan,), (math.inf,), ("0",), (0.0, 0), (0.0, -1), (0.0, 3)):
                with self.subTest(args=args), self.assertRaises(ValueError):
                    limiter.request(*args)

    def test_rejects_backwards_time(self) -> None:
        limiter = TokenBucket(2, 1)
        limiter.request(5.0)
        with self.assertRaises(ValueError):
            limiter.request(4.0)
        with self.assertRaises(ValueError):
            simulate(limiter, [4.0])

    def test_invalid_trace_leaves_limiter_untouched(self) -> None:
        for trace in ([0.0, 2.0, 1.0], [0.0, (1.0, 9)], [0.0, (1.0,)]):
            with self.subTest(trace=trace):
                limiter = TokenBucket(2, 1)
                with self.assertRaises(ValueError):
                    simulate(limiter, trace)
                self.assertEqual(limiter.request(0.0).remaining, 1.0)


if __name__ == "__main__":
    unittest.main()
