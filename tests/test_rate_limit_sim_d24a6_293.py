import json
import math
import random
import unittest

from repo_ready.rate_limit_sim_d24a6_293 import (
    Request,
    SlidingWindowCounter,
    TokenBucket,
    simulate_trace,
)


def allowed(report) -> list[bool]:
    return [decision.allowed for decision in report.decisions]


class TestTokenBucket(unittest.TestCase):
    def test_absorbs_burst_up_to_capacity(self) -> None:
        report = simulate_trace(TokenBucket(3, 1.0), [0.0] * 5)
        self.assertEqual(allowed(report), [True, True, True, False, False])
        self.assertEqual([d.remaining for d in report.decisions], [2, 1, 0, 0, 0])
        self.assertEqual([d.retry_after_s for d in report.decisions], [0, 0, 0, 1, 1])

    def test_refill_is_capped_at_capacity(self) -> None:
        bucket = TokenBucket(2, 1.0)
        simulate_trace(bucket, [0.0, 0.0])
        self.assertEqual(allowed(simulate_trace(bucket, [100.0] * 3)), [True, True, False])

    def test_small_refills_accumulate_exactly(self) -> None:
        bucket = TokenBucket(1, 1.0)
        bucket.allow(0.0)
        for step in range(1, 10):
            self.assertFalse(bucket.allow(step / 10).allowed)
        decision = bucket.allow(1.0)
        self.assertTrue(decision.allowed)
        self.assertEqual(decision.remaining, 0.0)

    def test_retry_after_accounts_for_partial_tokens_and_cost(self) -> None:
        bucket = TokenBucket(10, 4.0)
        bucket.allow(0.0, 10)
        decision = bucket.allow(0.25, 3)
        self.assertFalse(decision.allowed)
        self.assertEqual(decision.remaining, 1.0)
        self.assertEqual(decision.retry_after_s, 0.5)
        self.assertTrue(bucket.allow(0.75, 3).allowed)

    def test_cost_above_capacity_is_never_admissible(self) -> None:
        bucket = TokenBucket(2, 1.0)
        decision = bucket.allow(0.0, 3)
        self.assertFalse(decision.allowed)
        self.assertIsNone(decision.retry_after_s)
        self.assertEqual(decision.remaining, 2.0)


class TestSlidingWindowCounter(unittest.TestCase):
    def test_absorbs_burst_up_to_limit(self) -> None:
        report = simulate_trace(SlidingWindowCounter(3, 10.0), [1.0] * 4)
        self.assertEqual(allowed(report), [True, True, True, False])
        self.assertEqual([d.remaining for d in report.decisions], [2, 1, 0, 0])

    def test_previous_window_is_weighted(self) -> None:
        counter = SlidingWindowCounter(10, 10.0)
        counter.allow(0.0, 10)
        decision = counter.allow(15.0)
        self.assertTrue(decision.allowed)
        self.assertEqual(decision.remaining, 4)

    def test_retry_after_within_current_window(self) -> None:
        counter = SlidingWindowCounter(10, 10.0)
        counter.allow(0.0, 10)
        decision = counter.allow(10.0, 5)
        self.assertEqual(decision.retry_after_s, 5.0)
        self.assertFalse(counter.allow(14.9, 5).allowed)
        self.assertTrue(counter.allow(15.0, 5).allowed)

    def test_retry_after_crosses_into_next_window(self) -> None:
        counter = SlidingWindowCounter(4, 10.0)
        counter.allow(2.0, 4)
        decision = counter.allow(5.0)
        self.assertEqual(decision.retry_after_s, 7.5)
        self.assertFalse(counter.allow(12.4).allowed)
        self.assertTrue(counter.allow(12.5).allowed)

    def test_idle_window_forgets_history(self) -> None:
        counter = SlidingWindowCounter(2, 1.0)
        counter.allow(0.0, 2)
        self.assertTrue(counter.allow(2.0, 2).allowed)

    def test_cost_above_limit_is_never_admissible(self) -> None:
        self.assertIsNone(SlidingWindowCounter(2, 1.0).allow(0.0, 3).retry_after_s)


class TestSimulateTrace(unittest.TestCase):
    def test_aggregate_stats(self) -> None:
        trace = [0.0, 0.0, Request(0.0, 5), 0.0, 1.0]
        report = simulate_trace(TokenBucket(1, 1.0), trace)
        self.assertEqual((report.total, report.allowed, report.rejected), (5, 2, 3))
        self.assertEqual(report.rejection_rate, 0.6)
        self.assertEqual(report.rejected_cost, 7)
        self.assertEqual(report.never_admissible, 1)
        self.assertEqual(report.max_consecutive_rejections, 3)
        self.assertEqual(report.max_retry_after_s, 1.0)
        self.assertEqual(json.loads(json.dumps(report.to_dict()))["rejected"], 3)

    def test_empty_trace(self) -> None:
        report = simulate_trace(TokenBucket(1, 1), [])
        self.assertEqual((report.total, report.rejection_rate), (0, 0.0))

    def test_retry_after_is_sufficient_on_random_traces(self) -> None:
        rng = random.Random(293)
        factories = [
            lambda: TokenBucket(5, 0.7),
            lambda: SlidingWindowCounter(5, 0.3),
        ]
        for factory in factories:
            for _ in range(30):
                now = rng.choice([0.0, 1.7e9])
                trace = []
                for _ in range(20):
                    now += rng.choice([0.0, 0.0, 0.1, rng.random()])
                    trace.append(Request(now, rng.randint(1, 5)))
                report = simulate_trace(factory(), trace)
                self.assertEqual(report, simulate_trace(factory(), trace))
                for index, decision in enumerate(report.decisions):
                    if decision.allowed:
                        continue
                    replay = factory()
                    simulate_trace(replay, trace[: index + 1])
                    retry_at = decision.timestamp + decision.retry_after_s
                    self.assertTrue(replay.allow(retry_at, trace[index].cost).allowed)


class TestInvalidInput(unittest.TestCase):
    def test_rejects_invalid_parameters(self) -> None:
        for bad in (0, -1, math.nan, math.inf, True, "1", None):
            for build in (
                lambda: TokenBucket(bad, 1),
                lambda: TokenBucket(1, bad),
                lambda: SlidingWindowCounter(bad, 1),
                lambda: SlidingWindowCounter(1, bad),
                lambda: TokenBucket(1, 1).allow(0.0, bad),
                lambda: SlidingWindowCounter(1, 1).allow(0.0, bad),
            ):
                with self.subTest(bad=bad), self.assertRaises(ValueError):
                    build()
        with self.assertRaises(ValueError):
            TokenBucket(10**400, 1)
        with self.assertRaises(ValueError):
            SlidingWindowCounter(1.5, 1)

    def test_rejects_bad_timestamps(self) -> None:
        for bad in (math.nan, math.inf, -math.inf, "0", None):
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                TokenBucket(1, 1).allow(bad)

    def test_invalid_trace_leaves_limiter_untouched(self) -> None:
        for limiter in (TokenBucket(2, 1), SlidingWindowCounter(2, 10)):
            limiter.allow(5.0)
            for trace in ([6.0, 5.5], [4.0], [6.0, Request(7.0, 0)]):
                with self.subTest(trace=trace), self.assertRaises(ValueError):
                    simulate_trace(limiter, trace)
            with self.assertRaises(ValueError):
                limiter.allow(4.0)
            self.assertEqual(allowed(simulate_trace(limiter, [5.0, 5.0])), [True, False])


if __name__ == "__main__":
    unittest.main()
