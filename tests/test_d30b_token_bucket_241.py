import unittest

from repo_ready.d30b_token_bucket_241 import (
    MAX_VALUE,
    MIN_VALUE,
    BucketConfig,
    Decision,
    Request,
    TokenBucketError,
    TokenBucketLimiter,
    simulate,
)


class TestLimiter(unittest.TestCase):
    def setUp(self) -> None:
        self.limiter = TokenBucketLimiter(BucketConfig(capacity=3, refill_rate=1))

    def test_burst_then_denied_with_wait(self) -> None:
        for remaining in (2.0, 1.0, 0.0):
            decision = self.limiter.consume("a", 0)
            self.assertTrue(decision.allowed)
            self.assertEqual(decision.remaining, remaining)
            self.assertEqual(decision.retry_after, 0.0)
        self.assertEqual(
            self.limiter.consume("a", 0.25),
            Decision("a", 0.25, 1, False, 0.25, 0.75),
        )
        self.assertTrue(self.limiter.consume("a", 1).allowed)

    def test_refill_is_capped_at_capacity(self) -> None:
        self.limiter.consume("a", 0, 3)
        self.assertEqual(self.limiter.available("a", 1000), 3.0)

    def test_refill_has_no_float_drift(self) -> None:
        limiter = TokenBucketLimiter(BucketConfig(3, 0.3))
        limiter.consume("a", 0, 3)
        self.assertTrue(limiter.consume("a", 10, 3).allowed)

    def test_wait_estimate_is_sufficient(self) -> None:
        limiter = TokenBucketLimiter(BucketConfig(1, 3))
        limiter.consume("a", 0)
        wait = limiter.wait_time("a", 0)
        self.assertAlmostEqual(wait, 1 / 3)
        self.assertTrue(limiter.consume("a", wait).allowed)

    def test_queries_do_not_change_state(self) -> None:
        self.assertEqual(self.limiter.wait_time("a", 5, 3), 0.0)
        self.assertEqual(self.limiter.available("a", 5), 3.0)
        self.assertEqual(self.limiter.keys(), ())

    def test_cost_above_capacity_never_succeeds(self) -> None:
        decision = self.limiter.consume("a", 0, 3.5)
        self.assertFalse(decision.allowed)
        self.assertIsNone(decision.retry_after)
        self.assertEqual(decision.remaining, 3.0)
        self.assertIsNone(self.limiter.wait_time("a", 0, 4))

    def test_keys_are_independent_sorted_and_overridable(self) -> None:
        limiter = TokenBucketLimiter(BucketConfig(1, 1), {"vip": BucketConfig(5, 1)})
        self.assertTrue(limiter.consume("vip", 10, 5).allowed)
        self.assertTrue(limiter.consume("a", 0).allowed)
        self.assertEqual(limiter.keys(), ("a", "vip"))

    def test_time_cannot_go_backwards_per_key(self) -> None:
        self.limiter.consume("a", 5)
        for call in (self.limiter.consume, self.limiter.wait_time, self.limiter.available):
            with self.assertRaises(TokenBucketError):
                call("a", 4)


class TestSimulate(unittest.TestCase):
    def test_empty_input(self) -> None:
        self.assertEqual(simulate(BucketConfig(1, 1), []), ())

    def test_orders_by_time_and_keeps_ties_stable(self) -> None:
        records = [
            {"key": "b", "timestamp": 2},
            Request("z", 1),
            {"key": "a", "timestamp": 1, "cost": 1},
            {"key": "z", "timestamp": 1},
        ]
        result = simulate(BucketConfig(1, 1), iter(records))
        self.assertEqual([d.key for d in result], ["z", "a", "z", "b"])
        self.assertEqual([d.allowed for d in result], [True, True, False, True])

    def test_rejects_malformed_records(self) -> None:
        good = {"key": "a", "timestamp": 0}
        for bad in (
            None,
            ("a", 0),
            {},
            {"key": "a"},
            {**good, "extra": 1},
            {**good, 1: 1},
            {**good, "cost": None},
        ):
            with self.subTest(bad=bad), self.assertRaises(TokenBucketError):
                simulate(BucketConfig(1, 1), [good, bad])

    def test_rejects_non_iterable_requests(self) -> None:
        for bad in (None, 1, "", {}):
            with self.subTest(bad=bad), self.assertRaises(TokenBucketError):
                simulate(BucketConfig(1, 1), bad)


class TestValidation(unittest.TestCase):
    def test_limits_are_inclusive(self) -> None:
        BucketConfig(MIN_VALUE, MAX_VALUE)
        Request("a", 0, MIN_VALUE)
        Request("a", MAX_VALUE, MAX_VALUE)

    def test_rejects_bad_numbers(self) -> None:
        nan, inf = float("nan"), float("inf")
        for bad in (0, -1, MIN_VALUE / 2, MAX_VALUE * 2, 10**400, nan, inf, True, "1", None):
            for build in (
                lambda: BucketConfig(bad, 1),
                lambda: BucketConfig(1, bad),
                lambda: Request("a", 0, bad),
            ):
                with self.subTest(bad=bad), self.assertRaises(TokenBucketError):
                    build()
        for bad in (-1e-12, MAX_VALUE * 2, nan, False):
            with self.subTest(timestamp=bad), self.assertRaises(TokenBucketError):
                Request("a", bad)

    def test_rejects_bad_keys_and_configs(self) -> None:
        config = BucketConfig(1, 1)
        for key in ("", "  ", None, 1):
            with self.subTest(key=key), self.assertRaises(TokenBucketError):
                TokenBucketLimiter(config).consume(key, 0)
        for args in ((None,), (config, []), (config, {"": config}), (config, {"a": 1})):
            with self.subTest(args=args), self.assertRaises(TokenBucketError):
                TokenBucketLimiter(*args)


if __name__ == "__main__":
    unittest.main()
