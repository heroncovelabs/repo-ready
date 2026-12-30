import math
import unittest

from repo_ready.d30a_token_bucket_191 import (
    BucketConfig,
    TokenBucketError,
    TokenBucketLimiter,
)

BAD_NUMBERS = (True, "1", None, math.nan, math.inf, -math.inf, 10**400)


def limiter(capacity: float = 2, rate: float = 1) -> TokenBucketLimiter:
    return TokenBucketLimiter(BucketConfig(capacity, rate))


class TestAcquire(unittest.TestCase):
    def test_burst_then_deny_then_refill(self) -> None:
        bucket = limiter()
        self.assertEqual([bucket.acquire("a", at=0).allowed for _ in range(3)], [True, True, False])
        denied = bucket.acquire("a", at=0.25)
        self.assertEqual((denied.remaining, denied.wait_seconds), (0.25, 0.75))
        allowed = bucket.acquire("a", at=1)
        self.assertEqual((allowed.allowed, allowed.remaining, allowed.wait_seconds), (True, 0.0, 0.0))

    def test_refill_is_capped_at_capacity(self) -> None:
        bucket = limiter()
        bucket.acquire("a", at=0)
        self.assertEqual(bucket.acquire("a", at=1000).remaining, 1.0)

    def test_cost_boundaries(self) -> None:
        bucket = limiter()
        too_big = bucket.acquire("a", at=0, cost=2.000001)
        self.assertEqual((too_big.allowed, too_big.remaining, too_big.wait_seconds), (False, 2.0, None))
        self.assertTrue(bucket.acquire("a", at=0, cost=2).allowed)

    def test_fractional_refill_does_not_drift(self) -> None:
        bucket = limiter(1, 0.1)
        bucket.acquire("a", at=0)
        for at in range(1, 10):
            self.assertFalse(bucket.acquire("a", at=at).allowed)
        self.assertTrue(bucket.acquire("a", at=10).allowed)

    def test_waiting_the_estimate_is_enough(self) -> None:
        bucket = limiter(1, 3)
        bucket.acquire("a", at=0)
        wait = bucket.peek("a", at=0).wait_seconds
        assert wait is not None
        self.assertTrue(bucket.acquire("a", at=wait).allowed)

    def test_unrepresentably_long_wait_is_infinite(self) -> None:
        bucket = limiter(1e308, 5e-324)
        bucket.acquire("a", at=0, cost=1e308)
        self.assertEqual(bucket.peek("a", at=0, cost=1e308).wait_seconds, math.inf)

    def test_keys_are_independent_with_overrides(self) -> None:
        bucket = TokenBucketLimiter(BucketConfig(1, 1), {"vip": BucketConfig(3, 1)})
        self.assertEqual(bucket.acquire("vip", at=0).remaining, 2.0)
        self.assertEqual(bucket.acquire("b", at=0).remaining, 0.0)
        self.assertEqual(bucket.keys(), ["b", "vip"])

    def test_peek_changes_nothing(self) -> None:
        bucket = limiter()
        bucket.peek("a", at=5)
        self.assertEqual(bucket.keys(), [])
        self.assertEqual(bucket.acquire("a", at=0).remaining, 1.0)

    def test_time_must_not_move_backwards(self) -> None:
        bucket = limiter()
        bucket.acquire("a", at=5)
        with self.assertRaises(TokenBucketError):
            bucket.acquire("a", at=4.999)
        self.assertTrue(bucket.acquire("b", at=0).allowed)


class TestValidation(unittest.TestCase):
    def test_invalid_config(self) -> None:
        for bad in (*BAD_NUMBERS, 0, -0.004):
            for args in ((bad, 1), (1, bad)):
                with self.subTest(args=args), self.assertRaises(TokenBucketError):
                    BucketConfig(*args)

    def test_invalid_arguments(self) -> None:
        bucket = limiter()
        cases = [{"key": key, "at": 0} for key in ("", "  ", 1, None)]
        cases += [{"key": "a", "at": at} for at in (*BAD_NUMBERS, -0.004)]
        cases += [{"key": "a", "at": 0, "cost": cost} for cost in (*BAD_NUMBERS, 0, -0.004)]
        for case in cases:
            with self.subTest(case=case), self.assertRaises(TokenBucketError):
                bucket.acquire(case.pop("key"), **case)
        self.assertEqual(bucket.keys(), [])

    def test_invalid_limiter(self) -> None:
        config = BucketConfig(1, 1)
        for args in ((None,), (config, []), (config, {"": config}), (config, {"a": None})):
            with self.subTest(args=args), self.assertRaises(TokenBucketError):
                TokenBucketLimiter(*args)  # type: ignore[arg-type]


class TestProcess(unittest.TestCase):
    def test_empty_batch(self) -> None:
        self.assertEqual(limiter().process([]), [])

    def test_order_independent_of_input_order(self) -> None:
        records = [
            {"key": "b", "at": 1},
            {"key": "a", "at": 0, "cost": 2},
            {"key": "a", "at": 0},
        ]
        forward = limiter().process(records)
        self.assertEqual(forward, limiter().process(iter(records[::-1])))
        self.assertEqual(
            [(d.key, d.at, d.cost, d.allowed) for d in forward],
            [("a", 0, 1, True), ("a", 0, 2, False), ("b", 1, 1, True)],
        )

    def test_malformed_record_leaves_buckets_unchanged(self) -> None:
        good = {"key": "a", "at": 5}
        bad_records = (
            None,
            {},
            {"key": "a"},
            {"at": 0},
            {"key": "a", "at": 5, "cots": 1},
            {"key": "a", "at": 5, 1: 2, "x": 3},
            {"key": "a", "at": 5, "cost": None},
            {"key": "", "at": 5},
        )
        for bad in bad_records:
            bucket = limiter()
            with self.subTest(bad=bad), self.assertRaises(TokenBucketError):
                bucket.process([good, bad])  # type: ignore[list-item]
            self.assertEqual(bucket.keys(), [])

    def test_stale_record_leaves_buckets_unchanged(self) -> None:
        bucket = limiter()
        bucket.acquire("b", at=5)
        with self.assertRaises(TokenBucketError):
            bucket.process([{"key": "a", "at": 0}, {"key": "b", "at": 4}])
        self.assertEqual(bucket.keys(), ["b"])

    def test_records_container_must_be_iterable_of_mappings(self) -> None:
        for bad in (None, 1, "ab", {"key": "a", "at": 0}):
            with self.subTest(bad=bad), self.assertRaises(TokenBucketError):
                limiter().process(bad)  # type: ignore[arg-type]


if __name__ == "__main__":
    unittest.main()
