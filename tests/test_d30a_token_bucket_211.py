import math
import unittest

from repo_ready.d30a_token_bucket_211 import (
    BucketConfig,
    Request,
    TokenBucketError,
    TokenBucketLimiter,
    process_requests,
)


def limiter(capacity: float = 2, refill_rate: float = 1, **extra: float) -> TokenBucketLimiter:
    return TokenBucketLimiter([BucketConfig("a", capacity, refill_rate, **extra)])


class TestLimiter(unittest.TestCase):
    def test_burst_then_deny_then_refill(self) -> None:
        bucket = limiter()
        self.assertTrue(bucket.try_acquire("a", now=0, cost=2).allowed)
        denied = bucket.try_acquire("a", now=0.5)
        self.assertEqual(
            (denied.allowed, denied.tokens_remaining, denied.wait_seconds), (False, 0.5, 0.5)
        )
        self.assertTrue(bucket.try_acquire("a", now=1).allowed)

    def test_refill_stops_at_ceiling(self) -> None:
        bucket = limiter()
        bucket.try_acquire("a", now=0, cost=2)
        self.assertEqual(bucket.available("a", now=1000), 2.0)

    def test_decimal_refill_is_exact(self) -> None:
        bucket = limiter(capacity=1, refill_rate=0.1, initial_tokens=0)
        for now in range(10):
            self.assertFalse(bucket.try_acquire("a", now=now).allowed)
        self.assertTrue(bucket.try_acquire("a", now=10).allowed)

    def test_retry_after_estimate_succeeds(self) -> None:
        for start in (0, 0.1, 1e9 + 0.3):
            for rate in (3, 7, 0.3):
                with self.subTest(start=start, rate=rate):
                    bucket = limiter(capacity=1, refill_rate=rate)
                    bucket.try_acquire("a", now=start)
                    wait = bucket.wait_time("a", now=start)
                    self.assertTrue(bucket.try_acquire("a", now=start + wait).allowed)

    def test_wait_time_boundaries(self) -> None:
        bucket = limiter()
        self.assertEqual(bucket.wait_time("a", now=0, cost=2), 0.0)
        self.assertIsNone(bucket.wait_time("a", now=0, cost=2.000001))
        frozen = limiter(refill_rate=0, initial_tokens=0)
        self.assertIsNone(frozen.wait_time("a", now=5))
        slow = limiter(capacity=1e308, refill_rate=5e-324, initial_tokens=0)
        self.assertEqual(slow.wait_time("a", now=0, cost=1e308), math.inf)

    def test_queries_do_not_change_state(self) -> None:
        bucket = limiter()
        bucket.available("a", now=100)
        bucket.wait_time("a", now=100)
        self.assertTrue(bucket.try_acquire("a", now=0).allowed)

    def test_keys_are_independent_and_sorted(self) -> None:
        bucket = TokenBucketLimiter([BucketConfig("b", 1, 1), BucketConfig("a", 1, 1)])
        self.assertEqual(bucket.keys(), ("a", "b"))
        self.assertTrue(bucket.try_acquire("a", now=5).allowed)
        self.assertTrue(bucket.try_acquire("b", now=0).allowed)

    def test_backwards_time_and_unknown_key_raise(self) -> None:
        bucket = limiter()
        bucket.try_acquire("a", now=5)
        for call in (bucket.available, bucket.wait_time, bucket.try_acquire):
            with self.subTest(call=call.__name__):
                with self.assertRaises(TokenBucketError):
                    call("a", now=4)
                with self.assertRaises(TokenBucketError):
                    call("zzz", now=6)


class TestValidation(unittest.TestCase):
    def test_invalid_config(self) -> None:
        good = {"key": "a", "capacity": 1, "refill_rate": 1}
        for change in (
            {"key": ""},
            {"key": "  "},
            {"key": 1},
            {"capacity": 0},
            {"capacity": True},
            {"capacity": "1"},
            {"capacity": math.inf},
            {"capacity": 10**400},
            {"refill_rate": -1e-12},
            {"refill_rate": math.nan},
            {"initial_tokens": -0.001},
            {"initial_tokens": 1.001},
            {"extra": 1},
        ):
            with self.subTest(change=change), self.assertRaises(TokenBucketError):
                TokenBucketLimiter([{**good, **change}])

    def test_malformed_records_and_containers(self) -> None:
        for configs in (None, "a", {"key": "a"}, [None], [{"key": "a"}]):
            with self.subTest(configs=configs), self.assertRaises(TokenBucketError):
                TokenBucketLimiter(configs)
        with self.assertRaises(TokenBucketError):
            TokenBucketLimiter([BucketConfig("a", 1, 1)] * 2)

    def test_invalid_request(self) -> None:
        for record in (
            {"key": "a"},
            {"key": "a", "timestamp": -0.001},
            {"key": "a", "timestamp": None},
            {"key": "a", "timestamp": 0, "cost": 0},
            {"key": "a", "timestamp": 0, "cost": -1},
            {"key": "a", "timestamp": 0, "weight": 1},
            {"key": "b", "timestamp": 0},
            ("a", 0),
        ):
            with self.subTest(record=record), self.assertRaises(TokenBucketError):
                process_requests([BucketConfig("a", 1, 1)], [record])


class TestProcessRequests(unittest.TestCase):
    def test_empty(self) -> None:
        self.assertEqual(process_requests([], []), [])
        self.assertEqual(TokenBucketLimiter([]).keys(), ())

    def test_order_is_independent_of_input_order(self) -> None:
        configs = [BucketConfig("b", 2, 1), BucketConfig("a", 2, 1)]
        requests = [
            Request("b", 1),
            Request("a", 0, 2),
            Request("a", 0, 1),
            Request("b", 0),
        ]
        forward = process_requests(configs, requests)
        self.assertEqual(forward, process_requests(configs, reversed(requests)))
        self.assertEqual(
            [(d.timestamp, d.key, d.cost, d.allowed) for d in forward],
            [(0, "a", 1, True), (0, "a", 2, False), (0, "b", 1, True), (1, "b", 1, True)],
        )


if __name__ == "__main__":
    unittest.main()
