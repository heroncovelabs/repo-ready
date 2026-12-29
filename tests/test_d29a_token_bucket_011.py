import unittest

from repo_ready.d29a_token_bucket_011 import (
    AcquireResult,
    BucketState,
    MultiKeyTokenBucket,
    refill_tokens,
    replay_requests,
    wait_time_seconds,
)


class TestRefillTokens(unittest.TestCase):
    def test_refills_linearly_and_caps_at_burst(self) -> None:
        self.assertEqual(refill_tokens(0.0, 2.0, 1.5, 10), 3.0)
        self.assertEqual(refill_tokens(9.0, 100.0, 1.0, 10), 10.0)

    def test_zero_elapsed_keeps_tokens(self) -> None:
        self.assertEqual(refill_tokens(4.0, 0, 1.0, 10), 4.0)

    def test_rejects_invalid_values(self) -> None:
        with self.assertRaises(ValueError):
            refill_tokens(-1.0, 1.0, 1.0, 10)
        with self.assertRaises(ValueError):
            refill_tokens(11.0, 1.0, 1.0, 10)
        with self.assertRaises(ValueError):
            refill_tokens(1.0, -0.1, 1.0, 10)
        with self.assertRaises(ValueError):
            refill_tokens(1.0, 1.0, 0.0, 10)
        with self.assertRaises(ValueError):
            refill_tokens(1.0, 1.0, float("nan"), 10)
        with self.assertRaises(ValueError):
            refill_tokens(1.0, 1.0, 1.0, 0)
        with self.assertRaises(TypeError):
            refill_tokens(1.0, 1.0, 1.0, 2.0)
        with self.assertRaises(TypeError):
            refill_tokens(True, 1.0, 1.0, 10)
        with self.assertRaises(TypeError):
            refill_tokens("1", 1.0, 1.0, 10)


class TestWaitTimeSeconds(unittest.TestCase):
    def test_zero_when_available(self) -> None:
        self.assertEqual(wait_time_seconds(3.0, 2, 1.0), 0.0)
        self.assertEqual(wait_time_seconds(2.0, 2, 1.0), 0.0)

    def test_estimates_missing_tokens_over_rate(self) -> None:
        self.assertEqual(wait_time_seconds(0.5, 2, 0.5), 3.0)

    def test_rejects_invalid_values(self) -> None:
        with self.assertRaises(ValueError):
            wait_time_seconds(-1.0, 1, 1.0)
        with self.assertRaises(ValueError):
            wait_time_seconds(1.0, 0, 1.0)
        with self.assertRaises(ValueError):
            wait_time_seconds(1.0, 1, -1.0)
        with self.assertRaises(TypeError):
            wait_time_seconds(1.0, 1.0, 1.0)
        with self.assertRaises(TypeError):
            wait_time_seconds(1.0, True, 1.0)


class TestMultiKeyTokenBucket(unittest.TestCase):
    def test_starts_full_and_drains(self) -> None:
        bucket = MultiKeyTokenBucket(rate=1.0, burst=2)
        self.assertEqual(bucket.available("a", 0), 2.0)
        self.assertTrue(bucket.try_acquire("a", 0))
        self.assertTrue(bucket.try_acquire("a", 0))
        self.assertFalse(bucket.try_acquire("a", 0))
        self.assertEqual(bucket.available("a", 0), 0.0)

    def test_keys_are_independent(self) -> None:
        bucket = MultiKeyTokenBucket(rate=1.0, burst=1)
        self.assertTrue(bucket.try_acquire("a", 0))
        self.assertFalse(bucket.try_acquire("a", 0))
        self.assertTrue(bucket.try_acquire("b", 0))
        self.assertEqual(bucket.keys(), ("a", "b"))

    def test_refill_after_time_and_burst_ceiling(self) -> None:
        bucket = MultiKeyTokenBucket(rate=2.0, burst=3)
        self.assertTrue(bucket.try_acquire("k", 0, cost=3))
        self.assertAlmostEqual(bucket.available("k", 0.5), 1.0)
        self.assertEqual(bucket.available("k", 100), 3.0)

    def test_wait_time_does_not_consume(self) -> None:
        bucket = MultiKeyTokenBucket(rate=2.0, burst=4)
        self.assertEqual(bucket.wait_time("k", 0), 0.0)
        self.assertTrue(bucket.try_acquire("k", 0, cost=4))
        self.assertEqual(bucket.wait_time("k", 0, cost=2), 1.0)
        self.assertEqual(bucket.wait_time("k", 0, cost=2), 1.0)
        self.assertEqual(bucket.wait_time("k", 1, cost=2), 0.0)
        self.assertTrue(bucket.try_acquire("k", 1, cost=2))

    def test_denied_request_still_advances_clock(self) -> None:
        bucket = MultiKeyTokenBucket(rate=1.0, burst=1)
        self.assertTrue(bucket.try_acquire("k", 0))
        self.assertFalse(bucket.try_acquire("k", 0.5))
        self.assertTrue(bucket.try_acquire("k", 1.0))

    def test_start_offset_and_properties(self) -> None:
        bucket = MultiKeyTokenBucket(rate=1, burst=5, start=10)
        self.assertEqual(bucket.rate, 1.0)
        self.assertEqual(bucket.burst, 5)
        self.assertEqual(bucket.available("k", 10), 5.0)
        self.assertEqual(bucket.keys(), ())
        with self.assertRaises(ValueError):
            bucket.available("k", 9.9)

    def test_clock_moving_backwards_is_rejected(self) -> None:
        bucket = MultiKeyTokenBucket(rate=1.0, burst=2)
        self.assertTrue(bucket.try_acquire("k", 5))
        with self.assertRaises(ValueError):
            bucket.try_acquire("k", 4)
        with self.assertRaises(ValueError):
            bucket.wait_time("k", 4)

    def test_constructor_validation(self) -> None:
        with self.assertRaises(ValueError):
            MultiKeyTokenBucket(rate=0, burst=1)
        with self.assertRaises(ValueError):
            MultiKeyTokenBucket(rate=-1.0, burst=1)
        with self.assertRaises(ValueError):
            MultiKeyTokenBucket(rate=float("inf"), burst=1)
        with self.assertRaises(TypeError):
            MultiKeyTokenBucket(rate=True, burst=1)
        with self.assertRaises(ValueError):
            MultiKeyTokenBucket(rate=1.0, burst=0)
        with self.assertRaises(TypeError):
            MultiKeyTokenBucket(rate=1.0, burst=1.0)
        with self.assertRaises(TypeError):
            MultiKeyTokenBucket(rate=1.0, burst=True)
        with self.assertRaises(TypeError):
            MultiKeyTokenBucket(rate=1.0, burst=1, start="0")
        with self.assertRaises(ValueError):
            MultiKeyTokenBucket(rate=1.0, burst=1, start=float("nan"))

    def test_key_and_cost_validation(self) -> None:
        bucket = MultiKeyTokenBucket(rate=1.0, burst=2)
        with self.assertRaises(TypeError):
            bucket.try_acquire(1, 0)  # type: ignore[arg-type]
        with self.assertRaises(ValueError):
            bucket.try_acquire("", 0)
        with self.assertRaises(ValueError):
            bucket.try_acquire("   ", 0)
        with self.assertRaises(ValueError):
            bucket.try_acquire("k", 0, cost=0)
        with self.assertRaises(ValueError):
            bucket.try_acquire("k", 0, cost=3)
        with self.assertRaises(TypeError):
            bucket.try_acquire("k", 0, cost=1.0)  # type: ignore[arg-type]
        with self.assertRaises(TypeError):
            bucket.try_acquire("k", 0, cost=False)  # type: ignore[arg-type]
        with self.assertRaises(TypeError):
            bucket.try_acquire("k", "0")  # type: ignore[arg-type]
        with self.assertRaises(ValueError):
            bucket.try_acquire("k", float("nan"))
        with self.assertRaises(ValueError):
            bucket.wait_time("k", 0, cost=3)
        with self.assertRaises(TypeError):
            bucket.available(None, 0)  # type: ignore[arg-type]

    def test_failed_validation_does_not_mutate_state(self) -> None:
        bucket = MultiKeyTokenBucket(rate=1.0, burst=2)
        with self.assertRaises(ValueError):
            bucket.try_acquire("k", 0, cost=9)
        self.assertEqual(bucket.keys(), ())


class TestReplayRequests(unittest.TestCase):
    def test_empty_input_gives_empty_tuple(self) -> None:
        self.assertEqual(replay_requests(1.0, 1, []), ())

    def test_replays_in_deterministic_order(self) -> None:
        records = [
            {"key": "b", "at": 0},
            {"key": "a", "at": 0},
            {"key": "a", "at": 0},
        ]
        results = replay_requests(1.0, 1, records)
        self.assertEqual(
            results,
            (
                AcquireResult("a", 0.0, 1, True, 0.0),
                AcquireResult("a", 0.0, 1, False, 1.0),
                AcquireResult("b", 0.0, 1, True, 0.0),
            ),
        )

    def test_input_order_only_breaks_ties(self) -> None:
        forward = [{"key": "x", "at": 0}, {"key": "x", "at": 0, "cost": 1}]
        reverse = list(reversed(forward))
        self.assertEqual(replay_requests(1.0, 1, forward)[0].allowed, True)
        self.assertEqual(replay_requests(1.0, 1, reverse)[0].allowed, True)

    def test_cost_defaults_to_one_and_wait_is_reported(self) -> None:
        records = [{"key": "k", "at": 0, "cost": 2}, {"key": "k", "at": 0.5, "cost": 2}]
        results = replay_requests(1.0, 2, records)
        self.assertEqual(results[0], AcquireResult("k", 0.0, 2, True, 0.0))
        self.assertFalse(results[1].allowed)
        self.assertEqual(results[1].wait_seconds, 1.5)
        self.assertEqual(replay_requests(1.0, 2, [{"key": "k", "at": 0}])[0].cost, 1)

    def test_start_offset_is_applied(self) -> None:
        results = replay_requests(1.0, 1, [{"key": "k", "at": 3}], start=3)
        self.assertEqual(results[0].allowed, True)
        with self.assertRaises(ValueError):
            replay_requests(1.0, 1, [{"key": "k", "at": 1}], start=3)

    def test_malformed_records_are_rejected(self) -> None:
        with self.assertRaises(TypeError):
            replay_requests(1.0, 1, ["not-a-mapping"])  # type: ignore[list-item]
        with self.assertRaises(ValueError):
            replay_requests(1.0, 1, [{"at": 0}])
        with self.assertRaises(ValueError):
            replay_requests(1.0, 1, [{"key": "k"}])
        with self.assertRaises(ValueError):
            replay_requests(1.0, 1, [{"key": "k", "at": 0, "extra": 1}])
        with self.assertRaises(ValueError):
            replay_requests(1.0, 1, [{"key": "k", "at": -1}])
        with self.assertRaises(TypeError):
            replay_requests(1.0, 1, [{"key": 3, "at": 0}])
        with self.assertRaises(TypeError):
            replay_requests(1.0, 1, [{"key": "k", "at": "0"}])
        with self.assertRaises(ValueError):
            replay_requests(1.0, 1, [{"key": "", "at": 0}])
        with self.assertRaises(ValueError):
            replay_requests(1.0, 2, [{"key": "k", "at": 0, "cost": 3}])
        with self.assertRaises(TypeError):
            replay_requests(1.0, 2, [{"key": "k", "at": 0, "cost": "1"}])

    def test_validation_happens_before_any_record_is_applied(self) -> None:
        with self.assertRaises(ValueError):
            replay_requests(1.0, 1, [{"key": "k", "at": 0}, {"key": "k"}])

    def test_bucket_state_is_frozen_value(self) -> None:
        state = BucketState(tokens=1.0, updated_at=0.0)
        self.assertEqual(state, BucketState(1.0, 0.0))
        with self.assertRaises(AttributeError):
            state.tokens = 2.0  # type: ignore[misc]


if __name__ == "__main__":
    unittest.main()
