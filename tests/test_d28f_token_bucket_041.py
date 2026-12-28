import dataclasses
import unittest

from repo_ready.d28f_token_bucket_041 import (
    AcquireResult,
    BucketConfig,
    BucketState,
    MultiKeyTokenBucket,
    TokenBucketError,
    refill,
    wait_time_ms,
)


def make_limiter(capacity: int = 5, amount: int = 1, interval: int = 100, burst=None):
    return MultiKeyTokenBucket(
        BucketConfig(
            capacity=capacity,
            refill_amount=amount,
            refill_interval_ms=interval,
            burst_limit=burst,
        )
    )


class TestBucketConfig(unittest.TestCase):
    def test_burst_defaults_to_capacity(self) -> None:
        self.assertEqual(BucketConfig(4, 1, 10).burst_limit, 4)

    def test_explicit_burst_is_kept(self) -> None:
        self.assertEqual(BucketConfig(4, 1, 10, burst_limit=2).burst_limit, 2)

    def test_burst_equal_to_capacity_is_allowed(self) -> None:
        self.assertEqual(BucketConfig(4, 1, 10, burst_limit=4).burst_limit, 4)

    def test_burst_above_capacity_rejected(self) -> None:
        with self.assertRaises(TokenBucketError):
            BucketConfig(4, 1, 10, burst_limit=5)

    def test_zero_capacity_rejected(self) -> None:
        with self.assertRaises(TokenBucketError):
            BucketConfig(0, 1, 10)

    def test_zero_refill_amount_rejected(self) -> None:
        with self.assertRaises(TokenBucketError):
            BucketConfig(1, 0, 10)

    def test_zero_interval_rejected(self) -> None:
        with self.assertRaises(TokenBucketError):
            BucketConfig(1, 1, 0)

    def test_zero_burst_rejected(self) -> None:
        with self.assertRaises(TokenBucketError):
            BucketConfig(1, 1, 1, burst_limit=0)

    def test_float_capacity_is_type_error(self) -> None:
        with self.assertRaises(TypeError):
            BucketConfig(4.0, 1, 10)

    def test_bool_capacity_is_type_error(self) -> None:
        with self.assertRaises(TypeError):
            BucketConfig(True, 1, 10)

    def test_string_interval_is_type_error(self) -> None:
        with self.assertRaises(TypeError):
            BucketConfig(1, 1, "10")

    def test_none_refill_amount_is_type_error(self) -> None:
        with self.assertRaises(TypeError):
            BucketConfig(1, None, 10)

    def test_config_is_frozen(self) -> None:
        config = BucketConfig(1, 1, 10)
        with self.assertRaises(dataclasses.FrozenInstanceError):
            config.capacity = 2  # type: ignore[misc]


class TestBucketState(unittest.TestCase):
    def test_negative_tokens_rejected(self) -> None:
        with self.assertRaises(TokenBucketError):
            BucketState(tokens=-1, updated_ms=0)

    def test_negative_time_rejected(self) -> None:
        with self.assertRaises(TokenBucketError):
            BucketState(tokens=0, updated_ms=-1)

    def test_list_tokens_is_type_error(self) -> None:
        with self.assertRaises(TypeError):
            BucketState(tokens=[1], updated_ms=0)

    def test_negative_carry_rejected(self) -> None:
        with self.assertRaises(TokenBucketError):
            BucketState(tokens=0, updated_ms=0, carry=-1)


class TestRefill(unittest.TestCase):
    def setUp(self) -> None:
        self.config = BucketConfig(capacity=5, refill_amount=1, refill_interval_ms=100)

    def test_no_time_passed_changes_nothing(self) -> None:
        state = BucketState(tokens=2, updated_ms=50, carry=0)
        self.assertEqual(refill(self.config, state, 50), state)

    def test_whole_intervals_add_tokens(self) -> None:
        state = BucketState(tokens=0, updated_ms=0)
        self.assertEqual(refill(self.config, state, 300).tokens, 3)

    def test_partial_interval_adds_nothing_yet(self) -> None:
        state = BucketState(tokens=0, updated_ms=0)
        self.assertEqual(refill(self.config, state, 99).tokens, 0)

    def test_fractional_progress_is_carried(self) -> None:
        state = BucketState(tokens=0, updated_ms=0)
        first = refill(self.config, state, 60)
        second = refill(self.config, first, 120)
        self.assertEqual(second.tokens, 1)
        self.assertEqual(second.carry, 20)

    def test_refill_caps_at_capacity_and_drops_carry(self) -> None:
        state = BucketState(tokens=4, updated_ms=0, carry=50)
        capped = refill(self.config, state, 10_000)
        self.assertEqual(capped, BucketState(tokens=5, updated_ms=10_000, carry=0))

    def test_full_bucket_does_not_accumulate_carry(self) -> None:
        full = BucketState(tokens=5, updated_ms=0, carry=0)
        self.assertEqual(refill(self.config, full, 1_000).carry, 0)

    def test_refill_amount_greater_than_one(self) -> None:
        config = BucketConfig(capacity=10, refill_amount=3, refill_interval_ms=100)
        state = BucketState(tokens=0, updated_ms=0)
        self.assertEqual(refill(config, state, 100).tokens, 3)
        self.assertEqual(refill(config, state, 50).tokens, 1)

    def test_time_moving_backwards_rejected(self) -> None:
        state = BucketState(tokens=0, updated_ms=100)
        with self.assertRaises(TokenBucketError):
            refill(self.config, state, 99)

    def test_wrong_config_type_rejected(self) -> None:
        with self.assertRaises(TypeError):
            refill({"capacity": 1}, BucketState(0, 0), 0)  # type: ignore[arg-type]

    def test_wrong_state_type_rejected(self) -> None:
        with self.assertRaises(TypeError):
            refill(self.config, (0, 0), 0)  # type: ignore[arg-type]

    def test_float_now_rejected(self) -> None:
        with self.assertRaises(TypeError):
            refill(self.config, BucketState(0, 0), 1.0)  # type: ignore[arg-type]


class TestWaitTimeMs(unittest.TestCase):
    def setUp(self) -> None:
        self.config = BucketConfig(capacity=5, refill_amount=1, refill_interval_ms=100)

    def test_zero_wait_when_enough_tokens(self) -> None:
        state = BucketState(tokens=2, updated_ms=0)
        self.assertEqual(wait_time_ms(self.config, state, 2, 0), 0)

    def test_wait_for_single_missing_token(self) -> None:
        state = BucketState(tokens=0, updated_ms=0)
        self.assertEqual(wait_time_ms(self.config, state, 1, 0), 100)

    def test_wait_accounts_for_carry(self) -> None:
        state = BucketState(tokens=0, updated_ms=0, carry=40)
        self.assertEqual(wait_time_ms(self.config, state, 1, 0), 60)

    def test_wait_for_several_tokens(self) -> None:
        state = BucketState(tokens=1, updated_ms=0)
        self.assertEqual(wait_time_ms(self.config, state, 4, 0), 300)

    def test_wait_is_exact_boundary(self) -> None:
        config = BucketConfig(capacity=10, refill_amount=3, refill_interval_ms=100)
        state = BucketState(tokens=0, updated_ms=0)
        wait = wait_time_ms(config, state, 2, 0)
        self.assertEqual(wait, 67)  # ceil(200 / 3)
        self.assertGreaterEqual(refill(config, state, wait).tokens, 2)
        self.assertLess(refill(config, state, wait - 1).tokens, 2)

    def test_wait_counts_time_since_last_update(self) -> None:
        state = BucketState(tokens=0, updated_ms=0)
        self.assertEqual(wait_time_ms(self.config, state, 1, 30), 70)

    def test_cost_above_burst_rejected(self) -> None:
        config = BucketConfig(capacity=5, refill_amount=1, refill_interval_ms=100, burst_limit=2)
        with self.assertRaises(TokenBucketError):
            wait_time_ms(config, BucketState(5, 0), 3, 0)

    def test_zero_cost_rejected(self) -> None:
        with self.assertRaises(TokenBucketError):
            wait_time_ms(self.config, BucketState(5, 0), 0, 0)

    def test_bool_cost_rejected(self) -> None:
        with self.assertRaises(TypeError):
            wait_time_ms(self.config, BucketState(5, 0), True, 0)


class TestAcquire(unittest.TestCase):
    def test_new_key_starts_full(self) -> None:
        limiter = make_limiter(capacity=3)
        self.assertEqual(limiter.available("a", 0), 3)

    def test_successful_acquire_consumes(self) -> None:
        limiter = make_limiter(capacity=3)
        result = limiter.acquire("a", 2, 0)
        self.assertEqual(result, AcquireResult("a", True, 1, 0))
        self.assertEqual(limiter.available("a", 0), 1)

    def test_default_cost_is_one(self) -> None:
        limiter = make_limiter(capacity=2)
        self.assertEqual(limiter.acquire("a", now_ms=0).tokens_remaining, 1)

    def test_exhausted_bucket_denies_with_retry_after(self) -> None:
        limiter = make_limiter(capacity=1, interval=100)
        self.assertTrue(limiter.acquire("a", 1, 0).allowed)
        denied = limiter.acquire("a", 1, 0)
        self.assertEqual(denied, AcquireResult("a", False, 0, 100))

    def test_denied_request_consumes_nothing(self) -> None:
        limiter = make_limiter(capacity=2, interval=100)
        limiter.acquire("a", 2, 0)
        limiter.acquire("a", 2, 50)
        self.assertEqual(limiter.available("a", 50), 0)
        self.assertEqual(limiter.available("a", 100), 1)

    def test_retry_after_is_honoured_exactly(self) -> None:
        limiter = make_limiter(capacity=1, interval=100)
        limiter.acquire("a", 1, 0)
        retry = limiter.acquire("a", 1, 0).retry_after_ms
        self.assertFalse(limiter.acquire("a", 1, retry - 1).allowed)
        self.assertTrue(limiter.acquire("a", 1, retry).allowed)

    def test_keys_are_independent(self) -> None:
        limiter = make_limiter(capacity=1)
        self.assertTrue(limiter.acquire("a", 1, 0).allowed)
        self.assertTrue(limiter.acquire("b", 1, 0).allowed)
        self.assertFalse(limiter.acquire("a", 1, 0).allowed)

    def test_refill_restores_tokens_over_time(self) -> None:
        limiter = make_limiter(capacity=2, interval=100)
        limiter.acquire("a", 2, 0)
        self.assertEqual(limiter.available("a", 200), 2)

    def test_burst_ceiling_limits_single_request(self) -> None:
        limiter = make_limiter(capacity=10, burst=3)
        with self.assertRaises(TokenBucketError):
            limiter.acquire("a", 4, 0)
        self.assertTrue(limiter.acquire("a", 3, 0).allowed)

    def test_cost_zero_rejected(self) -> None:
        with self.assertRaises(TokenBucketError):
            make_limiter().acquire("a", 0, 0)

    def test_negative_cost_rejected(self) -> None:
        with self.assertRaises(TokenBucketError):
            make_limiter().acquire("a", -1, 0)

    def test_float_cost_is_type_error(self) -> None:
        with self.assertRaises(TypeError):
            make_limiter().acquire("a", 1.0, 0)  # type: ignore[arg-type]

    def test_time_moving_backwards_rejected(self) -> None:
        limiter = make_limiter()
        limiter.acquire("a", 1, 500)
        with self.assertRaises(TokenBucketError):
            limiter.acquire("a", 1, 499)

    def test_empty_key_rejected(self) -> None:
        with self.assertRaises(TokenBucketError):
            make_limiter().acquire("", 1, 0)

    def test_non_string_key_is_type_error(self) -> None:
        with self.assertRaises(TypeError):
            make_limiter().acquire(["a"], 1, 0)  # type: ignore[arg-type]

    def test_bytes_key_is_type_error(self) -> None:
        with self.assertRaises(TypeError):
            make_limiter().acquire(b"a", 1, 0)  # type: ignore[arg-type]

    def test_negative_now_rejected(self) -> None:
        with self.assertRaises(TokenBucketError):
            make_limiter().acquire("a", 1, -1)

    def test_bool_now_is_type_error(self) -> None:
        with self.assertRaises(TypeError):
            make_limiter().acquire("a", 1, True)  # type: ignore[arg-type]

    def test_huge_integer_now_is_accepted_exactly(self) -> None:
        limiter = make_limiter(capacity=1, interval=10)
        huge = 10**30
        self.assertTrue(limiter.acquire("a", 1, huge).allowed)


class TestWaitTimeApi(unittest.TestCase):
    def test_unseen_key_has_no_wait(self) -> None:
        self.assertEqual(make_limiter().wait_time_ms("new", 3, 0), 0)

    def test_wait_does_not_create_state(self) -> None:
        limiter = make_limiter()
        limiter.wait_time_ms("ghost", 1, 0)
        self.assertIsNone(limiter.state("ghost"))
        self.assertEqual(limiter.keys(), ())

    def test_wait_does_not_consume(self) -> None:
        limiter = make_limiter(capacity=1, interval=100)
        limiter.acquire("a", 1, 0)
        self.assertEqual(limiter.wait_time_ms("a", 1, 0), 100)
        self.assertEqual(limiter.wait_time_ms("a", 1, 0), 100)

    def test_wait_matches_acquire_retry(self) -> None:
        limiter = make_limiter(capacity=3, amount=2, interval=50)
        limiter.acquire("a", 3, 0)
        estimate = limiter.wait_time_ms("a", 2, 10)
        self.assertEqual(limiter.acquire("a", 2, 10).retry_after_ms, estimate)

    def test_wait_validates_cost(self) -> None:
        with self.assertRaises(TokenBucketError):
            make_limiter(capacity=5, burst=2).wait_time_ms("a", 3, 0)

    def test_wait_validates_key(self) -> None:
        with self.assertRaises(TokenBucketError):
            make_limiter().wait_time_ms("", 1, 0)


class TestAcquireMany(unittest.TestCase):
    def test_empty_batch_returns_empty_tuple(self) -> None:
        limiter = make_limiter()
        self.assertEqual(limiter.acquire_many([], 0), ())
        self.assertEqual(limiter.keys(), ())

    def test_results_follow_request_order(self) -> None:
        limiter = make_limiter(capacity=2)
        results = limiter.acquire_many([("b", 1), ("a", 2)], 0)
        self.assertEqual([r.key for r in results], ["b", "a"])
        self.assertTrue(all(r.allowed for r in results))

    def test_same_key_charged_in_order(self) -> None:
        limiter = make_limiter(capacity=2)
        results = limiter.acquire_many([("a", 1), ("a", 1), ("a", 1)], 0)
        self.assertEqual([r.allowed for r in results], [True, True, False])

    def test_tuple_input_accepted(self) -> None:
        limiter = make_limiter(capacity=1)
        results = limiter.acquire_many((("a", 1),), 0)
        self.assertEqual(len(results), 1)

    def test_malformed_record_leaves_limiter_untouched(self) -> None:
        limiter = make_limiter(capacity=5)
        with self.assertRaises(TypeError):
            limiter.acquire_many([("a", 1), ("b", 1, 9)], 0)  # type: ignore[list-item]
        self.assertEqual(limiter.keys(), ())

    def test_bad_cost_later_in_batch_is_atomic(self) -> None:
        limiter = make_limiter(capacity=5)
        with self.assertRaises(TokenBucketError):
            limiter.acquire_many([("a", 1), ("b", 0)], 0)
        self.assertEqual(limiter.keys(), ())

    def test_list_record_rejected(self) -> None:
        with self.assertRaises(TypeError):
            make_limiter().acquire_many([["a", 1]], 0)  # type: ignore[list-item]

    def test_non_pair_scalar_rejected(self) -> None:
        with self.assertRaises(TypeError):
            make_limiter().acquire_many(["a"], 0)  # type: ignore[list-item]

    def test_unhashable_key_in_record_is_type_error(self) -> None:
        with self.assertRaises(TypeError):
            make_limiter().acquire_many([(["a"], 1)], 0)  # type: ignore[list-item]

    def test_unhashable_list_cost_is_type_error(self) -> None:
        with self.assertRaises(TypeError):
            make_limiter().acquire_many([("a", [1])], 0)  # type: ignore[list-item]

    def test_string_requests_rejected(self) -> None:
        with self.assertRaises(TypeError):
            make_limiter().acquire_many("ab", 0)  # type: ignore[arg-type]

    def test_none_requests_rejected(self) -> None:
        with self.assertRaises(TypeError):
            make_limiter().acquire_many(None, 0)  # type: ignore[arg-type]

    def test_dict_requests_rejected(self) -> None:
        with self.assertRaises(TypeError):
            make_limiter().acquire_many({"a": 1}, 0)  # type: ignore[arg-type]

    def test_bad_now_rejected(self) -> None:
        with self.assertRaises(TokenBucketError):
            make_limiter().acquire_many([("a", 1)], -5)


class TestLimiterIntrospection(unittest.TestCase):
    def test_keys_are_sorted(self) -> None:
        limiter = make_limiter()
        limiter.acquire("zeta", 1, 0)
        limiter.acquire("alpha", 1, 0)
        limiter.acquire("mid", 1, 0)
        self.assertEqual(limiter.keys(), ("alpha", "mid", "zeta"))

    def test_state_returns_stored_snapshot(self) -> None:
        limiter = make_limiter(capacity=3)
        limiter.acquire("a", 1, 0)
        self.assertEqual(limiter.state("a"), BucketState(tokens=2, updated_ms=0, carry=0))

    def test_config_property(self) -> None:
        limiter = make_limiter(capacity=7)
        self.assertEqual(limiter.config.capacity, 7)

    def test_bad_config_type_rejected(self) -> None:
        with self.assertRaises(TypeError):
            MultiKeyTokenBucket({"capacity": 1})  # type: ignore[arg-type]

    def test_state_validates_key(self) -> None:
        with self.assertRaises(TypeError):
            make_limiter().state(None)  # type: ignore[arg-type]


class TestDeterminism(unittest.TestCase):
    def test_same_sequence_same_results(self) -> None:
        script = [("a", 1, 0), ("b", 2, 10), ("a", 1, 120), ("b", 1, 130), ("a", 3, 400)]

        def run():
            limiter = make_limiter(capacity=3, amount=1, interval=100)
            return [limiter.acquire(k, c, t) for k, c, t in script]

        self.assertEqual(run(), run())


if __name__ == "__main__":
    unittest.main()
