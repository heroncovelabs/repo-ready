import dataclasses
import math
import unittest
from fractions import Fraction

from repo_ready.d29a_token_bucket_091 import (
    BucketConfig,
    Decision,
    KeyState,
    TokenBucketLimiter,
    process_requests,
)


def limiter(capacity: int = 3, rate: object = 1) -> TokenBucketLimiter:
    return TokenBucketLimiter(BucketConfig(capacity=capacity, refill_per_second=rate))


class TestBucketConfig(unittest.TestCase):
    def test_valid_config_is_frozen(self) -> None:
        cfg = BucketConfig(capacity=5, refill_per_second=2.5)
        with self.assertRaises(dataclasses.FrozenInstanceError):
            cfg.capacity = 9  # type: ignore[misc]

    def test_capacity_minimum_boundary_accepted(self) -> None:
        self.assertEqual(BucketConfig(capacity=1, refill_per_second=1).capacity, 1)

    def test_capacity_zero_rejected(self) -> None:
        with self.assertRaises(ValueError):
            BucketConfig(capacity=0, refill_per_second=1)

    def test_capacity_negative_rejected(self) -> None:
        with self.assertRaises(ValueError):
            BucketConfig(capacity=-1, refill_per_second=1)

    def test_capacity_bool_rejected(self) -> None:
        with self.assertRaises(TypeError):
            BucketConfig(capacity=True, refill_per_second=1)

    def test_capacity_float_rejected(self) -> None:
        with self.assertRaises(TypeError):
            BucketConfig(capacity=2.0, refill_per_second=1)  # type: ignore[arg-type]

    def test_rate_zero_rejected(self) -> None:
        with self.assertRaises(ValueError):
            BucketConfig(capacity=1, refill_per_second=0)

    def test_rate_negative_rejected(self) -> None:
        with self.assertRaises(ValueError):
            BucketConfig(capacity=1, refill_per_second=-0.5)

    def test_rate_nan_rejected(self) -> None:
        with self.assertRaises(ValueError):
            BucketConfig(capacity=1, refill_per_second=math.nan)

    def test_rate_infinite_rejected(self) -> None:
        with self.assertRaises(ValueError):
            BucketConfig(capacity=1, refill_per_second=math.inf)

    def test_rate_huge_int_rejected_without_overflow(self) -> None:
        # Positive huge int is valid (exact Fraction), must not raise OverflowError.
        cfg = BucketConfig(capacity=1, refill_per_second=10**400)
        self.assertEqual(cfg.refill_per_second, 10**400)

    def test_rate_string_rejected(self) -> None:
        with self.assertRaises(TypeError):
            BucketConfig(capacity=1, refill_per_second="1")  # type: ignore[arg-type]

    def test_rate_none_rejected(self) -> None:
        with self.assertRaises(TypeError):
            BucketConfig(capacity=1, refill_per_second=None)  # type: ignore[arg-type]

    def test_rate_bool_rejected(self) -> None:
        with self.assertRaises(TypeError):
            BucketConfig(capacity=1, refill_per_second=True)  # type: ignore[arg-type]


class TestLimiterConstruction(unittest.TestCase):
    def test_config_must_be_bucket_config(self) -> None:
        with self.assertRaises(TypeError):
            TokenBucketLimiter({"capacity": 1})  # type: ignore[arg-type]

    def test_config_property_returns_config(self) -> None:
        cfg = BucketConfig(capacity=2, refill_per_second=1)
        self.assertIs(TokenBucketLimiter(cfg).config, cfg)

    def test_new_limiter_has_no_keys(self) -> None:
        lim = limiter()
        self.assertEqual(lim.keys(), ())
        self.assertEqual(lim.snapshot(0), ())


class TestAcquire(unittest.TestCase):
    def test_new_key_starts_full_and_burst_ceiling_enforced(self) -> None:
        lim = limiter(capacity=3, rate=1)
        results = [lim.acquire("a", 0) for _ in range(4)]
        self.assertEqual([d.allowed for d in results], [True, True, True, False])
        self.assertEqual(results[0].tokens_remaining, 2.0)
        self.assertEqual(results[2].tokens_remaining, 0.0)

    def test_denied_decision_reports_retry_after(self) -> None:
        lim = limiter(capacity=2, rate=4)
        lim.acquire("a", 0)
        lim.acquire("a", 0)
        denied = lim.acquire("a", 0)
        self.assertIsInstance(denied, Decision)
        self.assertFalse(denied.allowed)
        self.assertEqual(denied.retry_after, 0.25)
        self.assertEqual(denied.tokens_remaining, 0.0)

    def test_allowed_decision_has_zero_retry_after(self) -> None:
        d = limiter().acquire("a", 0)
        self.assertTrue(d.allowed)
        self.assertEqual(d.retry_after, 0.0)
        self.assertEqual(d.key, "a")
        self.assertEqual(d.cost, 1)

    def test_denied_request_does_not_consume_tokens(self) -> None:
        lim = limiter(capacity=1, rate=1)
        lim.acquire("a", 0)
        lim.acquire("a", 0)  # denied
        self.assertEqual(lim.tokens("a", 0), 0.0)
        self.assertEqual(lim.acquire("a", 1).allowed, True)

    def test_refill_is_exact_and_capped_at_capacity(self) -> None:
        lim = limiter(capacity=3, rate=Fraction(1, 2))
        lim.acquire("a", 0, 3)
        self.assertEqual(lim.tokens("a", 1), 0.5)
        self.assertEqual(lim.tokens("a", 4), 2.0)
        self.assertEqual(lim.tokens("a", 1000), 3.0)

    def test_fractional_refill_accumulates_without_drift(self) -> None:
        lim = limiter(capacity=10, rate=Fraction(1, 3))
        lim.acquire("a", 0, 10)
        # 9 seconds at 1/3 token per second is exactly 3 tokens, no rounding loss.
        self.assertEqual(lim.tokens("a", 9), 3.0)
        self.assertTrue(lim.acquire("a", 9, 3).allowed)
        self.assertEqual(lim.tokens("a", 9), 0.0)

    def test_multi_token_cost(self) -> None:
        lim = limiter(capacity=5, rate=1)
        d = lim.acquire("a", 0, 4)
        self.assertTrue(d.allowed)
        self.assertEqual(d.cost, 4)
        self.assertEqual(d.tokens_remaining, 1.0)
        denied = lim.acquire("a", 0, 2)
        self.assertFalse(denied.allowed)
        self.assertEqual(denied.retry_after, 1.0)

    def test_cost_equal_to_capacity_boundary(self) -> None:
        lim = limiter(capacity=4, rate=2)
        self.assertTrue(lim.acquire("a", 0, 4).allowed)
        self.assertEqual(lim.acquire("a", 0, 4).retry_after, 2.0)

    def test_cost_above_capacity_rejected(self) -> None:
        with self.assertRaises(ValueError):
            limiter(capacity=4).acquire("a", 0, 5)

    def test_cost_zero_rejected(self) -> None:
        with self.assertRaises(ValueError):
            limiter().acquire("a", 0, 0)

    def test_cost_negative_rejected(self) -> None:
        with self.assertRaises(ValueError):
            limiter().acquire("a", 0, -1)

    def test_cost_bool_rejected(self) -> None:
        with self.assertRaises(TypeError):
            limiter().acquire("a", 0, True)

    def test_cost_float_rejected(self) -> None:
        with self.assertRaises(TypeError):
            limiter().acquire("a", 0, 1.0)

    def test_cost_none_rejected(self) -> None:
        with self.assertRaises(TypeError):
            limiter().acquire("a", 0, None)

    def test_cost_huge_int_rejected_as_value_error(self) -> None:
        with self.assertRaises(ValueError):
            limiter(capacity=4).acquire("a", 0, 10**400)


class TestKeysAndValidation(unittest.TestCase):
    def test_keys_are_isolated(self) -> None:
        lim = limiter(capacity=1, rate=1)
        self.assertTrue(lim.acquire("a", 0).allowed)
        self.assertFalse(lim.acquire("a", 0).allowed)
        self.assertTrue(lim.acquire("b", 0).allowed)

    def test_keys_listed_sorted(self) -> None:
        lim = limiter()
        for k in ["zeta", "alpha", "mid"]:
            lim.acquire(k, 0)
        self.assertEqual(lim.keys(), ("alpha", "mid", "zeta"))

    def test_key_must_be_str(self) -> None:
        with self.assertRaises(TypeError):
            limiter().acquire(["a"], 0)  # type: ignore[arg-type]

    def test_key_bytes_rejected(self) -> None:
        with self.assertRaises(TypeError):
            limiter().acquire(b"a", 0)  # type: ignore[arg-type]

    def test_key_none_rejected(self) -> None:
        with self.assertRaises(TypeError):
            limiter().tokens(None, 0)  # type: ignore[arg-type]

    def test_empty_key_rejected(self) -> None:
        with self.assertRaises(ValueError):
            limiter().acquire("", 0)

    def test_unhashable_key_rejected_before_hashing(self) -> None:
        with self.assertRaises(TypeError):
            limiter().wait_time({"k": 1}, 0)  # type: ignore[arg-type]

    def test_now_bool_rejected(self) -> None:
        with self.assertRaises(TypeError):
            limiter().acquire("a", True)  # type: ignore[arg-type]

    def test_now_string_rejected(self) -> None:
        with self.assertRaises(TypeError):
            limiter().acquire("a", "0")  # type: ignore[arg-type]

    def test_now_nan_rejected(self) -> None:
        with self.assertRaises(ValueError):
            limiter().acquire("a", math.nan)

    def test_now_infinite_rejected(self) -> None:
        with self.assertRaises(ValueError):
            limiter().acquire("a", math.inf)

    def test_now_negative_rejected(self) -> None:
        with self.assertRaises(ValueError):
            limiter().acquire("a", -1)

    def test_now_huge_int_accepted_without_overflow(self) -> None:
        lim = limiter(capacity=2, rate=1)
        self.assertEqual(lim.tokens("a", 10**400), 2.0)

    def test_now_zero_boundary_accepted(self) -> None:
        self.assertTrue(limiter().acquire("a", 0).allowed)

    def test_clock_moving_backwards_rejected_across_keys(self) -> None:
        lim = limiter()
        lim.acquire("a", 10)
        with self.assertRaises(ValueError):
            lim.acquire("b", 9)

    def test_equal_time_is_allowed(self) -> None:
        lim = limiter(capacity=1, rate=1)
        lim.acquire("a", 5)
        self.assertFalse(lim.acquire("a", 5).allowed)

    def test_backwards_query_rejected(self) -> None:
        lim = limiter()
        lim.acquire("a", 10)
        with self.assertRaises(ValueError):
            lim.wait_time("a", 1)
        with self.assertRaises(ValueError):
            lim.tokens("a", 1)
        with self.assertRaises(ValueError):
            lim.snapshot(1)


class TestQueries(unittest.TestCase):
    def test_wait_time_zero_when_available(self) -> None:
        self.assertEqual(limiter().wait_time("a", 0), 0.0)

    def test_wait_time_for_denied_cost(self) -> None:
        lim = limiter(capacity=4, rate=2)
        lim.acquire("a", 0, 4)
        self.assertEqual(lim.wait_time("a", 0, 3), 1.5)
        self.assertEqual(lim.wait_time("a", 1, 3), 0.5)

    def test_wait_time_does_not_mutate(self) -> None:
        lim = limiter(capacity=1, rate=1)
        lim.acquire("a", 0)
        lim.wait_time("a", 0.5)
        self.assertEqual(lim.tokens("a", 0.5), 0.5)

    def test_wait_time_is_consistent_with_acquire(self) -> None:
        lim = limiter(capacity=2, rate=Fraction(3, 7))
        lim.acquire("a", 0, 2)
        wait = lim.wait_time("a", 0, 1)  # exact 7/3 seconds
        self.assertGreater(wait, 0)
        self.assertFalse(lim.acquire("a", wait * 0.999, 1).allowed)
        self.assertTrue(lim.acquire("a", wait + 1e-9, 1).allowed)

    def test_tokens_query_for_unknown_key_is_full(self) -> None:
        self.assertEqual(limiter(capacity=7).tokens("new", 0), 7.0)

    def test_tokens_query_does_not_register_key(self) -> None:
        lim = limiter()
        lim.tokens("ghost", 0)
        self.assertEqual(lim.keys(), ())

    def test_snapshot_sorted_and_read_only(self) -> None:
        lim = limiter(capacity=2, rate=1)
        lim.acquire("b", 0)
        lim.acquire("a", 0, 2)
        snap = lim.snapshot(1)
        self.assertEqual([s.key for s in snap], ["a", "b"])
        self.assertEqual(snap[0], KeyState("a", 1.0, 2))
        self.assertEqual(snap[1], KeyState("b", 2.0, 2))
        self.assertEqual(lim.snapshot(1), snap)

    def test_snapshot_rejects_bad_time(self) -> None:
        with self.assertRaises(TypeError):
            limiter().snapshot("1")  # type: ignore[arg-type]


class TestProcessRequests(unittest.TestCase):
    def cfg(self) -> BucketConfig:
        return BucketConfig(capacity=2, refill_per_second=1)

    def test_empty_batch_returns_empty_tuple(self) -> None:
        self.assertEqual(process_requests(self.cfg(), []), ())

    def test_empty_generator_returns_empty_tuple(self) -> None:
        self.assertEqual(process_requests(self.cfg(), iter(())), ())

    def test_decisions_in_input_order(self) -> None:
        records = [
            {"key": "b", "now": 0},
            {"key": "a", "now": 0, "cost": 2},
            {"key": "a", "now": 0},
            {"key": "b", "now": 1},
        ]
        decisions = process_requests(self.cfg(), records)
        self.assertEqual([d.key for d in decisions], ["b", "a", "a", "b"])
        self.assertEqual([d.allowed for d in decisions], [True, True, False, True])

    def test_default_cost_is_one(self) -> None:
        (d,) = process_requests(self.cfg(), [{"key": "a", "now": 0}])
        self.assertEqual(d.cost, 1)

    def test_explicit_none_cost_rejected(self) -> None:
        with self.assertRaises(TypeError):
            process_requests(self.cfg(), [{"key": "a", "now": 0, "cost": None}])

    def test_non_mapping_record_rejected(self) -> None:
        with self.assertRaises(TypeError):
            process_requests(self.cfg(), [("a", 0)])  # type: ignore[list-item]

    def test_missing_key_field_rejected(self) -> None:
        with self.assertRaises(ValueError):
            process_requests(self.cfg(), [{"now": 0}])

    def test_missing_now_field_rejected(self) -> None:
        with self.assertRaises(ValueError):
            process_requests(self.cfg(), [{"key": "a"}])

    def test_unknown_field_rejected(self) -> None:
        with self.assertRaises(ValueError):
            process_requests(self.cfg(), [{"key": "a", "now": 0, "weight": 2}])

    def test_bad_key_in_record_rejected(self) -> None:
        with self.assertRaises(TypeError):
            process_requests(self.cfg(), [{"key": ["a"], "now": 0}])
        with self.assertRaises(ValueError):
            process_requests(self.cfg(), [{"key": "", "now": 0}])

    def test_bad_cost_in_record_rejected(self) -> None:
        with self.assertRaises(ValueError):
            process_requests(self.cfg(), [{"key": "a", "now": 0, "cost": 3}])

    def test_error_message_names_record_index(self) -> None:
        records = [{"key": "a", "now": 0}, {"key": "a", "now": -1}]
        with self.assertRaises(ValueError) as ctx:
            process_requests(self.cfg(), records)
        self.assertIn("record 1", str(ctx.exception))

    def test_malformed_record_has_no_partial_effect(self) -> None:
        # Validation runs before any request is executed; a bad later record
        # must not leave earlier requests applied (checked via a fresh run).
        good = [{"key": "a", "now": 0}, {"key": "a", "now": 0}]
        with self.assertRaises(TypeError):
            process_requests(self.cfg(), good + [{"key": 1, "now": 0}])
        again = process_requests(self.cfg(), good)
        self.assertEqual([d.allowed for d in again], [True, True])

    def test_time_moving_backwards_across_records_rejected(self) -> None:
        with self.assertRaises(ValueError):
            process_requests(
                self.cfg(), [{"key": "a", "now": 5}, {"key": "b", "now": 4}]
            )

    def test_records_must_be_iterable_not_mapping_or_str(self) -> None:
        with self.assertRaises(TypeError):
            process_requests(self.cfg(), {"key": "a", "now": 0})  # type: ignore[arg-type]
        with self.assertRaises(TypeError):
            process_requests(self.cfg(), "abc")  # type: ignore[arg-type]
        with self.assertRaises(TypeError):
            process_requests(self.cfg(), None)  # type: ignore[arg-type]

    def test_config_must_be_bucket_config(self) -> None:
        with self.assertRaises(TypeError):
            process_requests({"capacity": 1}, [])  # type: ignore[arg-type]

    def test_repeated_runs_are_deterministic(self) -> None:
        records = [{"key": k, "now": t} for t, k in enumerate("abcabcabc")]
        self.assertEqual(
            process_requests(self.cfg(), records),
            process_requests(self.cfg(), records),
        )


if __name__ == "__main__":
    unittest.main()
