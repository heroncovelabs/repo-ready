import dataclasses
import unittest

from repo_ready.d28f_token_bucket_031 import (
    MAX_BURST,
    AcquireResult,
    BucketConfig,
    MultiKeyTokenBucket,
    RequestRecord,
    refill_tokens,
    replay,
    wait_seconds,
)


def make(rate=1.0, burst=3, overrides=None):
    return MultiKeyTokenBucket(BucketConfig(rate=rate, burst=burst), overrides or {})


class TestBucketConfig(unittest.TestCase):
    def test_valid_config_is_normalised_to_float_rate(self):
        cfg = BucketConfig(rate=2, burst=5)
        self.assertIsInstance(cfg.rate, float)
        self.assertEqual(cfg.rate, 2.0)
        self.assertEqual(cfg.burst, 5)

    def test_rate_must_be_positive(self):
        with self.assertRaises(ValueError):
            BucketConfig(rate=0, burst=1)
        with self.assertRaises(ValueError):
            BucketConfig(rate=-0.5, burst=1)

    def test_rate_must_be_finite(self):
        with self.assertRaises(ValueError):
            BucketConfig(rate=float("inf"), burst=1)
        with self.assertRaises(ValueError):
            BucketConfig(rate=float("nan"), burst=1)

    def test_rate_rejects_bool_and_strings(self):
        with self.assertRaises(TypeError):
            BucketConfig(rate=True, burst=1)
        with self.assertRaises(TypeError):
            BucketConfig(rate="1", burst=1)
        with self.assertRaises(TypeError):
            BucketConfig(rate=None, burst=1)

    def test_rate_too_large_int_raises_value_error_not_overflow(self):
        with self.assertRaises(ValueError):
            BucketConfig(rate=10**400, burst=1)

    def test_burst_must_be_int_in_range(self):
        with self.assertRaises(ValueError):
            BucketConfig(rate=1, burst=0)
        with self.assertRaises(ValueError):
            BucketConfig(rate=1, burst=MAX_BURST + 1)
        with self.assertRaises(TypeError):
            BucketConfig(rate=1, burst=2.0)
        with self.assertRaises(TypeError):
            BucketConfig(rate=1, burst=True)

    def test_burst_at_boundaries_accepted(self):
        self.assertEqual(BucketConfig(rate=1, burst=1).burst, 1)
        self.assertEqual(BucketConfig(rate=1, burst=MAX_BURST).burst, MAX_BURST)

    def test_config_is_frozen(self):
        cfg = BucketConfig(rate=1, burst=1)
        with self.assertRaises(dataclasses.FrozenInstanceError):
            cfg.burst = 2  # type: ignore[misc]


class TestRefillMath(unittest.TestCase):
    def test_refill_adds_rate_times_elapsed(self):
        self.assertEqual(refill_tokens(1.0, 2.0, 0.5, 10), 2.0)

    def test_refill_caps_at_burst(self):
        self.assertEqual(refill_tokens(4.0, 100.0, 1.0, 5), 5.0)

    def test_zero_elapsed_keeps_tokens(self):
        self.assertEqual(refill_tokens(2.5, 0, 1, 5), 2.5)

    def test_refill_rejects_negative_elapsed(self):
        with self.assertRaises(ValueError):
            refill_tokens(1, -0.1, 1, 5)

    def test_refill_rejects_tokens_outside_range(self):
        with self.assertRaises(ValueError):
            refill_tokens(-1, 0, 1, 5)
        with self.assertRaises(ValueError):
            refill_tokens(6, 0, 1, 5)

    def test_refill_rejects_bad_types(self):
        with self.assertRaises(TypeError):
            refill_tokens("1", 0, 1, 5)
        with self.assertRaises(TypeError):
            refill_tokens(1, 0, 1, 5.0)

    def test_refill_rejects_huge_int_as_value_error(self):
        with self.assertRaises(ValueError):
            refill_tokens(1, 10**400, 1, 5)

    def test_wait_seconds_zero_when_enough_tokens(self):
        self.assertEqual(wait_seconds(3.0, 3, 1.0), 0.0)

    def test_wait_seconds_is_deficit_over_rate(self):
        self.assertEqual(wait_seconds(0.5, 2, 0.5), 3.0)

    def test_wait_seconds_validates_arguments(self):
        with self.assertRaises(ValueError):
            wait_seconds(-1, 1, 1)
        with self.assertRaises(ValueError):
            wait_seconds(0, 1, 0)
        with self.assertRaises(ValueError):
            wait_seconds(0, 0, 1)
        with self.assertRaises(TypeError):
            wait_seconds(0, 1.0, 1)


class TestAcquire(unittest.TestCase):
    def test_new_key_starts_full_and_burst_is_ceiling(self):
        lim = make(rate=1, burst=3)
        results = [lim.acquire("a", 0) for _ in range(4)]
        self.assertEqual([r.allowed for r in results], [True, True, True, False])
        self.assertEqual(results[-1].tokens_remaining, 0.0)

    def test_denied_request_reports_retry_after_and_consumes_nothing(self):
        lim = make(rate=2, burst=1)
        self.assertTrue(lim.acquire("a", 0).allowed)
        denied = lim.acquire("a", 0)
        self.assertFalse(denied.allowed)
        self.assertEqual(denied.retry_after, 0.5)
        self.assertEqual(denied.tokens_remaining, 0.0)
        self.assertTrue(lim.acquire("a", 0.5).allowed)

    def test_refill_restores_tokens_over_time(self):
        lim = make(rate=1, burst=2)
        lim.acquire("a", 0)
        lim.acquire("a", 0)
        self.assertFalse(lim.acquire("a", 0.5).allowed)
        self.assertTrue(lim.acquire("a", 1.0).allowed)

    def test_refill_never_exceeds_burst(self):
        lim = make(rate=10, burst=2)
        self.assertEqual(lim.available("a", 1000), 2.0)

    def test_keys_are_independent(self):
        lim = make(rate=1, burst=1)
        self.assertTrue(lim.acquire("a", 0).allowed)
        self.assertFalse(lim.acquire("a", 0).allowed)
        self.assertTrue(lim.acquire("b", 0).allowed)

    def test_weighted_cost(self):
        lim = make(rate=1, burst=5)
        r = lim.acquire("a", 0, cost=3)
        self.assertTrue(r.allowed)
        self.assertEqual(r.tokens_remaining, 2.0)
        denied = lim.acquire("a", 0, cost=3)
        self.assertFalse(denied.allowed)
        self.assertEqual(denied.retry_after, 1.0)

    def test_cost_above_burst_is_rejected_as_value_error(self):
        lim = make(rate=1, burst=2)
        with self.assertRaises(ValueError):
            lim.acquire("a", 0, cost=3)

    def test_result_is_frozen_dataclass(self):
        r = make().acquire("a", 0)
        self.assertIsInstance(r, AcquireResult)
        with self.assertRaises(dataclasses.FrozenInstanceError):
            r.allowed = False  # type: ignore[misc]

    def test_per_key_override_config(self):
        lim = make(rate=1, burst=1, overrides={"vip": BucketConfig(rate=1, burst=3)})
        self.assertEqual(lim.config_for("vip").burst, 3)
        self.assertEqual(lim.config_for("other").burst, 1)
        self.assertTrue(all(lim.acquire("vip", 0).allowed for _ in range(3)))
        self.assertFalse(lim.acquire("vip", 0).allowed)


class TestWaitAndPeek(unittest.TestCase):
    def test_wait_time_zero_when_available(self):
        self.assertEqual(make(burst=2).wait_time("a", 0), 0.0)

    def test_wait_time_estimate_matches_retry_after(self):
        lim = make(rate=4, burst=1)
        lim.acquire("a", 0)
        estimate = lim.wait_time("a", 0)
        denied = lim.acquire("a", 0)
        self.assertEqual(estimate, denied.retry_after)
        self.assertEqual(estimate, 0.25)

    def test_wait_time_for_larger_cost(self):
        lim = make(rate=2, burst=4)
        lim.acquire("a", 0, cost=4)
        self.assertEqual(lim.wait_time("a", 0, cost=3), 1.5)

    def test_wait_time_does_not_consume(self):
        lim = make(rate=1, burst=1)
        lim.wait_time("a", 0)
        self.assertTrue(lim.acquire("a", 0).allowed)

    def test_wait_time_rejects_cost_above_burst(self):
        with self.assertRaises(ValueError):
            make(burst=2).wait_time("a", 0, cost=3)

    def test_available_does_not_advance_clock(self):
        lim = make(rate=1, burst=5)
        lim.acquire("a", 10)
        self.assertEqual(lim.available("a", 10), 4.0)
        # Reading at an earlier time than the last acquire is still rejected
        # only when it would move the shared clock backwards.
        with self.assertRaises(ValueError):
            lim.available("a", 9)


class TestClockAndValidation(unittest.TestCase):
    def test_clock_cannot_move_backwards(self):
        lim = make()
        lim.acquire("a", 5)
        with self.assertRaises(ValueError):
            lim.acquire("b", 4.999)

    def test_same_time_is_allowed(self):
        lim = make()
        lim.acquire("a", 5)
        self.assertTrue(lim.acquire("b", 5).allowed)

    def test_denied_request_still_advances_clock(self):
        lim = make(rate=1, burst=1)
        lim.acquire("a", 0)
        lim.acquire("a", 3)  # denied, but clock moves to 3
        with self.assertRaises(ValueError):
            lim.acquire("a", 2)

    def test_now_rejects_bool_none_string(self):
        lim = make()
        for bad in (True, None, "1"):
            with self.assertRaises(TypeError):
                lim.acquire("a", bad)

    def test_now_rejects_non_finite(self):
        lim = make()
        for bad in (float("nan"), float("inf"), float("-inf")):
            with self.assertRaises(ValueError):
                lim.acquire("a", bad)

    def test_now_huge_int_is_value_error(self):
        with self.assertRaises(ValueError):
            make().acquire("a", 10**400)

    def test_now_accepts_int(self):
        self.assertTrue(make().acquire("a", 7).allowed)

    def test_key_must_be_nonempty_str(self):
        lim = make()
        with self.assertRaises(ValueError):
            lim.acquire("", 0)
        for bad in (None, 1, ["a"], ("a",), b"a"):
            with self.assertRaises(TypeError):
                lim.acquire(bad, 0)

    def test_key_unhashable_list_is_type_error_not_crash(self):
        with self.assertRaises(TypeError):
            make().acquire(["a", ["b"]], 0)

    def test_cost_must_be_int(self):
        lim = make()
        for bad in (True, 1.0, "1", None):
            with self.assertRaises(TypeError):
                lim.acquire("a", 0, cost=bad)
        with self.assertRaises(ValueError):
            lim.acquire("a", 0, cost=0)
        with self.assertRaises(ValueError):
            lim.acquire("a", 0, cost=-1)

    def test_constructor_validates_default_and_overrides(self):
        with self.assertRaises(TypeError):
            MultiKeyTokenBucket(default="nope")  # type: ignore[arg-type]
        with self.assertRaises(TypeError):
            MultiKeyTokenBucket(BucketConfig(1, 1), overrides=[("a", BucketConfig(1, 1))])  # type: ignore[arg-type]
        with self.assertRaises(TypeError):
            MultiKeyTokenBucket(BucketConfig(1, 1), overrides={"a": {"rate": 1}})  # type: ignore[dict-item]
        with self.assertRaises(ValueError):
            MultiKeyTokenBucket(BucketConfig(1, 1), overrides={"": BucketConfig(1, 1)})
        with self.assertRaises(TypeError):
            MultiKeyTokenBucket(BucketConfig(1, 1), overrides={1: BucketConfig(1, 1)})  # type: ignore[dict-item]


class TestSnapshotAndReset(unittest.TestCase):
    def test_snapshot_sorted_by_key(self):
        lim = make(rate=1, burst=3)
        lim.acquire("b", 0)
        lim.acquire("a", 0, cost=2)
        self.assertEqual(lim.snapshot(), (("a", 1.0), ("b", 2.0)))

    def test_empty_snapshot(self):
        self.assertEqual(make().snapshot(), ())

    def test_reset_restores_full_bucket(self):
        lim = make(rate=1, burst=2)
        lim.acquire("a", 0, cost=2)
        self.assertTrue(lim.reset("a"))
        self.assertFalse(lim.reset("a"))
        self.assertEqual(lim.available("a", 0), 2.0)

    def test_reset_validates_key(self):
        with self.assertRaises(ValueError):
            make().reset("")
        with self.assertRaises(TypeError):
            make().reset(None)  # type: ignore[arg-type]


class TestReplay(unittest.TestCase):
    def test_records_applied_in_time_then_key_order(self):
        lim = make(rate=1, burst=1)
        records = [
            {"key": "b", "now": 0},
            {"key": "a", "now": 0},
            {"key": "a", "now": 0.5},
        ]
        results = replay(lim, records)
        self.assertEqual([(r.key, r.allowed) for r in results],
                         [("a", True), ("b", True), ("a", False)])

    def test_accepts_request_record_objects(self):
        lim = make(rate=1, burst=1)
        results = replay(lim, [RequestRecord("a", 0), RequestRecord("a", 0, 1)])
        self.assertEqual([r.allowed for r in results], [True, False])

    def test_empty_records_returns_empty_tuple(self):
        self.assertEqual(replay(make(), []), ())

    def test_unknown_field_rejected(self):
        with self.assertRaises(ValueError):
            replay(make(), [{"key": "a", "now": 0, "extra": 1}])

    def test_missing_field_rejected(self):
        with self.assertRaises(ValueError):
            replay(make(), [{"key": "a"}])

    def test_non_mapping_record_rejected(self):
        with self.assertRaises(TypeError):
            replay(make(), [("a", 0)])

    def test_malformed_record_leaves_limiter_unchanged(self):
        lim = make(rate=1, burst=1)
        with self.assertRaises(TypeError):
            replay(lim, [{"key": "a", "now": 0}, {"key": "b", "now": True}])
        self.assertEqual(lim.snapshot(), ())

    def test_cost_above_key_burst_rejected_before_applying(self):
        lim = make(rate=1, burst=2)
        with self.assertRaises(ValueError):
            replay(lim, [{"key": "a", "now": 0}, {"key": "a", "now": 0, "cost": 3}])
        self.assertEqual(lim.snapshot(), ())

    def test_replay_respects_existing_clock(self):
        lim = make()
        lim.acquire("a", 10)
        with self.assertRaises(ValueError):
            replay(lim, [{"key": "a", "now": 9}])

    def test_replay_rejects_bad_arguments(self):
        with self.assertRaises(TypeError):
            replay("not-a-limiter", [])  # type: ignore[arg-type]
        with self.assertRaises(TypeError):
            replay(make(), "abc")
        with self.assertRaises(TypeError):
            replay(make(), {"key": "a", "now": 0})
        with self.assertRaises(TypeError):
            replay(make(), 5)  # type: ignore[arg-type]

    def test_request_record_validates_fields(self):
        with self.assertRaises(ValueError):
            RequestRecord("", 0)
        with self.assertRaises(TypeError):
            RequestRecord("a", False)
        with self.assertRaises(TypeError):
            RequestRecord("a", 0, cost=1.0)  # type: ignore[arg-type]


if __name__ == "__main__":
    unittest.main()
