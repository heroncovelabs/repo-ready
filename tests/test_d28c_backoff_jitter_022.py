import math
import unittest

from repo_ready.d28c_backoff_jitter_022 import (
    BackoffPolicy,
    BackoffSchedule,
    compute_schedule,
    compute_schedules,
)


class HappyPathTests(unittest.TestCase):
    def test_default_policy_yields_five_bounded_delays(self) -> None:
        schedule = compute_schedule(BackoffPolicy())
        self.assertIsInstance(schedule, BackoffSchedule)
        self.assertEqual(len(schedule.delays), 5)
        self.assertEqual(schedule.delays[0], 0.1)
        self.assertFalse(schedule.timed_out)

    def test_same_policy_is_deterministic(self) -> None:
        policy = BackoffPolicy(base_delay=0.5, max_delay=10.0, max_attempts=8, seed=42)
        self.assertEqual(compute_schedule(policy), compute_schedule(policy))

    def test_different_seeds_differ(self) -> None:
        a = compute_schedule(BackoffPolicy(max_attempts=8, seed=1))
        b = compute_schedule(BackoffPolicy(max_attempts=8, seed=2))
        self.assertNotEqual(a.delays, b.delays)

    def test_total_seconds_is_sum_of_delays(self) -> None:
        schedule = compute_schedule(BackoffPolicy(max_attempts=6, seed=7))
        self.assertAlmostEqual(schedule.total_seconds, sum(schedule.delays))

    def test_integer_fields_are_accepted_and_stored_as_float(self) -> None:
        policy = BackoffPolicy(base_delay=1, max_delay=4, multiplier=2, total_timeout=10)
        self.assertIsInstance(policy.base_delay, float)
        self.assertIsInstance(policy.max_delay, float)
        self.assertIsInstance(policy.multiplier, float)
        self.assertIsInstance(policy.total_timeout, float)
        self.assertEqual(compute_schedule(policy).delays[0], 1.0)


class BoundsTests(unittest.TestCase):
    def test_every_delay_stays_within_base_and_max(self) -> None:
        for seed in range(50):
            policy = BackoffPolicy(base_delay=0.2, max_delay=5.0, max_attempts=12, seed=seed)
            for delay in compute_schedule(policy).delays:
                self.assertGreaterEqual(delay, 0.2)
                self.assertLessEqual(delay, 5.0)

    def test_multiplier_one_keeps_every_delay_at_base(self) -> None:
        policy = BackoffPolicy(base_delay=0.3, max_delay=9.0, multiplier=1.0, max_attempts=6)
        self.assertEqual(compute_schedule(policy).delays, (0.3,) * 6)

    def test_base_equal_to_max_gives_constant_delays(self) -> None:
        policy = BackoffPolicy(base_delay=2.0, max_delay=2.0, max_attempts=4, seed=9)
        self.assertEqual(compute_schedule(policy).delays, (2.0,) * 4)

    def test_envelope_grows_exponentially_until_capped(self) -> None:
        policy = BackoffPolicy(base_delay=1.0, max_delay=8.0, multiplier=2.0, max_attempts=10, seed=3)
        delays = compute_schedule(policy).delays
        # The n-th jitter window is [base, min(max, prev * multiplier)], so no
        # delay can exceed twice the previous one, and none exceeds max_delay.
        for previous, current in zip(delays, delays[1:]):
            self.assertLessEqual(current, min(8.0, previous * 2.0) + 1e-12)

    def test_huge_multiplier_does_not_overflow(self) -> None:
        policy = BackoffPolicy(base_delay=1e300, max_delay=1e308, multiplier=1e308, max_attempts=4, seed=5)
        for delay in compute_schedule(policy).delays:
            self.assertTrue(math.isfinite(delay))
            self.assertLessEqual(delay, 1e308)

    def test_total_seconds_reports_inf_when_sum_overflows(self) -> None:
        policy = BackoffPolicy(base_delay=1e308, max_delay=1e308, max_attempts=3)
        self.assertEqual(compute_schedule(policy).total_seconds, math.inf)

    def test_max_attempts_one_gives_single_base_delay(self) -> None:
        schedule = compute_schedule(BackoffPolicy(base_delay=0.4, max_attempts=1))
        self.assertEqual(schedule.delays, (0.4,))
        self.assertFalse(schedule.timed_out)


class TimeoutCapTests(unittest.TestCase):
    def test_total_never_exceeds_timeout(self) -> None:
        for seed in range(30):
            policy = BackoffPolicy(base_delay=1.0, max_delay=20.0, max_attempts=10, total_timeout=25.0, seed=seed)
            schedule = compute_schedule(policy)
            self.assertLessEqual(schedule.total_seconds, 25.0 + 1e-9)

    def test_crossing_delay_is_shortened_and_flagged(self) -> None:
        policy = BackoffPolicy(base_delay=1.0, max_delay=1.0, max_attempts=10, total_timeout=2.5)
        schedule = compute_schedule(policy)
        self.assertEqual(schedule.delays, (1.0, 1.0, 0.5))
        self.assertAlmostEqual(schedule.total_seconds, 2.5)
        self.assertTrue(schedule.timed_out)

    def test_timeout_smaller_than_base_yields_single_clipped_delay(self) -> None:
        schedule = compute_schedule(BackoffPolicy(base_delay=5.0, max_delay=5.0, total_timeout=0.75))
        self.assertEqual(schedule.delays, (0.75,))
        self.assertTrue(schedule.timed_out)

    def test_timeout_exactly_covering_all_attempts_is_not_flagged(self) -> None:
        unbounded = compute_schedule(BackoffPolicy(base_delay=1.0, max_delay=1.0, max_attempts=3))
        capped = compute_schedule(
            BackoffPolicy(base_delay=1.0, max_delay=1.0, max_attempts=3, total_timeout=3.0)
        )
        self.assertEqual(capped.delays, unbounded.delays)
        self.assertFalse(capped.timed_out)

    def test_generous_timeout_leaves_schedule_unchanged(self) -> None:
        plain = compute_schedule(BackoffPolicy(max_attempts=5, seed=11))
        capped = compute_schedule(BackoffPolicy(max_attempts=5, seed=11, total_timeout=1e6))
        self.assertEqual(plain.delays, capped.delays)
        self.assertFalse(capped.timed_out)

    def test_tiny_timeout_stops_after_budget(self) -> None:
        schedule = compute_schedule(BackoffPolicy(base_delay=0.1, total_timeout=1e-6))
        self.assertLessEqual(schedule.total_seconds, 1e-6)
        self.assertTrue(schedule.timed_out)


class BatchOrderingTests(unittest.TestCase):
    def test_empty_sequence_gives_empty_tuple(self) -> None:
        self.assertEqual(compute_schedules([]), ())

    def test_results_follow_input_order(self) -> None:
        policies = [
            BackoffPolicy(base_delay=1.0, max_delay=1.0, max_attempts=2),
            BackoffPolicy(base_delay=2.0, max_delay=2.0, max_attempts=3),
        ]
        results = compute_schedules(policies)
        self.assertEqual(results[0].delays, (1.0, 1.0))
        self.assertEqual(results[1].delays, (2.0, 2.0, 2.0))

    def test_batch_matches_individual_computation(self) -> None:
        policies = [BackoffPolicy(seed=s, max_attempts=4) for s in (3, 1, 2)]
        self.assertEqual(
            compute_schedules(policies),
            tuple(compute_schedule(p) for p in policies),
        )


class PolicyValidationTests(unittest.TestCase):
    def assertRejects(self, exc: type[Exception], **kwargs: object) -> None:
        with self.assertRaises(exc):
            BackoffPolicy(**kwargs)  # type: ignore[arg-type]

    def test_wrong_types_raise_type_error(self) -> None:
        for field in ("base_delay", "max_delay", "multiplier", "total_timeout"):
            for bad in ("1", None, [1.0], True, b"1"):
                if field == "total_timeout" and bad is None:
                    continue
                with self.subTest(field=field, value=repr(bad)):
                    self.assertRejects(TypeError, **{field: bad})

    def test_max_attempts_and_seed_require_int(self) -> None:
        for bad in (1.0, "3", None, True):
            with self.subTest(max_attempts=repr(bad)):
                self.assertRejects(TypeError, max_attempts=bad)
        for bad in (1.5, "0", None, False):
            with self.subTest(seed=repr(bad)):
                self.assertRejects(TypeError, seed=bad)

    def test_non_finite_values_raise_value_error(self) -> None:
        for bad in (math.nan, math.inf, -math.inf):
            with self.subTest(value=repr(bad)):
                self.assertRejects(ValueError, base_delay=bad)
                self.assertRejects(ValueError, max_delay=bad)
                self.assertRejects(ValueError, multiplier=bad)
                self.assertRejects(ValueError, total_timeout=bad)

    def test_integer_too_large_for_float_raises_value_error(self) -> None:
        huge = 10**400
        self.assertRejects(ValueError, base_delay=huge)
        self.assertRejects(ValueError, max_delay=huge)
        self.assertRejects(ValueError, multiplier=huge)
        self.assertRejects(ValueError, total_timeout=huge)

    def test_out_of_range_values_raise_value_error(self) -> None:
        self.assertRejects(ValueError, base_delay=0)
        self.assertRejects(ValueError, base_delay=-1.0)
        self.assertRejects(ValueError, base_delay=2.0, max_delay=1.0)
        self.assertRejects(ValueError, multiplier=0.5)
        self.assertRejects(ValueError, max_attempts=0)
        self.assertRejects(ValueError, max_attempts=-3)
        self.assertRejects(ValueError, total_timeout=0)
        self.assertRejects(ValueError, total_timeout=-1.0)

    def test_none_timeout_means_no_cap(self) -> None:
        self.assertIsNone(BackoffPolicy(total_timeout=None).total_timeout)

    def test_validate_rejects_fields_mutated_after_construction(self) -> None:
        policy = BackoffPolicy()
        object.__setattr__(policy, "max_attempts", 0)
        with self.assertRaises(ValueError):
            compute_schedule(policy)


class ComputeScheduleInputTests(unittest.TestCase):
    def test_non_policy_argument_raises_type_error(self) -> None:
        for bad in (None, {}, [], "policy", 3):
            with self.subTest(value=repr(bad)):
                with self.assertRaises(TypeError):
                    compute_schedule(bad)  # type: ignore[arg-type]


class BatchInputTests(unittest.TestCase):
    def test_non_sequence_container_raises_type_error(self) -> None:
        for bad in (None, BackoffPolicy(), "abc", b"abc", {BackoffPolicy()}):
            with self.subTest(value=repr(bad)):
                with self.assertRaises(TypeError):
                    compute_schedules(bad)  # type: ignore[arg-type]

    def test_malformed_record_raises_with_index(self) -> None:
        records = [BackoffPolicy(), {"base_delay": 1.0}, BackoffPolicy()]
        with self.assertRaises(TypeError) as ctx:
            compute_schedules(records)  # type: ignore[arg-type]
        self.assertIn("policies[1]", str(ctx.exception))

    def test_invalid_record_value_raises_with_index(self) -> None:
        bad = BackoffPolicy()
        object.__setattr__(bad, "multiplier", 0.5)
        with self.assertRaises(ValueError) as ctx:
            compute_schedules([BackoffPolicy(), bad])
        self.assertIn("policies[1]", str(ctx.exception))

    def test_no_schedules_returned_when_any_record_is_malformed(self) -> None:
        with self.assertRaises(TypeError):
            compute_schedules([BackoffPolicy(), None])  # type: ignore[list-item]


if __name__ == "__main__":
    unittest.main()
