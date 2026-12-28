import dataclasses
import unittest

from repo_ready.d28c_queue_fairshare_190 import (
    DEFAULT_STARVATION_LIMIT,
    MAX_INT,
    FairShareError,
    FairShareSchedule,
    Job,
    ScheduledJob,
    TenantPolicy,
    schedule_fair_share,
)


def order(schedule: FairShareSchedule) -> list[str]:
    return [e.job_id for e in schedule.entries]


class TestJobValidation(unittest.TestCase):
    def test_valid_job_defaults_duration_to_one(self) -> None:
        job = Job("j1", "acme")
        self.assertEqual(job.duration, 1)

    def test_job_id_must_be_str(self) -> None:
        with self.assertRaises(FairShareError):
            Job(1, "acme")  # type: ignore[arg-type]

    def test_job_id_must_not_be_empty(self) -> None:
        with self.assertRaises(FairShareError):
            Job("", "acme")

    def test_job_id_must_not_be_blank(self) -> None:
        with self.assertRaises(FairShareError):
            Job("   ", "acme")

    def test_tenant_must_be_str(self) -> None:
        with self.assertRaises(FairShareError):
            Job("j1", ["acme"])  # type: ignore[arg-type]

    def test_tenant_must_not_be_empty(self) -> None:
        with self.assertRaises(FairShareError):
            Job("j1", "")

    def test_duration_must_be_int_not_bool(self) -> None:
        with self.assertRaises(FairShareError):
            Job("j1", "acme", True)  # type: ignore[arg-type]

    def test_duration_must_be_int_not_float(self) -> None:
        with self.assertRaises(FairShareError):
            Job("j1", "acme", 1.0)  # type: ignore[arg-type]

    def test_duration_must_be_positive(self) -> None:
        with self.assertRaises(FairShareError):
            Job("j1", "acme", 0)

    def test_duration_upper_bound_accepted(self) -> None:
        self.assertEqual(Job("j1", "acme", MAX_INT).duration, MAX_INT)

    def test_duration_above_bound_rejected(self) -> None:
        with self.assertRaises(FairShareError):
            Job("j1", "acme", MAX_INT + 1)

    def test_duration_huge_int_rejected_without_overflow(self) -> None:
        with self.assertRaises(FairShareError):
            Job("j1", "acme", 10**400)

    def test_duration_none_rejected(self) -> None:
        with self.assertRaises(FairShareError):
            Job("j1", "acme", None)  # type: ignore[arg-type]

    def test_job_is_frozen(self) -> None:
        job = Job("j1", "acme")
        with self.assertRaises(dataclasses.FrozenInstanceError):
            job.duration = 5  # type: ignore[misc]


class TestPolicyValidation(unittest.TestCase):
    def test_valid_policy(self) -> None:
        policy = TenantPolicy("acme", 2, 3)
        self.assertEqual((policy.weight, policy.max_inflight), (2, 3))

    def test_tenant_must_be_str(self) -> None:
        with self.assertRaises(FairShareError):
            TenantPolicy(None, 1, 1)  # type: ignore[arg-type]

    def test_tenant_must_not_be_empty(self) -> None:
        with self.assertRaises(FairShareError):
            TenantPolicy("", 1, 1)

    def test_weight_must_be_positive(self) -> None:
        with self.assertRaises(FairShareError):
            TenantPolicy("acme", 0, 1)

    def test_weight_must_be_int_not_bool(self) -> None:
        with self.assertRaises(FairShareError):
            TenantPolicy("acme", True, 1)  # type: ignore[arg-type]

    def test_weight_must_be_int_not_str(self) -> None:
        with self.assertRaises(FairShareError):
            TenantPolicy("acme", "2", 1)  # type: ignore[arg-type]

    def test_weight_above_bound_rejected(self) -> None:
        with self.assertRaises(FairShareError):
            TenantPolicy("acme", MAX_INT + 1, 1)

    def test_max_inflight_must_be_positive(self) -> None:
        with self.assertRaises(FairShareError):
            TenantPolicy("acme", 1, 0)

    def test_max_inflight_must_be_int_not_float(self) -> None:
        with self.assertRaises(FairShareError):
            TenantPolicy("acme", 1, 2.0)  # type: ignore[arg-type]

    def test_max_inflight_huge_int_rejected(self) -> None:
        with self.assertRaises(FairShareError):
            TenantPolicy("acme", 1, 10**400)


class TestScheduleHappyPath(unittest.TestCase):
    def test_empty_inputs_yield_empty_schedule(self) -> None:
        result = schedule_fair_share([], [], capacity=1)
        self.assertEqual(result, FairShareSchedule((), 0, 0))

    def test_policies_without_jobs_yield_empty_schedule(self) -> None:
        result = schedule_fair_share([], [TenantPolicy("acme", 1, 1)], capacity=2)
        self.assertEqual(result.entries, ())
        self.assertEqual(result.makespan, 0)

    def test_single_tenant_runs_in_job_id_order(self) -> None:
        jobs = [Job("c", "acme"), Job("a", "acme"), Job("b", "acme")]
        result = schedule_fair_share(jobs, [TenantPolicy("acme", 1, 10)], capacity=1)
        self.assertEqual(order(result), ["a", "b", "c"])

    def test_single_slot_serialises_jobs(self) -> None:
        jobs = [Job("a", "acme", 2), Job("b", "acme", 3)]
        result = schedule_fair_share(jobs, [TenantPolicy("acme", 1, 5)], capacity=1)
        self.assertEqual(
            result.entries,
            (
                ScheduledJob("a", "acme", 0, 2, False),
                ScheduledJob("b", "acme", 2, 5, False),
            ),
        )
        self.assertEqual(result.makespan, 5)
        self.assertEqual(result.starvation_promotions, 0)

    def test_parallel_slots_start_jobs_together(self) -> None:
        jobs = [Job("a", "acme", 4), Job("b", "acme", 4)]
        result = schedule_fair_share(jobs, [TenantPolicy("acme", 1, 5)], capacity=2)
        self.assertEqual([(e.start, e.end) for e in result.entries], [(0, 4), (0, 4)])
        self.assertEqual(result.makespan, 4)

    def test_equal_weights_alternate_tenants(self) -> None:
        jobs = [Job(f"a{i}", "a") for i in range(3)] + [Job(f"b{i}", "b") for i in range(3)]
        policies = [TenantPolicy("a", 1, 10), TenantPolicy("b", 1, 10)]
        result = schedule_fair_share(jobs, policies, capacity=1)
        self.assertEqual(order(result), ["a0", "b0", "a1", "b1", "a2", "b2"])

    def test_weighted_share_favours_heavier_tenant(self) -> None:
        jobs = [Job(f"h{i}", "heavy") for i in range(6)] + [Job(f"l{i}", "light") for i in range(2)]
        policies = [TenantPolicy("heavy", 2, 10), TenantPolicy("light", 1, 10)]
        result = schedule_fair_share(jobs, policies, capacity=1)
        tenants = [e.tenant for e in result.entries]
        # Stride order: heavy gets two dispatches for every light one.
        self.assertEqual(tenants[:6], ["heavy", "light", "heavy", "heavy", "light", "heavy"])
        self.assertEqual(tenants.count("heavy"), 6)

    def test_max_inflight_caps_concurrency(self) -> None:
        jobs = [Job(f"a{i}", "acme", 2) for i in range(4)]
        result = schedule_fair_share(jobs, [TenantPolicy("acme", 1, 1)], capacity=4)
        self.assertEqual([e.start for e in result.entries], [0, 2, 4, 6])
        self.assertEqual(result.makespan, 8)

    def test_cap_leaves_slots_for_other_tenants(self) -> None:
        jobs = [Job("a0", "a", 10), Job("a1", "a", 10), Job("b0", "b", 1)]
        policies = [TenantPolicy("a", 1, 1), TenantPolicy("b", 1, 5)]
        result = schedule_fair_share(jobs, policies, capacity=2)
        starts = {e.job_id: e.start for e in result.entries}
        self.assertEqual(starts, {"a0": 0, "b0": 0, "a1": 10})

    def test_starvation_prevention_promotes_long_waiting_tenant(self) -> None:
        # "aaa" (weight 1) is served first and its virtual time jumps to 1.0,
        # while "zzz" (weight 1000) keeps winning on virtual time.  Without
        # starvation prevention "aaa" would wait about 1000 ticks; with a limit
        # of 3 it is promoted as soon as it has waited 3 ticks.
        jobs = [Job("a0", "aaa", 1), Job("a1", "aaa", 1)] + [
            Job(f"z{i}", "zzz", 1) for i in range(5)
        ]
        policies = [TenantPolicy("aaa", 1, 10), TenantPolicy("zzz", 1000, 10)]
        result = schedule_fair_share(jobs, policies, capacity=1, starvation_limit=3)
        second = [e for e in result.entries if e.job_id == "a1"][0]
        self.assertTrue(second.starved)
        self.assertEqual(second.start, 3)
        self.assertEqual(result.starvation_promotions, 1)

    def test_starvation_limit_above_wait_gives_no_promotion(self) -> None:
        jobs = [Job("a0", "aaa", 1), Job("a1", "aaa", 1)] + [
            Job(f"z{i}", "zzz", 1) for i in range(5)
        ]
        policies = [TenantPolicy("aaa", 1, 10), TenantPolicy("zzz", 1000, 10)]
        result = schedule_fair_share(jobs, policies, capacity=1, starvation_limit=50)
        self.assertEqual(result.starvation_promotions, 0)
        self.assertEqual(order(result)[:2], ["a0", "z0"])

    def test_without_starvation_pressure_no_promotions(self) -> None:
        jobs = [Job(f"a{i}", "a") for i in range(3)] + [Job(f"b{i}", "b") for i in range(3)]
        policies = [TenantPolicy("a", 1, 10), TenantPolicy("b", 1, 10)]
        result = schedule_fair_share(jobs, policies, capacity=1, starvation_limit=10)
        self.assertEqual(result.starvation_promotions, 0)
        self.assertFalse(any(e.starved for e in result.entries))

    def test_default_starvation_limit_is_used(self) -> None:
        self.assertEqual(DEFAULT_STARVATION_LIMIT, 100)
        jobs = [Job("a", "a")]
        result = schedule_fair_share(jobs, [TenantPolicy("a", 1, 1)], capacity=1)
        self.assertEqual(result.starvation_promotions, 0)

    def test_policy_for_unused_tenant_is_ignored(self) -> None:
        jobs = [Job("a", "a")]
        policies = [TenantPolicy("a", 1, 1), TenantPolicy("zzz", 1, 1)]
        result = schedule_fair_share(jobs, policies, capacity=1)
        self.assertEqual(order(result), ["a"])

    def test_large_capacity_is_accepted(self) -> None:
        jobs = [Job("a", "a", 3)]
        result = schedule_fair_share(jobs, [TenantPolicy("a", 1, 1)], capacity=MAX_INT)
        self.assertEqual(result.makespan, 3)

    def test_result_is_immutable(self) -> None:
        result = schedule_fair_share([Job("a", "a")], [TenantPolicy("a", 1, 1)], capacity=1)
        with self.assertRaises(dataclasses.FrozenInstanceError):
            result.makespan = 9  # type: ignore[misc]


class TestDeterminism(unittest.TestCase):
    def test_output_independent_of_input_order(self) -> None:
        jobs = [Job(f"{t}{i}", t, 1 + i % 3) for t in ("x", "y", "z") for i in range(4)]
        policies = [TenantPolicy("x", 1, 2), TenantPolicy("y", 3, 1), TenantPolicy("z", 2, 2)]
        forward = schedule_fair_share(jobs, policies, capacity=2, starvation_limit=4)
        backward = schedule_fair_share(
            list(reversed(jobs)), list(reversed(policies)), capacity=2, starvation_limit=4
        )
        self.assertEqual(forward, backward)

    def test_repeated_runs_are_identical(self) -> None:
        jobs = [Job(f"j{i}", "t" + str(i % 2), 2) for i in range(7)]
        policies = [TenantPolicy("t0", 1, 2), TenantPolicy("t1", 2, 2)]
        first = schedule_fair_share(jobs, policies, capacity=3)
        second = schedule_fair_share(jobs, policies, capacity=3)
        self.assertEqual(first, second)

    def test_tie_between_tenants_broken_by_name(self) -> None:
        jobs = [Job("1", "beta"), Job("2", "alpha")]
        policies = [TenantPolicy("beta", 1, 1), TenantPolicy("alpha", 1, 1)]
        result = schedule_fair_share(jobs, policies, capacity=1)
        self.assertEqual(order(result), ["2", "1"])


class TestArgumentValidation(unittest.TestCase):
    def setUp(self) -> None:
        self.job = Job("a", "acme")
        self.policy = TenantPolicy("acme", 1, 1)

    def test_jobs_must_be_sequence(self) -> None:
        with self.assertRaises(FairShareError):
            schedule_fair_share(None, [self.policy], capacity=1)  # type: ignore[arg-type]

    def test_jobs_string_rejected(self) -> None:
        with self.assertRaises(FairShareError):
            schedule_fair_share("abc", [self.policy], capacity=1)  # type: ignore[arg-type]

    def test_policies_must_be_sequence(self) -> None:
        with self.assertRaises(FairShareError):
            schedule_fair_share([self.job], None, capacity=1)  # type: ignore[arg-type]

    def test_policies_bytes_rejected(self) -> None:
        with self.assertRaises(FairShareError):
            schedule_fair_share([], b"xy", capacity=1)  # type: ignore[arg-type]

    def test_job_record_must_be_job(self) -> None:
        with self.assertRaises(FairShareError):
            schedule_fair_share([["a", "acme"]], [self.policy], capacity=1)  # type: ignore[list-item]

    def test_job_record_dict_rejected(self) -> None:
        with self.assertRaises(FairShareError):
            schedule_fair_share([{"job_id": "a"}], [self.policy], capacity=1)  # type: ignore[list-item]

    def test_policy_record_must_be_policy(self) -> None:
        with self.assertRaises(FairShareError):
            schedule_fair_share([self.job], [("acme", 1, 1)], capacity=1)  # type: ignore[list-item]

    def test_policy_record_list_holding_list_rejected(self) -> None:
        with self.assertRaises(FairShareError):
            schedule_fair_share([], [[["x"]]], capacity=1)  # type: ignore[list-item]

    def test_duplicate_job_id_rejected(self) -> None:
        with self.assertRaises(FairShareError):
            schedule_fair_share([Job("a", "acme"), Job("a", "acme")], [self.policy], capacity=1)

    def test_duplicate_job_id_across_tenants_rejected(self) -> None:
        policies = [TenantPolicy("acme", 1, 1), TenantPolicy("other", 1, 1)]
        jobs = [Job("a", "acme"), Job("a", "other")]
        with self.assertRaises(FairShareError):
            schedule_fair_share(jobs, policies, capacity=1)

    def test_duplicate_tenant_policy_rejected(self) -> None:
        with self.assertRaises(FairShareError):
            schedule_fair_share([], [self.policy, TenantPolicy("acme", 2, 2)], capacity=1)

    def test_job_without_policy_rejected(self) -> None:
        with self.assertRaises(FairShareError):
            schedule_fair_share([self.job], [], capacity=1)

    def test_job_with_other_tenant_policy_rejected(self) -> None:
        with self.assertRaises(FairShareError):
            schedule_fair_share([Job("a", "ghost")], [self.policy], capacity=1)

    def test_capacity_zero_rejected(self) -> None:
        with self.assertRaises(FairShareError):
            schedule_fair_share([], [], capacity=0)

    def test_capacity_negative_rejected(self) -> None:
        with self.assertRaises(FairShareError):
            schedule_fair_share([], [], capacity=-1)

    def test_capacity_bool_rejected(self) -> None:
        with self.assertRaises(FairShareError):
            schedule_fair_share([], [], capacity=True)  # type: ignore[arg-type]

    def test_capacity_float_rejected(self) -> None:
        with self.assertRaises(FairShareError):
            schedule_fair_share([], [], capacity=2.0)  # type: ignore[arg-type]

    def test_capacity_none_rejected(self) -> None:
        with self.assertRaises(FairShareError):
            schedule_fair_share([], [], capacity=None)  # type: ignore[arg-type]

    def test_capacity_huge_int_rejected(self) -> None:
        with self.assertRaises(FairShareError):
            schedule_fair_share([], [], capacity=10**400)

    def test_starvation_limit_zero_rejected(self) -> None:
        with self.assertRaises(FairShareError):
            schedule_fair_share([], [], capacity=1, starvation_limit=0)

    def test_starvation_limit_str_rejected(self) -> None:
        with self.assertRaises(FairShareError):
            schedule_fair_share([], [], capacity=1, starvation_limit="5")  # type: ignore[arg-type]

    def test_starvation_limit_float_rejected(self) -> None:
        with self.assertRaises(FairShareError):
            schedule_fair_share([], [], capacity=1, starvation_limit=5.0)  # type: ignore[arg-type]

    def test_error_message_does_not_echo_value(self) -> None:
        secret = "tenant-" + "secret" * 2
        with self.assertRaises(FairShareError) as ctx:
            schedule_fair_share([Job("a", secret)], [], capacity=1)
        self.assertNotIn(secret, str(ctx.exception))

    def test_fair_share_error_is_value_error(self) -> None:
        self.assertTrue(issubclass(FairShareError, ValueError))


if __name__ == "__main__":
    unittest.main()
