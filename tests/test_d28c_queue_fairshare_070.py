import random
import unittest

from repo_ready.d28c_queue_fairshare_070 import (
    Dispatch,
    FairshareError,
    Job,
    TenantPolicy,
    plan_dispatch,
)

BIG = 10**400  # far beyond float range; must never be converted to float


def ids(plan):
    return [d.job_id for d in plan]


class TestDataclassValidation(unittest.TestCase):
    def test_job_valid_record(self):
        job = Job("j1", "acme", 0, 1)
        self.assertEqual((job.job_id, job.tenant, job.submitted_at, job.duration), ("j1", "acme", 0, 1))

    def test_job_empty_job_id_rejected(self):
        with self.assertRaises(FairshareError):
            Job("", "acme", 0, 1)

    def test_job_whitespace_job_id_rejected(self):
        with self.assertRaises(FairshareError):
            Job("   ", "acme", 0, 1)

    def test_job_non_str_job_id_rejected(self):
        with self.assertRaises(TypeError):
            Job(7, "acme", 0, 1)

    def test_job_empty_tenant_rejected(self):
        with self.assertRaises(FairshareError):
            Job("j1", "", 0, 1)

    def test_job_non_str_tenant_rejected(self):
        with self.assertRaises(TypeError):
            Job("j1", ["acme"], 0, 1)

    def test_job_negative_submitted_at_rejected(self):
        with self.assertRaises(FairshareError):
            Job("j1", "acme", -1, 1)

    def test_job_bool_submitted_at_rejected(self):
        with self.assertRaises(TypeError):
            Job("j1", "acme", True, 1)

    def test_job_float_submitted_at_rejected(self):
        with self.assertRaises(TypeError):
            Job("j1", "acme", 1.0, 1)

    def test_job_zero_duration_rejected(self):
        with self.assertRaises(FairshareError):
            Job("j1", "acme", 0, 0)

    def test_job_none_duration_rejected(self):
        with self.assertRaises(TypeError):
            Job("j1", "acme", 0, None)

    def test_job_huge_int_accepted(self):
        job = Job("j1", "acme", BIG, BIG)
        self.assertEqual(job.submitted_at, BIG)

    def test_policy_valid_record(self):
        policy = TenantPolicy("acme", 2, 3)
        self.assertEqual((policy.tenant, policy.weight, policy.max_inflight), ("acme", 2, 3))

    def test_policy_zero_weight_rejected(self):
        with self.assertRaises(FairshareError):
            TenantPolicy("acme", 0, 1)

    def test_policy_negative_weight_rejected(self):
        with self.assertRaises(FairshareError):
            TenantPolicy("acme", -1, 1)

    def test_policy_zero_max_inflight_rejected(self):
        with self.assertRaises(FairshareError):
            TenantPolicy("acme", 1, 0)

    def test_policy_str_weight_rejected(self):
        with self.assertRaises(TypeError):
            TenantPolicy("acme", "1", 1)

    def test_policy_bool_max_inflight_rejected(self):
        with self.assertRaises(TypeError):
            TenantPolicy("acme", 1, True)

    def test_policy_empty_tenant_rejected(self):
        with self.assertRaises(FairshareError):
            TenantPolicy("", 1, 1)

    def test_policy_huge_weight_accepted(self):
        self.assertEqual(TenantPolicy("acme", BIG, BIG).weight, BIG)


class TestPlanEmptyAndBoundary(unittest.TestCase):
    def test_empty_jobs_returns_empty_tuple(self):
        self.assertEqual(plan_dispatch([], [], workers=1, starvation_limit=0), ())

    def test_empty_jobs_with_policies_returns_empty_tuple(self):
        plan = plan_dispatch([], [TenantPolicy("a", 1, 1)], workers=4, starvation_limit=5)
        self.assertEqual(plan, ())

    def test_tuple_inputs_accepted(self):
        plan = plan_dispatch(
            (Job("j1", "a", 0, 1),), (TenantPolicy("a", 1, 1),), workers=1, starvation_limit=0
        )
        self.assertEqual(ids(plan), ["j1"])

    def test_single_job_runs_at_submission_tick(self):
        plan = plan_dispatch(
            [Job("j1", "a", 4, 2)], [TenantPolicy("a", 1, 1)], workers=1, starvation_limit=10
        )
        self.assertEqual(plan, (Dispatch("j1", "a", 0, 4, 6),))

    def test_minimum_boundaries_accepted(self):
        plan = plan_dispatch(
            [Job("j", "a", 0, 1)], [TenantPolicy("a", 1, 1)], workers=1, starvation_limit=0
        )
        self.assertEqual(plan, (Dispatch("j", "a", 0, 0, 1),))

    def test_huge_ticks_do_not_overflow(self):
        plan = plan_dispatch(
            [Job("j", "a", BIG, BIG)],
            [TenantPolicy("a", BIG, BIG)],
            workers=BIG,
            starvation_limit=BIG,
        )
        self.assertEqual(plan, (Dispatch("j", "a", 0, BIG, BIG + BIG),))

    def test_idle_gap_is_skipped(self):
        jobs = [Job("early", "a", 0, 1), Job("late", "a", 10**9, 1)]
        plan = plan_dispatch(jobs, [TenantPolicy("a", 1, 1)], workers=1, starvation_limit=0)
        self.assertEqual([(d.job_id, d.start) for d in plan], [("early", 0), ("late", 10**9)])


class TestFairShare(unittest.TestCase):
    def test_weighted_share_two_to_one(self):
        jobs = [Job("a1", "A", 0, 1), Job("a2", "A", 0, 1), Job("a3", "A", 0, 1), Job("a4", "A", 0, 1),
                Job("b1", "B", 0, 1), Job("b2", "B", 0, 1)]
        policies = [TenantPolicy("A", 2, 10), TenantPolicy("B", 1, 10)]
        plan = plan_dispatch(jobs, policies, workers=1, starvation_limit=1000)
        self.assertEqual(ids(plan), ["a1", "b1", "a2", "a3", "b2", "a4"])

    def test_equal_weights_alternate(self):
        jobs = [Job("a1", "A", 0, 1), Job("a2", "A", 0, 1), Job("b1", "B", 0, 1), Job("b2", "B", 0, 1)]
        policies = [TenantPolicy("A", 1, 10), TenantPolicy("B", 1, 10)]
        plan = plan_dispatch(jobs, policies, workers=1, starvation_limit=1000)
        self.assertEqual(ids(plan), ["a1", "b1", "a2", "b2"])

    def test_tie_on_share_breaks_by_tenant_name(self):
        jobs = [Job("z1", "zeta", 0, 1), Job("a1", "alpha", 0, 1)]
        policies = [TenantPolicy("zeta", 1, 1), TenantPolicy("alpha", 1, 1)]
        plan = plan_dispatch(jobs, policies, workers=1, starvation_limit=100)
        self.assertEqual(ids(plan), ["a1", "z1"])

    def test_within_tenant_fifo_by_submission_then_id(self):
        jobs = [Job("c", "A", 0, 1), Job("b", "A", 0, 1), Job("a", "A", 0, 1)]
        plan = plan_dispatch(jobs, [TenantPolicy("A", 1, 1)], workers=1, starvation_limit=100)
        self.assertEqual(ids(plan), ["a", "b", "c"])

    def test_late_tenant_catches_up_on_cumulative_share(self):
        # B arrives at tick 2 with zero served, so it runs until its count
        # catches up with A's (A has 2 served, B has 1 after b1).
        jobs = [Job("a1", "A", 0, 1), Job("a2", "A", 0, 1), Job("a3", "A", 0, 1),
                Job("b1", "B", 2, 1), Job("b2", "B", 2, 1)]
        policies = [TenantPolicy("A", 1, 10), TenantPolicy("B", 1, 10)]
        plan = plan_dispatch(jobs, policies, workers=1, starvation_limit=1000)
        self.assertEqual(ids(plan), ["a1", "a2", "b1", "b2", "a3"])


class TestStarvationPrevention(unittest.TestCase):
    def _jobs(self):
        # B's jobs wait from tick 0; A's later jobs arrive at tick 2, when b2
        # has waited exactly starvation_limit=2 ticks.
        return [Job("a1", "A", 0, 1), Job("b1", "B", 0, 1), Job("b2", "B", 0, 1),
                Job("a2", "A", 2, 1), Job("a3", "A", 2, 1), Job("a4", "A", 2, 1)]

    def _policies(self):
        return [TenantPolicy("A", 3, 10), TenantPolicy("B", 1, 10)]

    def test_waiting_job_jumps_fair_share_at_limit(self):
        plan = plan_dispatch(self._jobs(), self._policies(), workers=1, starvation_limit=2)
        self.assertEqual(ids(plan), ["a1", "b1", "b2", "a2", "a3", "a4"])
        self.assertEqual(plan[2], Dispatch("b2", "B", 0, 2, 3))

    def test_without_limit_fair_share_applies(self):
        plan = plan_dispatch(self._jobs(), self._policies(), workers=1, starvation_limit=1000)
        self.assertEqual(ids(plan), ["a1", "b1", "a2", "a3", "a4", "b2"])

    def test_zero_limit_is_global_fifo(self):
        jobs = [Job("y", "B", 0, 1), Job("x", "A", 0, 1), Job("z", "A", 1, 1)]
        policies = [TenantPolicy("A", 100, 10), TenantPolicy("B", 1, 10)]
        plan = plan_dispatch(jobs, policies, workers=1, starvation_limit=0)
        self.assertEqual(ids(plan), ["x", "y", "z"])

    def test_starved_oldest_job_goes_first(self):
        jobs = [Job("old", "B", 0, 1), Job("new", "A", 1, 1)]
        policies = [TenantPolicy("A", 1, 10), TenantPolicy("B", 1, 10)]
        plan = plan_dispatch(jobs, policies, workers=1, starvation_limit=0)
        self.assertEqual(ids(plan), ["old", "new"])


class TestInflightCaps(unittest.TestCase):
    def test_cap_limits_concurrent_jobs_of_one_tenant(self):
        jobs = [Job("a1", "A", 0, 3), Job("a2", "A", 0, 3), Job("b1", "B", 0, 3)]
        policies = [TenantPolicy("A", 1, 1), TenantPolicy("B", 1, 1)]
        plan = plan_dispatch(jobs, policies, workers=2, starvation_limit=100)
        self.assertEqual(plan[0], Dispatch("a1", "A", 0, 0, 3))
        self.assertEqual(plan[1], Dispatch("b1", "B", 1, 0, 3))
        self.assertEqual(plan[2], Dispatch("a2", "A", 0, 3, 6))

    def test_cap_never_exceeded_in_any_interval(self):
        rng = random.Random(7)
        jobs = [Job(f"j{i}", rng.choice("AB"), rng.randint(0, 20), rng.randint(1, 6)) for i in range(60)]
        policies = [TenantPolicy("A", 2, 2), TenantPolicy("B", 1, 3)]
        plan = plan_dispatch(jobs, policies, workers=4, starvation_limit=5)
        caps = {"A": 2, "B": 3}
        for d in plan:
            concurrent = [e for e in plan if e.tenant == d.tenant and e.start <= d.start < e.end]
            self.assertLessEqual(len(concurrent), caps[d.tenant])

    def test_workers_never_run_two_jobs_at_once(self):
        jobs = [Job(f"j{i}", "A", 0, 2) for i in range(6)]
        plan = plan_dispatch(jobs, [TenantPolicy("A", 1, 10)], workers=3, starvation_limit=100)
        for d in plan:
            same = [e for e in plan if e.worker == d.worker and e.start <= d.start < e.end]
            self.assertEqual(same, [d])

    def test_cap_of_one_serializes_tenant(self):
        jobs = [Job("a1", "A", 0, 2), Job("a2", "A", 0, 2)]
        plan = plan_dispatch(jobs, [TenantPolicy("A", 1, 1)], workers=5, starvation_limit=100)
        self.assertEqual([(d.start, d.end) for d in plan], [(0, 2), (2, 4)])


class TestDeterminism(unittest.TestCase):
    def test_input_order_does_not_change_plan(self):
        jobs = [Job(f"j{i}", "ABC"[i % 3], i % 4, 1 + i % 3) for i in range(20)]
        policies = [TenantPolicy("A", 1, 2), TenantPolicy("B", 2, 2), TenantPolicy("C", 3, 1)]
        expected = plan_dispatch(jobs, policies, workers=2, starvation_limit=4)
        shuffled = list(jobs)
        random.Random(1).shuffle(shuffled)
        reversed_policies = list(reversed(policies))
        self.assertEqual(plan_dispatch(shuffled, reversed_policies, workers=2, starvation_limit=4), expected)

    def test_repeated_calls_identical(self):
        jobs = [Job("x", "A", 0, 2), Job("y", "B", 0, 2)]
        policies = [TenantPolicy("A", 1, 1), TenantPolicy("B", 1, 1)]
        first = plan_dispatch(jobs, policies, workers=1, starvation_limit=3)
        self.assertEqual(first, plan_dispatch(jobs, policies, workers=1, starvation_limit=3))

    def test_every_job_dispatched_exactly_once(self):
        jobs = [Job(f"j{i}", "AB"[i % 2], i, 1 + i % 4) for i in range(30)]
        policies = [TenantPolicy("A", 1, 2), TenantPolicy("B", 4, 3)]
        plan = plan_dispatch(jobs, policies, workers=3, starvation_limit=6)
        self.assertEqual(sorted(ids(plan)), sorted(j.job_id for j in jobs))
        for d in plan:
            self.assertGreaterEqual(d.start, next(j.submitted_at for j in jobs if j.job_id == d.job_id))
            self.assertEqual(d.end - d.start, next(j.duration for j in jobs if j.job_id == d.job_id))


class TestInvalidArguments(unittest.TestCase):
    def setUp(self):
        self.job = Job("j1", "A", 0, 1)
        self.policy = TenantPolicy("A", 1, 1)

    def call(self, jobs=None, policies=None, workers=1, limit=0):
        return plan_dispatch(
            [self.job] if jobs is None else jobs,
            [self.policy] if policies is None else policies,
            workers=workers,
            starvation_limit=limit,
        )

    def test_jobs_not_a_sequence_rejected(self):
        with self.assertRaises(TypeError):
            self.call(jobs={"j1": self.job})

    def test_jobs_generator_rejected(self):
        with self.assertRaises(TypeError):
            self.call(jobs=(j for j in [self.job]))

    def test_jobs_int_rejected(self):
        with self.assertRaises(TypeError):
            self.call(jobs=5)

    def test_string_jobs_rejected(self):
        with self.assertRaises(TypeError):
            self.call(jobs="j1")

    def test_job_record_dict_rejected(self):
        with self.assertRaises(TypeError):
            self.call(jobs=[{"job_id": "j1", "tenant": "A", "submitted_at": 0, "duration": 1}])

    def test_job_record_list_rejected_without_crash(self):
        with self.assertRaises(TypeError):
            self.call(jobs=[["j1", "A", 0, 1]])

    def test_duplicate_job_id_rejected(self):
        with self.assertRaises(FairshareError):
            self.call(jobs=[self.job, Job("j1", "A", 5, 1)])

    def test_policies_not_a_sequence_rejected(self):
        with self.assertRaises(TypeError):
            self.call(policies={"A": self.policy})

    def test_policy_record_wrong_type_rejected(self):
        with self.assertRaises(TypeError):
            self.call(policies=[("A", 1, 1)])

    def test_policy_record_none_rejected(self):
        with self.assertRaises(TypeError):
            self.call(policies=[None])

    def test_duplicate_policy_rejected(self):
        with self.assertRaises(FairshareError):
            self.call(policies=[self.policy, TenantPolicy("A", 2, 2)])

    def test_missing_policy_rejected(self):
        with self.assertRaises(FairshareError):
            self.call(jobs=[Job("j2", "B", 0, 1)])

    def test_unused_invalid_policy_entry_still_rejected(self):
        with self.assertRaises(TypeError):
            plan_dispatch([], [object()], workers=1, starvation_limit=0)

    def test_unused_duplicate_policy_still_rejected(self):
        with self.assertRaises(FairshareError):
            plan_dispatch([], [TenantPolicy("Z", 1, 1), TenantPolicy("Z", 1, 1)], workers=1, starvation_limit=0)

    def test_unused_job_entry_still_validated(self):
        with self.assertRaises(TypeError):
            plan_dispatch([self.job, None], [self.policy], workers=1, starvation_limit=0)

    def test_workers_zero_rejected(self):
        with self.assertRaises(FairshareError):
            self.call(workers=0)

    def test_workers_bool_rejected(self):
        with self.assertRaises(TypeError):
            self.call(workers=True)

    def test_workers_float_rejected(self):
        with self.assertRaises(TypeError):
            self.call(workers=2.0)

    def test_workers_huge_int_accepted(self):
        self.assertEqual(len(self.call(workers=BIG)), 1)

    def test_starvation_limit_negative_rejected(self):
        with self.assertRaises(FairshareError):
            self.call(limit=-1)

    def test_starvation_limit_none_rejected(self):
        with self.assertRaises(TypeError):
            self.call(limit=None)

    def test_starvation_limit_str_rejected(self):
        with self.assertRaises(TypeError):
            self.call(limit="5")

    def test_huge_starvation_limit_accepted(self):
        self.assertEqual(len(self.call(limit=BIG)), 1)

    def test_invalid_workers_checked_before_empty_return(self):
        with self.assertRaises(FairshareError):
            plan_dispatch([], [], workers=0, starvation_limit=0)

    def test_keyword_only_arguments(self):
        with self.assertRaises(TypeError):
            plan_dispatch([self.job], [self.policy], 1, 0)


if __name__ == "__main__":
    unittest.main()
