import dataclasses
import unittest

from repo_ready.d28c_queue_fairshare_050 import (
    Assignment,
    FairShareError,
    FairSharePlan,
    JobSpec,
    TenantSpec,
    plan_fairshare,
)


def jobs_for(tenant: str, count: int, start: int = 0) -> list[JobSpec]:
    return [JobSpec(f"{tenant}-{i}", tenant, start + i) for i in range(count)]


def order(plan: FairSharePlan) -> list[str]:
    return [a.tenant for a in plan.assignments]


class TestTenantSpec(unittest.TestCase):
    def test_available_is_cap_minus_inflight(self) -> None:
        self.assertEqual(TenantSpec("a", 1, 5, 2).available, 3)

    def test_available_clamps_at_zero_when_over_cap(self) -> None:
        self.assertEqual(TenantSpec("a", 1, 2, 5).available, 0)

    def test_default_inflight_is_zero(self) -> None:
        self.assertEqual(TenantSpec("a", 1, 4).inflight, 0)

    def test_boundary_values_accepted(self) -> None:
        spec = TenantSpec("a", 1, 0, 0)
        self.assertEqual(spec.available, 0)

    def test_empty_name_rejected(self) -> None:
        with self.assertRaises(FairShareError):
            TenantSpec("", 1, 1)

    def test_whitespace_name_rejected(self) -> None:
        with self.assertRaises(FairShareError):
            TenantSpec("   ", 1, 1)

    def test_non_str_name_rejected(self) -> None:
        with self.assertRaises(TypeError):
            TenantSpec(["a"], 1, 1)  # type: ignore[arg-type]

    def test_zero_weight_rejected(self) -> None:
        with self.assertRaises(FairShareError):
            TenantSpec("a", 0, 1)

    def test_float_weight_rejected(self) -> None:
        with self.assertRaises(TypeError):
            TenantSpec("a", 1.5, 1)  # type: ignore[arg-type]

    def test_bool_weight_rejected(self) -> None:
        with self.assertRaises(TypeError):
            TenantSpec("a", True, 1)  # type: ignore[arg-type]

    def test_negative_max_inflight_rejected(self) -> None:
        with self.assertRaises(FairShareError):
            TenantSpec("a", 1, -1)

    def test_string_max_inflight_rejected(self) -> None:
        with self.assertRaises(TypeError):
            TenantSpec("a", 1, "3")  # type: ignore[arg-type]

    def test_negative_inflight_rejected(self) -> None:
        with self.assertRaises(FairShareError):
            TenantSpec("a", 1, 1, -1)

    def test_huge_int_weight_accepted_without_overflow(self) -> None:
        spec = TenantSpec("a", 10**400, 1)
        self.assertEqual(spec.weight, 10**400)

    def test_frozen(self) -> None:
        spec = TenantSpec("a", 1, 1)
        with self.assertRaises(dataclasses.FrozenInstanceError):
            spec.weight = 2  # type: ignore[misc]


class TestJobSpec(unittest.TestCase):
    def test_valid_job(self) -> None:
        job = JobSpec("j1", "a", 0)
        self.assertEqual((job.job_id, job.tenant, job.enqueued_at), ("j1", "a", 0))

    def test_empty_job_id_rejected(self) -> None:
        with self.assertRaises(FairShareError):
            JobSpec("", "a", 0)

    def test_non_str_job_id_rejected(self) -> None:
        with self.assertRaises(TypeError):
            JobSpec(1, "a", 0)  # type: ignore[arg-type]

    def test_non_str_tenant_rejected(self) -> None:
        with self.assertRaises(TypeError):
            JobSpec("j", None, 0)  # type: ignore[arg-type]

    def test_negative_enqueued_at_rejected(self) -> None:
        with self.assertRaises(FairShareError):
            JobSpec("j", "a", -1)

    def test_none_enqueued_at_rejected(self) -> None:
        with self.assertRaises(TypeError):
            JobSpec("j", "a", None)  # type: ignore[arg-type]

    def test_float_enqueued_at_rejected(self) -> None:
        with self.assertRaises(TypeError):
            JobSpec("j", "a", 1.0)  # type: ignore[arg-type]


class TestEmptyAndBoundaryPlans(unittest.TestCase):
    def test_no_tenants_no_jobs(self) -> None:
        plan = plan_fairshare([], [], 5)
        self.assertEqual(plan, FairSharePlan((), (), ()))

    def test_no_jobs_lists_tenants_with_zero(self) -> None:
        plan = plan_fairshare([TenantSpec("b", 1, 2), TenantSpec("a", 1, 2)], [], 3)
        self.assertEqual(plan.assignments, ())
        self.assertEqual(plan.dispatched_per_tenant, (("a", 0), ("b", 0)))

    def test_zero_slots_schedules_nothing(self) -> None:
        plan = plan_fairshare([TenantSpec("a", 1, 5)], jobs_for("a", 2), 0)
        self.assertEqual(plan.assignments, ())
        self.assertEqual(plan.unscheduled, ("a-0", "a-1"))

    def test_zero_cap_schedules_nothing(self) -> None:
        plan = plan_fairshare([TenantSpec("a", 1, 0)], jobs_for("a", 2), 5)
        self.assertEqual(plan.assignments, ())
        self.assertEqual(plan.unscheduled, ("a-0", "a-1"))

    def test_fully_inflight_tenant_gets_nothing(self) -> None:
        plan = plan_fairshare([TenantSpec("a", 1, 2, 2)], jobs_for("a", 1), 5)
        self.assertEqual(plan.assignments, ())

    def test_slots_larger_than_jobs(self) -> None:
        plan = plan_fairshare([TenantSpec("a", 1, 10)], jobs_for("a", 2), 100)
        self.assertEqual(len(plan.assignments), 2)
        self.assertEqual(plan.unscheduled, ())

    def test_huge_slots_value_accepted(self) -> None:
        plan = plan_fairshare([TenantSpec("a", 1, 10)], jobs_for("a", 1), 10**400)
        self.assertEqual(len(plan.assignments), 1)

    def test_tenant_order_does_not_change_plan(self) -> None:
        tenants = [TenantSpec("a", 2, 9), TenantSpec("b", 1, 9)]
        jobs = jobs_for("a", 4) + jobs_for("b", 4, start=10)
        forward = plan_fairshare(tenants, jobs, 6)
        backward = plan_fairshare(list(reversed(tenants)), list(reversed(jobs)), 6)
        self.assertEqual(forward, backward)


class TestFairShare(unittest.TestCase):
    def test_equal_weights_alternate(self) -> None:
        plan = plan_fairshare(
            [TenantSpec("a", 1, 9), TenantSpec("b", 1, 9)],
            jobs_for("a", 3) + jobs_for("b", 3, start=10),
            6,
        )
        self.assertEqual(order(plan), ["a", "b", "a", "b", "a", "b"])

    def test_weights_two_to_one(self) -> None:
        plan = plan_fairshare(
            [TenantSpec("a", 2, 9), TenantSpec("b", 1, 9)],
            jobs_for("a", 10) + jobs_for("b", 10, start=20),
            6,
        )
        self.assertEqual(plan.dispatched_per_tenant, (("a", 4), ("b", 2)))

    def test_fifo_within_tenant_by_enqueued_at(self) -> None:
        jobs = [JobSpec("late", "a", 5), JobSpec("early", "a", 1), JobSpec("mid", "a", 3)]
        plan = plan_fairshare([TenantSpec("a", 1, 9)], jobs, 3)
        self.assertEqual([a.job_id for a in plan.assignments], ["early", "mid", "late"])

    def test_same_enqueued_at_broken_by_job_id(self) -> None:
        jobs = [JobSpec("b", "a", 0), JobSpec("a", "a", 0)]
        plan = plan_fairshare([TenantSpec("a", 1, 9)], jobs, 2)
        self.assertEqual([a.job_id for a in plan.assignments], ["a", "b"])

    def test_single_tenant_gets_everything_in_order(self) -> None:
        plan = plan_fairshare([TenantSpec("a", 3, 9)], jobs_for("a", 4), 4)
        self.assertEqual(
            plan.assignments,
            tuple(Assignment(i, f"a-{i}", "a") for i in range(4)),
        )

    def test_cap_limits_dispatch_below_slots(self) -> None:
        plan = plan_fairshare(
            [TenantSpec("a", 1, 2), TenantSpec("b", 1, 9)],
            jobs_for("a", 5) + jobs_for("b", 5, start=10),
            6,
        )
        self.assertEqual(plan.dispatched_per_tenant, (("a", 2), ("b", 4)))

    def test_inflight_reduces_available(self) -> None:
        plan = plan_fairshare(
            [TenantSpec("a", 1, 3, 2), TenantSpec("b", 1, 9)],
            jobs_for("a", 5) + jobs_for("b", 5, start=10),
            4,
        )
        self.assertEqual(plan.dispatched_per_tenant, (("a", 1), ("b", 3)))

    def test_positions_are_sequential(self) -> None:
        plan = plan_fairshare([TenantSpec("a", 1, 9), TenantSpec("b", 1, 9)],
                              jobs_for("a", 2) + jobs_for("b", 2, start=5), 4)
        self.assertEqual([a.position for a in plan.assignments], [0, 1, 2, 3])

    def test_unscheduled_sorted_and_complete(self) -> None:
        plan = plan_fairshare([TenantSpec("a", 1, 9)], jobs_for("a", 3), 1)
        self.assertEqual(plan.unscheduled, ("a-1", "a-2"))

    def test_big_weight_takes_leading_slots_until_starvation_limit(self) -> None:
        plan = plan_fairshare(
            [TenantSpec("big", 1000, 99), TenantSpec("small", 1, 99)],
            jobs_for("big", 5) + jobs_for("small", 5, start=10),
            5,
        )
        # small is passed over 3 times (default limit), then served at position 3.
        self.assertEqual(order(plan), ["big", "big", "big", "small", "big"])


class TestStarvationPrevention(unittest.TestCase):
    def test_low_weight_tenant_not_starved_past_limit(self) -> None:
        # Without aging, weight 1000:1 would give "small" nothing in 10 slots.
        plan = plan_fairshare(
            [TenantSpec("big", 1000, 99), TenantSpec("small", 1, 99)],
            jobs_for("big", 20) + jobs_for("small", 2, start=100),
            10,
            starvation_limit=3,
        )
        seq = order(plan)
        self.assertIn("small", seq)
        self.assertLessEqual(seq.index("small"), 3)

    def test_starvation_limit_one_serves_every_other_round(self) -> None:
        plan = plan_fairshare(
            [TenantSpec("big", 1000, 99), TenantSpec("small", 1, 99)],
            jobs_for("big", 10) + jobs_for("small", 10, start=100),
            6,
            starvation_limit=1,
        )
        self.assertEqual(order(plan), ["big", "small", "big", "small", "big", "small"])

    def test_large_limit_defers_to_weights(self) -> None:
        plan = plan_fairshare(
            [TenantSpec("big", 1000, 99), TenantSpec("small", 1, 99)],
            jobs_for("big", 20) + jobs_for("small", 2, start=100),
            10,
            starvation_limit=100,
        )
        self.assertNotIn("small", order(plan))

    def test_starvation_counts_only_rounds_with_eligible_work(self) -> None:
        # "small" has no work until later; it must not accrue skips while empty.
        plan = plan_fairshare(
            [TenantSpec("big", 1000, 99), TenantSpec("small", 1, 99)],
            jobs_for("big", 20),
            5,
            starvation_limit=2,
        )
        self.assertEqual(order(plan), ["big"] * 5)

    def test_capped_tenant_is_not_counted_as_starving(self) -> None:
        plan = plan_fairshare(
            [TenantSpec("big", 1000, 99), TenantSpec("small", 1, 0)],
            jobs_for("big", 5) + jobs_for("small", 2, start=100),
            5,
            starvation_limit=1,
        )
        self.assertEqual(order(plan), ["big"] * 5)


class TestValidation(unittest.TestCase):
    def test_tenants_must_be_list_or_tuple(self) -> None:
        with self.assertRaises(TypeError):
            plan_fairshare("ab", [], 1)  # type: ignore[arg-type]

    def test_jobs_must_be_list_or_tuple(self) -> None:
        with self.assertRaises(TypeError):
            plan_fairshare([], None, 1)  # type: ignore[arg-type]

    def test_slots_none_rejected(self) -> None:
        with self.assertRaises(TypeError):
            plan_fairshare([], [], None)  # type: ignore[arg-type]

    def test_slots_bool_rejected(self) -> None:
        with self.assertRaises(TypeError):
            plan_fairshare([], [], True)  # type: ignore[arg-type]

    def test_slots_negative_rejected(self) -> None:
        with self.assertRaises(FairShareError):
            plan_fairshare([], [], -1)

    def test_slots_float_rejected(self) -> None:
        with self.assertRaises(TypeError):
            plan_fairshare([], [], 2.0)  # type: ignore[arg-type]

    def test_starvation_limit_zero_rejected(self) -> None:
        with self.assertRaises(FairShareError):
            plan_fairshare([], [], 1, starvation_limit=0)

    def test_starvation_limit_str_rejected(self) -> None:
        with self.assertRaises(TypeError):
            plan_fairshare([], [], 1, starvation_limit="2")  # type: ignore[arg-type]

    def test_tenant_entry_wrong_type_rejected(self) -> None:
        with self.assertRaises(TypeError):
            plan_fairshare([("a", 1, 1)], [], 1)  # type: ignore[list-item]

    def test_job_entry_wrong_type_rejected(self) -> None:
        with self.assertRaises(TypeError):
            plan_fairshare([TenantSpec("a", 1, 1)], [("a-0", "a", 0)], 1)  # type: ignore[list-item]

    def test_unhashable_entry_rejected_before_hashing(self) -> None:
        with self.assertRaises(TypeError):
            plan_fairshare([["a"]], [], 1)  # type: ignore[list-item]

    def test_duplicate_tenant_rejected(self) -> None:
        with self.assertRaises(FairShareError):
            plan_fairshare([TenantSpec("a", 1, 1), TenantSpec("a", 2, 2)], [], 1)

    def test_duplicate_job_id_rejected(self) -> None:
        with self.assertRaises(FairShareError):
            plan_fairshare(
                [TenantSpec("a", 1, 1)],
                [JobSpec("j", "a", 0), JobSpec("j", "a", 1)],
                1,
            )

    def test_unknown_tenant_rejected_even_with_zero_slots(self) -> None:
        with self.assertRaises(FairShareError):
            plan_fairshare([TenantSpec("a", 1, 1)], [JobSpec("j", "ghost", 0)], 0)

    def test_job_with_unknown_tenant_rejected_when_cap_zero(self) -> None:
        with self.assertRaises(FairShareError):
            plan_fairshare([TenantSpec("a", 1, 0)], [JobSpec("j", "b", 0)], 1)


class TestDeterminism(unittest.TestCase):
    def test_repeated_calls_equal(self) -> None:
        tenants = [TenantSpec("x", 3, 5), TenantSpec("y", 2, 5), TenantSpec("z", 1, 5)]
        jobs = jobs_for("x", 4) + jobs_for("y", 4, 10) + jobs_for("z", 4, 20)
        self.assertEqual(plan_fairshare(tenants, jobs, 9), plan_fairshare(tenants, jobs, 9))

    def test_unscheduled_sorted(self) -> None:
        plan = plan_fairshare([TenantSpec("b", 1, 0), TenantSpec("a", 1, 0)],
                              [JobSpec("z", "b", 0), JobSpec("m", "a", 0)], 3)
        self.assertEqual(plan.unscheduled, ("m", "z"))


if __name__ == "__main__":
    unittest.main()
