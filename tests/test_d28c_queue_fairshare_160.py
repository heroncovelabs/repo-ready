import dataclasses
import unittest

from repo_ready.d28c_queue_fairshare_160 import (
    DEFAULT_STARVATION_LIMIT,
    Assignment,
    Job,
    TenantPolicy,
    schedule_fair_share,
)


def ids(assignments: tuple[Assignment, ...]) -> list[str]:
    return [a.job_id for a in assignments]


def jobs_for(tenant: str, count: int, duration: int = 1) -> list[Job]:
    return [Job(f"{tenant}{i}", tenant, duration) for i in range(count)]


class TestJobValidation(unittest.TestCase):
    def test_valid_job(self) -> None:
        job = Job("j1", "acme", 3)
        self.assertEqual((job.job_id, job.tenant, job.duration), ("j1", "acme", 3))

    def test_rejects_non_string_job_id(self) -> None:
        with self.assertRaises(TypeError):
            Job(7, "acme", 1)  # type: ignore[arg-type]

    def test_rejects_non_string_tenant(self) -> None:
        with self.assertRaises(TypeError):
            Job("j1", ["acme"], 1)  # type: ignore[arg-type]

    def test_rejects_blank_job_id(self) -> None:
        with self.assertRaises(ValueError):
            Job("   ", "acme", 1)

    def test_rejects_blank_tenant(self) -> None:
        with self.assertRaises(ValueError):
            Job("j1", "", 1)

    def test_rejects_zero_duration(self) -> None:
        with self.assertRaises(ValueError):
            Job("j1", "acme", 0)

    def test_rejects_negative_duration(self) -> None:
        with self.assertRaises(ValueError):
            Job("j1", "acme", -4)

    def test_rejects_float_duration(self) -> None:
        with self.assertRaises(TypeError):
            Job("j1", "acme", 2.0)  # type: ignore[arg-type]

    def test_rejects_bool_duration(self) -> None:
        with self.assertRaises(TypeError):
            Job("j1", "acme", True)  # type: ignore[arg-type]

    def test_job_is_frozen(self) -> None:
        job = Job("j1", "acme", 1)
        with self.assertRaises(dataclasses.FrozenInstanceError):
            job.duration = 2  # type: ignore[misc]


class TestTenantPolicyValidation(unittest.TestCase):
    def test_defaults(self) -> None:
        policy = TenantPolicy("acme")
        self.assertEqual((policy.weight, policy.max_inflight), (1, 1))

    def test_rejects_zero_weight(self) -> None:
        with self.assertRaises(ValueError):
            TenantPolicy("acme", weight=0)

    def test_rejects_negative_max_inflight(self) -> None:
        with self.assertRaises(ValueError):
            TenantPolicy("acme", max_inflight=-1)

    def test_rejects_float_weight(self) -> None:
        with self.assertRaises(TypeError):
            TenantPolicy("acme", weight=1.5)  # type: ignore[arg-type]

    def test_rejects_none_max_inflight(self) -> None:
        with self.assertRaises(TypeError):
            TenantPolicy("acme", max_inflight=None)  # type: ignore[arg-type]

    def test_rejects_blank_tenant(self) -> None:
        with self.assertRaises(ValueError):
            TenantPolicy(" ")


class TestScheduleEmptyAndBoundary(unittest.TestCase):
    def test_no_jobs_returns_empty_tuple(self) -> None:
        self.assertEqual(schedule_fair_share([], [], capacity=1), ())

    def test_no_jobs_with_policies_returns_empty_tuple(self) -> None:
        self.assertEqual(schedule_fair_share((), [TenantPolicy("a")], capacity=2), ())

    def test_single_job(self) -> None:
        result = schedule_fair_share([Job("j", "a", 5)], [TenantPolicy("a")], capacity=1)
        self.assertEqual(result, (Assignment("j", "a", 0, 5),))

    def test_capacity_one_runs_strictly_in_sequence(self) -> None:
        result = schedule_fair_share(
            [Job("x", "a", 2), Job("y", "a", 3)],
            [TenantPolicy("a", max_inflight=5)],
            capacity=1,
        )
        self.assertEqual(result, (Assignment("x", "a", 0, 2), Assignment("y", "a", 2, 5)))

    def test_capacity_limits_concurrency(self) -> None:
        result = schedule_fair_share(
            jobs_for("a", 3, duration=4),
            [TenantPolicy("a", max_inflight=10)],
            capacity=2,
        )
        self.assertEqual([a.start for a in result], [0, 0, 4])

    def test_capacity_larger_than_jobs(self) -> None:
        result = schedule_fair_share(
            jobs_for("a", 2, duration=3),
            [TenantPolicy("a", max_inflight=10)],
            capacity=50,
        )
        self.assertEqual([(a.start, a.finish) for a in result], [(0, 3), (0, 3)])

    def test_huge_duration_is_exact(self) -> None:
        big = 10**30
        result = schedule_fair_share(
            [Job("x", "a", big), Job("y", "a", 1)],
            [TenantPolicy("a", max_inflight=1)],
            capacity=1,
        )
        self.assertEqual(result[1], Assignment("y", "a", big, big + 1))

    def test_huge_weight_is_exact(self) -> None:
        big = 10**30
        result = schedule_fair_share(
            jobs_for("a", 2) + jobs_for("b", 2),
            [TenantPolicy("a", weight=big, max_inflight=9), TenantPolicy("b", max_inflight=9)],
            capacity=1,
        )
        self.assertEqual(ids(result)[:2], ["a0", "b0"])

    def test_default_starvation_limit_is_positive(self) -> None:
        self.assertGreaterEqual(DEFAULT_STARVATION_LIMIT, 1)


class TestWeightedFairShare(unittest.TestCase):
    def test_equal_weights_alternate(self) -> None:
        policies = [TenantPolicy("a", max_inflight=9), TenantPolicy("b", max_inflight=9)]
        result = schedule_fair_share(jobs_for("a", 3) + jobs_for("b", 3), policies, capacity=1)
        self.assertEqual(ids(result), ["a0", "b0", "a1", "b1", "a2", "b2"])

    def test_weight_three_to_one_ratio(self) -> None:
        policies = [TenantPolicy("a", weight=3, max_inflight=9), TenantPolicy("b", max_inflight=9)]
        result = schedule_fair_share(jobs_for("a", 6) + jobs_for("b", 6), policies, capacity=1)
        first_eight = ids(result)[:8]
        self.assertEqual(sum(1 for j in first_eight if j.startswith("a")), 6)

    def test_longer_jobs_consume_more_share(self) -> None:
        policies = [TenantPolicy("a", max_inflight=9), TenantPolicy("b", max_inflight=9)]
        jobs = [Job("a0", "a", 4), Job("a1", "a", 4), Job("b0", "b", 1), Job("b1", "b", 1), Job("b2", "b", 1)]
        result = schedule_fair_share(jobs, policies, capacity=1)
        self.assertEqual(ids(result)[:4], ["a0", "b0", "b1", "b2"])

    def test_within_tenant_order_is_fifo(self) -> None:
        result = schedule_fair_share(
            [Job("z", "a", 1), Job("m", "a", 1), Job("q", "a", 1)],
            [TenantPolicy("a", max_inflight=9)],
            capacity=1,
        )
        self.assertEqual(ids(result), ["z", "m", "q"])

    def test_equal_virtual_time_breaks_ties_by_tenant_name(self) -> None:
        policies = [TenantPolicy("beta", max_inflight=9), TenantPolicy("alpha", max_inflight=9)]
        jobs = [Job("b0", "beta", 1), Job("a0", "alpha", 1)]
        result = schedule_fair_share(jobs, policies, capacity=1)
        self.assertEqual(ids(result), ["a0", "b0"])

    def test_policy_order_does_not_change_result(self) -> None:
        jobs = jobs_for("a", 4) + jobs_for("b", 4)
        first = schedule_fair_share(
            jobs, [TenantPolicy("a", max_inflight=9), TenantPolicy("b", max_inflight=9)], capacity=2
        )
        second = schedule_fair_share(
            jobs, [TenantPolicy("b", max_inflight=9), TenantPolicy("a", max_inflight=9)], capacity=2
        )
        self.assertEqual(first, second)

    def test_job_order_within_tenant_is_input_order(self) -> None:
        result = schedule_fair_share(
            [Job("first", "a", 1), Job("second", "a", 2)],
            [TenantPolicy("a", max_inflight=9)],
            capacity=1,
        )
        self.assertEqual(ids(result), ["first", "second"])


class TestInflightCaps(unittest.TestCase):
    def test_cap_limits_tenant_concurrency(self) -> None:
        result = schedule_fair_share(
            jobs_for("a", 3, duration=5),
            [TenantPolicy("a", max_inflight=1)],
            capacity=4,
        )
        self.assertEqual([a.start for a in result], [0, 5, 10])

    def test_cap_two_allows_two_concurrent(self) -> None:
        result = schedule_fair_share(
            jobs_for("a", 3, duration=5),
            [TenantPolicy("a", max_inflight=2)],
            capacity=4,
        )
        self.assertEqual([a.start for a in result], [0, 0, 5])

    def test_capped_tenant_yields_slots_to_others(self) -> None:
        policies = [TenantPolicy("a", max_inflight=1), TenantPolicy("b", max_inflight=4)]
        result = schedule_fair_share(
            jobs_for("a", 2, duration=10) + jobs_for("b", 2, duration=10),
            policies,
            capacity=2,
        )
        starts = {a.job_id: a.start for a in result}
        self.assertEqual(starts["a0"], 0)
        self.assertEqual(starts["b0"], 0)
        self.assertEqual(starts["a1"], 10)

    def test_never_exceeds_cap_or_capacity(self) -> None:
        policies = [TenantPolicy("a", max_inflight=2), TenantPolicy("b", max_inflight=1)]
        jobs = [Job(f"a{i}", "a", 1 + i % 3) for i in range(7)] + [Job(f"b{i}", "b", 2) for i in range(5)]
        result = schedule_fair_share(jobs, policies, capacity=3)
        caps = {"a": 2, "b": 1}
        for moment in sorted({a.start for a in result}):
            live = [a for a in result if a.start <= moment < a.finish]
            self.assertLessEqual(len(live), 3)
            for tenant, cap in caps.items():
                self.assertLessEqual(sum(1 for a in live if a.tenant == tenant), cap)

    def test_every_job_scheduled_exactly_once(self) -> None:
        policies = [TenantPolicy("a", weight=2, max_inflight=2), TenantPolicy("b", max_inflight=1)]
        jobs = jobs_for("a", 5, 2) + jobs_for("b", 4, 3)
        result = schedule_fair_share(jobs, policies, capacity=2)
        self.assertEqual(sorted(ids(result)), sorted(j.job_id for j in jobs))


class TestStarvationPrevention(unittest.TestCase):
    def test_low_weight_tenant_forced_after_limit(self) -> None:
        policies = [TenantPolicy("a", weight=100, max_inflight=9), TenantPolicy("b", max_inflight=9)]
        jobs = jobs_for("a", 6) + jobs_for("b", 6)
        result = schedule_fair_share(jobs, policies, capacity=1, starvation_limit=2)
        order = ids(result)
        self.assertEqual(order[:4], ["a0", "b0", "a1", "a2"])
        self.assertEqual(order.index("b1"), 4)

    def test_larger_limit_delays_forced_turn(self) -> None:
        policies = [TenantPolicy("a", weight=100, max_inflight=9), TenantPolicy("b", max_inflight=9)]
        jobs = jobs_for("a", 6) + jobs_for("b", 6)
        result = schedule_fair_share(jobs, policies, capacity=1, starvation_limit=100)
        self.assertEqual(ids(result)[:7], ["a0", "b0", "a1", "a2", "a3", "a4", "a5"])

    def test_no_tenant_passed_over_more_than_limit(self) -> None:
        limit = 3
        policies = [TenantPolicy("a", weight=50, max_inflight=9), TenantPolicy("b", max_inflight=9),
                    TenantPolicy("c", max_inflight=9)]
        jobs = jobs_for("a", 20) + jobs_for("b", 5) + jobs_for("c", 5)
        result = schedule_fair_share(jobs, policies, capacity=1, starvation_limit=limit)
        streak = {"a": 0, "b": 0, "c": 0}
        remaining = {"a": 20, "b": 5, "c": 5}
        for item in result:
            for tenant in streak:
                if tenant != item.tenant and remaining[tenant] > 0:
                    streak[tenant] += 1
                    self.assertLessEqual(streak[tenant], limit)
            streak[item.tenant] = 0
            remaining[item.tenant] -= 1

    def test_limit_one_is_accepted(self) -> None:
        result = schedule_fair_share(
            jobs_for("a", 2) + jobs_for("b", 2),
            [TenantPolicy("a", max_inflight=9), TenantPolicy("b", max_inflight=9)],
            capacity=1,
            starvation_limit=1,
        )
        self.assertEqual(len(result), 4)


class TestDeterminism(unittest.TestCase):
    def test_repeated_runs_identical(self) -> None:
        policies = [TenantPolicy("a", weight=2, max_inflight=2), TenantPolicy("b", max_inflight=3)]
        jobs = jobs_for("a", 5, 2) + jobs_for("b", 5, 3)
        self.assertEqual(
            schedule_fair_share(jobs, policies, capacity=3),
            schedule_fair_share(jobs, policies, capacity=3),
        )

    def test_output_is_in_nondecreasing_start_order(self) -> None:
        policies = [TenantPolicy("a", weight=2, max_inflight=2), TenantPolicy("b", max_inflight=2)]
        result = schedule_fair_share(jobs_for("a", 4, 2) + jobs_for("b", 4, 3), policies, capacity=2)
        starts = [a.start for a in result]
        self.assertEqual(starts, sorted(starts))

    def test_input_sequences_not_mutated(self) -> None:
        jobs = jobs_for("a", 2)
        policies = [TenantPolicy("a")]
        schedule_fair_share(jobs, policies, capacity=1)
        self.assertEqual([j.job_id for j in jobs], ["a0", "a1"])
        self.assertEqual(len(policies), 1)

    def test_accepts_tuples(self) -> None:
        result = schedule_fair_share(tuple(jobs_for("a", 2)), (TenantPolicy("a"),), capacity=1)
        self.assertEqual(len(result), 2)


class TestInvalidInputs(unittest.TestCase):
    def setUp(self) -> None:
        self.policies = [TenantPolicy("a")]

    def test_jobs_must_be_sequence(self) -> None:
        with self.assertRaises(TypeError):
            schedule_fair_share(None, self.policies, capacity=1)  # type: ignore[arg-type]

    def test_jobs_rejects_string(self) -> None:
        with self.assertRaises(TypeError):
            schedule_fair_share("abc", self.policies, capacity=1)  # type: ignore[arg-type]

    def test_jobs_rejects_non_job_record(self) -> None:
        with self.assertRaises(TypeError):
            schedule_fair_share([("a0", "a", 1)], self.policies, capacity=1)  # type: ignore[list-item]

    def test_jobs_rejects_list_record_without_hashing(self) -> None:
        with self.assertRaises(TypeError):
            schedule_fair_share([["a0"]], self.policies, capacity=1)  # type: ignore[list-item]

    def test_policies_must_be_sequence(self) -> None:
        with self.assertRaises(TypeError):
            schedule_fair_share(jobs_for("a", 1), None, capacity=1)  # type: ignore[arg-type]

    def test_policies_rejects_non_policy_record(self) -> None:
        with self.assertRaises(TypeError):
            schedule_fair_share(jobs_for("a", 1), [{"tenant": "a"}], capacity=1)  # type: ignore[list-item]

    def test_policies_rejects_unhashable_record(self) -> None:
        with self.assertRaises(TypeError):
            schedule_fair_share(jobs_for("a", 1), [["a"]], capacity=1)  # type: ignore[list-item]

    def test_duplicate_job_id_rejected(self) -> None:
        with self.assertRaises(ValueError):
            schedule_fair_share([Job("x", "a", 1), Job("x", "a", 2)], self.policies, capacity=1)

    def test_duplicate_tenant_policy_rejected(self) -> None:
        with self.assertRaises(ValueError):
            schedule_fair_share(jobs_for("a", 1), [TenantPolicy("a"), TenantPolicy("a", weight=2)], capacity=1)

    def test_job_without_policy_rejected(self) -> None:
        with self.assertRaises(ValueError):
            schedule_fair_share([Job("x", "ghost", 1)], self.policies, capacity=1)

    def test_capacity_zero_rejected(self) -> None:
        with self.assertRaises(ValueError):
            schedule_fair_share(jobs_for("a", 1), self.policies, capacity=0)

    def test_capacity_bool_rejected(self) -> None:
        with self.assertRaises(TypeError):
            schedule_fair_share(jobs_for("a", 1), self.policies, capacity=True)  # type: ignore[arg-type]

    def test_capacity_float_rejected(self) -> None:
        with self.assertRaises(TypeError):
            schedule_fair_share(jobs_for("a", 1), self.policies, capacity=1.0)  # type: ignore[arg-type]

    def test_capacity_missing_rejected(self) -> None:
        with self.assertRaises(TypeError):
            schedule_fair_share(jobs_for("a", 1), self.policies)  # type: ignore[call-arg]

    def test_starvation_limit_zero_rejected(self) -> None:
        with self.assertRaises(ValueError):
            schedule_fair_share(jobs_for("a", 1), self.policies, capacity=1, starvation_limit=0)

    def test_starvation_limit_none_rejected(self) -> None:
        with self.assertRaises(TypeError):
            schedule_fair_share(jobs_for("a", 1), self.policies, capacity=1, starvation_limit=None)  # type: ignore[arg-type]

    def test_huge_capacity_accepted(self) -> None:
        result = schedule_fair_share(jobs_for("a", 2), self.policies, capacity=10**30)
        self.assertEqual(len(result), 2)


if __name__ == "__main__":
    unittest.main()
