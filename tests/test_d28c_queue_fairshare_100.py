import unittest
from dataclasses import FrozenInstanceError

from repo_ready.d28c_queue_fairshare_100 import (
    DEFAULT_STARVATION_ROUNDS,
    FairShareError,
    Job,
    ScheduleResult,
    Tenant,
    schedule_fairshare,
)


def jobs_for(tenant: str, count: int) -> list[Job]:
    return [Job(job_id=f"{tenant}-{i}", tenant=tenant) for i in range(count)]


class TestTenantValidation(unittest.TestCase):
    def test_defaults(self) -> None:
        tenant = Tenant(name="acme")
        self.assertEqual((tenant.weight, tenant.inflight_cap), (1, None))

    def test_rejects_bad_name(self) -> None:
        for name in ("", "   ", 3, None):
            with self.subTest(name=name), self.assertRaises(FairShareError):
                Tenant(name=name)  # type: ignore[arg-type]

    def test_rejects_bad_weight(self) -> None:
        for weight in (0, -2, True, 1.5, "2"):
            with self.subTest(weight=weight), self.assertRaises(FairShareError):
                Tenant(name="a", weight=weight)  # type: ignore[arg-type]

    def test_rejects_bad_cap(self) -> None:
        for cap in (-1, True, 2.0, "3"):
            with self.subTest(cap=cap), self.assertRaises(FairShareError):
                Tenant(name="a", inflight_cap=cap)  # type: ignore[arg-type]

    def test_zero_cap_is_allowed(self) -> None:
        self.assertEqual(Tenant(name="a", inflight_cap=0).inflight_cap, 0)

    def test_tenant_is_frozen(self) -> None:
        with self.assertRaises(FrozenInstanceError):
            Tenant(name="a").weight = 5  # type: ignore[misc]


class TestJobValidation(unittest.TestCase):
    def test_rejects_bad_fields(self) -> None:
        cases = [("", "t"), ("  ", "t"), (3, "t"), ("j", ""), ("j", None)]
        for job_id, tenant in cases:
            with self.subTest(job_id=job_id, tenant=tenant), self.assertRaises(FairShareError):
                Job(job_id=job_id, tenant=tenant)  # type: ignore[arg-type]


class TestScheduleValidation(unittest.TestCase):
    def test_rejects_bad_slots(self) -> None:
        for slots in (-1, True, 1.0, "2"):
            with self.subTest(slots=slots), self.assertRaises(FairShareError):
                schedule_fairshare([], [], slots=slots)  # type: ignore[arg-type]

    def test_rejects_bad_starvation_rounds(self) -> None:
        for rounds in (0, -3, True):
            with self.subTest(rounds=rounds), self.assertRaises(FairShareError):
                schedule_fairshare([], [], slots=1, starvation_rounds=rounds)  # type: ignore[arg-type]

    def test_rejects_duplicate_tenant(self) -> None:
        with self.assertRaises(FairShareError):
            schedule_fairshare([Tenant("a"), Tenant("a")], [], slots=1)

    def test_rejects_unknown_tenant_reference(self) -> None:
        with self.assertRaises(FairShareError):
            schedule_fairshare([Tenant("a")], [Job("j1", "zz")], slots=1)

    def test_rejects_duplicate_job_id(self) -> None:
        with self.assertRaises(FairShareError):
            schedule_fairshare([Tenant("a")], [Job("j", "a"), Job("j", "a")], slots=1)

    def test_rejects_wrong_record_types(self) -> None:
        with self.assertRaises(FairShareError):
            schedule_fairshare(["acme"], [], slots=1)  # type: ignore[list-item]
        with self.assertRaises(FairShareError):
            schedule_fairshare([Tenant("a")], ["job"], slots=1)  # type: ignore[list-item]

    def test_rejects_malformed_mapping_records(self) -> None:
        with self.assertRaises(FairShareError):
            schedule_fairshare([{"name": "a", "weight": 0}], [], slots=1)
        with self.assertRaises(FairShareError):
            schedule_fairshare([{"weight": 2}], [], slots=1)
        with self.assertRaises(FairShareError):
            schedule_fairshare([{"name": "a"}], [{"job_id": "", "tenant": "a"}], slots=1)


class TestScheduleBehaviour(unittest.TestCase):
    def test_empty_inputs(self) -> None:
        result = schedule_fairshare([], [], slots=5)
        self.assertEqual(result, ScheduleResult(dispatched=(), deferred=(), served={}))

    def test_zero_slots_defers_everything(self) -> None:
        result = schedule_fairshare([Tenant("a")], jobs_for("a", 2), slots=0)
        self.assertEqual(result.dispatched, ())
        self.assertEqual(result.deferred, ("a-0", "a-1"))

    def test_equal_weights_alternate_with_name_tiebreak(self) -> None:
        tenants = [Tenant("b"), Tenant("a")]
        jobs = jobs_for("a", 2) + jobs_for("b", 2)
        result = schedule_fairshare(tenants, jobs, slots=4)
        self.assertEqual(result.dispatched, ("a-0", "b-0", "a-1", "b-1"))
        self.assertEqual(result.deferred, ())
        self.assertEqual(result.served, {"a": 2, "b": 2})

    def test_weights_give_proportional_share(self) -> None:
        tenants = [Tenant("heavy", weight=3), Tenant("light", weight=1)]
        jobs = jobs_for("heavy", 6) + jobs_for("light", 6)
        result = schedule_fairshare(tenants, jobs, slots=8)
        self.assertEqual(result.served, {"heavy": 6, "light": 2})

    def test_inflight_cap_limits_tenant(self) -> None:
        tenants = [Tenant("a", inflight_cap=1), Tenant("b")]
        jobs = jobs_for("a", 3) + jobs_for("b", 2)
        result = schedule_fairshare(tenants, jobs, slots=10)
        self.assertEqual(result.served, {"a": 1, "b": 2})
        self.assertEqual(result.deferred, ("a-1", "a-2"))

    def test_zero_cap_blocks_tenant_entirely(self) -> None:
        result = schedule_fairshare([Tenant("a", inflight_cap=0)], jobs_for("a", 2), slots=3)
        self.assertEqual(result.dispatched, ())
        self.assertEqual(result.served, {})
        self.assertEqual(result.deferred, ("a-0", "a-1"))

    def test_tenant_without_jobs_is_ignored(self) -> None:
        result = schedule_fairshare([Tenant("idle"), Tenant("busy")], jobs_for("busy", 1), slots=2)
        self.assertEqual(result.dispatched, ("busy-0",))
        self.assertNotIn("idle", result.served)

    def test_slots_larger_than_jobs(self) -> None:
        result = schedule_fairshare([Tenant("a")], jobs_for("a", 2), slots=100)
        self.assertEqual(result.dispatched, ("a-0", "a-1"))
        self.assertEqual(result.deferred, ())

    def test_fifo_within_tenant(self) -> None:
        result = schedule_fairshare([Tenant("a")], [Job("z", "a"), Job("m", "a"), Job("b", "a")], slots=3)
        self.assertEqual(result.dispatched, ("z", "m", "b"))

    def test_fair_share_serves_light_tenant_early(self) -> None:
        # hog (weight 100) takes pick 1 on the name tie-break; small (vt 0) wins pick 2.
        tenants = [Tenant("hog", weight=100), Tenant("small", weight=1)]
        jobs = jobs_for("hog", 20) + jobs_for("small", 1)
        result = schedule_fairshare(tenants, jobs, slots=20, starvation_rounds=DEFAULT_STARVATION_ROUNDS)
        self.assertEqual(result.dispatched.index("small-0"), 1)

    def test_starvation_threshold_forces_waiting_tenant(self) -> None:
        # With equal weights and a capped "other" tenant, "late" is passed over
        # by the lower-name tenant on every tie.  starvation_rounds=2 forces it in.
        tenants = [Tenant("a", weight=1000), Tenant("b", weight=1000), Tenant("c", weight=1)]
        jobs = jobs_for("a", 10) + jobs_for("b", 10) + jobs_for("c", 1)
        result = schedule_fairshare(tenants, jobs, slots=10, starvation_rounds=2)
        self.assertEqual(result.dispatched.index("c-0"), 2)
        self.assertEqual(len(result.dispatched), 10)

    def test_starvation_rounds_one_is_minimum_valid_value(self) -> None:
        result = schedule_fairshare(
            [Tenant("a", weight=1000), Tenant("b", weight=1)],
            jobs_for("a", 3) + jobs_for("b", 1),
            slots=4,
            starvation_rounds=1,
        )
        self.assertEqual(result.dispatched, ("a-0", "b-0", "a-1", "a-2"))

    def test_unknown_tenant_after_valid_job_is_still_refused(self) -> None:
        with self.assertRaises(FairShareError):
            schedule_fairshare([Tenant("a")], [Job("ok", "a"), Job("bad", "ghost")], slots=5)

    def test_mixed_object_and_mapping_records(self) -> None:
        result = schedule_fairshare(
            [Tenant("a"), {"name": "b", "inflight_cap": 1}],
            [Job("a1", "a"), {"job_id": "b1", "tenant": "b"}, {"job_id": "b2", "tenant": "b"}],
            slots=3,
        )
        self.assertEqual(result.dispatched, ("a1", "b1"))
        self.assertEqual(result.deferred, ("b2",))

    def test_mapping_with_extra_non_string_name_is_refused(self) -> None:
        with self.assertRaises(FairShareError):
            schedule_fairshare([{"name": 7}], [], slots=1)

    def test_cap_reached_mid_run_frees_slots_for_others(self) -> None:
        tenants = [Tenant("a", inflight_cap=2), Tenant("b")]
        jobs = jobs_for("a", 4) + jobs_for("b", 4)
        result = schedule_fairshare(tenants, jobs, slots=6)
        self.assertEqual(result.served, {"a": 2, "b": 4})
        self.assertEqual(result.deferred, ("a-2", "a-3"))

    def test_mapping_records_are_accepted(self) -> None:
        result = schedule_fairshare(
            [{"name": "a", "weight": 2}, {"name": "b"}],
            [{"job_id": "j1", "tenant": "a"}, {"job_id": "j2", "tenant": "b"}],
            slots=2,
        )
        self.assertEqual(result.dispatched, ("j1", "j2"))

    def test_deterministic_and_order_independent_for_tenants(self) -> None:
        jobs = jobs_for("a", 3) + jobs_for("b", 3)
        first = schedule_fairshare([Tenant("a"), Tenant("b")], jobs, slots=6)
        second = schedule_fairshare([Tenant("b"), Tenant("a")], jobs, slots=6)
        self.assertEqual(first, second)

    def test_deferred_keeps_submission_order(self) -> None:
        jobs = [Job("x3", "a"), Job("y1", "b"), Job("x4", "a"), Job("y2", "b")]
        result = schedule_fairshare([Tenant("a"), Tenant("b")], jobs, slots=1)
        self.assertEqual(result.dispatched, ("x3",))
        self.assertEqual(result.deferred, ("y1", "x4", "y2"))


if __name__ == "__main__":
    unittest.main()
