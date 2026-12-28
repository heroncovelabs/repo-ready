import dataclasses
import unittest

from repo_ready.d28c_queue_fairshare_170 import (
    Dispatch,
    FairShareError,
    Job,
    Tenant,
    parse_job_records,
    schedule_fair_share,
)


def jobs_for(tenant: str, count: int, start: int = 0) -> list[Job]:
    return [Job(f"{tenant}-{i}", tenant, start + i) for i in range(count)]


def run(tenants, jobs, slots=10, now=10, starvation_age=100):
    return schedule_fair_share(tenants, jobs, slots=slots, now=now, starvation_age=starvation_age)


def summary(dispatches):
    return [(d.job_id, d.reason) for d in dispatches]


class TestFairShare(unittest.TestCase):
    def test_equal_weights_alternate(self) -> None:
        tenants = [Tenant("a", 1, 5), Tenant("b", 1, 5)]
        result = run(tenants, jobs_for("a", 3) + jobs_for("b", 3), slots=4)
        self.assertEqual([d.job_id for d in result], ["a-0", "b-0", "a-1", "b-1"])
        self.assertEqual([d.slot for d in result], [0, 1, 2, 3])
        self.assertTrue(all(d.reason == "fair" for d in result))

    def test_weights_split_slots_proportionally(self) -> None:
        tenants = [Tenant("heavy", 3, 10), Tenant("light", 1, 10)]
        result = run(tenants, jobs_for("heavy", 10) + jobs_for("light", 10), slots=8)
        tenants_served = [d.tenant for d in result]
        self.assertEqual(tenants_served.count("heavy"), 6)
        self.assertEqual(tenants_served.count("light"), 2)

    def test_existing_inflight_counts_towards_share(self) -> None:
        tenants = [Tenant("a", 1, 5, inflight=2), Tenant("b", 1, 5)]
        result = run(tenants, jobs_for("a", 3) + jobs_for("b", 3), slots=3)
        self.assertEqual([d.job_id for d in result], ["b-0", "b-1", "a-0"])

    def test_inflight_cap_limits_tenant(self) -> None:
        tenants = [Tenant("a", 10, 2), Tenant("b", 1, 5)]
        result = run(tenants, jobs_for("a", 5) + jobs_for("b", 5), slots=5)
        self.assertEqual([d.tenant for d in result].count("a"), 2)
        self.assertEqual([d.tenant for d in result].count("b"), 3)

    def test_stops_when_all_capped(self) -> None:
        tenants = [Tenant("a", 1, 2, inflight=1), Tenant("b", 1, 1, inflight=1)]
        result = run(tenants, jobs_for("a", 3) + jobs_for("b", 3), slots=5)
        self.assertEqual(summary(result), [("a-0", "fair")])

    def test_stops_when_jobs_run_out(self) -> None:
        result = run([Tenant("a", 1, 9)], jobs_for("a", 2), slots=5)
        self.assertEqual(len(result), 2)

    def test_jobs_ordered_by_enqueue_time_then_id(self) -> None:
        jobs = [Job("z", "a", 1), Job("y", "a", 1), Job("x", "a", 2), Job("w", "a", 0)]
        result = run([Tenant("a", 1, 9)], jobs)
        self.assertEqual([d.job_id for d in result], ["w", "y", "z", "x"])

    def test_fair_tie_broken_by_tenant_name(self) -> None:
        tenants = [Tenant("zeta", 2, 5), Tenant("alpha", 2, 5)]
        result = run(tenants, jobs_for("zeta", 1) + jobs_for("alpha", 1), slots=1)
        self.assertEqual(result[0].tenant, "alpha")

    def test_tenant_without_jobs_is_ignored(self) -> None:
        result = run([Tenant("a", 1, 5), Tenant("idle", 100, 5)], jobs_for("a", 2))
        self.assertEqual([d.tenant for d in result], ["a", "a"])


class TestStarvation(unittest.TestCase):
    def test_old_job_preempts_fair_order(self) -> None:
        tenants = [Tenant("big", 100, 10), Tenant("small", 1, 10)]
        jobs = jobs_for("big", 5, start=50) + [Job("old", "small", 0)]
        result = run(tenants, jobs, slots=3, now=60, starvation_age=30)
        self.assertEqual(summary(result)[0], ("old", "starvation"))
        self.assertEqual([d.reason for d in result[1:]], ["fair", "fair"])

    def test_age_boundary_is_inclusive(self) -> None:
        tenants = [Tenant("a", 10, 5), Tenant("b", 1, 5, inflight=1)]
        jobs = [Job("a-0", "a", 9), Job("b-0", "b", 0)]
        at_limit = run(tenants, jobs, slots=1, now=10, starvation_age=10)
        below = run(tenants, jobs, slots=1, now=9, starvation_age=10)
        self.assertEqual(summary(at_limit), [("b-0", "starvation")])
        self.assertEqual(summary(below), [("a-0", "fair")])

    def test_oldest_starving_job_first_then_name(self) -> None:
        tenants = [Tenant("c", 1, 5), Tenant("b", 1, 5), Tenant("a", 1, 5)]
        jobs = [Job("c-0", "c", 0), Job("b-0", "b", 1), Job("a-0", "a", 1)]
        result = run(tenants, jobs, slots=3, now=50, starvation_age=5)
        self.assertEqual([d.job_id for d in result], ["c-0", "a-0", "b-0"])
        self.assertTrue(all(d.reason == "starvation" for d in result))

    def test_starving_tenant_still_respects_cap(self) -> None:
        tenants = [Tenant("a", 1, 1, inflight=1), Tenant("b", 1, 5)]
        jobs = [Job("a-0", "a", 0), Job("b-0", "b", 9)]
        result = run(tenants, jobs, slots=2, now=10, starvation_age=5)
        self.assertEqual(summary(result), [("b-0", "fair")])


class TestEdgeCases(unittest.TestCase):
    def test_empty_inputs(self) -> None:
        self.assertEqual(run([], []), ())
        self.assertEqual(run([Tenant("a", 1, 1)], []), ())

    def test_zero_slots(self) -> None:
        self.assertEqual(run([Tenant("a", 1, 1)], jobs_for("a", 1), slots=0), ())

    def test_input_order_does_not_matter(self) -> None:
        tenants = [Tenant("a", 2, 4), Tenant("b", 1, 4), Tenant("c", 3, 2)]
        jobs = jobs_for("a", 4) + jobs_for("b", 4, start=1) + jobs_for("c", 4, start=2)
        forward = run(tenants, jobs, now=20, starvation_age=19)
        backward = run(list(reversed(tenants)), list(reversed(jobs)), now=20, starvation_age=19)
        self.assertEqual(forward, backward)
        self.assertEqual(forward, run(tenants, jobs, now=20, starvation_age=19))

    def test_accepts_generators(self) -> None:
        tenants = (t for t in [Tenant("a", 1, 2)])
        jobs = (j for j in jobs_for("a", 2))
        self.assertEqual(len(run(tenants, jobs)), 2)

    def test_dataclasses_are_frozen(self) -> None:
        dispatch = Dispatch(0, "j", "a", "fair")
        with self.assertRaises(dataclasses.FrozenInstanceError):
            dispatch.slot = 1  # type: ignore[misc]
        with self.assertRaises(dataclasses.FrozenInstanceError):
            Tenant("a", 1, 1).weight = 2  # type: ignore[misc]


class TestValidation(unittest.TestCase):
    def assert_error(self, message: str, func, *args, **kwargs) -> None:
        with self.assertRaises(FairShareError) as ctx:
            func(*args, **kwargs)
        self.assertIn(message, str(ctx.exception))
        self.assertIsInstance(ctx.exception, ValueError)

    def test_tenant_fields(self) -> None:
        self.assert_error("tenant name", Tenant, "", 1, 1)
        self.assert_error("tenant name", Tenant, "  ", 1, 1)
        self.assert_error("tenant name", Tenant, None, 1, 1)
        self.assert_error("weight must be >= 1", Tenant, "a", 0, 1)
        self.assert_error("weight must be an integer", Tenant, "a", 1.5, 1)
        self.assert_error("weight must be an integer", Tenant, "a", True, 1)
        self.assert_error("max_inflight must be >= 1", Tenant, "a", 1, 0)
        self.assert_error("inflight must be >= 0", Tenant, "a", 1, 1, -1)
        self.assert_error("exceeds max_inflight", Tenant, "a", 1, 2, 3)

    def test_job_fields(self) -> None:
        self.assert_error("job_id", Job, "", "a", 0)
        self.assert_error("job tenant", Job, "j", 3, 0)
        self.assert_error("enqueued_at must be >= 0", Job, "j", "a", -1)
        self.assert_error("enqueued_at must be an integer", Job, "j", "a", "0")

    def test_scheduler_arguments(self) -> None:
        tenants = [Tenant("a", 1, 1)]
        self.assert_error("slots must be >= 0", run, tenants, [], slots=-1)
        self.assert_error("slots must be an integer", run, tenants, [], slots=False)
        self.assert_error("now must be >= 0", run, tenants, [], now=-1)
        self.assert_error("starvation_age must be >= 1", run, tenants, [], starvation_age=0)

    def test_scheduler_records(self) -> None:
        tenants = [Tenant("a", 1, 1)]
        self.assert_error("duplicate tenant 'a'", run, tenants * 2, [])
        self.assert_error("Tenant instances", run, [{"name": "a"}], [])
        self.assert_error("Job instances", run, tenants, [("j", "a", 0)])
        self.assert_error("duplicate job_id 'j'", run, tenants, [Job("j", "a", 0)] * 2)
        self.assert_error("unknown tenant 'b'", run, tenants, [Job("j", "b", 0)])
        self.assert_error("enqueued after now", run, tenants, [Job("j", "a", 11)], now=10)


class TestParseJobRecords(unittest.TestCase):
    def test_happy_path(self) -> None:
        records = [
            {"job_id": "j1", "tenant": "a", "enqueued_at": 3},
            {"job_id": "j2", "tenant": "b", "enqueued_at": 0},
        ]
        self.assertEqual(parse_job_records(records), (Job("j1", "a", 3), Job("j2", "b", 0)))
        self.assertEqual(parse_job_records([]), ())

    def test_malformed_records(self) -> None:
        good = {"job_id": "j", "tenant": "a", "enqueued_at": 0}
        cases = [
            (["oops"], "record 0 must be a mapping"),
            ([good, {"job_id": "k", "tenant": "a"}], "record 1 is missing enqueued_at"),
            ([{**good, "priority": 1}], "record 0 has unknown priority"),
            ([{**good, "enqueued_at": -5}], "record 0: enqueued_at must be >= 0, got -5"),
            ([{**good, "job_id": ""}], "record 0: job_id must be a non-empty string"),
        ]
        for records, message in cases:
            with self.subTest(message=message):
                with self.assertRaises(FairShareError) as ctx:
                    parse_job_records(records)
                self.assertEqual(str(ctx.exception), message)


if __name__ == "__main__":
    unittest.main()
