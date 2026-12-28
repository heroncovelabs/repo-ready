import dataclasses
import unittest

from repo_ready.d28c_queue_fairshare_030 import (
    Dispatch,
    FairShareError,
    Job,
    Tenant,
    parse_job,
    schedule_fair_share,
)


def schedule(tenants, jobs, slots=10, now=0, starvation_age=100, inflight=None):
    return schedule_fair_share(
        tenants, jobs, slots=slots, now=now, starvation_age=starvation_age, inflight=inflight
    )


def ids(dispatches):
    return [d.job_id for d in dispatches]


class TestHappyPath(unittest.TestCase):
    def test_equal_weights_round_robin_by_name(self) -> None:
        tenants = [Tenant("b", 1, 5), Tenant("a", 1, 5)]
        jobs = [Job("b1", "b", 0), Job("b2", "b", 0), Job("a1", "a", 0), Job("a2", "a", 0)]
        self.assertEqual(ids(schedule(tenants, jobs)), ["a1", "b1", "a2", "b2"])

    def test_weights_shape_share(self) -> None:
        tenants = [Tenant("heavy", 3, 10), Tenant("light", 1, 10)]
        jobs = [Job(f"h{i}", "heavy", 0) for i in range(6)] + [Job(f"l{i}", "light", 0) for i in range(6)]
        result = schedule(tenants, jobs, slots=8)
        tenants_served = [d.tenant for d in result]
        self.assertEqual(tenants_served.count("heavy"), 6)
        self.assertEqual(tenants_served.count("light"), 2)

    def test_queue_served_oldest_first_then_job_id(self) -> None:
        tenants = [Tenant("a", 1, 5)]
        jobs = [Job("z", "a", 2), Job("y", "a", 1), Job("x", "a", 2)]
        self.assertEqual(ids(schedule(tenants, jobs, now=2)), ["y", "x", "z"])

    def test_existing_inflight_counts_toward_share(self) -> None:
        tenants = [Tenant("a", 1, 5), Tenant("b", 1, 5)]
        jobs = [Job("a1", "a", 0), Job("b1", "b", 0)]
        result = schedule(tenants, jobs, slots=1, inflight={"a": 2})
        self.assertEqual(result, (Dispatch("b1", "b", False),))

    def test_dispatch_is_frozen(self) -> None:
        result = schedule([Tenant("a", 1, 1)], [Job("j", "a", 0)])
        with self.assertRaises(dataclasses.FrozenInstanceError):
            result[0].starved = True  # type: ignore[misc]


class TestInflightCaps(unittest.TestCase):
    def test_cap_limits_dispatches(self) -> None:
        tenants = [Tenant("a", 5, 2)]
        jobs = [Job(f"j{i}", "a", 0) for i in range(5)]
        self.assertEqual(ids(schedule(tenants, jobs)), ["j0", "j1"])

    def test_cap_includes_existing_inflight(self) -> None:
        tenants = [Tenant("a", 1, 3), Tenant("b", 1, 3)]
        jobs = [Job("a1", "a", 0), Job("a2", "a", 0), Job("b1", "b", 0)]
        result = schedule(tenants, jobs, inflight={"a": 2})
        self.assertEqual(ids(result), ["b1", "a1"])

    def test_inflight_above_cap_is_ineligible(self) -> None:
        tenants = [Tenant("a", 1, 1)]
        self.assertEqual(schedule(tenants, [Job("a1", "a", 0)], inflight={"a": 4}), ())

    def test_capped_tenant_frees_slots_for_others(self) -> None:
        tenants = [Tenant("a", 10, 1), Tenant("b", 1, 10)]
        jobs = [Job("a1", "a", 0), Job("a2", "a", 0), Job("b1", "b", 0), Job("b2", "b", 0)]
        self.assertEqual(ids(schedule(tenants, jobs)), ["a1", "b1", "b2"])


class TestStarvation(unittest.TestCase):
    def test_old_job_preempts_fair_share(self) -> None:
        tenants = [Tenant("big", 10, 10), Tenant("small", 1, 10)]
        jobs = [Job("b1", "big", 95), Job("b2", "big", 95), Job("s1", "small", 0)]
        result = schedule(tenants, jobs, slots=1, now=100, starvation_age=50, inflight={"small": 3})
        self.assertEqual(result, (Dispatch("s1", "small", True),))

    def test_starvation_boundary_is_inclusive(self) -> None:
        tenants = [Tenant("a", 1, 5), Tenant("b", 1, 5)]
        jobs = [Job("a1", "a", 10), Job("b1", "b", 15)]
        at_limit = schedule(tenants, jobs, slots=1, now=20, starvation_age=10, inflight={"a": 2})
        self.assertEqual(at_limit, (Dispatch("a1", "a", True),))
        below = schedule(tenants, jobs, slots=1, now=19, starvation_age=10, inflight={"a": 2})
        self.assertEqual(below, (Dispatch("b1", "b", False),))

    def test_oldest_starving_job_first_with_name_tiebreak(self) -> None:
        tenants = [Tenant("c", 1, 5), Tenant("b", 1, 5), Tenant("a", 1, 5)]
        jobs = [Job("c1", "c", 1), Job("b1", "b", 3), Job("a1", "a", 3)]
        result = schedule(tenants, jobs, now=10, starvation_age=5)
        self.assertEqual(ids(result), ["c1", "a1", "b1"])
        self.assertTrue(all(d.starved for d in result))

    def test_starved_flag_false_for_fair_share_picks(self) -> None:
        tenants = [Tenant("a", 1, 5)]
        jobs = [Job("old", "a", 0), Job("new", "a", 9)]
        result = schedule(tenants, jobs, now=10, starvation_age=5)
        self.assertEqual(result, (Dispatch("old", "a", True), Dispatch("new", "a", False)))

    def test_starving_tenant_at_cap_is_skipped(self) -> None:
        tenants = [Tenant("a", 1, 1), Tenant("b", 1, 5)]
        jobs = [Job("a1", "a", 0), Job("b1", "b", 10)]
        result = schedule(tenants, jobs, now=10, starvation_age=5, inflight={"a": 1})
        self.assertEqual(result, (Dispatch("b1", "b", False),))


class TestEdgeCases(unittest.TestCase):
    def test_empty_inputs(self) -> None:
        self.assertEqual(schedule([], []), ())
        self.assertEqual(schedule([Tenant("a", 1, 1)], []), ())

    def test_zero_slots(self) -> None:
        self.assertEqual(schedule([Tenant("a", 1, 1)], [Job("j", "a", 0)], slots=0), ())

    def test_slots_exceed_work(self) -> None:
        result = schedule([Tenant("a", 1, 9)], [Job("j", "a", 0)], slots=1000)
        self.assertEqual(ids(result), ["j"])

    def test_job_enqueued_exactly_now(self) -> None:
        result = schedule([Tenant("a", 1, 1)], [Job("j", "a", 5)], now=5)
        self.assertEqual(result, (Dispatch("j", "a", False),))

    def test_deterministic_regardless_of_input_order(self) -> None:
        tenants = [Tenant("a", 2, 4), Tenant("b", 1, 4), Tenant("c", 3, 2)]
        jobs = [Job(f"{t}{i}", t, i) for t in "abc" for i in range(4)]
        first = schedule(tenants, jobs, now=10, starvation_age=8)
        second = schedule(list(reversed(tenants)), list(reversed(jobs)), now=10, starvation_age=8)
        self.assertEqual(first, second)
        self.assertEqual(len(first), 10)

    def test_accepts_generators(self) -> None:
        result = schedule((t for t in [Tenant("a", 1, 1)]), (j for j in [Job("j", "a", 0)]))
        self.assertEqual(ids(result), ["j"])


class TestParseJob(unittest.TestCase):
    def test_valid_record(self) -> None:
        record = {"job_id": "j1", "tenant": "a", "enqueued_at": 3}
        self.assertEqual(parse_job(record), Job("j1", "a", 3))

    def test_missing_and_extra_keys(self) -> None:
        with self.assertRaisesRegex(FairShareError, r"missing=\['enqueued_at'\] extra=\['priority'\]"):
            parse_job({"job_id": "j1", "tenant": "a", "priority": 1})

    def test_non_mapping(self) -> None:
        with self.assertRaisesRegex(FairShareError, "must be a mapping"):
            parse_job(["j1", "a", 0])  # type: ignore[arg-type]

    def test_bad_field_values(self) -> None:
        for record in (
            {"job_id": "", "tenant": "a", "enqueued_at": 0},
            {"job_id": "j", "tenant": None, "enqueued_at": 0},
            {"job_id": "j", "tenant": "a", "enqueued_at": "0"},
            {"job_id": "j", "tenant": "a", "enqueued_at": -1},
        ):
            with self.subTest(record=record), self.assertRaises(FairShareError):
                parse_job(record)


class TestValidation(unittest.TestCase):
    def test_error_is_value_error(self) -> None:
        self.assertTrue(issubclass(FairShareError, ValueError))

    def test_invalid_tenant_fields(self) -> None:
        for args in (("", 1, 1), ("  ", 1, 1), (1, 1, 1), ("a", 0, 1), ("a", 1, 0), ("a", True, 1), ("a", 1.5, 1)):
            with self.subTest(args=args), self.assertRaises(FairShareError):
                Tenant(*args)  # type: ignore[arg-type]

    def test_invalid_job_fields(self) -> None:
        for args in (("", "a", 0), ("j", "", 0), ("j", "a", -1), ("j", "a", False), ("j", "a", 1.0)):
            with self.subTest(args=args), self.assertRaises(FairShareError):
                Job(*args)  # type: ignore[arg-type]

    def test_invalid_parameters(self) -> None:
        tenants = [Tenant("a", 1, 1)]
        for kwargs in (
            {"slots": -1},
            {"slots": True},
            {"now": -1},
            {"starvation_age": 0},
            {"starvation_age": 1.5},
        ):
            with self.subTest(kwargs=kwargs), self.assertRaises(FairShareError):
                schedule(tenants, [], **kwargs)

    def test_duplicate_tenant(self) -> None:
        with self.assertRaisesRegex(FairShareError, "duplicate tenant: a"):
            schedule([Tenant("a", 1, 1), Tenant("a", 2, 2)], [])

    def test_duplicate_job_id(self) -> None:
        with self.assertRaisesRegex(FairShareError, "duplicate job_id: j"):
            schedule([Tenant("a", 1, 1)], [Job("j", "a", 0), Job("j", "a", 0)])

    def test_unknown_job_tenant(self) -> None:
        with self.assertRaisesRegex(FairShareError, "unknown tenant: x"):
            schedule([Tenant("a", 1, 1)], [Job("j", "x", 0)])

    def test_job_in_future(self) -> None:
        with self.assertRaisesRegex(FairShareError, "enqueued after now"):
            schedule([Tenant("a", 1, 1)], [Job("j", "a", 6)], now=5)

    def test_wrong_record_types(self) -> None:
        with self.assertRaisesRegex(FairShareError, "Tenant instances"):
            schedule([{"name": "a"}], [])  # type: ignore[list-item]
        with self.assertRaisesRegex(FairShareError, "Job instances"):
            schedule([Tenant("a", 1, 1)], [("j", "a", 0)])  # type: ignore[list-item]

    def test_invalid_inflight(self) -> None:
        tenants = [Tenant("a", 1, 1)]
        with self.assertRaisesRegex(FairShareError, "unknown tenant: z"):
            schedule(tenants, [], inflight={"z": 1})
        for count in (-1, True, 1.0):
            with self.subTest(count=count), self.assertRaises(FairShareError):
                schedule(tenants, [], inflight={"a": count})


if __name__ == "__main__":
    unittest.main()
