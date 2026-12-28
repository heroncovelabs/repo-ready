import dataclasses
import unittest

from repo_ready.d28c_queue_fairshare_230 import (
    Dispatch,
    FairShareError,
    ScheduleResult,
    Tenant,
    WorkItem,
    parse_item,
    schedule,
)


def items(tenant: str, count: int, enqueued_at: int = 0) -> list[WorkItem]:
    return [WorkItem(f"{tenant}{i}", tenant, enqueued_at) for i in range(1, count + 1)]


def run(tenants, work, slots=10, now=0, starvation_after=100) -> ScheduleResult:
    return schedule(tenants, work, slots=slots, now=now, starvation_after=starvation_after)


def ids(result: ScheduleResult) -> list[str]:
    return [d.item.item_id for d in result.dispatched]


class TestHappyPath(unittest.TestCase):
    def test_weighted_interleaving(self) -> None:
        tenants = [Tenant("a", 2, 10), Tenant("b", 1, 10)]
        result = run(tenants, items("a", 4) + items("b", 3), slots=5)
        self.assertEqual(ids(result), ["a1", "b1", "a2", "a3", "b2"])
        self.assertEqual([i.item_id for i in result.pending], ["a4", "b3"])
        self.assertFalse(any(d.starved for d in result.dispatched))

    def test_equal_weights_round_robin_by_name(self) -> None:
        tenants = [Tenant("b", 1, 5), Tenant("a", 1, 5)]
        result = run(tenants, items("b", 2) + items("a", 2))
        self.assertEqual(ids(result), ["a1", "b1", "a2", "b2"])
        self.assertEqual(result.pending, ())

    def test_fifo_within_tenant(self) -> None:
        work = [WorkItem("late", "a", 5), WorkItem("y", "a", 1), WorkItem("x", "a", 1)]
        result = run([Tenant("a", 1, 5)], work, now=5)
        self.assertEqual(ids(result), ["x", "y", "late"])

    def test_existing_inflight_counts_toward_share(self) -> None:
        tenants = [Tenant("a", 1, 10, inflight=2), Tenant("b", 1, 10)]
        result = run(tenants, items("a", 2) + items("b", 3), slots=3)
        self.assertEqual(ids(result), ["b1", "b2", "a1"])

    def test_returns_dispatch_records(self) -> None:
        result = run([Tenant("a", 1, 1)], items("a", 1))
        self.assertEqual(result.dispatched, (Dispatch(WorkItem("a1", "a", 0), False),))


class TestCapsAndSlots(unittest.TestCase):
    def test_inflight_cap_limits_tenant(self) -> None:
        tenants = [Tenant("a", 1, 1), Tenant("b", 1, 3)]
        result = run(tenants, items("a", 3) + items("b", 3), slots=10)
        self.assertEqual(ids(result), ["a1", "b1", "b2", "b3"])
        self.assertEqual([i.item_id for i in result.pending], ["a2", "a3"])

    def test_tenant_already_at_cap_gets_nothing(self) -> None:
        result = run([Tenant("a", 5, 2, inflight=2)], items("a", 2))
        self.assertEqual(result.dispatched, ())
        self.assertEqual(len(result.pending), 2)

    def test_slots_limit_total(self) -> None:
        result = run([Tenant("a", 1, 10)], items("a", 5), slots=2)
        self.assertEqual(ids(result), ["a1", "a2"])

    def test_zero_slots(self) -> None:
        result = run([Tenant("a", 1, 10)], items("a", 2), slots=0)
        self.assertEqual(result.dispatched, ())
        self.assertEqual(len(result.pending), 2)


class TestStarvation(unittest.TestCase):
    def test_old_item_jumps_ahead_of_heavier_tenant(self) -> None:
        tenants = [Tenant("a", 10, 10), Tenant("b", 1, 10)]
        work = items("a", 3, enqueued_at=9) + [WorkItem("b1", "b", 2)]
        result = run(tenants, work, slots=2, now=10, starvation_after=5)
        self.assertEqual(result.dispatched[0], Dispatch(WorkItem("b1", "b", 2), True))
        self.assertEqual(result.dispatched[1], Dispatch(WorkItem("a1", "a", 9), False))

    def test_threshold_boundary_is_inclusive(self) -> None:
        tenants = [Tenant("a", 1, 10), Tenant("b", 1, 10)]
        work = [WorkItem("a1", "a", 6), WorkItem("b1", "b", 5)]
        result = run(tenants, work, now=10, starvation_after=5)
        self.assertEqual([(d.item.item_id, d.starved) for d in result.dispatched],
                         [("b1", True), ("a1", False)])

    def test_oldest_starving_first_then_tenant_name(self) -> None:
        tenants = [Tenant("a", 1, 10), Tenant("b", 1, 10), Tenant("c", 1, 10)]
        work = [WorkItem("a1", "a", 3), WorkItem("b1", "b", 1), WorkItem("c1", "c", 1)]
        result = run(tenants, work, now=20, starvation_after=5)
        self.assertEqual(ids(result), ["b1", "c1", "a1"])
        self.assertTrue(all(d.starved for d in result.dispatched))

    def test_starvation_respects_inflight_cap(self) -> None:
        tenants = [Tenant("a", 1, 10), Tenant("b", 1, 1, inflight=1)]
        work = [WorkItem("a1", "a", 9), WorkItem("b1", "b", 0)]
        result = run(tenants, work, now=10, starvation_after=5)
        self.assertEqual(ids(result), ["a1"])
        self.assertEqual(result.pending, (WorkItem("b1", "b", 0),))


class TestEdgeCases(unittest.TestCase):
    def test_empty_inputs(self) -> None:
        self.assertEqual(run([], []), ScheduleResult((), ()))

    def test_tenants_without_items(self) -> None:
        self.assertEqual(run([Tenant("a", 1, 1)], []), ScheduleResult((), ()))

    def test_deterministic_regardless_of_input_order(self) -> None:
        tenants = [Tenant("a", 3, 4), Tenant("b", 2, 4), Tenant("c", 1, 4)]
        work = items("a", 5, 1) + items("b", 5, 2) + items("c", 5, 0)
        first = run(tenants, work, slots=9, now=6, starvation_after=6)
        second = run(tenants[::-1], work[::-1], slots=9, now=6, starvation_after=6)
        self.assertEqual(first, second)

    def test_pending_sorted_by_age_tenant_id(self) -> None:
        work = [WorkItem("z", "b", 1), WorkItem("y", "a", 1), WorkItem("x", "a", 0)]
        result = run([Tenant("a", 1, 1), Tenant("b", 1, 1)], work, slots=0, now=1)
        self.assertEqual([i.item_id for i in result.pending], ["x", "y", "z"])

    def test_accepts_generators(self) -> None:
        result = run((t for t in [Tenant("a", 1, 2)]), (i for i in items("a", 1)))
        self.assertEqual(ids(result), ["a1"])

    def test_results_are_frozen(self) -> None:
        result = run([], [])
        with self.assertRaises(dataclasses.FrozenInstanceError):
            result.pending = ()  # type: ignore[misc]


class TestValidation(unittest.TestCase):
    def test_invalid_tenants(self) -> None:
        cases = [
            ("", 1, 1, 0),
            ("   ", 1, 1, 0),
            (None, 1, 1, 0),
            ("a", 0, 1, 0),
            ("a", True, 1, 0),
            ("a", 1.5, 1, 0),
            ("a", 1, 0, 0),
            ("a", 1, 1, -1),
            ("a", 1, 1, 2),
        ]
        for args in cases:
            with self.subTest(args=args), self.assertRaises(FairShareError):
                Tenant(*args)  # type: ignore[arg-type]

    def test_invalid_work_items(self) -> None:
        cases = [("", "a", 0), ("x", "", 0), ("x", "a", -1), ("x", "a", "0"), (1, "a", 0)]
        for args in cases:
            with self.subTest(args=args), self.assertRaises(FairShareError):
                WorkItem(*args)  # type: ignore[arg-type]

    def test_invalid_parameters(self) -> None:
        tenants = [Tenant("a", 1, 1)]
        cases = [
            {"slots": -1, "now": 0, "starvation_after": 1},
            {"slots": 1, "now": -1, "starvation_after": 1},
            {"slots": 1, "now": 0, "starvation_after": 0},
            {"slots": False, "now": 0, "starvation_after": 1},
            {"slots": 1, "now": 0.0, "starvation_after": 1},
        ]
        for kwargs in cases:
            with self.subTest(kwargs=kwargs), self.assertRaises(FairShareError):
                schedule(tenants, [], **kwargs)  # type: ignore[arg-type]

    def test_duplicate_tenant(self) -> None:
        with self.assertRaisesRegex(FairShareError, "duplicate tenant 'a'"):
            run([Tenant("a", 1, 1), Tenant("a", 2, 2)], [])

    def test_duplicate_item_id(self) -> None:
        work = [WorkItem("x", "a", 0), WorkItem("x", "a", 0)]
        with self.assertRaisesRegex(FairShareError, "duplicate item_id 'x'"):
            run([Tenant("a", 1, 1)], work)

    def test_unknown_tenant(self) -> None:
        with self.assertRaisesRegex(FairShareError, "unknown tenant 'b'"):
            run([Tenant("a", 1, 1)], [WorkItem("x", "b", 0)])

    def test_item_from_future(self) -> None:
        with self.assertRaisesRegex(FairShareError, "enqueued after now"):
            run([Tenant("a", 1, 1)], [WorkItem("x", "a", 6)], now=5)

    def test_wrong_record_types(self) -> None:
        with self.assertRaises(FairShareError):
            run([("a", 1, 1)], [])  # type: ignore[list-item]
        with self.assertRaises(FairShareError):
            run([Tenant("a", 1, 1)], [{"item_id": "x"}])  # type: ignore[list-item]

    def test_is_value_error(self) -> None:
        self.assertTrue(issubclass(FairShareError, ValueError))


class TestParseItem(unittest.TestCase):
    def test_valid_record(self) -> None:
        record = {"item_id": "x", "tenant": "a", "enqueued_at": 3}
        self.assertEqual(parse_item(record), WorkItem("x", "a", 3))

    def test_malformed_records(self) -> None:
        cases = [
            (["x", "a", 3], "must be a mapping"),
            ({"item_id": "x", "tenant": "a"}, r"missing \['enqueued_at'\]"),
            ({"item_id": "x", "tenant": "a", "enqueued_at": 0, "extra": 1}, "unknown fields"),
            ({"item_id": "x", "tenant": "a", "enqueued_at": "3"}, "must be an integer"),
        ]
        for record, message in cases:
            with self.subTest(record=record), self.assertRaisesRegex(FairShareError, message):
                parse_item(record)  # type: ignore[arg-type]


if __name__ == "__main__":
    unittest.main()
