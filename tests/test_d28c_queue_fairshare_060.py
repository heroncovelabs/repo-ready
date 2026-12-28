import unittest

from repo_ready.d28c_queue_fairshare_060 import (
    Dispatch,
    FairShareError,
    SchedulePlan,
    Tenant,
    WorkItem,
    parse_tenants,
    parse_work_items,
    schedule_fair_share,
)


def items_for(tenant: str, count: int, *, start: int = 0) -> list[WorkItem]:
    return [WorkItem(f"{tenant}-{i}", tenant, start + i) for i in range(count)]


class TestTenantAndWorkItem(unittest.TestCase):
    def test_valid_records(self) -> None:
        self.assertEqual(Tenant("a", 1, 0).inflight, 0)
        self.assertEqual(Tenant("a", 2, 3, inflight=3).inflight, 3)
        self.assertEqual(WorkItem("x", "a", 0).enqueued_at, 0)

    def test_rejects_invalid_tenants(self) -> None:
        cases = [
            ("", 1, 1, 0),
            (" a", 1, 1, 0),
            (3, 1, 1, 0),
            ("a", 0, 1, 0),
            ("a", True, 1, 0),
            ("a", 1.5, 1, 0),
            ("a", 1, -1, 0),
            ("a", 1, 1, -1),
            ("a", 1, 1, 2),
        ]
        for args in cases:
            with self.subTest(args=args), self.assertRaises(FairShareError):
                Tenant(*args)

    def test_rejects_invalid_items(self) -> None:
        cases = [("", "a", 0), ("x", "", 0), ("x", None, 0), ("x", "a", -1), ("x", "a", "1"), ("x", "a", False)]
        for args in cases:
            with self.subTest(args=args), self.assertRaises(FairShareError):
                WorkItem(*args)

    def test_error_is_value_error(self) -> None:
        self.assertTrue(issubclass(FairShareError, ValueError))


class TestParsing(unittest.TestCase):
    def test_parse_tenants_sorts_by_name(self) -> None:
        tenants = parse_tenants(
            [
                {"name": "b", "weight": 1, "max_inflight": 2},
                {"name": "a", "weight": 3, "max_inflight": 4, "inflight": 1},
            ]
        )
        self.assertEqual(tenants, (Tenant("a", 3, 4, 1), Tenant("b", 1, 2)))

    def test_parse_work_items_sorts_by_age_then_id(self) -> None:
        items = parse_work_items(
            [
                {"item_id": "z", "tenant": "a", "enqueued_at": 1},
                {"item_id": "y", "tenant": "b", "enqueued_at": 1},
                {"item_id": "x", "tenant": "a", "enqueued_at": 2},
            ]
        )
        self.assertEqual([item.item_id for item in items], ["y", "z", "x"])

    def test_empty_inputs(self) -> None:
        self.assertEqual(parse_tenants([]), ())
        self.assertEqual(parse_work_items([]), ())

    def test_rejects_malformed_records(self) -> None:
        tenant_cases = [
            ["not a mapping"],
            [{"name": "a", "weight": 1}],
            [{"name": "a", "weight": 1, "max_inflight": 1, "extra": 1}],
            [{"name": "a", "weight": "1", "max_inflight": 1}],
        ]
        for records in tenant_cases:
            with self.subTest(records=records), self.assertRaises(FairShareError):
                parse_tenants(records)
        item_cases = [
            [None],
            [{"item_id": "x", "tenant": "a"}],
            [{"item_id": "x", "tenant": "a", "enqueued_at": 0, "cost": 2}],
            [{"item_id": "x", "tenant": "a", "enqueued_at": -5}],
        ]
        for records in item_cases:
            with self.subTest(records=records), self.assertRaises(FairShareError):
                parse_work_items(records)

    def test_error_names_record_index(self) -> None:
        with self.assertRaisesRegex(FairShareError, "record 1 is missing field"):
            parse_tenants([{"name": "a", "weight": 1, "max_inflight": 1}, {"name": "b"}])


class TestScheduleFairShare(unittest.TestCase):
    def test_empty_inputs(self) -> None:
        self.assertEqual(schedule_fair_share([], [], capacity=5, now=0), SchedulePlan((), ()))
        plan = schedule_fair_share([Tenant("a", 1, 5)], [], capacity=5, now=0)
        self.assertEqual(plan, SchedulePlan((), ()))

    def test_zero_capacity_defers_everything(self) -> None:
        plan = schedule_fair_share([Tenant("a", 1, 5)], items_for("a", 2), capacity=0, now=10)
        self.assertEqual(plan.dispatched, ())
        self.assertEqual(plan.deferred, ("a-0", "a-1"))

    def test_weighted_shares(self) -> None:
        tenants = [Tenant("a", 2, 10), Tenant("b", 1, 10)]
        plan = schedule_fair_share(tenants, items_for("a", 10) + items_for("b", 10), capacity=6, now=20)
        self.assertEqual(plan.counts_by_tenant(), {"a": 4, "b": 2})
        self.assertEqual(
            [d.item_id for d in plan.dispatched],
            ["a-0", "b-0", "a-1", "a-2", "b-1", "a-3"],
        )
        self.assertTrue(all(d.reason == "fair" for d in plan.dispatched))
        self.assertEqual([d.slot for d in plan.dispatched], list(range(6)))

    def test_equal_weights_tie_break_by_name(self) -> None:
        tenants = [Tenant("b", 1, 5), Tenant("a", 1, 5)]
        plan = schedule_fair_share(tenants, items_for("a", 2) + items_for("b", 2), capacity=4, now=5)
        self.assertEqual([d.tenant for d in plan.dispatched], ["a", "b", "a", "b"])

    def test_existing_inflight_counts_toward_share(self) -> None:
        tenants = [Tenant("a", 1, 10, inflight=3), Tenant("b", 1, 10)]
        plan = schedule_fair_share(tenants, items_for("a", 5) + items_for("b", 5), capacity=4, now=10)
        self.assertEqual([d.tenant for d in plan.dispatched], ["b", "b", "b", "a"])

    def test_fifo_within_tenant(self) -> None:
        items = [WorkItem("late", "a", 5), WorkItem("b-id", "a", 1), WorkItem("a-id", "a", 1)]
        plan = schedule_fair_share([Tenant("a", 1, 5)], items, capacity=3, now=5)
        self.assertEqual([d.item_id for d in plan.dispatched], ["a-id", "b-id", "late"])

    def test_inflight_cap_is_respected(self) -> None:
        tenants = [Tenant("a", 10, 2, inflight=1), Tenant("b", 1, 3)]
        plan = schedule_fair_share(tenants, items_for("a", 5) + items_for("b", 5), capacity=10, now=10)
        self.assertEqual(plan.counts_by_tenant(), {"a": 1, "b": 3})
        self.assertEqual(plan.deferred, ("a-1", "a-2", "a-3", "a-4", "b-3", "b-4"))

    def test_tenant_at_cap_gets_nothing(self) -> None:
        tenants = [Tenant("a", 1, 0), Tenant("b", 1, 1, inflight=1)]
        plan = schedule_fair_share(tenants, items_for("a", 1) + items_for("b", 1), capacity=5, now=5)
        self.assertEqual(plan.dispatched, ())
        self.assertEqual(plan.deferred, ("a-0", "b-0"))

    def test_starvation_prevention(self) -> None:
        tenants = [Tenant("big", 100, 10), Tenant("small", 1, 10, inflight=1)]
        items = items_for("big", 5, start=5) + [WorkItem("old", "small", 0)]
        without = schedule_fair_share(tenants, items, capacity=2, now=10)
        self.assertEqual([d.item_id for d in without.dispatched], ["big-0", "big-1"])
        self.assertIn("old", without.deferred)

        plan = schedule_fair_share(tenants, items, capacity=2, now=10, starvation_age=10)
        self.assertEqual(
            plan.dispatched,
            (Dispatch(0, "old", "small", "starvation"), Dispatch(1, "big-0", "big", "fair")),
        )

    def test_starvation_age_boundary(self) -> None:
        tenants = [Tenant("big", 100, 10), Tenant("small", 1, 10, inflight=1)]
        items = [WorkItem("b", "big", 9), WorkItem("s", "small", 1)]
        below = schedule_fair_share(tenants, items, capacity=1, now=10, starvation_age=10)
        self.assertEqual(below.dispatched[0].item_id, "b")
        at = schedule_fair_share(tenants, items, capacity=1, now=11, starvation_age=10)
        self.assertEqual(at.dispatched[0], Dispatch(0, "s", "small", "starvation"))

    def test_starving_items_served_oldest_first_with_name_tie_break(self) -> None:
        tenants = [Tenant("a", 1, 5), Tenant("b", 1, 5), Tenant("c", 1, 5)]
        items = [WorkItem("c1", "c", 0), WorkItem("b1", "b", 1), WorkItem("a1", "a", 1)]
        plan = schedule_fair_share(tenants, items, capacity=3, now=10, starvation_age=1)
        self.assertEqual([d.item_id for d in plan.dispatched], ["c1", "a1", "b1"])
        self.assertTrue(all(d.reason == "starvation" for d in plan.dispatched))

    def test_starvation_does_not_bypass_inflight_cap(self) -> None:
        tenants = [Tenant("a", 1, 1, inflight=1), Tenant("b", 1, 5)]
        items = [WorkItem("old", "a", 0), WorkItem("new", "b", 9)]
        plan = schedule_fair_share(tenants, items, capacity=2, now=10, starvation_age=1)
        self.assertEqual([d.item_id for d in plan.dispatched], ["new"])
        self.assertEqual(plan.deferred, ("old",))

    def test_output_independent_of_input_order(self) -> None:
        tenants = [Tenant("a", 3, 4), Tenant("b", 2, 4), Tenant("c", 1, 4)]
        items = items_for("a", 6) + items_for("b", 6) + items_for("c", 6, start=2)
        forward = schedule_fair_share(tenants, items, capacity=9, now=20, starvation_age=15)
        backward = schedule_fair_share(reversed(tenants), reversed(items), capacity=9, now=20, starvation_age=15)
        self.assertEqual(forward, backward)

    def test_rejects_invalid_parameters(self) -> None:
        tenants = [Tenant("a", 1, 1)]
        cases = [
            {"capacity": -1, "now": 0},
            {"capacity": True, "now": 0},
            {"capacity": 1.0, "now": 0},
            {"capacity": 1, "now": -1},
            {"capacity": 1, "now": 0, "starvation_age": 0},
            {"capacity": 1, "now": 0, "starvation_age": "5"},
        ]
        for kwargs in cases:
            with self.subTest(kwargs=kwargs), self.assertRaises(FairShareError):
                schedule_fair_share(tenants, [], **kwargs)

    def test_rejects_inconsistent_records(self) -> None:
        cases = [
            ([Tenant("a", 1, 1), Tenant("a", 2, 2)], []),
            ([Tenant("a", 1, 1)], [WorkItem("x", "a", 0), WorkItem("x", "a", 1)]),
            ([Tenant("a", 1, 1)], [WorkItem("x", "ghost", 0)]),
            ([Tenant("a", 1, 1)], [WorkItem("x", "a", 11)]),
            ([{"name": "a"}], []),
            ([Tenant("a", 1, 1)], [("x", "a", 0)]),
        ]
        for tenants, items in cases:
            with self.subTest(tenants=tenants, items=items), self.assertRaises(FairShareError):
                schedule_fair_share(tenants, items, capacity=1, now=10)


if __name__ == "__main__":
    unittest.main()
