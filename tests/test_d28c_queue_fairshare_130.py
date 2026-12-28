import dataclasses
import unittest

from repo_ready.d28c_queue_fairshare_130 import (
    Dispatch,
    FairShareError,
    SchedulePlan,
    Tenant,
    WorkItem,
    parse_work_items,
    schedule,
)


def items_for(tenant: str, count: int, enqueued_at: int = 0) -> list[WorkItem]:
    return [WorkItem(f"{tenant}{i}", tenant, enqueued_at) for i in range(1, count + 1)]


def ids(plan: SchedulePlan) -> list[str]:
    return [dispatch.item_id for dispatch in plan.dispatched]


class TestModels(unittest.TestCase):
    def test_defaults(self) -> None:
        self.assertEqual(Tenant("a"), Tenant("a", weight=1, max_inflight=1))
        self.assertEqual(WorkItem("x", "a").enqueued_at, 0)

    def test_models_are_frozen(self) -> None:
        with self.assertRaises(dataclasses.FrozenInstanceError):
            Tenant("a").weight = 2  # type: ignore[misc]
        with self.assertRaises(dataclasses.FrozenInstanceError):
            WorkItem("x", "a").tenant = "b"  # type: ignore[misc]

    def test_invalid_tenants(self) -> None:
        cases = [
            {"name": ""},
            {"name": "   "},
            {"name": 3},
            {"name": "a", "weight": 0},
            {"name": "a", "weight": -1},
            {"name": "a", "weight": 1.5},
            {"name": "a", "weight": True},
            {"name": "a", "max_inflight": 0},
            {"name": "a", "max_inflight": "2"},
        ]
        for kwargs in cases:
            with self.subTest(kwargs=kwargs), self.assertRaises(FairShareError):
                Tenant(**kwargs)

    def test_invalid_work_items(self) -> None:
        cases = [
            ("", "a", 0),
            ("x", "", 0),
            (None, "a", 0),
            ("x", "a", -1),
            ("x", "a", 1.0),
            ("x", "a", False),
        ]
        for args in cases:
            with self.subTest(args=args), self.assertRaises(FairShareError):
                WorkItem(*args)  # type: ignore[arg-type]

    def test_error_is_value_error(self) -> None:
        self.assertTrue(issubclass(FairShareError, ValueError))


class TestFairShare(unittest.TestCase):
    def test_empty_inputs(self) -> None:
        self.assertEqual(schedule([], [], capacity=5, now=0), SchedulePlan((), ()))
        self.assertEqual(schedule([Tenant("a")], [], capacity=5, now=0), SchedulePlan((), ()))

    def test_zero_capacity_defers_everything(self) -> None:
        plan = schedule([Tenant("a", max_inflight=5)], items_for("a", 2), capacity=0, now=0)
        self.assertEqual(plan, SchedulePlan((), ("a1", "a2")))

    def test_equal_weights_alternate_by_name(self) -> None:
        tenants = [Tenant("b", max_inflight=9), Tenant("a", max_inflight=9)]
        plan = schedule(tenants, items_for("b", 3) + items_for("a", 3), capacity=4, now=0)
        self.assertEqual(ids(plan), ["a1", "b1", "a2", "b2"])
        self.assertEqual(plan.deferred, ("b3", "a3"))
        self.assertTrue(all(d.reason == "fair_share" for d in plan.dispatched))

    def test_weights_split_slots_proportionally(self) -> None:
        tenants = [Tenant("a", weight=2, max_inflight=10), Tenant("b", weight=1, max_inflight=10)]
        plan = schedule(tenants, items_for("a", 6) + items_for("b", 6), capacity=6, now=0)
        self.assertEqual(ids(plan), ["a1", "b1", "a2", "a3", "b2", "a4"])

    def test_existing_inflight_lowers_priority(self) -> None:
        tenants = [Tenant("a", max_inflight=9), Tenant("b", max_inflight=9)]
        plan = schedule(
            tenants,
            items_for("a", 3) + items_for("b", 3),
            capacity=3,
            now=0,
            inflight={"a": 2},
        )
        self.assertEqual(ids(plan), ["b1", "b2", "a1"])

    def test_single_tenant_takes_all_slots(self) -> None:
        plan = schedule([Tenant("a", max_inflight=3)], items_for("a", 2), capacity=5, now=0)
        self.assertEqual(ids(plan), ["a1", "a2"])
        self.assertEqual(plan.deferred, ())

    def test_fifo_within_tenant_by_enqueue_time_then_input_order(self) -> None:
        items = [WorkItem("x", "a", 5), WorkItem("y", "a", 1), WorkItem("z", "a", 1)]
        plan = schedule([Tenant("a", max_inflight=3)], items, capacity=3, now=5)
        self.assertEqual(ids(plan), ["y", "z", "x"])

    def test_dispatch_records(self) -> None:
        plan = schedule([Tenant("a")], [WorkItem("x", "a")], capacity=1, now=0)
        self.assertEqual(plan.dispatched, (Dispatch("x", "a", "fair_share"),))


class TestInflightCaps(unittest.TestCase):
    def test_caps_limit_each_tenant(self) -> None:
        tenants = [Tenant("a", max_inflight=1), Tenant("b", max_inflight=2)]
        plan = schedule(tenants, items_for("a", 3) + items_for("b", 3), capacity=10, now=0)
        self.assertEqual(ids(plan), ["a1", "b1", "b2"])
        self.assertEqual(plan.deferred, ("a2", "a3", "b3"))

    def test_tenant_already_at_or_over_cap_is_skipped(self) -> None:
        tenants = [Tenant("a", max_inflight=2), Tenant("b", max_inflight=1)]
        for running in (2, 5):
            with self.subTest(running=running):
                plan = schedule(
                    tenants,
                    items_for("a", 2) + items_for("b", 1),
                    capacity=3,
                    now=0,
                    inflight={"a": running},
                )
                self.assertEqual(ids(plan), ["b1"])
                self.assertEqual(plan.deferred, ("a1", "a2"))

    def test_starved_tenant_at_cap_is_not_dispatched(self) -> None:
        tenants = [Tenant("a", max_inflight=1), Tenant("b", max_inflight=1)]
        items = [WorkItem("old", "a", 0), WorkItem("new", "b", 9)]
        plan = schedule(
            tenants, items, capacity=2, now=10, inflight={"a": 1}, starvation_after=5
        )
        self.assertEqual(plan.dispatched, (Dispatch("new", "b", "fair_share"),))
        self.assertEqual(plan.deferred, ("old",))


class TestStarvation(unittest.TestCase):
    def setUp(self) -> None:
        self.tenants = [Tenant("a", weight=10, max_inflight=5), Tenant("b", max_inflight=5)]
        self.items = [*items_for("a", 3, enqueued_at=10), WorkItem("b1", "b", 0)]

    def test_without_starvation_heavy_tenant_wins(self) -> None:
        plan = schedule(self.tenants, self.items, capacity=2, now=10, inflight={"b": 1})
        self.assertEqual(ids(plan), ["a1", "a2"])

    def test_starved_item_jumps_the_share(self) -> None:
        plan = schedule(
            self.tenants, self.items, capacity=2, now=10, inflight={"b": 1}, starvation_after=5
        )
        self.assertEqual(
            plan.dispatched,
            (Dispatch("b1", "b", "starvation"), Dispatch("a1", "a", "fair_share")),
        )
        self.assertEqual(plan.deferred, ("a2", "a3"))

    def test_threshold_boundary_is_inclusive(self) -> None:
        tenants = [Tenant("a"), Tenant("b")]
        for threshold, reason in ((4, "starvation"), (5, "starvation"), (6, "fair_share")):
            with self.subTest(threshold=threshold):
                plan = schedule(
                    tenants,
                    [WorkItem("x", "b", 0)],
                    capacity=1,
                    now=5,
                    starvation_after=threshold,
                )
                self.assertEqual(plan.dispatched[0].reason, reason)

    def test_starved_items_go_oldest_first_then_by_tenant_name(self) -> None:
        tenants = [Tenant(name) for name in ("d", "c", "b", "a")]
        items = [
            WorkItem("b-item", "b", 2),
            WorkItem("c-item", "c", 1),
            WorkItem("d-item", "d", 1),
            WorkItem("a-item", "a", 0),
        ]
        plan = schedule(tenants, items, capacity=4, now=10, starvation_after=1)
        self.assertEqual(ids(plan), ["a-item", "c-item", "d-item", "b-item"])
        self.assertTrue(all(d.reason == "starvation" for d in plan.dispatched))


class TestDeterminism(unittest.TestCase):
    def test_tenant_order_does_not_matter(self) -> None:
        tenants = [Tenant("a", weight=3, max_inflight=4), Tenant("b", weight=2, max_inflight=4)]
        items = items_for("a", 5) + items_for("b", 5)
        first = schedule(tenants, items, capacity=6, now=0)
        self.assertEqual(first, schedule(list(reversed(tenants)), items, capacity=6, now=0))
        self.assertEqual(first, schedule(tenants, items, capacity=6, now=0))

    def test_accepts_generators(self) -> None:
        plan = schedule(
            (t for t in [Tenant("a")]), (i for i in items_for("a", 1)), capacity=1, now=0
        )
        self.assertEqual(ids(plan), ["a1"])


class TestScheduleErrors(unittest.TestCase):
    def assert_rejected(self, message: str, **overrides: object) -> None:
        kwargs: dict[str, object] = {
            "tenants": [Tenant("a")],
            "items": [WorkItem("x", "a", 0)],
            "capacity": 1,
            "now": 0,
        }
        kwargs.update(overrides)
        with self.assertRaisesRegex(FairShareError, message):
            schedule(**kwargs)  # type: ignore[arg-type]

    def test_invalid_parameters(self) -> None:
        self.assert_rejected("capacity must be >= 0", capacity=-1)
        self.assert_rejected("capacity must be an integer", capacity=1.0)
        self.assert_rejected("now must be an integer", now=None)
        self.assert_rejected("now must be >= 0", now=-1)
        self.assert_rejected("starvation_after must be >= 1", starvation_after=0)
        self.assert_rejected("starvation_after must be an integer", starvation_after=True)

    def test_invalid_tenants(self) -> None:
        self.assert_rejected("Tenant instances", tenants=[{"name": "a"}])
        self.assert_rejected("duplicate tenant", tenants=[Tenant("a"), Tenant("a", weight=2)])

    def test_invalid_items(self) -> None:
        self.assert_rejected("WorkItem instances", items=[("x", "a", 0)])
        self.assert_rejected("duplicate item_id", items=[WorkItem("x", "a"), WorkItem("x", "a")])
        self.assert_rejected("unknown tenant: 'zz'", items=[WorkItem("x", "zz")])
        self.assert_rejected("enqueued after now", items=[WorkItem("x", "a", 1)])

    def test_invalid_inflight(self) -> None:
        self.assert_rejected("unknown tenant: 'zz'", inflight={"zz": 1})
        self.assert_rejected(r"inflight\['a'\] must be >= 0", inflight={"a": -1})
        self.assert_rejected(r"inflight\['a'\] must be an integer", inflight={"a": "1"})


class TestParseWorkItems(unittest.TestCase):
    def test_parses_records(self) -> None:
        records = [{"item_id": "x", "tenant": "a", "enqueued_at": 3}, {"item_id": "y", "tenant": "b"}]
        self.assertEqual(
            parse_work_items(records), (WorkItem("x", "a", 3), WorkItem("y", "b", 0))
        )

    def test_empty(self) -> None:
        self.assertEqual(parse_work_items([]), ())

    def test_malformed_records(self) -> None:
        cases = [
            ([["x", "a"]], "record 0 must be a mapping"),
            ([{"item_id": "x", "tenant": "a", "prio": 1}], r"record 0 has unknown keys: \['prio'\]"),
            ([{"item_id": "x"}], r"record 0 is missing keys: \['tenant'\]"),
            (
                [{"item_id": "x", "tenant": "a"}, {"item_id": "y", "tenant": "a", "enqueued_at": -2}],
                "record 1: enqueued_at must be >= 0",
            ),
            ([{"item_id": "", "tenant": "a"}], "record 0: item_id must be a non-empty string"),
        ]
        for records, message in cases:
            with self.subTest(records=records), self.assertRaisesRegex(FairShareError, message):
                parse_work_items(records)  # type: ignore[arg-type]


if __name__ == "__main__":
    unittest.main()
