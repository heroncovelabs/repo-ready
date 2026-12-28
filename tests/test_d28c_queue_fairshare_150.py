import dataclasses
import itertools
import unittest

from repo_ready.d28c_queue_fairshare_150 import (
    Dispatch,
    DispatchPlan,
    FairShareError,
    Tenant,
    WorkItem,
    plan_dispatch,
    work_items_from_records,
)


def make_items(tenant: str, count: int, enqueued_at: int = 0) -> list[WorkItem]:
    return [WorkItem(tenant, f"{tenant}-{i}", enqueued_at) for i in range(count)]


def plan(tenants, items, capacity=10, now=0, starvation_age=100, inflight=None) -> DispatchPlan:
    return plan_dispatch(
        tenants,
        items,
        capacity=capacity,
        now=now,
        starvation_age=starvation_age,
        inflight=inflight,
    )


class TestDataclasses(unittest.TestCase):
    def test_defaults_and_frozen(self) -> None:
        tenant = Tenant("a")
        self.assertEqual((tenant.weight, tenant.max_inflight), (1, 1))
        with self.assertRaises(dataclasses.FrozenInstanceError):
            tenant.weight = 2  # type: ignore[misc]

    def test_invalid_tenants(self) -> None:
        cases = [
            {"name": ""},
            {"name": "   "},
            {"name": 7},
            {"name": "a", "weight": 0},
            {"name": "a", "weight": -1},
            {"name": "a", "weight": 1.5},
            {"name": "a", "weight": True},
            {"name": "a", "max_inflight": -1},
            {"name": "a", "max_inflight": "2"},
        ]
        for kwargs in cases:
            with self.subTest(kwargs=kwargs), self.assertRaises(FairShareError):
                Tenant(**kwargs)  # type: ignore[arg-type]

    def test_invalid_work_items(self) -> None:
        cases = [
            ("", "x", 0),
            ("a", "", 0),
            ("a", None, 0),
            ("a", "x", -1),
            ("a", "x", 1.0),
            ("a", "x", False),
        ]
        for args in cases:
            with self.subTest(args=args), self.assertRaises(FairShareError):
                WorkItem(*args)  # type: ignore[arg-type]

    def test_error_is_value_error(self) -> None:
        self.assertTrue(issubclass(FairShareError, ValueError))


class TestRecords(unittest.TestCase):
    def test_parses_records(self) -> None:
        records = [{"tenant": "a", "item_id": "x", "enqueued_at": 3, "extra": "ignored"}]
        self.assertEqual(work_items_from_records(records), (WorkItem("a", "x", 3),))

    def test_empty_records(self) -> None:
        self.assertEqual(work_items_from_records([]), ())

    def test_missing_keys(self) -> None:
        with self.assertRaisesRegex(FairShareError, r"record 0 is missing item_id, enqueued_at"):
            work_items_from_records([{"tenant": "a"}])

    def test_non_mapping_record(self) -> None:
        with self.assertRaisesRegex(FairShareError, r"record 1 must be a mapping"):
            work_items_from_records([{"tenant": "a", "item_id": "x", "enqueued_at": 0}, ["a"]])  # type: ignore[list-item]

    def test_bad_field_value_names_record(self) -> None:
        with self.assertRaisesRegex(FairShareError, r"record 0: enqueued_at must be an integer"):
            work_items_from_records([{"tenant": "a", "item_id": "x", "enqueued_at": "soon"}])


class TestFairShare(unittest.TestCase):
    def test_empty_inputs(self) -> None:
        self.assertEqual(plan([], []), DispatchPlan((), ()))
        self.assertEqual(plan([Tenant("a")], []), DispatchPlan((), ()))

    def test_zero_capacity_dispatches_nothing(self) -> None:
        items = make_items("a", 2)
        result = plan([Tenant("a", max_inflight=5)], items, capacity=0)
        self.assertEqual(result.dispatched, ())
        self.assertEqual(result.waiting, tuple(items))

    def test_equal_weights_alternate_by_name(self) -> None:
        tenants = [Tenant("b", max_inflight=5), Tenant("a", max_inflight=5)]
        items = make_items("a", 3) + make_items("b", 3)
        result = plan(tenants, items, capacity=4)
        self.assertEqual(result.dispatched_ids, ("a-0", "b-0", "a-1", "b-1"))
        self.assertTrue(all(d.reason == "fair" for d in result.dispatched))
        self.assertEqual([i.item_id for i in result.waiting], ["a-2", "b-2"])

    def test_weights_split_capacity_proportionally(self) -> None:
        tenants = [Tenant("heavy", weight=3, max_inflight=10), Tenant("light", weight=1, max_inflight=10)]
        items = make_items("heavy", 10) + make_items("light", 10)
        result = plan(tenants, items, capacity=8)
        counts = {name: sum(d.item.tenant == name for d in result.dispatched) for name in ("heavy", "light")}
        self.assertEqual(counts, {"heavy": 6, "light": 2})

    def test_existing_inflight_counts_toward_share(self) -> None:
        tenants = [Tenant("a", max_inflight=5), Tenant("b", max_inflight=5)]
        items = make_items("a", 3) + make_items("b", 3)
        result = plan(tenants, items, capacity=2, inflight={"a": 2})
        self.assertEqual(result.dispatched_ids, ("b-0", "b-1"))

    def test_inflight_cap_limits_tenant(self) -> None:
        tenants = [Tenant("a", weight=10, max_inflight=2), Tenant("b", max_inflight=5)]
        items = make_items("a", 5) + make_items("b", 5)
        result = plan(tenants, items, capacity=6, inflight={"a": 1})
        self.assertEqual(sum(d.item.tenant == "a" for d in result.dispatched), 1)
        self.assertEqual(len(result.dispatched), 6)

    def test_paused_and_over_cap_tenants_are_ineligible(self) -> None:
        tenants = [Tenant("a", max_inflight=0), Tenant("b", max_inflight=1)]
        items = make_items("a", 2) + make_items("b", 2)
        result = plan(tenants, items, capacity=5, inflight={"b": 3})
        self.assertEqual(result.dispatched, ())
        self.assertEqual(len(result.waiting), 4)

    def test_capacity_exceeding_work_dispatches_everything(self) -> None:
        tenants = [Tenant("a", max_inflight=3)]
        result = plan(tenants, make_items("a", 2), capacity=100)
        self.assertEqual(result.dispatched_ids, ("a-0", "a-1"))
        self.assertEqual(result.waiting, ())

    def test_fifo_within_tenant_uses_enqueue_time_then_id(self) -> None:
        items = [WorkItem("a", "z", 1), WorkItem("a", "y", 2), WorkItem("a", "x", 1)]
        result = plan([Tenant("a", max_inflight=3)], items, now=5)
        self.assertEqual(result.dispatched_ids, ("x", "z", "y"))


class TestStarvation(unittest.TestCase):
    def test_starved_items_go_first(self) -> None:
        tenants = [Tenant("big", weight=100, max_inflight=10), Tenant("small", max_inflight=10)]
        items = make_items("big", 5, enqueued_at=90) + [WorkItem("small", "old", 0)]
        result = plan(tenants, items, capacity=1, now=100, starvation_age=50)
        self.assertEqual(result.dispatched, (Dispatch(WorkItem("small", "old", 0), "starved"),))

    def test_age_boundary_is_inclusive(self) -> None:
        tenants = [Tenant("a", weight=100, max_inflight=5), Tenant("b", max_inflight=5)]
        items = [WorkItem("a", "a1", 10), WorkItem("b", "edge", 0), WorkItem("b", "fresh", 1)]
        result = plan(tenants, items, capacity=1, now=10, starvation_age=10)
        self.assertEqual(result.dispatched, (Dispatch(WorkItem("b", "edge", 0), "starved"),))

    def test_starved_items_ordered_oldest_first(self) -> None:
        tenants = [Tenant("a", max_inflight=5), Tenant("b", max_inflight=5)]
        items = [WorkItem("b", "b-old", 1), WorkItem("a", "a-old", 2), WorkItem("a", "a-older", 1)]
        result = plan(tenants, items, capacity=2, now=50, starvation_age=10)
        self.assertEqual(result.dispatched_ids, ("a-older", "b-old"))
        self.assertEqual(result.waiting, (WorkItem("a", "a-old", 2),))

    def test_starvation_respects_inflight_cap(self) -> None:
        tenants = [Tenant("a", max_inflight=1), Tenant("b", max_inflight=5)]
        items = make_items("a", 3, enqueued_at=0) + [WorkItem("b", "b-new", 49)]
        result = plan(tenants, items, capacity=5, now=50, starvation_age=10)
        self.assertEqual(
            [(d.item.item_id, d.reason) for d in result.dispatched],
            [("a-0", "starved"), ("b-new", "fair")],
        )

    def test_remaining_capacity_after_starvation_is_fair(self) -> None:
        tenants = [Tenant("a", max_inflight=5), Tenant("b", max_inflight=5)]
        items = [WorkItem("a", "a-old", 0)] + make_items("a", 2, 95) + make_items("b", 2, 95)
        result = plan(tenants, items, capacity=3, now=100, starvation_age=50)
        self.assertEqual(
            [(d.item.item_id, d.reason) for d in result.dispatched],
            [("a-old", "starved"), ("b-0", "fair"), ("a-0", "fair")],
        )


class TestDeterminism(unittest.TestCase):
    def test_input_order_does_not_matter(self) -> None:
        tenants = [Tenant("a", 2, 3), Tenant("b", 1, 3), Tenant("c", 1, 1)]
        items = make_items("a", 3, 5) + make_items("b", 3, 0) + make_items("c", 2, 8)
        expected = plan(tenants, items, capacity=5, now=20, starvation_age=18)
        for t_perm in itertools.permutations(tenants):
            with self.subTest(tenants=[t.name for t in t_perm]):
                shuffled = list(reversed(items))
                self.assertEqual(plan(t_perm, shuffled, capacity=5, now=20, starvation_age=18), expected)

    def test_accepts_generators(self) -> None:
        result = plan((t for t in [Tenant("a")]), (i for i in make_items("a", 1)))
        self.assertEqual(result.dispatched_ids, ("a-0",))


class TestValidation(unittest.TestCase):
    def test_invalid_parameters(self) -> None:
        cases = [
            {"capacity": -1},
            {"capacity": 1.0},
            {"capacity": True},
            {"now": -1},
            {"starvation_age": 0},
            {"starvation_age": "5"},
        ]
        for overrides in cases:
            kwargs = {"capacity": 1, "now": 0, "starvation_age": 1, **overrides}
            with self.subTest(overrides=overrides), self.assertRaises(FairShareError):
                plan_dispatch([Tenant("a")], [], **kwargs)  # type: ignore[arg-type]

    def test_duplicate_tenant(self) -> None:
        with self.assertRaisesRegex(FairShareError, "duplicate tenant 'a'"):
            plan([Tenant("a"), Tenant("a", weight=2)], [])

    def test_non_tenant_entry(self) -> None:
        with self.assertRaisesRegex(FairShareError, "Tenant instances"):
            plan([{"name": "a"}], [])  # type: ignore[list-item]

    def test_non_item_entry(self) -> None:
        with self.assertRaisesRegex(FairShareError, "WorkItem instances"):
            plan([Tenant("a")], [("a", "x", 0)])  # type: ignore[list-item]

    def test_unknown_item_tenant(self) -> None:
        with self.assertRaisesRegex(FairShareError, "unknown tenant 'ghost'"):
            plan([Tenant("a")], [WorkItem("ghost", "x", 0)])

    def test_duplicate_item_id_across_tenants(self) -> None:
        with self.assertRaisesRegex(FairShareError, "duplicate item_id 'x'"):
            plan([Tenant("a"), Tenant("b")], [WorkItem("a", "x", 0), WorkItem("b", "x", 0)])

    def test_item_from_the_future(self) -> None:
        with self.assertRaisesRegex(FairShareError, "enqueued after now"):
            plan([Tenant("a")], [WorkItem("a", "x", 6)], now=5)

    def test_invalid_inflight(self) -> None:
        for inflight in ({"ghost": 1}, {"a": -1}, {"a": 1.5}, {"a": True}):
            with self.subTest(inflight=inflight), self.assertRaises(FairShareError):
                plan([Tenant("a")], [], inflight=inflight)  # type: ignore[arg-type]


if __name__ == "__main__":
    unittest.main()
