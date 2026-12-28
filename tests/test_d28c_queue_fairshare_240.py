import unittest

from repo_ready.d28c_queue_fairshare_240 import (
    REASON_FAIR,
    REASON_STARVED,
    Dispatch,
    FairShareError,
    Tenant,
    WorkItem,
    parse_work_items,
    schedule,
)


def items_for(tenant: str, count: int, enqueued_at: int = 0) -> list[WorkItem]:
    return [WorkItem(f"{tenant}{i}", tenant, enqueued_at) for i in range(count)]


def order(dispatches: list[Dispatch]) -> list[str]:
    return [dispatch.item_id for dispatch in dispatches]


class TestDataclasses(unittest.TestCase):
    def test_defaults(self) -> None:
        self.assertEqual(Tenant("a"), Tenant("a", weight=1, max_inflight=1))
        self.assertEqual(WorkItem("x", "a").enqueued_at, 0)

    def test_rejects_invalid_tenants(self) -> None:
        cases = [
            {"name": ""},
            {"name": "  "},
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

    def test_rejects_invalid_items(self) -> None:
        cases = [
            ("", "a", 0),
            (None, "a", 0),
            ("x", "", 0),
            ("x", "a", -1),
            ("x", "a", 1.0),
            ("x", "a", False),
        ]
        for args in cases:
            with self.subTest(args=args), self.assertRaises(FairShareError):
                WorkItem(*args)


class TestParseWorkItems(unittest.TestCase):
    def test_builds_items(self) -> None:
        records = [{"item_id": "x", "tenant": "a", "enqueued_at": 3}, {"item_id": "y", "tenant": "b"}]
        self.assertEqual(parse_work_items(records), [WorkItem("x", "a", 3), WorkItem("y", "b", 0)])

    def test_empty(self) -> None:
        self.assertEqual(parse_work_items([]), [])

    def test_rejects_malformed_records(self) -> None:
        cases = [
            "not records",
            {"item_id": "x", "tenant": "a"},
            [["item_id", "x"]],
            [{"item_id": "x"}],
            [{"tenant": "a"}],
            [{"item_id": "x", "tenant": "a", "priority": 1}],
            [{"item_id": "x", "tenant": "a", "enqueued_at": "soon"}],
        ]
        for records in cases:
            with self.subTest(records=records), self.assertRaises(FairShareError):
                parse_work_items(records)


class TestSchedule(unittest.TestCase):
    def test_empty_inputs(self) -> None:
        self.assertEqual(schedule([], [], slots=5), [])
        self.assertEqual(schedule([Tenant("a")], [], slots=5), [])

    def test_zero_slots(self) -> None:
        self.assertEqual(schedule([Tenant("a")], items_for("a", 2), slots=0), [])

    def test_weighted_interleaving(self) -> None:
        tenants = [Tenant("a", weight=2, max_inflight=10), Tenant("b", weight=1, max_inflight=10)]
        result = schedule(tenants, items_for("a", 4) + items_for("b", 3), slots=7)
        self.assertEqual(order(result), ["a0", "a1", "b0", "a2", "a3", "b1", "b2"])
        self.assertEqual([d.slot for d in result], list(range(7)))
        self.assertTrue(all(d.reason == REASON_FAIR for d in result))

    def test_equal_weights_alternate_by_name(self) -> None:
        tenants = [Tenant("b", max_inflight=5), Tenant("a", max_inflight=5)]
        result = schedule(tenants, items_for("b", 2) + items_for("a", 2), slots=4)
        self.assertEqual(order(result), ["a0", "b0", "a1", "b1"])

    def test_fifo_within_tenant(self) -> None:
        tenants = [Tenant("a", max_inflight=3)]
        items = [WorkItem("late", "a", 5), WorkItem("z-early", "a", 1), WorkItem("a-early", "a", 1)]
        result = schedule(tenants, items, slots=3, now=5)
        self.assertEqual(order(result), ["a-early", "z-early", "late"])

    def test_inflight_cap_limits_dispatch(self) -> None:
        tenants = [Tenant("a", weight=5, max_inflight=2), Tenant("b", max_inflight=1)]
        result = schedule(tenants, items_for("a", 5) + items_for("b", 5), slots=10)
        self.assertEqual(order(result), ["a0", "a1", "b0"])

    def test_existing_inflight_counts_toward_cap_and_share(self) -> None:
        tenants = [Tenant("a", max_inflight=2), Tenant("b", max_inflight=2)]
        items = items_for("a", 2) + items_for("b", 2)
        result = schedule(tenants, items, slots=4, inflight={"a": 1})
        self.assertEqual(order(result), ["b0", "a0", "b1"])
        full = schedule(tenants, items, slots=4, inflight={"a": 2, "b": 2})
        self.assertEqual(full, [])

    def test_starvation_preempts_weight(self) -> None:
        tenants = [Tenant("a", weight=10, max_inflight=5), Tenant("b", weight=1, max_inflight=5)]
        items = items_for("a", 3, enqueued_at=9) + [WorkItem("old", "b", 0)]
        result = schedule(tenants, items, slots=4, now=10, starvation_age=5)
        self.assertEqual(result[0], Dispatch(slot=0, item_id="old", tenant="b", reason=REASON_STARVED))
        self.assertEqual(order(result[1:]), ["a0", "a1", "a2"])
        self.assertTrue(all(d.reason == REASON_FAIR for d in result[1:]))

    def test_starvation_threshold_is_inclusive(self) -> None:
        tenants = [Tenant("a", weight=10), Tenant("b")]
        items = [WorkItem("a0", "a", 10), WorkItem("b0", "b", 5)]
        at_threshold = schedule(tenants, items, slots=1, now=10, starvation_age=5)
        below = schedule(tenants, items, slots=1, now=10, starvation_age=6)
        self.assertEqual((at_threshold[0].item_id, at_threshold[0].reason), ("b0", REASON_STARVED))
        self.assertEqual((below[0].item_id, below[0].reason), ("a0", REASON_FAIR))

    def test_starvation_disabled_by_default(self) -> None:
        tenants = [Tenant("a", weight=10), Tenant("b")]
        items = [WorkItem("a0", "a", 100), WorkItem("b0", "b", 0)]
        self.assertEqual(order(schedule(tenants, items, slots=1, now=100)), ["a0"])

    def test_starved_tenant_at_cap_is_skipped(self) -> None:
        tenants = [Tenant("a"), Tenant("b")]
        items = [WorkItem("a0", "a", 0), WorkItem("b0", "b", 9)]
        result = schedule(tenants, items, slots=2, now=10, starvation_age=5, inflight={"a": 1})
        self.assertEqual(result, [Dispatch(slot=0, item_id="b0", tenant="b", reason=REASON_FAIR)])

    def test_deterministic_regardless_of_input_order(self) -> None:
        tenants = [Tenant("a", weight=3, max_inflight=4), Tenant("b", weight=2, max_inflight=4), Tenant("c")]
        items = items_for("a", 4) + items_for("b", 4) + items_for("c", 2, enqueued_at=1)
        expected = schedule(tenants, items, slots=8, now=4, starvation_age=3)
        again = schedule(list(reversed(tenants)), list(reversed(items)), slots=8, now=4, starvation_age=3)
        self.assertEqual(expected, again)

    def test_accepts_generators(self) -> None:
        result = schedule((t for t in [Tenant("a", max_inflight=2)]), iter(items_for("a", 2)), slots=2)
        self.assertEqual(order(result), ["a0", "a1"])

    def test_rejects_invalid_parameters(self) -> None:
        tenants = [Tenant("a", max_inflight=2)]
        items = items_for("a", 1)
        cases = [
            {"slots": -1},
            {"slots": 1.0},
            {"slots": True},
            {"slots": 1, "now": -1},
            {"slots": 1, "starvation_age": 0},
            {"slots": 1, "starvation_age": "5"},
            {"slots": 1, "inflight": [("a", 1)]},
            {"slots": 1, "inflight": {"ghost": 1}},
            {"slots": 1, "inflight": {"a": -1}},
            {"slots": 1, "inflight": {"a": 3}},
        ]
        for kwargs in cases:
            with self.subTest(kwargs=kwargs), self.assertRaises(FairShareError):
                schedule(tenants, items, **kwargs)

    def test_rejects_malformed_tenants_and_items(self) -> None:
        cases = [
            ([Tenant("a"), Tenant("a")], []),
            ([{"name": "a"}], []),
            ([Tenant("a")], [{"item_id": "x", "tenant": "a"}]),
            ([Tenant("a")], [WorkItem("x", "a"), WorkItem("x", "a")]),
            ([Tenant("a")], [WorkItem("x", "ghost")]),
            ([Tenant("a")], [WorkItem("x", "a", 5)]),
        ]
        for tenants, items in cases:
            with self.subTest(tenants=tenants, items=items), self.assertRaises(FairShareError):
                schedule(tenants, items, slots=1, now=1)


if __name__ == "__main__":
    unittest.main()
