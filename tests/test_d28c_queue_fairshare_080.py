import unittest

from repo_ready.d28c_queue_fairshare_080 import (
    REASON_FAIR_SHARE,
    REASON_STARVATION,
    Dispatch,
    FairShareError,
    TenantConfig,
    WorkItem,
    plan_dispatch,
    work_items_from_records,
)


def items_for(tenant: str, count: int, enqueued_at: int = 100) -> list[WorkItem]:
    return [WorkItem(f"{tenant}-{i}", tenant, enqueued_at) for i in range(count)]


def plan(tenants, items, **overrides) -> tuple[Dispatch, ...]:
    kwargs = {"capacity": 10, "now": 100, "starvation_after": 50}
    kwargs.update(overrides)
    return plan_dispatch(tenants, items, **kwargs)


def tenants_of(dispatches) -> list[str]:
    return [d.tenant for d in dispatches]


class TestFairShare(unittest.TestCase):
    def test_weights_split_capacity_proportionally(self) -> None:
        tenants = [TenantConfig("a", 2, 10), TenantConfig("b", 1, 10)]
        result = plan(tenants, items_for("a", 10) + items_for("b", 10), capacity=6)
        self.assertEqual(tenants_of(result), ["a", "b", "a", "a", "b", "a"])
        self.assertEqual(tenants_of(result).count("a"), 4)
        self.assertTrue(all(d.reason == REASON_FAIR_SHARE for d in result))

    def test_equal_weights_round_robin_by_name(self) -> None:
        tenants = [TenantConfig("b", 1, 5), TenantConfig("a", 1, 5)]
        result = plan(tenants, items_for("a", 3) + items_for("b", 3), capacity=4)
        self.assertEqual(tenants_of(result), ["a", "b", "a", "b"])

    def test_existing_inflight_counts_toward_share(self) -> None:
        tenants = [TenantConfig("a", 1, 10), TenantConfig("b", 1, 10)]
        result = plan(tenants, items_for("a", 5) + items_for("b", 5), capacity=3, inflight={"a": 2})
        self.assertEqual(tenants_of(result), ["b", "b", "a"])

    def test_fifo_within_tenant(self) -> None:
        tenants = [TenantConfig("a", 1, 10)]
        items = [WorkItem("z", "a", 30), WorkItem("y", "a", 10), WorkItem("x", "a", 10)]
        result = plan(tenants, items)
        self.assertEqual([d.item_id for d in result], ["x", "y", "z"])

    def test_output_is_deterministic_regardless_of_input_order(self) -> None:
        tenants = [TenantConfig("a", 3, 4), TenantConfig("b", 2, 4), TenantConfig("c", 1, 4)]
        items = items_for("a", 4, 90) + items_for("b", 4, 80) + items_for("c", 4, 95)
        first = plan(tenants, items)
        self.assertEqual(first, plan(list(reversed(tenants)), list(reversed(items))))
        self.assertEqual(len(first), 10)


class TestInflightCaps(unittest.TestCase):
    def test_cap_limits_tenant_and_frees_capacity_for_others(self) -> None:
        tenants = [TenantConfig("a", 10, 2), TenantConfig("b", 1, 10)]
        result = plan(tenants, items_for("a", 5) + items_for("b", 5), capacity=5)
        self.assertEqual(tenants_of(result).count("a"), 2)
        self.assertEqual(tenants_of(result).count("b"), 3)

    def test_zero_cap_pauses_tenant(self) -> None:
        tenants = [TenantConfig("a", 1, 0), TenantConfig("b", 1, 1)]
        result = plan(tenants, items_for("a", 3, 0) + items_for("b", 3))
        self.assertEqual(tenants_of(result), ["b"])

    def test_inflight_above_cap_is_ineligible(self) -> None:
        tenants = [TenantConfig("a", 1, 2)]
        self.assertEqual(plan(tenants, items_for("a", 3), inflight={"a": 5}), ())

    def test_stops_when_all_tenants_capped(self) -> None:
        tenants = [TenantConfig("a", 1, 1), TenantConfig("b", 1, 1)]
        result = plan(tenants, items_for("a", 3) + items_for("b", 3), capacity=10)
        self.assertEqual(len(result), 2)


class TestStarvationPrevention(unittest.TestCase):
    def test_starving_item_jumps_ahead_of_fair_share(self) -> None:
        tenants = [TenantConfig("big", 100, 10), TenantConfig("small", 1, 10)]
        items = items_for("big", 5, 100) + [WorkItem("old", "small", 40)]
        result = plan(tenants, items, capacity=2, inflight={"small": 3})
        self.assertEqual(result[0], Dispatch("old", "small", REASON_STARVATION))
        self.assertEqual(result[1].reason, REASON_FAIR_SHARE)

    def test_threshold_boundary_is_inclusive(self) -> None:
        tenants = [TenantConfig("a", 10, 10), TenantConfig("b", 1, 10)]
        at_limit = plan(tenants, items_for("a", 1) + [WorkItem("b-0", "b", 50)], capacity=1, inflight={"b": 1})
        self.assertEqual(at_limit, (Dispatch("b-0", "b", REASON_STARVATION),))
        below = plan(tenants, items_for("a", 1) + [WorkItem("b-0", "b", 51)], capacity=1, inflight={"b": 1})
        self.assertEqual(below, (Dispatch("a-0", "a", REASON_FAIR_SHARE),))

    def test_oldest_starving_item_wins_with_name_tiebreak(self) -> None:
        tenants = [TenantConfig(name, 1, 5) for name in ("c", "b", "a")]
        items = [WorkItem("c1", "c", 10), WorkItem("b1", "b", 20), WorkItem("a1", "a", 20)]
        result = plan(tenants, items)
        self.assertEqual([d.item_id for d in result], ["c1", "a1", "b1"])
        self.assertTrue(all(d.reason == REASON_STARVATION for d in result))

    def test_starvation_still_respects_cap(self) -> None:
        tenants = [TenantConfig("a", 1, 1), TenantConfig("b", 1, 5)]
        items = items_for("a", 3, 0) + items_for("b", 2, 100)
        result = plan(tenants, items)
        self.assertEqual(tenants_of(result), ["a", "b", "b"])


class TestEmptyAndBoundaryInputs(unittest.TestCase):
    def test_no_tenants_or_items(self) -> None:
        self.assertEqual(plan([], []), ())
        self.assertEqual(plan([TenantConfig("a", 1, 1)], []), ())

    def test_zero_capacity(self) -> None:
        self.assertEqual(plan([TenantConfig("a", 1, 1)], items_for("a", 1), capacity=0), ())

    def test_item_enqueued_at_now_is_allowed(self) -> None:
        result = plan([TenantConfig("a", 1, 1)], [WorkItem("x", "a", 0)], now=0, starvation_after=1)
        self.assertEqual(result, (Dispatch("x", "a", REASON_FAIR_SHARE),))

    def test_accepts_generators(self) -> None:
        tenants = (t for t in [TenantConfig("a", 1, 2)])
        result = plan(tenants, iter(items_for("a", 2)))
        self.assertEqual(len(result), 2)


class TestValidation(unittest.TestCase):
    def test_rejects_bad_tenant_configs(self) -> None:
        bad = [
            ("", 1, 1),
            (" a", 1, 1),
            (3, 1, 1),
            ("a", 0, 1),
            ("a", 1.5, 1),
            ("a", True, 1),
            ("a", 1, -1),
            ("a", 1, None),
        ]
        for args in bad:
            with self.subTest(args=args), self.assertRaises(FairShareError):
                TenantConfig(*args)

    def test_rejects_bad_work_items(self) -> None:
        bad = [("", "a", 0), ("x", "", 0), ("x", "a", -1), ("x", "a", "1"), ("x", None, 0), ("x", "a", False)]
        for args in bad:
            with self.subTest(args=args), self.assertRaises(FairShareError):
                WorkItem(*args)

    def test_rejects_bad_parameters(self) -> None:
        tenants = [TenantConfig("a", 1, 1)]
        cases = [
            {"capacity": -1},
            {"capacity": 1.0},
            {"now": -1},
            {"starvation_after": 0},
            {"starvation_after": None},
            {"inflight": [("a", 1)]},
            {"inflight": {"ghost": 1}},
            {"inflight": {"a": -1}},
            {"inflight": {"a": True}},
        ]
        for kwargs in cases:
            with self.subTest(kwargs=kwargs), self.assertRaises(FairShareError):
                plan(tenants, [], **kwargs)

    def test_rejects_inconsistent_collections(self) -> None:
        a = TenantConfig("a", 1, 1)
        cases = [
            ([a, TenantConfig("a", 2, 2)], []),
            ([a, ("b", 1, 1)], []),
            ([a], [WorkItem("x", "a", 0), WorkItem("x", "a", 1)]),
            ([a], [WorkItem("x", "ghost", 0)]),
            ([a], [WorkItem("x", "a", 101)]),
            ([a], [{"item_id": "x", "tenant": "a", "enqueued_at": 0}]),
        ]
        for tenants, items in cases:
            with self.subTest(tenants=tenants, items=items), self.assertRaises(FairShareError):
                plan(tenants, items)


class TestWorkItemsFromRecords(unittest.TestCase):
    def test_converts_records(self) -> None:
        records = [{"item_id": "x", "tenant": "a", "enqueued_at": 5}]
        self.assertEqual(work_items_from_records(records), (WorkItem("x", "a", 5),))
        self.assertEqual(work_items_from_records([]), ())

    def test_rejects_malformed_records(self) -> None:
        cases = [
            "abc",
            {"item_id": "x"},
            [["x", "a", 0]],
            [{"item_id": "x", "tenant": "a"}],
            [{"item_id": "x", "tenant": "a", "enqueued_at": 0, "extra": 1}],
            [{"item_id": "x", "tenant": "a", "enqueued_at": "0"}],
        ]
        for records in cases:
            with self.subTest(records=records), self.assertRaises(FairShareError):
                work_items_from_records(records)


if __name__ == "__main__":
    unittest.main()
