import unittest

from repo_ready.d28c_queue_fairshare_140 import (
    DEFAULT_MAX_WAIT,
    Dispatch,
    FairShareError,
    Schedule,
    Tenant,
    WorkItem,
    parse_work_items,
    schedule,
)


def make_items(tenant: str, count: int) -> list[WorkItem]:
    return [WorkItem(f"{tenant}{i}", tenant, i) for i in range(count)]


def tenant_order(result: Schedule) -> list[str]:
    return [d.tenant for d in result.dispatched]


class TestModels(unittest.TestCase):
    def test_defaults(self) -> None:
        self.assertEqual(Tenant("a"), Tenant("a", weight=1, max_inflight=1))
        self.assertEqual(WorkItem("x", "a").seq, 0)
        self.assertEqual(DEFAULT_MAX_WAIT, 8)

    def test_rejects_invalid_tenants(self) -> None:
        cases = [
            {"name": ""},
            {"name": "  "},
            {"name": " a"},
            {"name": 3},
            {"name": "a", "weight": 0},
            {"name": "a", "weight": -2},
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
            {"item_id": "", "tenant": "a"},
            {"item_id": None, "tenant": "a"},
            {"item_id": "x", "tenant": ""},
            {"item_id": "x", "tenant": "a", "seq": -1},
            {"item_id": "x", "tenant": "a", "seq": False},
            {"item_id": "x", "tenant": "a", "seq": 1.0},
        ]
        for kwargs in cases:
            with self.subTest(kwargs=kwargs), self.assertRaises(FairShareError):
                WorkItem(**kwargs)

    def test_error_is_value_error(self) -> None:
        self.assertTrue(issubclass(FairShareError, ValueError))


class TestParseWorkItems(unittest.TestCase):
    def test_parses_records(self) -> None:
        records = [{"item_id": "x", "tenant": "a", "seq": 4}, {"item_id": "y", "tenant": "b"}]
        self.assertEqual(parse_work_items(records), (WorkItem("x", "a", 4), WorkItem("y", "b", 0)))

    def test_empty_records(self) -> None:
        self.assertEqual(parse_work_items([]), ())

    def test_rejects_malformed_records(self) -> None:
        cases = [
            ([1], "record 0 must be a mapping"),
            ([{"item_id": "x"}], "record 0 is missing field(s): tenant"),
            ([{"item_id": "x", "tenant": "a", "prio": 1}], "record 0 has unknown field(s): prio"),
            ([{"item_id": "x", "tenant": "a"}, {"item_id": "y", "tenant": "a", "seq": "1"}], "record 1: seq"),
        ]
        for records, message in cases:
            with self.subTest(records=records), self.assertRaises(FairShareError) as ctx:
                parse_work_items(records)
            self.assertIn(message, str(ctx.exception))

    def test_rejects_non_iterable(self) -> None:
        for records in ("abc", b"abc", None, 5):
            with self.subTest(records=records), self.assertRaises(FairShareError):
                parse_work_items(records)


class TestScheduleHappyPath(unittest.TestCase):
    def test_equal_weights_alternate(self) -> None:
        tenants = [Tenant("b", max_inflight=5), Tenant("a", max_inflight=5)]
        result = schedule(tenants, make_items("a", 2) + make_items("b", 2), 4)
        self.assertEqual(
            result.dispatched,
            (
                Dispatch(0, "a0", "a", False),
                Dispatch(1, "b0", "b", False),
                Dispatch(2, "a1", "a", False),
                Dispatch(3, "b1", "b", False),
            ),
        )
        self.assertEqual(result.pending, ())
        self.assertEqual(result.inflight, (("a", 2), ("b", 2)))

    def test_weights_set_the_share(self) -> None:
        tenants = [Tenant("a", weight=3, max_inflight=10), Tenant("b", weight=1, max_inflight=10)]
        result = schedule(tenants, make_items("a", 8) + make_items("b", 4), 8, max_wait=100)
        self.assertEqual(tenant_order(result), ["a", "b", "a", "a", "a", "b", "a", "a"])
        self.assertEqual(result.inflight, (("a", 6), ("b", 2)))
        self.assertEqual(result.pending, ("a6", "a7", "b2", "b3"))

    def test_queue_order_uses_seq_then_item_id(self) -> None:
        items = [WorkItem("z", "a", 0), WorkItem("late", "a", 9), WorkItem("m", "a", 0)]
        result = schedule([Tenant("a", max_inflight=3)], items, 3)
        self.assertEqual([d.item_id for d in result.dispatched], ["m", "z", "late"])

    def test_existing_inflight_counts_toward_share(self) -> None:
        tenants = [Tenant("a", max_inflight=5), Tenant("b", max_inflight=5)]
        result = schedule(tenants, make_items("a", 3) + make_items("b", 3), 3, inflight={"a": 2})
        self.assertEqual(tenant_order(result), ["b", "b", "a"])
        self.assertEqual(result.inflight, (("a", 3), ("b", 2)))

    def test_is_deterministic_regardless_of_input_order(self) -> None:
        tenants = [Tenant("a", 2, 4), Tenant("b", 1, 4), Tenant("c", 1, 4)]
        items = make_items("a", 4) + make_items("b", 4) + make_items("c", 4)
        first = schedule(tenants, items, 9)
        second = schedule(list(reversed(tenants)), list(reversed(items)), 9)
        self.assertEqual(first, second)


class TestInflightCaps(unittest.TestCase):
    def test_cap_limits_dispatch_and_leaves_pending(self) -> None:
        tenants = [Tenant("a", weight=10, max_inflight=1), Tenant("b", max_inflight=2)]
        result = schedule(tenants, make_items("a", 3) + make_items("b", 3), 10)
        self.assertEqual(tenant_order(result), ["a", "b", "b"])
        self.assertEqual(result.pending, ("a1", "a2", "b2"))
        self.assertEqual(result.inflight, (("a", 1), ("b", 2)))

    def test_tenant_already_at_or_over_cap_is_blocked(self) -> None:
        tenants = [Tenant("a", max_inflight=2), Tenant("b", max_inflight=2)]
        result = schedule(tenants, make_items("a", 2) + make_items("b", 1), 5, inflight={"a": 3})
        self.assertEqual(tenant_order(result), ["b"])
        self.assertEqual(result.pending, ("a0", "a1"))
        self.assertEqual(result.inflight, (("a", 3), ("b", 1)))

    def test_capacity_limits_total_dispatch(self) -> None:
        tenants = [Tenant("a", max_inflight=9), Tenant("b", max_inflight=9)]
        result = schedule(tenants, make_items("a", 5) + make_items("b", 5), 3)
        self.assertEqual(len(result.dispatched), 3)
        self.assertEqual([d.slot for d in result.dispatched], [0, 1, 2])
        self.assertEqual(len(result.pending), 7)


class TestStarvationPrevention(unittest.TestCase):
    def setUp(self) -> None:
        self.tenants = [Tenant("a", weight=100, max_inflight=20), Tenant("b", max_inflight=20)]
        self.items = make_items("a", 10) + make_items("b", 3)

    def test_low_weight_tenant_is_boosted_after_max_wait(self) -> None:
        result = schedule(self.tenants, self.items, 6, max_wait=2)
        self.assertEqual(tenant_order(result), ["a", "b", "a", "a", "b", "a"])
        self.assertEqual([d.boosted for d in result.dispatched], [False, False, False, False, True, False])

    def test_without_boost_heavy_tenant_dominates(self) -> None:
        result = schedule(self.tenants, self.items, 6, max_wait=100)
        self.assertEqual(tenant_order(result), ["a", "b", "a", "a", "a", "a"])
        self.assertFalse(any(d.boosted for d in result.dispatched))

    def test_max_wait_one_round_robins(self) -> None:
        tenants = [Tenant("a", 5, 9), Tenant("b", 1, 9), Tenant("c", 1, 9)]
        items = make_items("a", 3) + make_items("b", 3) + make_items("c", 3)
        result = schedule(tenants, items, 6, max_wait=1)
        self.assertEqual(tenant_order(result), ["a", "b", "c", "a", "b", "c"])

    def test_boost_after_other_tenant_drains(self) -> None:
        tenants = [Tenant("a", 50, 20), Tenant("b", 1, 20), Tenant("c", 1, 20)]
        items = make_items("a", 10) + make_items("b", 1) + make_items("c", 5)
        result = schedule(tenants, items, 7, max_wait=3)
        self.assertEqual(tenant_order(result), ["a", "b", "c", "a", "a", "a", "c"])
        self.assertEqual([d.slot for d in result.dispatched if d.boosted], [6])


class TestEmptyAndBoundaryInputs(unittest.TestCase):
    def test_empty_inputs(self) -> None:
        self.assertEqual(schedule([], [], 5), Schedule((), (), ()))
        result = schedule([Tenant("a")], [], 5)
        self.assertEqual(result, Schedule((), (), (("a", 0),)))

    def test_zero_capacity_dispatches_nothing(self) -> None:
        result = schedule([Tenant("a")], make_items("a", 2), 0)
        self.assertEqual(result.dispatched, ())
        self.assertEqual(result.pending, ("a0", "a1"))

    def test_accepts_generators(self) -> None:
        result = schedule((t for t in [Tenant("a")]), (i for i in make_items("a", 1)), 1)
        self.assertEqual(tenant_order(result), ["a"])


class TestScheduleValidation(unittest.TestCase):
    def test_rejects_bad_parameters(self) -> None:
        tenants = [Tenant("a")]
        cases = [
            {"capacity": -1},
            {"capacity": 1.0},
            {"capacity": True},
            {"capacity": 1, "max_wait": 0},
            {"capacity": 1, "max_wait": None},
            {"capacity": 1, "inflight": [("a", 1)]},
            {"capacity": 1, "inflight": {"zz": 1}},
            {"capacity": 1, "inflight": {"a": -1}},
            {"capacity": 1, "inflight": {"a": "1"}},
        ]
        for kwargs in cases:
            with self.subTest(kwargs=kwargs), self.assertRaises(FairShareError):
                schedule(tenants, [], **kwargs)

    def test_rejects_bad_tenants_and_items(self) -> None:
        cases = [
            ([Tenant("a"), Tenant("a", weight=2)], [], "duplicate tenant 'a'"),
            (["a"], [], "Tenant instances"),
            ([Tenant("a")], [{"item_id": "x", "tenant": "a"}], "WorkItem instances"),
            ([Tenant("a")], [WorkItem("x", "a"), WorkItem("x", "a", 1)], "duplicate item_id 'x'"),
            ([Tenant("a")], [WorkItem("x", "b")], "unknown tenant 'b'"),
        ]
        for tenants, items, message in cases:
            with self.subTest(message=message), self.assertRaises(FairShareError) as ctx:
                schedule(tenants, items, 1)
            self.assertIn(message, str(ctx.exception))


if __name__ == "__main__":
    unittest.main()
