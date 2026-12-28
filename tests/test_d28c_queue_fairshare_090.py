import dataclasses
import unittest

from repo_ready.d28c_queue_fairshare_090 import (
    Dispatch,
    FairShareError,
    Schedule,
    Tenant,
    WorkItem,
    parse_work_items,
    schedule_fair_share,
)


def items_for(tenant_id: str, count: int, enqueued_at: int = 100) -> list[WorkItem]:
    return [WorkItem(f"{tenant_id}{i}", tenant_id, enqueued_at) for i in range(count)]


def run(tenants, items, slots=10, now=100, starvation_age=1000, inflight=None) -> Schedule:
    return schedule_fair_share(
        tenants, items, slots=slots, now=now, starvation_age=starvation_age, inflight=inflight
    )


def tenant_order(schedule: Schedule) -> list[str]:
    return [d.tenant_id for d in schedule.dispatched]


class TestFairShare(unittest.TestCase):
    def test_weighted_interleaving(self) -> None:
        tenants = [Tenant("a", weight=2, max_inflight=10), Tenant("b", weight=1, max_inflight=10)]
        schedule = run(tenants, items_for("a", 5) + items_for("b", 5), slots=6)
        self.assertEqual(tenant_order(schedule), ["a", "b", "a", "a", "b", "a"])
        self.assertTrue(all(d.reason == "fair_share" for d in schedule.dispatched))
        self.assertEqual(schedule.inflight, (("a", 4), ("b", 2)))
        self.assertEqual(schedule.remaining, ("a4", "b2", "b3", "b4"))

    def test_equal_weights_tie_break_by_tenant_id(self) -> None:
        tenants = [Tenant("b", max_inflight=5), Tenant("a", max_inflight=5)]
        schedule = run(tenants, items_for("a", 2) + items_for("b", 2))
        self.assertEqual(tenant_order(schedule), ["a", "b", "a", "b"])

    def test_inflight_cap_limits_tenant(self) -> None:
        tenants = [Tenant("a", weight=5, max_inflight=1), Tenant("b", max_inflight=3)]
        schedule = run(tenants, items_for("a", 3) + items_for("b", 5))
        self.assertEqual(tenant_order(schedule), ["a", "b", "b", "b"])
        self.assertEqual(schedule.inflight, (("a", 1), ("b", 3)))
        self.assertEqual(schedule.remaining, ("a1", "a2", "b3", "b4"))

    def test_existing_inflight_counts_toward_share_and_cap(self) -> None:
        tenants = [Tenant("a", max_inflight=3), Tenant("b", max_inflight=3)]
        schedule = run(tenants, items_for("a", 3) + items_for("b", 3), slots=3, inflight={"a": 2})
        self.assertEqual(tenant_order(schedule), ["b", "b", "a"])
        self.assertEqual(schedule.inflight, (("a", 3), ("b", 2)))

    def test_tenant_at_cap_is_skipped(self) -> None:
        tenants = [Tenant("a", max_inflight=2), Tenant("b", max_inflight=1)]
        schedule = run(tenants, items_for("a", 2) + items_for("b", 2), inflight={"b": 1})
        self.assertEqual(tenant_order(schedule), ["a", "a"])

    def test_fifo_within_tenant_with_item_id_tie_break(self) -> None:
        tenants = [Tenant("a", max_inflight=4)]
        items = [
            WorkItem("late", "a", 50),
            WorkItem("y", "a", 10),
            WorkItem("x", "a", 10),
            WorkItem("first", "a", 5),
        ]
        schedule = run(tenants, items)
        self.assertEqual([d.item_id for d in schedule.dispatched], ["first", "x", "y", "late"])

    def test_dispatch_records(self) -> None:
        schedule = run([Tenant("a")], [WorkItem("job", "a", 100)])
        self.assertEqual(schedule.dispatched, (Dispatch("job", "a", "fair_share"),))
        self.assertEqual(schedule.remaining, ())


class TestStarvation(unittest.TestCase):
    def test_old_item_jumps_ahead_of_heavier_tenant(self) -> None:
        tenants = [Tenant("big", weight=10, max_inflight=5), Tenant("small", max_inflight=5)]
        items = items_for("big", 3) + [WorkItem("old", "small", 10)]
        schedule = run(tenants, items, slots=2, starvation_age=50)
        self.assertEqual(
            schedule.dispatched,
            (Dispatch("old", "small", "starvation"), Dispatch("big0", "big", "fair_share")),
        )

    def test_threshold_boundary(self) -> None:
        tenants = [Tenant("big", weight=10), Tenant("small")]
        items = [WorkItem("b", "big", 100), WorkItem("s", "small", 50)]
        at_threshold = run(tenants, items, slots=1, starvation_age=50)
        self.assertEqual(at_threshold.dispatched, (Dispatch("s", "small", "starvation"),))
        below = run(tenants, items, slots=1, starvation_age=51)
        self.assertEqual(below.dispatched, (Dispatch("b", "big", "fair_share"),))

    def test_oldest_starving_item_first_across_tenants(self) -> None:
        tenants = [Tenant("a"), Tenant("b"), Tenant("c")]
        items = [WorkItem("a1", "a", 30), WorkItem("b1", "b", 10), WorkItem("c1", "c", 10)]
        schedule = run(tenants, items, starvation_age=5)
        self.assertEqual([d.item_id for d in schedule.dispatched], ["b1", "c1", "a1"])
        self.assertTrue(all(d.reason == "starvation" for d in schedule.dispatched))

    def test_starvation_respects_inflight_cap(self) -> None:
        tenants = [Tenant("a", max_inflight=1), Tenant("b")]
        items = [WorkItem("old", "a", 0), WorkItem("new", "b", 100)]
        schedule = run(tenants, items, starvation_age=10, inflight={"a": 1})
        self.assertEqual(schedule.dispatched, (Dispatch("new", "b", "fair_share"),))
        self.assertEqual(schedule.remaining, ("old",))


class TestEdgeCases(unittest.TestCase):
    def test_empty_inputs(self) -> None:
        self.assertEqual(run([], []), Schedule((), (), ()))

    def test_tenants_without_items(self) -> None:
        schedule = run([Tenant("b"), Tenant("a")], [], inflight={"a": 1})
        self.assertEqual(schedule, Schedule((), (), (("a", 1), ("b", 0))))

    def test_zero_slots_dispatches_nothing(self) -> None:
        items = [WorkItem("z", "a", 5), WorkItem("y", "a", 5), WorkItem("x", "a", 1)]
        schedule = run([Tenant("a")], items, slots=0)
        self.assertEqual(schedule.dispatched, ())
        self.assertEqual(schedule.remaining, ("x", "y", "z"))

    def test_slots_exceeding_capacity(self) -> None:
        tenants = [Tenant("a", max_inflight=2), Tenant("b", max_inflight=1)]
        schedule = run(tenants, items_for("a", 1) + items_for("b", 1), slots=100)
        self.assertEqual(len(schedule.dispatched), 2)

    def test_item_enqueued_at_now_is_allowed(self) -> None:
        schedule = run([Tenant("a")], [WorkItem("x", "a", 0)], now=0, starvation_age=1)
        self.assertEqual(schedule.dispatched, (Dispatch("x", "a", "fair_share"),))

    def test_input_order_does_not_change_result(self) -> None:
        tenants = [Tenant("a", 3, 4), Tenant("b", 2, 4), Tenant("c", 1, 4)]
        items = items_for("a", 4, 90) + items_for("b", 4, 40) + items_for("c", 4, 95)
        first = run(tenants, items, slots=8, starvation_age=55)
        second = run(list(reversed(tenants)), list(reversed(items)), slots=8, starvation_age=55)
        self.assertEqual(first, second)
        self.assertEqual(first, run(tenants, items, slots=8, starvation_age=55))

    def test_accepts_generators(self) -> None:
        schedule = run((t for t in [Tenant("a")]), (i for i in items_for("a", 1)))
        self.assertEqual(len(schedule.dispatched), 1)

    def test_results_are_frozen(self) -> None:
        schedule = run([], [])
        with self.assertRaises(dataclasses.FrozenInstanceError):
            schedule.remaining = ("x",)  # type: ignore[misc]
        with self.assertRaises(dataclasses.FrozenInstanceError):
            Tenant("a").weight = 2  # type: ignore[misc]


class TestParseWorkItems(unittest.TestCase):
    def test_happy_path(self) -> None:
        records = [{"item_id": "x", "tenant_id": "a", "enqueued_at": 3}]
        self.assertEqual(parse_work_items(records), (WorkItem("x", "a", 3),))

    def test_empty(self) -> None:
        self.assertEqual(parse_work_items([]), ())

    def test_malformed_records(self) -> None:
        cases = [
            (["not a mapping"], "record 0 must be a mapping"),
            ([{"item_id": "x", "tenant_id": "a"}], "record 0 is missing enqueued_at"),
            (
                [{"item_id": "x", "tenant_id": "a", "enqueued_at": 0, "prio": 1}],
                "record 0 has unknown field(s) prio",
            ),
            (
                [
                    {"item_id": "x", "tenant_id": "a", "enqueued_at": 0},
                    {"item_id": "y", "tenant_id": "a", "enqueued_at": "1"},
                ],
                "record 1: enqueued_at must be an integer",
            ),
        ]
        for records, message in cases:
            with self.subTest(message=message):
                with self.assertRaises(FairShareError) as ctx:
                    parse_work_items(records)  # type: ignore[arg-type]
                self.assertEqual(str(ctx.exception), message)


class TestValidation(unittest.TestCase):
    def assert_error(self, message: str, func, *args, **kwargs) -> None:
        with self.assertRaises(FairShareError) as ctx:
            func(*args, **kwargs)
        self.assertEqual(str(ctx.exception), message)
        self.assertIsInstance(ctx.exception, ValueError)

    def test_invalid_tenant_fields(self) -> None:
        self.assert_error("tenant_id must be a non-empty string", Tenant, " ")
        self.assert_error("tenant_id must be a non-empty string", Tenant, None)
        self.assert_error("weight must be >= 1", Tenant, "a", 0)
        self.assert_error("weight must be an integer", Tenant, "a", 1.5)
        self.assert_error("weight must be an integer", Tenant, "a", True)
        self.assert_error("max_inflight must be >= 1", Tenant, "a", 1, 0)

    def test_invalid_work_item_fields(self) -> None:
        self.assert_error("item_id must be a non-empty string", WorkItem, "", "a")
        self.assert_error("tenant_id must be a non-empty string", WorkItem, "x", 7)
        self.assert_error("enqueued_at must be >= 0", WorkItem, "x", "a", -1)

    def test_invalid_parameters(self) -> None:
        self.assert_error("slots must be >= 0", run, [], [], slots=-1)
        self.assert_error("slots must be an integer", run, [], [], slots=False)
        self.assert_error("now must be >= 0", run, [], [], now=-5)
        self.assert_error("starvation_age must be >= 1", run, [], [], starvation_age=0)

    def test_invalid_collections(self) -> None:
        a = Tenant("a")
        self.assert_error("duplicate tenant_id 'a'", run, [a, Tenant("a", 2)], [])
        self.assert_error("tenants must contain only Tenant instances", run, ["a"], [])
        self.assert_error("items must contain only WorkItem instances", run, [a], [{"item_id": "x"}])
        self.assert_error(
            "duplicate item_id 'x'", run, [a], [WorkItem("x", "a"), WorkItem("x", "a", 1)]
        )
        self.assert_error("item 'x' has unknown tenant 'b'", run, [a], [WorkItem("x", "b")])
        self.assert_error("item 'x' is enqueued after now", run, [a], [WorkItem("x", "a", 101)])

    def test_invalid_inflight(self) -> None:
        tenants = [Tenant("a", max_inflight=2)]
        self.assert_error(
            "inflight must be a mapping of tenant_id to count", run, tenants, [], inflight=[1]
        )
        self.assert_error("inflight has unknown tenant 'b'", run, tenants, [], inflight={"b": 0})
        self.assert_error("inflight['a'] must be >= 0", run, tenants, [], inflight={"a": -1})
        self.assert_error("inflight['a'] must be an integer", run, tenants, [], inflight={"a": 1.0})
        self.assert_error("inflight['a'] exceeds max_inflight", run, tenants, [], inflight={"a": 3})


if __name__ == "__main__":
    unittest.main()
