import dataclasses
import unittest

from repo_ready.d28c_queue_fairshare_250 import (
    REASON_FAIR_SHARE,
    REASON_STARVATION,
    Dispatch,
    FairShareError,
    SchedulePlan,
    Tenant,
    WorkItem,
    schedule_fair_share,
)


def items_for(tenant: str, *times: int) -> list[WorkItem]:
    return [WorkItem(f"{tenant}{i}", tenant, t) for i, t in enumerate(times, start=1)]


def ids(plan: SchedulePlan) -> list[str]:
    return [d.item_id for d in plan.dispatched]


class TestFairShare(unittest.TestCase):
    def setUp(self) -> None:
        self.tenants = [Tenant("a", weight=2, max_inflight=10), Tenant("b", weight=1, max_inflight=10)]
        self.items = items_for("a", 0, 1, 2, 3) + items_for("b", 0, 1)

    def test_weighted_interleaving(self) -> None:
        plan = schedule_fair_share(self.tenants, self.items, slots=6, now=10)
        self.assertEqual(ids(plan), ["a1", "a2", "b1", "a3", "a4", "b2"])
        self.assertEqual(plan.deferred, ())
        self.assertTrue(all(d.reason == REASON_FAIR_SHARE for d in plan.dispatched))

    def test_slots_limit_and_deferred_in_queue_order(self) -> None:
        plan = schedule_fair_share(self.tenants, self.items, slots=3, now=10)
        self.assertEqual(ids(plan), ["a1", "a2", "b1"])
        self.assertEqual(plan.deferred, ("b2", "a3", "a4"))

    def test_inflight_cap(self) -> None:
        tenants = [Tenant("a", 2, max_inflight=1), Tenant("b", 1, max_inflight=10)]
        plan = schedule_fair_share(tenants, self.items, slots=6, now=10)
        self.assertEqual(ids(plan), ["a1", "b1", "b2"])
        self.assertEqual(plan.deferred, ("a2", "a3", "a4"))

    def test_existing_inflight_counts_toward_load_and_cap(self) -> None:
        tenants = [Tenant("a", 1, max_inflight=5, inflight=2), Tenant("b", 1, max_inflight=5)]
        items = items_for("a", 0) + items_for("b", 5, 6)
        plan = schedule_fair_share(tenants, items, slots=2, now=10)
        self.assertEqual(ids(plan), ["b1", "b2"])
        full = [Tenant("a", 1, max_inflight=2, inflight=2)]
        self.assertEqual(schedule_fair_share(full, items_for("a", 0), slots=1, now=1).dispatched, ())

    def test_queue_served_by_enqueue_time_then_id(self) -> None:
        items = [WorkItem("z", "a", 0), WorkItem("late", "a", 3), WorkItem("m", "a", 0)]
        plan = schedule_fair_share([Tenant("a", 1, 10)], items, slots=3, now=5)
        self.assertEqual(ids(plan), ["m", "z", "late"])

    def test_equal_load_ties_broken_by_name(self) -> None:
        tenants = [Tenant("b", 1, 10), Tenant("a", 1, 10)]
        items = items_for("b", 0) + items_for("a", 9)
        plan = schedule_fair_share(tenants, items, slots=2, now=9)
        self.assertEqual(plan.dispatched, (Dispatch("a1", "a", REASON_FAIR_SHARE), Dispatch("b1", "b", REASON_FAIR_SHARE)))

    def test_deterministic_regardless_of_input_order(self) -> None:
        first = schedule_fair_share(self.tenants, self.items, slots=4, now=10)
        again = schedule_fair_share(self.tenants[::-1], self.items[::-1], slots=4, now=10)
        self.assertEqual(first, again)

    def test_result_is_frozen(self) -> None:
        plan = schedule_fair_share([], [], slots=1, now=0)
        with self.assertRaises(dataclasses.FrozenInstanceError):
            plan.deferred = ("x",)  # type: ignore[misc]


class TestStarvation(unittest.TestCase):
    def setUp(self) -> None:
        self.tenants = [Tenant("a", weight=10, max_inflight=10), Tenant("b", weight=1, max_inflight=10)]
        self.items = items_for("a", 5, 5, 5) + items_for("b", 0)

    def test_without_starvation_age_heavy_tenant_wins(self) -> None:
        plan = schedule_fair_share(self.tenants, self.items, slots=2, now=10)
        self.assertEqual(ids(plan), ["a1", "a2"])

    def test_starving_item_jumps_ahead_at_threshold(self) -> None:
        plan = schedule_fair_share(self.tenants, self.items, slots=2, now=10, starvation_age=10)
        self.assertEqual(
            plan.dispatched,
            (Dispatch("b1", "b", REASON_STARVATION), Dispatch("a1", "a", REASON_FAIR_SHARE)),
        )

    def test_just_below_threshold_is_not_starving(self) -> None:
        plan = schedule_fair_share(self.tenants, self.items, slots=2, now=10, starvation_age=11)
        self.assertEqual(ids(plan), ["a1", "a2"])

    def test_oldest_starving_item_first(self) -> None:
        items = items_for("a", 2) + items_for("b", 1)
        plan = schedule_fair_share(self.tenants, items, slots=2, now=10, starvation_age=1)
        self.assertEqual(ids(plan), ["b1", "a1"])
        self.assertTrue(all(d.reason == REASON_STARVATION for d in plan.dispatched))

    def test_starvation_respects_inflight_cap(self) -> None:
        tenants = [self.tenants[0], Tenant("b", 1, max_inflight=1, inflight=1)]
        plan = schedule_fair_share(tenants, self.items, slots=2, now=10, starvation_age=1)
        self.assertEqual(ids(plan), ["a1", "a2"])
        self.assertEqual(plan.deferred, ("b1", "a3"))


class TestEmptyAndBoundary(unittest.TestCase):
    def test_empty_inputs(self) -> None:
        self.assertEqual(schedule_fair_share([], [], slots=5, now=0), SchedulePlan((), ()))

    def test_tenants_without_items(self) -> None:
        plan = schedule_fair_share([Tenant("a", 1, 1)], [], slots=5, now=0)
        self.assertEqual(plan, SchedulePlan((), ()))

    def test_zero_slots_defers_everything(self) -> None:
        plan = schedule_fair_share([Tenant("a", 1, 1)], items_for("a", 1, 0), slots=0, now=1)
        self.assertEqual(plan, SchedulePlan((), ("a2", "a1")))

    def test_item_enqueued_at_now_is_accepted(self) -> None:
        plan = schedule_fair_share([Tenant("a", 1, 1)], items_for("a", 7), slots=1, now=7)
        self.assertEqual(ids(plan), ["a1"])


class TestValidation(unittest.TestCase):
    def assert_invalid(self, message: str, func, *args, **kwargs) -> None:
        with self.assertRaises(FairShareError) as ctx:
            func(*args, **kwargs)
        self.assertIn(message, str(ctx.exception))
        self.assertIsInstance(ctx.exception, ValueError)

    def test_malformed_tenant_records(self) -> None:
        self.assert_invalid("tenant name", Tenant, "", 1, 1)
        self.assert_invalid("tenant name", Tenant, "  ", 1, 1)
        self.assert_invalid("tenant name", Tenant, 3, 1, 1)
        self.assert_invalid("weight must be >= 1", Tenant, "a", 0, 1)
        self.assert_invalid("weight must be an integer", Tenant, "a", 1.5, 1)
        self.assert_invalid("weight must be an integer", Tenant, "a", True, 1)
        self.assert_invalid("max_inflight must be >= 1", Tenant, "a", 1, 0)
        self.assert_invalid("inflight must be >= 0", Tenant, "a", 1, 1, -1)
        self.assert_invalid("exceeds max_inflight", Tenant, "a", 1, 1, 2)

    def test_malformed_item_records(self) -> None:
        self.assert_invalid("item_id", WorkItem, "", "a", 0)
        self.assert_invalid("item tenant", WorkItem, "x", None, 0)
        self.assert_invalid("enqueued_at must be >= 0", WorkItem, "x", "a", -1)
        self.assert_invalid("enqueued_at must be an integer", WorkItem, "x", "a", "0")

    def test_invalid_scheduler_arguments(self) -> None:
        tenants = [Tenant("a", 1, 1)]
        self.assert_invalid("slots must be >= 0", schedule_fair_share, tenants, [], slots=-1, now=0)
        self.assert_invalid("slots must be an integer", schedule_fair_share, tenants, [], slots=False, now=0)
        self.assert_invalid("now must be >= 0", schedule_fair_share, tenants, [], slots=1, now=-1)
        self.assert_invalid(
            "starvation_age must be >= 1", schedule_fair_share, tenants, [], slots=1, now=0, starvation_age=0
        )

    def test_inconsistent_records(self) -> None:
        tenants = [Tenant("a", 1, 1)]
        item = WorkItem("x", "a", 0)
        self.assert_invalid("duplicate tenant", schedule_fair_share, tenants * 2, [], slots=1, now=0)
        self.assert_invalid("duplicate item_id", schedule_fair_share, tenants, [item, item], slots=1, now=0)
        self.assert_invalid(
            "unknown tenant", schedule_fair_share, tenants, [WorkItem("y", "b", 0)], slots=1, now=0
        )
        self.assert_invalid("after now", schedule_fair_share, tenants, [WorkItem("y", "a", 5)], slots=1, now=4)
        self.assert_invalid("only Tenant records", schedule_fair_share, [{"name": "a"}], [], slots=1, now=0)
        self.assert_invalid("only WorkItem records", schedule_fair_share, tenants, [("x", "a", 0)], slots=1, now=0)


if __name__ == "__main__":
    unittest.main()
