import itertools
import unittest

from repo_ready.d28c_queue_fairshare_180 import (
    Dispatch,
    QueueFairshareError,
    SchedulePlan,
    TenantPolicy,
    WorkItem,
    parse_work_item,
    schedule,
)


def items_for(tenant: str, count: int, start: int = 0) -> list[WorkItem]:
    return [WorkItem(f"{tenant}-{i}", tenant, start + i) for i in range(count)]


def dispatched_ids(plan: SchedulePlan) -> list[str]:
    return [dispatch.item.item_id for dispatch in plan.dispatched]


def dispatched_tenants(plan: SchedulePlan) -> list[str]:
    return [dispatch.item.tenant for dispatch in plan.dispatched]


class TestTenantPolicy(unittest.TestCase):
    def test_valid_policy_defaults_inflight_to_zero(self) -> None:
        policy = TenantPolicy("acme", weight=2, max_inflight=3)
        self.assertEqual(policy.inflight, 0)

    def test_boundary_inflight_equal_to_cap_is_allowed(self) -> None:
        self.assertEqual(TenantPolicy("acme", 1, 1, inflight=1).inflight, 1)

    def test_rejects_invalid_fields(self) -> None:
        bad = [
            {"tenant": "", "weight": 1, "max_inflight": 1},
            {"tenant": " acme", "weight": 1, "max_inflight": 1},
            {"tenant": 7, "weight": 1, "max_inflight": 1},
            {"tenant": "acme", "weight": 0, "max_inflight": 1},
            {"tenant": "acme", "weight": 1.5, "max_inflight": 1},
            {"tenant": "acme", "weight": True, "max_inflight": 1},
            {"tenant": "acme", "weight": 1, "max_inflight": 0},
            {"tenant": "acme", "weight": 1, "max_inflight": 1, "inflight": -1},
            {"tenant": "acme", "weight": 1, "max_inflight": 2, "inflight": 3},
        ]
        for kwargs in bad:
            with self.subTest(kwargs=kwargs), self.assertRaises(QueueFairshareError):
                TenantPolicy(**kwargs)


class TestWorkItem(unittest.TestCase):
    def test_rejects_invalid_fields(self) -> None:
        bad = [("", "acme", 0), ("x", "", 0), ("x", "acme", -1), ("x", "acme", "0"), ("x", "acme", False)]
        for args in bad:
            with self.subTest(args=args), self.assertRaises(QueueFairshareError):
                WorkItem(*args)

    def test_parse_work_item(self) -> None:
        record = {"item_id": "job-1", "tenant": "acme", "enqueued_at": 5}
        self.assertEqual(parse_work_item(record), WorkItem("job-1", "acme", 5))

    def test_parse_rejects_malformed_records(self) -> None:
        bad = [
            ["item_id", "tenant", "enqueued_at"],
            {"item_id": "job-1", "tenant": "acme"},
            {"item_id": "job-1", "tenant": "acme", "enqueued_at": 0, "priority": 1},
            {"item_id": None, "tenant": "acme", "enqueued_at": 0},
            {"item_id": "job-1", "tenant": "acme", "enqueued_at": 1.0},
        ]
        for record in bad:
            with self.subTest(record=record), self.assertRaises(QueueFairshareError):
                parse_work_item(record)


class TestScheduleHappyPath(unittest.TestCase):
    def test_weighted_share_two_to_one(self) -> None:
        policies = [TenantPolicy("a", 2, 10), TenantPolicy("b", 1, 10)]
        items = items_for("a", 10) + items_for("b", 10)
        plan = schedule(policies, items, capacity=6, now=100)
        self.assertEqual(dispatched_tenants(plan).count("a"), 4)
        self.assertEqual(dispatched_tenants(plan).count("b"), 2)
        self.assertEqual(dispatched_ids(plan), ["a-0", "b-0", "a-1", "a-2", "b-1", "a-3"])
        self.assertEqual([d.slot for d in plan.dispatched], list(range(6)))
        self.assertFalse(any(d.starved for d in plan.dispatched))
        self.assertEqual(len(plan.waiting), 14)

    def test_existing_inflight_counts_toward_share(self) -> None:
        policies = [TenantPolicy("a", 1, 10, inflight=3), TenantPolicy("b", 1, 10)]
        plan = schedule(policies, items_for("a", 5) + items_for("b", 5), capacity=4, now=10)
        self.assertEqual(dispatched_tenants(plan), ["b", "b", "b", "a"])

    def test_fifo_within_tenant_by_enqueue_time_then_id(self) -> None:
        policies = [TenantPolicy("a", 1, 5)]
        items = [WorkItem("z", "a", 3), WorkItem("y", "a", 1), WorkItem("x", "a", 1)]
        plan = schedule(policies, items, capacity=3, now=3)
        self.assertEqual(dispatched_ids(plan), ["x", "y", "z"])

    def test_inflight_cap_is_hard_limit(self) -> None:
        policies = [TenantPolicy("a", 10, 2, inflight=1), TenantPolicy("b", 1, 10)]
        plan = schedule(policies, items_for("a", 5) + items_for("b", 2), capacity=10, now=10)
        self.assertEqual(dispatched_tenants(plan).count("a"), 1)
        self.assertEqual(dispatched_tenants(plan).count("b"), 2)
        self.assertEqual([item.item_id for item in plan.waiting], ["a-1", "a-2", "a-3", "a-4"])
        self.assertEqual(plan.inflight_by_tenant(policies), {"a": 2, "b": 2})

    def test_capacity_limits_dispatch(self) -> None:
        policies = [TenantPolicy("a", 1, 10)]
        plan = schedule(policies, items_for("a", 3), capacity=2, now=5)
        self.assertEqual(dispatched_ids(plan), ["a-0", "a-1"])
        self.assertEqual(plan.waiting, (WorkItem("a-2", "a", 2),))


class TestStarvationPrevention(unittest.TestCase):
    def test_old_item_overrides_weighted_share(self) -> None:
        policies = [TenantPolicy("heavy", 100, 10), TenantPolicy("light", 1, 10, inflight=5)]
        items = items_for("heavy", 5, start=50) + [WorkItem("old", "light", 0)]
        plan = schedule(policies, items, capacity=2, now=60, starvation_age=30)
        self.assertEqual(plan.dispatched[0], Dispatch(0, WorkItem("old", "light", 0), starved=True))
        self.assertEqual(plan.dispatched[1].item.tenant, "heavy")
        self.assertFalse(plan.dispatched[1].starved)

    def test_without_threshold_light_tenant_waits(self) -> None:
        policies = [TenantPolicy("heavy", 100, 10), TenantPolicy("light", 1, 10, inflight=5)]
        items = items_for("heavy", 5, start=50) + [WorkItem("old", "light", 0)]
        plan = schedule(policies, items, capacity=2, now=60)
        self.assertEqual(dispatched_tenants(plan), ["heavy", "heavy"])

    def test_age_boundary_is_inclusive(self) -> None:
        policies = [TenantPolicy("a", 5, 5), TenantPolicy("b", 1, 5, inflight=1)]
        items = [WorkItem("a-0", "a", 9), WorkItem("b-0", "b", 0)]
        self.assertTrue(schedule(policies, items, capacity=1, now=10, starvation_age=10).dispatched[0].starved)
        self.assertFalse(schedule(policies, items, capacity=1, now=10, starvation_age=11).dispatched[0].starved)

    def test_oldest_starving_item_wins_and_caps_still_apply(self) -> None:
        policies = [TenantPolicy("a", 1, 1, inflight=1), TenantPolicy("b", 1, 5), TenantPolicy("c", 1, 5)]
        items = [WorkItem("a-0", "a", 0), WorkItem("b-0", "b", 2), WorkItem("c-0", "c", 1)]
        plan = schedule(policies, items, capacity=5, now=10, starvation_age=5)
        self.assertEqual(dispatched_ids(plan), ["c-0", "b-0"])
        self.assertEqual(plan.waiting, (WorkItem("a-0", "a", 0),))


class TestScheduleEdgeCases(unittest.TestCase):
    def test_empty_inputs(self) -> None:
        self.assertEqual(schedule([], [], capacity=3, now=0), SchedulePlan((), ()))
        self.assertEqual(schedule([TenantPolicy("a", 1, 1)], [], capacity=3, now=0), SchedulePlan((), ()))

    def test_zero_capacity_leaves_everything_waiting(self) -> None:
        items = items_for("a", 2)
        plan = schedule([TenantPolicy("a", 1, 1)], items, capacity=0, now=5)
        self.assertEqual(plan, SchedulePlan((), tuple(items)))

    def test_output_is_independent_of_input_order(self) -> None:
        policies = [TenantPolicy("a", 3, 4), TenantPolicy("b", 2, 3, inflight=1), TenantPolicy("c", 1, 2)]
        items = items_for("a", 4) + items_for("b", 3, start=1) + items_for("c", 3, start=2)
        expected = schedule(policies, items, capacity=7, now=20, starvation_age=19)
        for perm in itertools.islice(itertools.permutations(policies), 6):
            with self.subTest(perm=[p.tenant for p in perm]):
                self.assertEqual(schedule(perm, list(reversed(items)), capacity=7, now=20, starvation_age=19), expected)

    def test_accepts_generators(self) -> None:
        plan = schedule((p for p in [TenantPolicy("a", 1, 2)]), iter(items_for("a", 3)), capacity=5, now=5)
        self.assertEqual(dispatched_ids(plan), ["a-0", "a-1"])


class TestScheduleValidation(unittest.TestCase):
    def test_rejects_bad_parameters(self) -> None:
        cases = [
            {"capacity": -1, "now": 0},
            {"capacity": 1.0, "now": 0},
            {"capacity": True, "now": 0},
            {"capacity": 1, "now": -1},
            {"capacity": 1, "now": 0, "starvation_age": 0},
            {"capacity": 1, "now": 0, "starvation_age": "5"},
        ]
        for kwargs in cases:
            with self.subTest(kwargs=kwargs), self.assertRaises(QueueFairshareError):
                schedule([], [], **kwargs)

    def test_rejects_bad_records(self) -> None:
        policy = TenantPolicy("a", 1, 1)
        cases = [
            ([policy, TenantPolicy("a", 2, 2)], []),
            ([{"tenant": "a"}], []),
            ([policy], [{"item_id": "x", "tenant": "a", "enqueued_at": 0}]),
            ([policy], [WorkItem("x", "a", 0), WorkItem("x", "a", 1)]),
            ([policy], [WorkItem("x", "ghost", 0)]),
            ([policy], [WorkItem("x", "a", 6)]),
        ]
        for policies, items in cases:
            with self.subTest(policies=policies, items=items), self.assertRaises(QueueFairshareError):
                schedule(policies, items, capacity=1, now=5)


if __name__ == "__main__":
    unittest.main()
