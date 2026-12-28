"""Deterministic unit tests for repo_ready.d28c_queue_fairshare_210."""

import unittest
from fractions import Fraction

from repo_ready.d28c_queue_fairshare_210 import (
    DEFAULT_STARVATION_LIMIT,
    FairShareQueue,
    QueueError,
    TenantSpec,
    WorkItem,
    fair_order,
    validate_tenant_spec,
    validate_work_item,
)


def spec(tenant: str = "a", weight: int = 1, max_inflight: int = 1) -> TenantSpec:
    return TenantSpec(tenant, weight, max_inflight)


def item(tenant: str, item_id: str, cost: int = 1) -> WorkItem:
    return WorkItem(tenant, item_id, cost)


class ConstructionTests(unittest.TestCase):
    def test_default_starvation_limit(self) -> None:
        self.assertEqual(FairShareQueue([spec()]).starvation_limit, DEFAULT_STARVATION_LIMIT)

    def test_custom_starvation_limit(self) -> None:
        self.assertEqual(FairShareQueue([spec()], starvation_limit=3).starvation_limit, 3)

    def test_accepts_generator_of_tenants(self) -> None:
        queue = FairShareQueue(s for s in [spec("a"), spec("b")])
        self.assertEqual(queue.pending(), 0)

    def test_rejects_string_as_tenants(self) -> None:
        with self.assertRaises(QueueError):
            FairShareQueue("abc")

    def test_rejects_bytes_as_tenants(self) -> None:
        with self.assertRaises(QueueError):
            FairShareQueue(b"abc")

    def test_rejects_non_iterable_tenants(self) -> None:
        with self.assertRaises(QueueError):
            FairShareQueue(42)  # type: ignore[arg-type]

    def test_rejects_empty_tenants(self) -> None:
        with self.assertRaises(QueueError):
            FairShareQueue([])

    def test_rejects_duplicate_tenant(self) -> None:
        with self.assertRaises(QueueError):
            FairShareQueue([spec("a"), spec("a", weight=2)])

    def test_rejects_non_spec_tenant_entry(self) -> None:
        with self.assertRaises(QueueError):
            FairShareQueue([("a", 1, 1)])  # type: ignore[list-item]

    def test_rejects_bool_starvation_limit(self) -> None:
        with self.assertRaises(QueueError):
            FairShareQueue([spec()], starvation_limit=True)

    def test_rejects_zero_starvation_limit(self) -> None:
        with self.assertRaises(QueueError):
            FairShareQueue([spec()], starvation_limit=0)

    def test_rejects_float_starvation_limit(self) -> None:
        with self.assertRaises(QueueError):
            FairShareQueue([spec()], starvation_limit=2.0)  # type: ignore[arg-type]


class TenantSpecValidationTests(unittest.TestCase):
    def test_valid_spec_returned_unchanged(self) -> None:
        s = spec("t", 3, 2)
        self.assertIs(validate_tenant_spec(s), s)

    def test_rejects_non_spec(self) -> None:
        with self.assertRaises(QueueError):
            validate_tenant_spec({"tenant": "a"})

    def test_rejects_non_str_tenant(self) -> None:
        with self.assertRaises(QueueError):
            validate_tenant_spec(TenantSpec(["a"], 1, 1))  # type: ignore[arg-type]

    def test_rejects_empty_tenant(self) -> None:
        with self.assertRaises(QueueError):
            validate_tenant_spec(TenantSpec("", 1, 1))

    def test_rejects_whitespace_tenant(self) -> None:
        with self.assertRaises(QueueError):
            validate_tenant_spec(TenantSpec("   ", 1, 1))

    def test_rejects_zero_weight(self) -> None:
        with self.assertRaises(QueueError):
            validate_tenant_spec(TenantSpec("a", 0, 1))

    def test_rejects_negative_weight(self) -> None:
        with self.assertRaises(QueueError):
            validate_tenant_spec(TenantSpec("a", -1, 1))

    def test_rejects_bool_weight(self) -> None:
        with self.assertRaises(QueueError):
            validate_tenant_spec(TenantSpec("a", True, 1))

    def test_rejects_float_weight(self) -> None:
        with self.assertRaises(QueueError):
            validate_tenant_spec(TenantSpec("a", 1.0, 1))  # type: ignore[arg-type]

    def test_rejects_zero_max_inflight(self) -> None:
        with self.assertRaises(QueueError):
            validate_tenant_spec(TenantSpec("a", 1, 0))

    def test_rejects_none_max_inflight(self) -> None:
        with self.assertRaises(QueueError):
            validate_tenant_spec(TenantSpec("a", 1, None))  # type: ignore[arg-type]

    def test_accepts_huge_weight(self) -> None:
        self.assertEqual(validate_tenant_spec(TenantSpec("a", 10**30, 1)).weight, 10**30)


class WorkItemValidationTests(unittest.TestCase):
    def test_valid_item_returned_unchanged(self) -> None:
        w = item("a", "x", 5)
        self.assertIs(validate_work_item(w), w)

    def test_default_cost_is_one(self) -> None:
        self.assertEqual(WorkItem("a", "x").cost, 1)

    def test_rejects_non_item(self) -> None:
        with self.assertRaises(QueueError):
            validate_work_item(("a", "x", 1))

    def test_rejects_list_tenant_without_type_error(self) -> None:
        with self.assertRaises(QueueError):
            validate_work_item(WorkItem(["a"], "x"))  # type: ignore[arg-type]

    def test_rejects_empty_item_id(self) -> None:
        with self.assertRaises(QueueError):
            validate_work_item(WorkItem("a", ""))

    def test_rejects_non_str_item_id(self) -> None:
        with self.assertRaises(QueueError):
            validate_work_item(WorkItem("a", 7))  # type: ignore[arg-type]

    def test_rejects_zero_cost(self) -> None:
        with self.assertRaises(QueueError):
            validate_work_item(WorkItem("a", "x", 0))

    def test_rejects_bool_cost(self) -> None:
        with self.assertRaises(QueueError):
            validate_work_item(WorkItem("a", "x", True))

    def test_rejects_float_cost(self) -> None:
        with self.assertRaises(QueueError):
            validate_work_item(WorkItem("a", "x", 1.5))  # type: ignore[arg-type]


class EnqueueTests(unittest.TestCase):
    def setUp(self) -> None:
        self.queue = FairShareQueue([spec("a"), spec("b")])

    def test_pending_counts(self) -> None:
        self.queue.enqueue(item("a", "1"))
        self.queue.enqueue(item("b", "2"))
        self.assertEqual(self.queue.pending(), 2)
        self.assertEqual(self.queue.pending("a"), 1)
        self.assertEqual(self.queue.pending("b"), 1)

    def test_enqueue_unknown_tenant(self) -> None:
        with self.assertRaises(QueueError):
            self.queue.enqueue(item("zzz", "1"))

    def test_enqueue_rejects_non_item(self) -> None:
        with self.assertRaises(QueueError):
            self.queue.enqueue("not-an-item")  # type: ignore[arg-type]

    def test_enqueue_rejects_unhashable_tenant_without_type_error(self) -> None:
        with self.assertRaises(QueueError):
            self.queue.enqueue(WorkItem(["a"], "1"))  # type: ignore[arg-type]

    def test_enqueue_rejects_duplicate_pending_id(self) -> None:
        self.queue.enqueue(item("a", "1"))
        with self.assertRaises(QueueError):
            self.queue.enqueue(item("b", "1"))

    def test_enqueue_rejects_id_still_inflight(self) -> None:
        self.queue.enqueue(item("a", "1"))
        self.queue.dispatch()
        with self.assertRaises(QueueError):
            self.queue.enqueue(item("a", "1"))

    def test_id_reusable_after_completion(self) -> None:
        self.queue.enqueue(item("a", "1"))
        self.queue.dispatch()
        self.queue.complete("1")
        self.queue.enqueue(item("a", "1"))
        self.assertEqual(self.queue.pending("a"), 1)

    def test_failed_enqueue_leaves_queue_unchanged(self) -> None:
        self.queue.enqueue(item("a", "1"))
        with self.assertRaises(QueueError):
            self.queue.enqueue(item("a", "1"))
        self.assertEqual(self.queue.pending(), 1)


class DispatchTests(unittest.TestCase):
    def test_empty_queue_returns_none(self) -> None:
        self.assertIsNone(FairShareQueue([spec()]).dispatch())

    def test_fifo_within_tenant(self) -> None:
        queue = FairShareQueue([spec("a", max_inflight=10)])
        for i in range(3):
            queue.enqueue(item("a", str(i)))
        self.assertEqual([queue.dispatch().item_id for _ in range(3)], ["0", "1", "2"])  # type: ignore[union-attr]

    def test_equal_weights_alternate_with_tie_break_by_name(self) -> None:
        queue = FairShareQueue([spec("b", max_inflight=10), spec("a", max_inflight=10)])
        for i in range(2):
            queue.enqueue(item("a", f"a{i}"))
            queue.enqueue(item("b", f"b{i}"))
        ids = [queue.dispatch().item_id for _ in range(4)]  # type: ignore[union-attr]
        self.assertEqual(ids, ["a0", "b0", "a1", "b1"])

    def test_dispatch_is_none_when_only_capped_tenants_have_work(self) -> None:
        queue = FairShareQueue([spec("a", max_inflight=1)])
        queue.enqueue(item("a", "1"))
        queue.enqueue(item("a", "2"))
        self.assertEqual(queue.dispatch().item_id, "1")  # type: ignore[union-attr]
        self.assertIsNone(queue.dispatch())
        self.assertEqual(queue.pending("a"), 1)

    def test_dispatch_resumes_after_completion(self) -> None:
        queue = FairShareQueue([spec("a", max_inflight=1)])
        queue.enqueue(item("a", "1"))
        queue.enqueue(item("a", "2"))
        queue.dispatch()
        queue.complete("1")
        nxt = queue.dispatch()
        self.assertIsNotNone(nxt)
        self.assertEqual(nxt.item_id, "2")  # type: ignore[union-attr]

    def test_capped_tenant_does_not_block_others(self) -> None:
        queue = FairShareQueue([spec("a", max_inflight=1), spec("b", max_inflight=1)])
        queue.enqueue(item("a", "a1"))
        queue.enqueue(item("a", "a2"))
        queue.enqueue(item("b", "b1"))
        self.assertEqual(queue.dispatch().item_id, "a1")  # type: ignore[union-attr]
        self.assertEqual(queue.dispatch().item_id, "b1")  # type: ignore[union-attr]
        self.assertIsNone(queue.dispatch())

    def test_inflight_counts(self) -> None:
        queue = FairShareQueue([spec("a", max_inflight=2), spec("b")])
        queue.enqueue(item("a", "1"))
        queue.enqueue(item("a", "2"))
        queue.enqueue(item("b", "3"))
        for _ in range(3):  # a1 (a), b3 (b), a2 (a)
            queue.dispatch()
        self.assertEqual(queue.inflight("a"), 2)
        self.assertEqual(queue.inflight("b"), 1)
        self.assertEqual(queue.inflight(), 3)

    def test_max_inflight_is_enforced(self) -> None:
        queue = FairShareQueue([spec("a", max_inflight=3)])
        for i in range(5):
            queue.enqueue(item("a", str(i)))
        for _ in range(3):
            self.assertIsNotNone(queue.dispatch())
        self.assertIsNone(queue.dispatch())
        self.assertEqual(queue.inflight("a"), 3)

    def test_weighted_share_two_to_one(self) -> None:
        queue = FairShareQueue([spec("heavy", weight=2, max_inflight=99), spec("light", weight=1, max_inflight=99)])
        for i in range(20):
            queue.enqueue(item("heavy", f"h{i}"))
            queue.enqueue(item("light", f"l{i}"))
        first_nine = [queue.dispatch().tenant for _ in range(9)]  # type: ignore[union-attr]
        self.assertEqual(first_nine.count("heavy"), 6)
        self.assertEqual(first_nine.count("light"), 3)

    def test_cost_counts_against_share(self) -> None:
        queue = FairShareQueue([spec("big", max_inflight=99), spec("small", max_inflight=99)])
        queue.enqueue(item("big", "b1", cost=4))
        queue.enqueue(item("big", "b2", cost=4))
        for i in range(4):
            queue.enqueue(item("small", f"s{i}", cost=1))
        ids = [queue.dispatch().item_id for _ in range(5)]  # type: ignore[union-attr]
        self.assertEqual(ids, ["b1", "s0", "s1", "s2", "s3"])

    def test_idle_tenant_gets_no_banked_credit(self) -> None:
        queue = FairShareQueue([spec("a", max_inflight=99), spec("b", max_inflight=99)])
        for i in range(10):
            queue.enqueue(item("a", f"a{i}"))
        for _ in range(10):
            queue.complete(queue.dispatch().item_id)  # type: ignore[union-attr]
        for i in range(4):
            queue.enqueue(item("b", f"b{i}"))
            queue.enqueue(item("a", f"late{i}"))
        ids = [queue.dispatch().tenant for _ in range(4)]  # type: ignore[union-attr]
        self.assertEqual(ids.count("a"), 2)
        self.assertEqual(ids.count("b"), 2)

    def test_huge_weight_and_cost_are_exact(self) -> None:
        big = 10**40
        queue = FairShareQueue([spec("a", weight=big, max_inflight=99), spec("b", max_inflight=99)])
        queue.enqueue(item("a", "a1", cost=big))
        queue.enqueue(item("a", "a2", cost=1))
        queue.enqueue(item("b", "b1"))
        queue.enqueue(item("b", "b2"))
        ids = [queue.dispatch().item_id for _ in range(4)]  # type: ignore[union-attr]
        # a1 costs 10**40/10**40 = 1 virtual unit; b1 then ties and a2 wins by name.
        self.assertEqual(ids, ["a1", "b1", "a2", "b2"])


class StarvationTests(unittest.TestCase):
    def test_low_weight_tenant_eventually_served_within_limit(self) -> None:
        queue = FairShareQueue(
            [spec("hog", weight=1000, max_inflight=99), spec("tiny", weight=1, max_inflight=99)],
            starvation_limit=3,
        )
        for i in range(50):
            queue.enqueue(item("hog", f"h{i}"))
        queue.enqueue(item("tiny", "t0"))
        ids = [queue.dispatch().item_id for _ in range(5)]  # type: ignore[union-attr]
        self.assertIn("t0", ids)
        self.assertLessEqual(ids.index("t0"), 3)

    def test_starvation_limit_one_forces_alternation(self) -> None:
        queue = FairShareQueue(
            [spec("hog", weight=1000, max_inflight=99), spec("tiny", weight=1, max_inflight=99)],
            starvation_limit=1,
        )
        for i in range(10):
            queue.enqueue(item("hog", f"h{i}"))
        for i in range(3):
            queue.enqueue(item("tiny", f"t{i}"))
        tenants = [queue.dispatch().tenant for _ in range(6)]  # type: ignore[union-attr]
        self.assertEqual(tenants, ["hog", "tiny", "hog", "tiny", "hog", "tiny"])

    def test_skip_counter_not_incremented_when_capped(self) -> None:
        queue = FairShareQueue(
            [spec("capped", max_inflight=1), spec("other", max_inflight=99)],
            starvation_limit=2,
        )
        queue.enqueue(item("capped", "c1"))
        queue.enqueue(item("capped", "c2"))
        queue.dispatch()  # c1 inflight; capped now ineligible
        for i in range(5):
            queue.enqueue(item("other", f"o{i}"))
        for _ in range(4):
            self.assertEqual(queue.dispatch().tenant, "other")  # type: ignore[union-attr]
        queue.complete("c1")
        # capped had no skips while ineligible, so it is not forced ahead immediately.
        self.assertEqual(queue.dispatch().tenant, "capped")  # type: ignore[union-attr]


class CompletionTests(unittest.TestCase):
    def test_complete_returns_item(self) -> None:
        queue = FairShareQueue([spec("a")])
        queue.enqueue(item("a", "1", cost=3))
        queue.dispatch()
        self.assertEqual(queue.complete("1"), item("a", "1", cost=3))
        self.assertEqual(queue.inflight(), 0)

    def test_complete_unknown_id(self) -> None:
        with self.assertRaises(QueueError):
            FairShareQueue([spec("a")]).complete("nope")

    def test_complete_twice_rejected(self) -> None:
        queue = FairShareQueue([spec("a")])
        queue.enqueue(item("a", "1"))
        queue.dispatch()
        queue.complete("1")
        with self.assertRaises(QueueError):
            queue.complete("1")

    def test_complete_pending_item_rejected(self) -> None:
        queue = FairShareQueue([spec("a")])
        queue.enqueue(item("a", "1"))
        with self.assertRaises(QueueError):
            queue.complete("1")

    def test_complete_rejects_empty_id(self) -> None:
        with self.assertRaises(QueueError):
            FairShareQueue([spec("a")]).complete("")

    def test_complete_rejects_non_str_id(self) -> None:
        with self.assertRaises(QueueError):
            FairShareQueue([spec("a")]).complete(["1"])  # type: ignore[arg-type]


class TenantArgumentTests(unittest.TestCase):
    def setUp(self) -> None:
        self.queue = FairShareQueue([spec("a")])

    def test_pending_unknown_tenant(self) -> None:
        with self.assertRaises(QueueError):
            self.queue.pending("missing")

    def test_inflight_unknown_tenant(self) -> None:
        with self.assertRaises(QueueError):
            self.queue.inflight("missing")

    def test_pending_rejects_non_str(self) -> None:
        with self.assertRaises(QueueError):
            self.queue.pending(3)  # type: ignore[arg-type]

    def test_inflight_rejects_list(self) -> None:
        with self.assertRaises(QueueError):
            self.queue.inflight(["a"])  # type: ignore[arg-type]


class FairOrderTests(unittest.TestCase):
    def test_empty_items_gives_empty_tuple(self) -> None:
        self.assertEqual(fair_order([], [spec("a")]), ())

    def test_deterministic_for_same_input(self) -> None:
        items = [item("a", "a1"), item("b", "b1"), item("a", "a2"), item("b", "b2")]
        tenants = [spec("a", max_inflight=9), spec("b", max_inflight=9)]
        first = fair_order(items, tenants)
        self.assertEqual(first, fair_order(items, tenants))
        self.assertEqual(
            [i.item_id for i in first], ["a1", "b1", "a2", "b2"]
        )

    def test_returns_every_item_once(self) -> None:
        items = [item("a", str(i)) for i in range(5)]
        order = fair_order(items, [spec("a", max_inflight=1)])
        self.assertEqual(sorted(i.item_id for i in order), sorted(str(i) for i in range(5)))

    def test_weighted_interleaving(self) -> None:
        items = [item("x", f"x{i}") for i in range(4)] + [item("y", f"y{i}") for i in range(2)]
        order = fair_order(items, [spec("x", weight=2, max_inflight=9), spec("y", weight=1, max_inflight=9)])
        self.assertEqual([i.tenant for i in order].count("x"), 4)
        self.assertEqual(order[0].tenant, "x")

    def test_rejects_non_iterable_items(self) -> None:
        with self.assertRaises(QueueError):
            fair_order(5, [spec("a")])  # type: ignore[arg-type]

    def test_rejects_string_items(self) -> None:
        with self.assertRaises(QueueError):
            fair_order("abc", [spec("a")])  # type: ignore[arg-type]

    def test_rejects_malformed_record(self) -> None:
        with self.assertRaises(QueueError):
            fair_order([item("a", "1"), ("a", "2")], [spec("a")])  # type: ignore[list-item]

    def test_rejects_duplicate_item_id(self) -> None:
        with self.assertRaises(QueueError):
            fair_order([item("a", "1"), item("a", "1")], [spec("a")])

    def test_rejects_item_for_unknown_tenant(self) -> None:
        with self.assertRaises(QueueError):
            fair_order([item("zz", "1")], [spec("a")])

    def test_rejects_bad_tenants(self) -> None:
        with self.assertRaises(QueueError):
            fair_order([item("a", "1")], [])


class PublicApiTypeTests(unittest.TestCase):
    def test_tenant_spec_is_frozen(self) -> None:
        with self.assertRaises(Exception):
            spec("a").weight = 5  # type: ignore[misc]

    def test_work_item_is_frozen(self) -> None:
        with self.assertRaises(Exception):
            item("a", "1").cost = 5  # type: ignore[misc]

    def test_queue_error_is_value_error(self) -> None:
        self.assertTrue(issubclass(QueueError, ValueError))

    def test_virtual_time_uses_exact_fractions(self) -> None:
        queue = FairShareQueue([spec("a", weight=3, max_inflight=9)])
        queue.enqueue(item("a", "1", cost=1))
        queue.dispatch()
        self.assertEqual(queue._tenants["a"].vtime, Fraction(1, 3))  # noqa: SLF001


if __name__ == "__main__":
    unittest.main()
