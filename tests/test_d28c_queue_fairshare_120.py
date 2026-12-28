import unittest

from repo_ready.d28c_queue_fairshare_120 import (
    DEFAULT_STARVATION_LIMIT,
    Dispatch,
    FairShareQueue,
    QueueFairShareError,
    TenantSpec,
    WorkItem,
)


def make_queue(*tenants: TenantSpec, starvation_limit: int = DEFAULT_STARVATION_LIMIT) -> FairShareQueue:
    return FairShareQueue(tenants, starvation_limit=starvation_limit)


def drain(queue: FairShareQueue) -> list[str]:
    """Dispatch and immediately complete everything; return item ids in order."""
    order: list[str] = []
    while True:
        d = queue.dispatch()
        if d is None:
            return order
        order.append(d.item_id)
        queue.complete(d.item_id)


class TestTenantSpec(unittest.TestCase):
    def test_defaults(self) -> None:
        spec = TenantSpec("acme")
        self.assertEqual((spec.weight, spec.max_inflight), (1, 1))

    def test_is_frozen(self) -> None:
        spec = TenantSpec("acme")
        with self.assertRaises(AttributeError):
            spec.weight = 5  # type: ignore[misc]

    def test_rejects_empty_tenant_id(self) -> None:
        with self.assertRaises(QueueFairShareError):
            TenantSpec("")

    def test_rejects_padded_tenant_id(self) -> None:
        with self.assertRaises(QueueFairShareError):
            TenantSpec(" acme")

    def test_rejects_non_str_tenant_id(self) -> None:
        with self.assertRaises(TypeError):
            TenantSpec(7)  # type: ignore[arg-type]

    def test_rejects_zero_weight(self) -> None:
        with self.assertRaises(QueueFairShareError):
            TenantSpec("a", weight=0)

    def test_rejects_negative_weight(self) -> None:
        with self.assertRaises(QueueFairShareError):
            TenantSpec("a", weight=-3)

    def test_rejects_bool_weight(self) -> None:
        with self.assertRaises(TypeError):
            TenantSpec("a", weight=True)

    def test_rejects_float_weight(self) -> None:
        with self.assertRaises(TypeError):
            TenantSpec("a", weight=2.0)  # type: ignore[arg-type]

    def test_rejects_zero_max_inflight(self) -> None:
        with self.assertRaises(QueueFairShareError):
            TenantSpec("a", max_inflight=0)

    def test_rejects_list_max_inflight(self) -> None:
        with self.assertRaises(TypeError):
            TenantSpec("a", max_inflight=[1])  # type: ignore[arg-type]

    def test_accepts_boundary_values(self) -> None:
        spec = TenantSpec("a", weight=1, max_inflight=1)
        self.assertEqual(spec.tenant_id, "a")


class TestWorkItem(unittest.TestCase):
    def test_default_cost(self) -> None:
        self.assertEqual(WorkItem("i1", "a").cost, 1)

    def test_rejects_empty_item_id(self) -> None:
        with self.assertRaises(QueueFairShareError):
            WorkItem("", "a")

    def test_rejects_non_str_item_id(self) -> None:
        with self.assertRaises(TypeError):
            WorkItem(["i1"], "a")  # type: ignore[arg-type]

    def test_rejects_non_str_tenant_id(self) -> None:
        with self.assertRaises(TypeError):
            WorkItem("i1", None)  # type: ignore[arg-type]

    def test_rejects_zero_cost(self) -> None:
        with self.assertRaises(QueueFairShareError):
            WorkItem("i1", "a", cost=0)

    def test_rejects_bool_cost(self) -> None:
        with self.assertRaises(TypeError):
            WorkItem("i1", "a", cost=False)  # type: ignore[arg-type]

    def test_rejects_huge_cost_without_overflow(self) -> None:
        # Large ints are valid values; they must not be converted to float.
        self.assertEqual(WorkItem("i1", "a", cost=10**400).cost, 10**400)


class TestQueueConstruction(unittest.TestCase):
    def test_requires_at_least_one_tenant(self) -> None:
        with self.assertRaises(QueueFairShareError):
            FairShareQueue([])

    def test_rejects_string_as_tenants(self) -> None:
        with self.assertRaises(TypeError):
            FairShareQueue("acme")  # type: ignore[arg-type]

    def test_rejects_non_iterable_tenants(self) -> None:
        with self.assertRaises(TypeError):
            FairShareQueue(None)  # type: ignore[arg-type]

    def test_rejects_non_tenantspec_entries(self) -> None:
        with self.assertRaises(TypeError):
            FairShareQueue(["acme"])  # type: ignore[list-item]

    def test_rejects_duplicate_tenant(self) -> None:
        with self.assertRaises(QueueFairShareError):
            make_queue(TenantSpec("a"), TenantSpec("a"))

    def test_rejects_zero_starvation_limit(self) -> None:
        with self.assertRaises(QueueFairShareError):
            make_queue(TenantSpec("a"), starvation_limit=0)

    def test_rejects_float_starvation_limit(self) -> None:
        with self.assertRaises(TypeError):
            make_queue(TenantSpec("a"), starvation_limit=2.5)  # type: ignore[arg-type]


class TestEnqueueValidation(unittest.TestCase):
    def setUp(self) -> None:
        self.queue = make_queue(TenantSpec("a"), TenantSpec("b"))

    def test_rejects_non_workitem(self) -> None:
        with self.assertRaises(TypeError):
            self.queue.enqueue(("i1", "a"))  # type: ignore[arg-type]

    def test_rejects_unknown_tenant(self) -> None:
        with self.assertRaises(QueueFairShareError):
            self.queue.enqueue(WorkItem("i1", "zzz"))

    def test_rejects_duplicate_item_id(self) -> None:
        self.queue.enqueue(WorkItem("i1", "a"))
        with self.assertRaises(QueueFairShareError):
            self.queue.enqueue(WorkItem("i1", "b"))

    def test_duplicate_id_rejected_even_after_dispatch(self) -> None:
        self.queue.enqueue(WorkItem("i1", "a"))
        self.queue.dispatch()
        with self.assertRaises(QueueFairShareError):
            self.queue.enqueue(WorkItem("i1", "a"))

    def test_counts_pending_items(self) -> None:
        self.queue.enqueue(WorkItem("i1", "a"))
        self.queue.enqueue(WorkItem("i2", "b"))
        self.assertEqual(self.queue.pending_count(), 2)
        self.assertEqual(self.queue.pending_count("a"), 1)


class TestDispatchBasics(unittest.TestCase):
    def test_empty_queue_returns_none(self) -> None:
        self.assertIsNone(make_queue(TenantSpec("a")).dispatch())

    def test_single_tenant_is_fifo(self) -> None:
        queue = make_queue(TenantSpec("a", max_inflight=10))
        for name in ("i1", "i2", "i3"):
            queue.enqueue(WorkItem(name, "a"))
        self.assertEqual(drain(queue), ["i1", "i2", "i3"])

    def test_dispatch_returns_record_with_sequence(self) -> None:
        queue = make_queue(TenantSpec("a", max_inflight=10))
        queue.enqueue(WorkItem("i1", "a", cost=4))
        queue.enqueue(WorkItem("i2", "a"))
        first = queue.dispatch()
        second = queue.dispatch()
        self.assertEqual(first, Dispatch(0, "i1", "a", 4))
        self.assertEqual(second, Dispatch(1, "i2", "a", 1))

    def test_dispatch_does_not_complete_item(self) -> None:
        queue = make_queue(TenantSpec("a"))
        queue.enqueue(WorkItem("i1", "a"))
        queue.dispatch()
        self.assertEqual(queue.inflight_count("a"), 1)
        self.assertEqual(queue.pending_count(), 0)

    def test_unused_tenant_does_not_block(self) -> None:
        queue = make_queue(TenantSpec("a"), TenantSpec("idle"))
        queue.enqueue(WorkItem("i1", "a"))
        self.assertEqual(drain(queue), ["i1"])


class TestWeightedFairShare(unittest.TestCase):
    def test_equal_weights_alternate(self) -> None:
        queue = make_queue(TenantSpec("a", max_inflight=10), TenantSpec("b", max_inflight=10))
        for n in range(3):
            queue.enqueue(WorkItem(f"a{n}", "a"))
            queue.enqueue(WorkItem(f"b{n}", "b"))
        order = drain(queue)
        tenants = [item[0] for item in order]
        self.assertEqual(tenants, ["a", "b", "a", "b", "a", "b"])

    def test_weight_two_gets_twice_the_share(self) -> None:
        queue = make_queue(
            TenantSpec("heavy", weight=2, max_inflight=100),
            TenantSpec("light", weight=1, max_inflight=100),
        )
        for n in range(6):
            queue.enqueue(WorkItem(f"h{n}", "heavy"))
            queue.enqueue(WorkItem(f"l{n}", "light"))
        first_six = drain(queue)[:6]
        heavy = sum(1 for i in first_six if i.startswith("h"))
        self.assertEqual(heavy, 4)

    def test_cost_is_charged_against_share(self) -> None:
        queue = make_queue(TenantSpec("big", max_inflight=10), TenantSpec("small", max_inflight=10))
        queue.enqueue(WorkItem("big1", "big", cost=4))
        queue.enqueue(WorkItem("big2", "big", cost=4))
        for n in range(4):
            queue.enqueue(WorkItem(f"s{n}", "small", cost=1))
        order = drain(queue)
        # After big1 (cost 4) small gets several turns before big2 runs.
        self.assertEqual(order[:5], ["big1", "s0", "s1", "s2", "s3"])
        self.assertEqual(order[5], "big2")

    def test_idle_tenant_gets_no_credit_for_idle_time(self) -> None:
        queue = make_queue(TenantSpec("a", max_inflight=10), TenantSpec("b", max_inflight=10))
        for n in range(4):
            queue.enqueue(WorkItem(f"a{n}", "a"))
        self.assertEqual(drain(queue), ["a0", "a1", "a2", "a3"])
        # b arrives late; it must not run its whole backlog before a resumes.
        for n in range(3):
            queue.enqueue(WorkItem(f"b{n}", "b"))
        for n in range(3):
            queue.enqueue(WorkItem(f"a{n + 4}", "a"))
        order = drain(queue)
        self.assertEqual([i[0] for i in order], ["b", "a", "b", "a", "b", "a"])

    def test_order_is_deterministic(self) -> None:
        def run() -> list[str]:
            q = make_queue(TenantSpec("x", weight=3, max_inflight=50), TenantSpec("y", weight=2, max_inflight=50))
            for n in range(10):
                q.enqueue(WorkItem(f"x{n}", "x", cost=1 + n % 3))
                q.enqueue(WorkItem(f"y{n}", "y", cost=2))
            return drain(q)

        self.assertEqual(run(), run())

    def test_ties_break_by_tenant_id(self) -> None:
        queue = make_queue(TenantSpec("zeta", max_inflight=5), TenantSpec("alpha", max_inflight=5))
        queue.enqueue(WorkItem("z1", "zeta"))
        queue.enqueue(WorkItem("a1", "alpha"))
        self.assertEqual(drain(queue), ["a1", "z1"])

    def test_fractional_shares_are_exact(self) -> None:
        queue = make_queue(TenantSpec("a", weight=3, max_inflight=100), TenantSpec("b", weight=7, max_inflight=100))
        for n in range(30):
            queue.enqueue(WorkItem(f"a{n}", "a"))
            queue.enqueue(WorkItem(f"b{n}", "b"))
        first_ten = drain(queue)[:10]
        self.assertEqual(sum(1 for i in first_ten if i[0] == "b"), 7)


class TestInflightCaps(unittest.TestCase):
    def test_cap_blocks_until_completion(self) -> None:
        queue = make_queue(TenantSpec("a", max_inflight=1))
        queue.enqueue(WorkItem("i1", "a"))
        queue.enqueue(WorkItem("i2", "a"))
        self.assertEqual(queue.dispatch().item_id, "i1")  # type: ignore[union-attr]
        self.assertIsNone(queue.dispatch())
        queue.complete("i1")
        self.assertEqual(queue.dispatch().item_id, "i2")  # type: ignore[union-attr]

    def test_capped_tenant_does_not_block_others(self) -> None:
        queue = make_queue(TenantSpec("a", max_inflight=1), TenantSpec("b", max_inflight=1))
        queue.enqueue(WorkItem("a1", "a"))
        queue.enqueue(WorkItem("a2", "a"))
        queue.enqueue(WorkItem("b1", "b"))
        self.assertEqual(queue.dispatch().item_id, "a1")  # type: ignore[union-attr]
        self.assertEqual(queue.dispatch().item_id, "b1")  # type: ignore[union-attr]
        self.assertIsNone(queue.dispatch())
        self.assertEqual(queue.inflight_count(), 2)

    def test_cap_allows_exactly_max_inflight(self) -> None:
        queue = make_queue(TenantSpec("a", max_inflight=3))
        for n in range(5):
            queue.enqueue(WorkItem(f"i{n}", "a"))
        for _ in range(3):
            self.assertIsNotNone(queue.dispatch())
        self.assertIsNone(queue.dispatch())
        self.assertEqual(queue.inflight_count("a"), 3)
        self.assertEqual(queue.pending_count("a"), 2)

    def test_complete_unknown_item_raises(self) -> None:
        queue = make_queue(TenantSpec("a"))
        with self.assertRaises(QueueFairShareError):
            queue.complete("nope")

    def test_complete_twice_raises(self) -> None:
        queue = make_queue(TenantSpec("a"))
        queue.enqueue(WorkItem("i1", "a"))
        queue.dispatch()
        queue.complete("i1")
        with self.assertRaises(QueueFairShareError):
            queue.complete("i1")

    def test_complete_pending_item_raises(self) -> None:
        queue = make_queue(TenantSpec("a"))
        queue.enqueue(WorkItem("i1", "a"))
        with self.assertRaises(QueueFairShareError):
            queue.complete("i1")

    def test_complete_rejects_non_str(self) -> None:
        queue = make_queue(TenantSpec("a"))
        with self.assertRaises(TypeError):
            queue.complete(["i1"])  # type: ignore[arg-type]

    def test_complete_rejects_empty_id(self) -> None:
        queue = make_queue(TenantSpec("a"))
        with self.assertRaises(QueueFairShareError):
            queue.complete("")

    def test_inflight_count_validates_tenant(self) -> None:
        queue = make_queue(TenantSpec("a"))
        with self.assertRaises(QueueFairShareError):
            queue.inflight_count("missing")
        with self.assertRaises(TypeError):
            queue.pending_count(3)  # type: ignore[arg-type]


class TestStarvationPrevention(unittest.TestCase):
    def test_skipped_tenant_is_served_after_limit(self) -> None:
        # "small" was charged 1000 units, so fair share alone would keep serving
        # "big" for about 1000 dispatches before "small" gets its second item.
        queue = make_queue(
            TenantSpec("big", max_inflight=1000),
            TenantSpec("small", max_inflight=1000),
            starvation_limit=3,
        )
        queue.enqueue(WorkItem("s0", "small", cost=1000))
        queue.enqueue(WorkItem("s1", "small", cost=1000))
        for n in range(2000):
            queue.enqueue(WorkItem(f"b{n}", "big"))
        order: list[str] = []
        while len(order) < 20:
            d = queue.dispatch()
            assert d is not None
            order.append(d.item_id)
            queue.complete(d.item_id)
        self.assertLessEqual(order.index("s1"), 5)

    def test_without_limit_fair_share_defers_skipped_tenant(self) -> None:
        queue = make_queue(
            TenantSpec("big", max_inflight=1000),
            TenantSpec("small", max_inflight=1000),
            starvation_limit=10**9,
        )
        queue.enqueue(WorkItem("s0", "small", cost=1000))
        queue.enqueue(WorkItem("s1", "small", cost=1000))
        for n in range(2000):
            queue.enqueue(WorkItem(f"b{n}", "big"))
        order: list[str] = []
        while len(order) < 1100:
            d = queue.dispatch()
            assert d is not None
            order.append(d.item_id)
            queue.complete(d.item_id)
        self.assertGreater(order.index("s1"), 900)

    def test_limit_one_forces_alternation_for_capped_tenant(self) -> None:
        queue = make_queue(
            TenantSpec("heavy", weight=100, max_inflight=100),
            TenantSpec("light", weight=1, max_inflight=100),
            starvation_limit=1,
        )
        for n in range(5):
            queue.enqueue(WorkItem(f"h{n}", "heavy"))
        queue.enqueue(WorkItem("l0", "light"))
        order = drain(queue)
        self.assertLess(order.index("l0"), 2)

    def test_starvation_does_not_override_inflight_cap(self) -> None:
        queue = make_queue(
            TenantSpec("a", max_inflight=1),
            TenantSpec("b", max_inflight=1),
            starvation_limit=1,
        )
        queue.enqueue(WorkItem("a1", "a"))
        queue.enqueue(WorkItem("a2", "a"))
        queue.enqueue(WorkItem("b1", "b"))
        queue.dispatch()  # a1 (b skipped once)
        queue.dispatch()  # b1 (starved, runs)
        self.assertIsNone(queue.dispatch())  # a is capped even if starved

    def test_default_limit_is_documented_value(self) -> None:
        self.assertEqual(DEFAULT_STARVATION_LIMIT, 8)


class TestNoStateLeakAcrossQueues(unittest.TestCase):
    def test_two_queues_are_independent(self) -> None:
        q1 = make_queue(TenantSpec("a", max_inflight=5))
        q2 = make_queue(TenantSpec("a", max_inflight=5))
        q1.enqueue(WorkItem("i1", "a"))
        q1.dispatch()
        self.assertEqual(q2.inflight_count(), 0)
        q2.enqueue(WorkItem("i1", "a"))  # same id is fine in a different queue
        self.assertEqual(q2.pending_count(), 1)


if __name__ == "__main__":
    unittest.main()
