import unittest
from dataclasses import FrozenInstanceError

from repo_ready.d28c_queue_fairshare_200 import (
    DEFAULT_STARVATION_LIMIT,
    FairShareScheduler,
    Job,
    QueueFairShareError,
    TenantConfig,
)


def drain(scheduler: FairShareScheduler, limit: int = 1000) -> list[str]:
    """Dispatch and complete jobs until none is eligible; return dispatched ids."""
    order: list[str] = []
    for _ in range(limit):
        job = scheduler.next_job()
        if job is None:
            break
        order.append(job.job_id)
        scheduler.complete(job.job_id)
    return order


class TestTenantConfig(unittest.TestCase):
    def test_defaults(self) -> None:
        config = TenantConfig("acme")
        self.assertEqual((config.name, config.weight, config.max_inflight), ("acme", 1, 1))

    def test_is_frozen(self) -> None:
        with self.assertRaises(FrozenInstanceError):
            TenantConfig("acme").weight = 5  # type: ignore[misc]

    def test_rejects_non_str_name(self) -> None:
        with self.assertRaises(TypeError):
            TenantConfig(["acme"])  # type: ignore[arg-type]

    def test_rejects_empty_or_padded_name(self) -> None:
        for name in ("", " acme", "acme "):
            with self.subTest(name=name), self.assertRaises(QueueFairShareError):
                TenantConfig(name)

    def test_rejects_bool_weight(self) -> None:
        with self.assertRaises(TypeError):
            TenantConfig("acme", weight=True)  # type: ignore[arg-type]

    def test_rejects_float_weight(self) -> None:
        with self.assertRaises(TypeError):
            TenantConfig("acme", weight=2.0)  # type: ignore[arg-type]

    def test_rejects_zero_weight(self) -> None:
        with self.assertRaises(QueueFairShareError):
            TenantConfig("acme", weight=0)

    def test_rejects_negative_weight(self) -> None:
        with self.assertRaises(QueueFairShareError):
            TenantConfig("acme", weight=-3)

    def test_rejects_zero_max_inflight(self) -> None:
        with self.assertRaises(QueueFairShareError):
            TenantConfig("acme", max_inflight=0)

    def test_rejects_non_int_max_inflight(self) -> None:
        with self.assertRaises(TypeError):
            TenantConfig("acme", max_inflight=None)  # type: ignore[arg-type]

    def test_accepts_large_int_weight(self) -> None:
        self.assertEqual(TenantConfig("acme", weight=10**30).weight, 10**30)


class TestJob(unittest.TestCase):
    def test_default_cost(self) -> None:
        self.assertEqual(Job("j1", "acme").cost, 1)

    def test_rejects_non_str_job_id(self) -> None:
        with self.assertRaises(TypeError):
            Job(7, "acme")  # type: ignore[arg-type]

    def test_rejects_empty_tenant(self) -> None:
        with self.assertRaises(QueueFairShareError):
            Job("j1", "")

    def test_rejects_bool_cost(self) -> None:
        with self.assertRaises(TypeError):
            Job("j1", "acme", cost=False)  # type: ignore[arg-type]

    def test_rejects_zero_cost(self) -> None:
        with self.assertRaises(QueueFairShareError):
            Job("j1", "acme", cost=0)

    def test_rejects_float_cost(self) -> None:
        with self.assertRaises(TypeError):
            Job("j1", "acme", cost=1.5)  # type: ignore[arg-type]


class TestSchedulerConstruction(unittest.TestCase):
    def test_empty_tenants_allowed(self) -> None:
        scheduler = FairShareScheduler([])
        self.assertIsNone(scheduler.next_job())
        self.assertEqual(scheduler.pending_counts(), {})

    def test_default_starvation_limit(self) -> None:
        self.assertEqual(FairShareScheduler([]).starvation_limit, DEFAULT_STARVATION_LIMIT)

    def test_rejects_none_tenants(self) -> None:
        with self.assertRaises(TypeError):
            FairShareScheduler(None)  # type: ignore[arg-type]

    def test_rejects_string_tenants(self) -> None:
        with self.assertRaises(TypeError):
            FairShareScheduler("acme")  # type: ignore[arg-type]

    def test_rejects_non_config_entry(self) -> None:
        with self.assertRaises(TypeError):
            FairShareScheduler([("acme", 1, 1)])  # type: ignore[list-item]

    def test_rejects_duplicate_tenant(self) -> None:
        with self.assertRaises(QueueFairShareError):
            FairShareScheduler([TenantConfig("a"), TenantConfig("a", weight=2)])

    def test_rejects_bad_starvation_limit(self) -> None:
        for bad in (0, -1, 2.0, True, "3"):
            with self.subTest(bad=bad), self.assertRaises((TypeError, QueueFairShareError)):
                FairShareScheduler([], starvation_limit=bad)  # type: ignore[arg-type]


class TestEnqueueValidation(unittest.TestCase):
    def setUp(self) -> None:
        self.scheduler = FairShareScheduler([TenantConfig("a")])

    def test_rejects_non_job(self) -> None:
        with self.assertRaises(TypeError):
            self.scheduler.enqueue(("j1", "a"))  # type: ignore[arg-type]

    def test_rejects_unknown_tenant(self) -> None:
        with self.assertRaises(QueueFairShareError):
            self.scheduler.enqueue(Job("j1", "zz"))

    def test_rejects_duplicate_job_id(self) -> None:
        self.scheduler.enqueue(Job("j1", "a"))
        with self.assertRaises(QueueFairShareError):
            self.scheduler.enqueue(Job("j1", "a"))

    def test_duplicate_id_rejected_after_dispatch(self) -> None:
        self.scheduler.enqueue(Job("j1", "a"))
        self.scheduler.next_job()
        with self.assertRaises(QueueFairShareError):
            self.scheduler.enqueue(Job("j1", "a"))


class TestDispatch(unittest.TestCase):
    def test_no_jobs_returns_none(self) -> None:
        scheduler = FairShareScheduler([TenantConfig("a")])
        self.assertIsNone(scheduler.next_job())

    def test_single_tenant_is_fifo(self) -> None:
        scheduler = FairShareScheduler([TenantConfig("a", max_inflight=10)])
        for i in range(4):
            scheduler.enqueue(Job(f"j{i}", "a"))
        self.assertEqual(drain(scheduler), ["j0", "j1", "j2", "j3"])

    def test_equal_weights_alternate_with_name_tiebreak(self) -> None:
        scheduler = FairShareScheduler([TenantConfig("b", max_inflight=9), TenantConfig("a", max_inflight=9)])
        for i in range(3):
            scheduler.enqueue(Job(f"a{i}", "a"))
            scheduler.enqueue(Job(f"b{i}", "b"))
        self.assertEqual(drain(scheduler), ["a0", "b0", "a1", "b1", "a2", "b2"])

    def test_weights_give_proportional_share(self) -> None:
        scheduler = FairShareScheduler(
            [TenantConfig("heavy", weight=3, max_inflight=100), TenantConfig("light", weight=1, max_inflight=100)]
        )
        for i in range(9):
            scheduler.enqueue(Job(f"h{i}", "heavy"))
            scheduler.enqueue(Job(f"l{i}", "light"))
        first_eight = drain(scheduler)[:8]
        heavy = sum(1 for job_id in first_eight if job_id.startswith("h"))
        self.assertEqual(heavy, 6)

    def test_costs_count_toward_share(self) -> None:
        scheduler = FairShareScheduler([TenantConfig("a", max_inflight=10), TenantConfig("b", max_inflight=10)])
        scheduler.enqueue(Job("a-big", "a", cost=4))
        scheduler.enqueue(Job("a-small", "a", cost=1))
        scheduler.enqueue(Job("b1", "b", cost=1))
        scheduler.enqueue(Job("b2", "b", cost=1))
        scheduler.enqueue(Job("b3", "b", cost=1))
        order = drain(scheduler)
        self.assertEqual(order[:2], ["a-big", "b1"])
        self.assertEqual(order[2:4], ["b2", "b3"])
        self.assertEqual(order[4:], ["a-small"])

    def test_idle_tenant_gets_no_banked_credit(self) -> None:
        scheduler = FairShareScheduler([TenantConfig("a", max_inflight=50), TenantConfig("b", max_inflight=50)])
        for i in range(5):
            scheduler.enqueue(Job(f"a{i}", "a"))
        self.assertEqual(drain(scheduler), [f"a{i}" for i in range(5)])
        for i in range(3):
            scheduler.enqueue(Job(f"a-late{i}", "a"))
            scheduler.enqueue(Job(f"b{i}", "b"))
        self.assertEqual(
            drain(scheduler),
            ["b0", "a-late0", "b1", "a-late1", "b2", "a-late2"],
        )

    def test_dispatch_is_deterministic(self) -> None:
        def run() -> list[str]:
            scheduler = FairShareScheduler(
                [TenantConfig("x", weight=2, max_inflight=3), TenantConfig("y", weight=5, max_inflight=2)]
            )
            for i in range(6):
                scheduler.enqueue(Job(f"x{i}", "x", cost=1 + i % 2))
                scheduler.enqueue(Job(f"y{i}", "y", cost=2))
            return drain(scheduler)

        self.assertEqual(run(), run())


class TestInflightCaps(unittest.TestCase):
    def test_cap_blocks_dispatch_until_completion(self) -> None:
        scheduler = FairShareScheduler([TenantConfig("a", max_inflight=2)])
        for i in range(3):
            scheduler.enqueue(Job(f"j{i}", "a"))
        self.assertEqual(scheduler.next_job().job_id, "j0")  # type: ignore[union-attr]
        self.assertEqual(scheduler.next_job().job_id, "j1")  # type: ignore[union-attr]
        self.assertIsNone(scheduler.next_job())
        self.assertEqual(scheduler.inflight_counts(), {"a": 2})
        scheduler.complete("j0")
        self.assertEqual(scheduler.next_job().job_id, "j2")  # type: ignore[union-attr]

    def test_capped_tenant_does_not_block_others(self) -> None:
        scheduler = FairShareScheduler([TenantConfig("a", max_inflight=1), TenantConfig("b", max_inflight=1)])
        scheduler.enqueue(Job("a1", "a"))
        scheduler.enqueue(Job("a2", "a"))
        scheduler.enqueue(Job("b1", "b"))
        self.assertEqual(scheduler.next_job().job_id, "a1")  # type: ignore[union-attr]
        self.assertEqual(scheduler.next_job().job_id, "b1")  # type: ignore[union-attr]
        self.assertIsNone(scheduler.next_job())

    def test_complete_unknown_job_raises(self) -> None:
        scheduler = FairShareScheduler([TenantConfig("a")])
        with self.assertRaises(QueueFairShareError):
            scheduler.complete("nope")

    def test_complete_twice_raises(self) -> None:
        scheduler = FairShareScheduler([TenantConfig("a")])
        scheduler.enqueue(Job("j1", "a"))
        scheduler.next_job()
        scheduler.complete("j1")
        with self.assertRaises(QueueFairShareError):
            scheduler.complete("j1")

    def test_complete_pending_job_raises(self) -> None:
        scheduler = FairShareScheduler([TenantConfig("a")])
        scheduler.enqueue(Job("j1", "a"))
        with self.assertRaises(QueueFairShareError):
            scheduler.complete("j1")

    def test_complete_rejects_non_str(self) -> None:
        scheduler = FairShareScheduler([TenantConfig("a")])
        with self.assertRaises(TypeError):
            scheduler.complete(["j1"])  # type: ignore[arg-type]


class TestStarvationPrevention(unittest.TestCase):
    def test_low_weight_tenant_served_within_limit(self) -> None:
        limit = 3
        scheduler = FairShareScheduler(
            [TenantConfig("big", weight=1000, max_inflight=100), TenantConfig("tiny", weight=1, max_inflight=100)],
            starvation_limit=limit,
        )
        for i in range(60):
            scheduler.enqueue(Job(f"b{i}", "big"))
        scheduler.enqueue(Job("t0", "tiny"))
        order = drain(scheduler)
        self.assertIn("t0", order)
        self.assertLessEqual(order.index("t0"), limit)

    def test_guard_serves_tenant_that_virtual_time_would_skip(self) -> None:
        # b2 carries a large virtual-time debt from b1 (cost 100), so pure
        # fair-share order would serve a0..a99 first. The guard must step in
        # after limit=3 skipped dispatches.
        scheduler = FairShareScheduler(
            [TenantConfig("a", max_inflight=50), TenantConfig("b", max_inflight=50)],
            starvation_limit=3,
        )
        for i in range(20):
            scheduler.enqueue(Job(f"a{i}", "a"))
        scheduler.enqueue(Job("b1", "b", cost=100))
        scheduler.enqueue(Job("b2", "b", cost=1))
        self.assertEqual(drain(scheduler)[:6], ["a0", "b1", "a1", "a2", "a3", "b2"])

    def test_without_guard_order_is_pure_fair_share(self) -> None:
        # Same workload with a huge limit: b2 waits for the whole a-backlog.
        scheduler = FairShareScheduler(
            [TenantConfig("a", max_inflight=50), TenantConfig("b", max_inflight=50)],
            starvation_limit=10**9,
        )
        for i in range(20):
            scheduler.enqueue(Job(f"a{i}", "a"))
        scheduler.enqueue(Job("b1", "b", cost=100))
        scheduler.enqueue(Job("b2", "b", cost=1))
        order = drain(scheduler)
        self.assertEqual(order.index("b2"), len(order) - 1)

    def test_starved_tenant_recovers_after_capped_tenant_frees_slots(self) -> None:
        scheduler = FairShareScheduler(
            [TenantConfig("a", weight=1, max_inflight=1), TenantConfig("b", weight=1, max_inflight=1)],
            starvation_limit=1,
        )
        for i in range(3):
            scheduler.enqueue(Job(f"a{i}", "a"))
            scheduler.enqueue(Job(f"b{i}", "b"))
        order = drain(scheduler)
        self.assertEqual(sorted(order), sorted([f"a{i}" for i in range(3)] + [f"b{i}" for i in range(3)]))

    def test_every_eligible_tenant_served_in_bounded_window(self) -> None:
        limit = 4
        names = ["t1", "t2", "t3", "t4"]
        scheduler = FairShareScheduler(
            [TenantConfig(n, weight=w, max_inflight=50) for n, w in zip(names, [50, 20, 5, 1])],
            starvation_limit=limit,
        )
        for name in names:
            for i in range(30):
                scheduler.enqueue(Job(f"{name}-{i}", name))
        order = drain(scheduler)
        tenants = [job_id.split("-")[0] for job_id in order]
        # Only meaningful while every tenant still has queued work.
        cutoff = min(max(i for i, t in enumerate(tenants) if t == name) for name in names)
        window = len(names) * (limit + 1)
        for start in range(cutoff - window + 1):
            self.assertEqual(set(tenants[start:start + window]), set(names))


class TestCountsAndOrdering(unittest.TestCase):
    def test_counts_sorted_by_name(self) -> None:
        scheduler = FairShareScheduler([TenantConfig("zeta"), TenantConfig("alpha")])
        scheduler.enqueue(Job("z1", "zeta"))
        scheduler.enqueue(Job("a1", "alpha"))
        scheduler.enqueue(Job("a2", "alpha"))
        self.assertEqual(list(scheduler.pending_counts().items()), [("alpha", 2), ("zeta", 1)])
        scheduler.next_job()
        self.assertEqual(list(scheduler.inflight_counts().keys()), ["alpha", "zeta"])
        self.assertEqual(sum(scheduler.pending_counts().values()), 2)
        self.assertEqual(sum(scheduler.inflight_counts().values()), 1)


if __name__ == "__main__":
    unittest.main()
