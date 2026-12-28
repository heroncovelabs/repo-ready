import dataclasses
import unittest
from fractions import Fraction

from repo_ready.d28c_queue_fairshare_110 import (
    DEFAULT_STARVATION_LIMIT,
    FairShareQueue,
    TenantConfig,
    WorkItem,
)


def drain(queue: FairShareQueue) -> list[str]:
    """Dispatch and immediately complete items until nothing is eligible."""
    order: list[str] = []
    while True:
        item = queue.dispatch()
        if item is None:
            return order
        order.append(item.job_id)
        queue.complete(item.job_id)


class TestTenantConfig(unittest.TestCase):
    def test_defaults(self) -> None:
        cfg = TenantConfig("alpha")
        self.assertEqual((cfg.name, cfg.weight, cfg.max_inflight), ("alpha", 1, 1))

    def test_is_frozen(self) -> None:
        cfg = TenantConfig("alpha")
        with self.assertRaises(dataclasses.FrozenInstanceError):
            cfg.weight = 5  # type: ignore[misc]

    def test_boundary_minimums_accepted(self) -> None:
        cfg = TenantConfig("a", weight=1, max_inflight=1)
        self.assertEqual(cfg.weight, 1)

    def test_large_values_accepted(self) -> None:
        cfg = TenantConfig("a", weight=10**30, max_inflight=10**30)
        self.assertEqual(cfg.weight, 10**30)

    def test_empty_name_rejected(self) -> None:
        with self.assertRaises(ValueError):
            TenantConfig("")

    def test_whitespace_name_rejected(self) -> None:
        with self.assertRaises(ValueError):
            TenantConfig("   ")

    def test_non_str_name_rejected(self) -> None:
        with self.assertRaises(TypeError):
            TenantConfig(["alpha"])  # type: ignore[arg-type]

    def test_none_name_rejected(self) -> None:
        with self.assertRaises(TypeError):
            TenantConfig(None)  # type: ignore[arg-type]

    def test_zero_weight_rejected(self) -> None:
        with self.assertRaises(ValueError):
            TenantConfig("a", weight=0)

    def test_negative_weight_rejected(self) -> None:
        with self.assertRaises(ValueError):
            TenantConfig("a", weight=-3)

    def test_bool_weight_rejected(self) -> None:
        with self.assertRaises(TypeError):
            TenantConfig("a", weight=True)

    def test_float_weight_rejected(self) -> None:
        with self.assertRaises(TypeError):
            TenantConfig("a", weight=2.0)  # type: ignore[arg-type]

    def test_zero_max_inflight_rejected(self) -> None:
        with self.assertRaises(ValueError):
            TenantConfig("a", max_inflight=0)

    def test_bool_max_inflight_rejected(self) -> None:
        with self.assertRaises(TypeError):
            TenantConfig("a", max_inflight=False)

    def test_str_max_inflight_rejected(self) -> None:
        with self.assertRaises(TypeError):
            TenantConfig("a", max_inflight="2")  # type: ignore[arg-type]


class TestWorkItem(unittest.TestCase):
    def test_default_cost(self) -> None:
        self.assertEqual(WorkItem("j1", "a").cost, 1)

    def test_is_frozen(self) -> None:
        item = WorkItem("j1", "a")
        with self.assertRaises(dataclasses.FrozenInstanceError):
            item.cost = 2  # type: ignore[misc]

    def test_empty_job_id_rejected(self) -> None:
        with self.assertRaises(ValueError):
            WorkItem("", "a")

    def test_non_str_job_id_rejected(self) -> None:
        with self.assertRaises(TypeError):
            WorkItem(7, "a")  # type: ignore[arg-type]

    def test_empty_tenant_rejected(self) -> None:
        with self.assertRaises(ValueError):
            WorkItem("j1", "")

    def test_non_str_tenant_rejected(self) -> None:
        with self.assertRaises(TypeError):
            WorkItem("j1", ("a",))  # type: ignore[arg-type]

    def test_zero_cost_rejected(self) -> None:
        with self.assertRaises(ValueError):
            WorkItem("j1", "a", cost=0)

    def test_negative_cost_rejected(self) -> None:
        with self.assertRaises(ValueError):
            WorkItem("j1", "a", cost=-1)

    def test_bool_cost_rejected(self) -> None:
        with self.assertRaises(TypeError):
            WorkItem("j1", "a", cost=True)

    def test_float_cost_rejected(self) -> None:
        with self.assertRaises(TypeError):
            WorkItem("j1", "a", cost=1.5)  # type: ignore[arg-type]


class TestQueueConstruction(unittest.TestCase):
    def test_default_starvation_limit(self) -> None:
        q = FairShareQueue([TenantConfig("a")])
        self.assertEqual(q.starvation_limit, DEFAULT_STARVATION_LIMIT)

    def test_tenant_names_sorted(self) -> None:
        q = FairShareQueue([TenantConfig("b"), TenantConfig("a"), TenantConfig("c")])
        self.assertEqual(q.tenant_names(), ("a", "b", "c"))

    def test_empty_tenant_list_rejected(self) -> None:
        with self.assertRaises(ValueError):
            FairShareQueue([])

    def test_non_iterable_tenants_rejected(self) -> None:
        with self.assertRaises(TypeError):
            FairShareQueue(None)  # type: ignore[arg-type]

    def test_string_tenants_rejected(self) -> None:
        with self.assertRaises(TypeError):
            FairShareQueue("alpha")  # type: ignore[arg-type]

    def test_non_config_element_rejected(self) -> None:
        with self.assertRaises(TypeError):
            FairShareQueue([TenantConfig("a"), "b"])  # type: ignore[list-item]

    def test_dict_element_rejected(self) -> None:
        with self.assertRaises(TypeError):
            FairShareQueue([{"name": "a"}])  # type: ignore[list-item]

    def test_duplicate_tenant_rejected(self) -> None:
        with self.assertRaises(ValueError):
            FairShareQueue([TenantConfig("a"), TenantConfig("a", weight=2)])

    def test_starvation_limit_zero_rejected(self) -> None:
        with self.assertRaises(ValueError):
            FairShareQueue([TenantConfig("a")], starvation_limit=0)

    def test_starvation_limit_bool_rejected(self) -> None:
        with self.assertRaises(TypeError):
            FairShareQueue([TenantConfig("a")], starvation_limit=True)

    def test_starvation_limit_float_rejected(self) -> None:
        with self.assertRaises(TypeError):
            FairShareQueue([TenantConfig("a")], starvation_limit=2.0)  # type: ignore[arg-type]


class TestSubmitValidation(unittest.TestCase):
    def setUp(self) -> None:
        self.q = FairShareQueue([TenantConfig("a"), TenantConfig("b")])

    def test_non_workitem_rejected(self) -> None:
        with self.assertRaises(TypeError):
            self.q.submit(("j1", "a"))  # type: ignore[arg-type]

    def test_none_rejected(self) -> None:
        with self.assertRaises(TypeError):
            self.q.submit(None)  # type: ignore[arg-type]

    def test_unknown_tenant_rejected(self) -> None:
        with self.assertRaises(ValueError):
            self.q.submit(WorkItem("j1", "zzz"))

    def test_duplicate_job_id_rejected(self) -> None:
        self.q.submit(WorkItem("j1", "a"))
        with self.assertRaises(ValueError):
            self.q.submit(WorkItem("j1", "b"))

    def test_job_id_not_reusable_after_completion(self) -> None:
        self.q.submit(WorkItem("j1", "a"))
        self.q.complete(self.q.dispatch().job_id)  # type: ignore[union-attr]
        with self.assertRaises(ValueError):
            self.q.submit(WorkItem("j1", "a"))

    def test_rejected_submit_does_not_queue(self) -> None:
        with self.assertRaises(ValueError):
            self.q.submit(WorkItem("j1", "zzz"))
        self.assertEqual(self.q.pending_count(), 0)

    def test_pending_counts_per_tenant(self) -> None:
        self.q.submit(WorkItem("j1", "a"))
        self.q.submit(WorkItem("j2", "a"))
        self.q.submit(WorkItem("j3", "b"))
        self.assertEqual(self.q.pending_count("a"), 2)
        self.assertEqual(self.q.pending_count("b"), 1)
        self.assertEqual(self.q.pending_count(), 3)

    def test_count_unknown_tenant_rejected(self) -> None:
        with self.assertRaises(ValueError):
            self.q.pending_count("zzz")

    def test_count_non_str_tenant_rejected(self) -> None:
        with self.assertRaises(TypeError):
            self.q.inflight_count(3)  # type: ignore[arg-type]


class TestDispatchBasics(unittest.TestCase):
    def test_empty_queue_returns_none(self) -> None:
        q = FairShareQueue([TenantConfig("a")])
        self.assertIsNone(q.dispatch())

    def test_fifo_within_tenant(self) -> None:
        q = FairShareQueue([TenantConfig("a", max_inflight=10)])
        for i in range(3):
            q.submit(WorkItem(f"j{i}", "a"))
        self.assertEqual(drain(q), ["j0", "j1", "j2"])

    def test_dispatch_moves_item_to_inflight(self) -> None:
        q = FairShareQueue([TenantConfig("a")])
        q.submit(WorkItem("j1", "a"))
        item = q.dispatch()
        self.assertEqual(item, WorkItem("j1", "a"))
        self.assertEqual(q.inflight_count("a"), 1)
        self.assertEqual(q.pending_count("a"), 0)

    def test_complete_returns_item_and_frees_slot(self) -> None:
        q = FairShareQueue([TenantConfig("a")])
        q.submit(WorkItem("j1", "a"))
        q.dispatch()
        self.assertEqual(q.complete("j1"), WorkItem("j1", "a"))
        self.assertEqual(q.inflight_count(), 0)

    def test_complete_unknown_job_rejected(self) -> None:
        q = FairShareQueue([TenantConfig("a")])
        with self.assertRaises(ValueError):
            q.complete("nope")

    def test_complete_twice_rejected(self) -> None:
        q = FairShareQueue([TenantConfig("a")])
        q.submit(WorkItem("j1", "a"))
        q.dispatch()
        q.complete("j1")
        with self.assertRaises(ValueError):
            q.complete("j1")

    def test_complete_pending_job_rejected(self) -> None:
        q = FairShareQueue([TenantConfig("a")])
        q.submit(WorkItem("j1", "a"))
        with self.assertRaises(ValueError):
            q.complete("j1")

    def test_complete_non_str_rejected(self) -> None:
        q = FairShareQueue([TenantConfig("a")])
        with self.assertRaises(TypeError):
            q.complete(1)  # type: ignore[arg-type]

    def test_complete_empty_str_rejected(self) -> None:
        q = FairShareQueue([TenantConfig("a")])
        with self.assertRaises(ValueError):
            q.complete("")

    def test_service_time_tracks_cost_over_weight(self) -> None:
        q = FairShareQueue([TenantConfig("a", weight=4)])
        q.submit(WorkItem("j1", "a", cost=2))
        q.dispatch()
        self.assertEqual(q.service_time("a"), Fraction(1, 2))

    def test_service_time_unknown_tenant_rejected(self) -> None:
        q = FairShareQueue([TenantConfig("a")])
        with self.assertRaises(ValueError):
            q.service_time("zzz")


class TestWeightedFairness(unittest.TestCase):
    def test_equal_weights_alternate(self) -> None:
        q = FairShareQueue([TenantConfig("a", max_inflight=9), TenantConfig("b", max_inflight=9)])
        for i in range(3):
            q.submit(WorkItem(f"a{i}", "a"))
            q.submit(WorkItem(f"b{i}", "b"))
        self.assertEqual(drain(q), ["a0", "b0", "a1", "b1", "a2", "b2"])

    def test_weight_two_gets_two_of_every_three(self) -> None:
        q = FairShareQueue([TenantConfig("heavy", weight=2, max_inflight=99),
                            TenantConfig("light", weight=1, max_inflight=99)])
        for i in range(6):
            q.submit(WorkItem(f"h{i}", "heavy"))
            q.submit(WorkItem(f"l{i}", "light"))
        order = drain(q)
        first_six = order[:6]
        self.assertEqual(sum(1 for j in first_six if j.startswith("h")), 4)
        self.assertEqual(sum(1 for j in first_six if j.startswith("l")), 2)

    def test_long_run_share_proportional_to_weight(self) -> None:
        q = FairShareQueue([TenantConfig("a", weight=3, max_inflight=999),
                            TenantConfig("b", weight=1, max_inflight=999)])
        for i in range(300):
            q.submit(WorkItem(f"a{i}", "a"))
            q.submit(WorkItem(f"b{i}", "b"))
        first = [q.dispatch() for _ in range(200)]
        a_count = sum(1 for item in first if item and item.tenant == "a")
        self.assertEqual(a_count, 150)

    def test_cost_counts_against_share(self) -> None:
        q = FairShareQueue([TenantConfig("big", max_inflight=9),
                            TenantConfig("small", max_inflight=9)])
        q.submit(WorkItem("big1", "big", cost=4))
        q.submit(WorkItem("big2", "big", cost=4))
        q.submit(WorkItem("s1", "small", cost=1))
        q.submit(WorkItem("s2", "small", cost=1))
        q.submit(WorkItem("s3", "small", cost=1))
        q.submit(WorkItem("s4", "small", cost=1))
        self.assertEqual(drain(q)[:5], ["big1", "s1", "s2", "s3", "s4"])

    def test_tie_broken_by_tenant_name(self) -> None:
        q = FairShareQueue([TenantConfig("zeta"), TenantConfig("alpha")])
        q.submit(WorkItem("z1", "zeta"))
        q.submit(WorkItem("a1", "alpha"))
        self.assertEqual(drain(q), ["a1", "z1"])

    def test_order_independent_of_tenant_declaration_order(self) -> None:
        def run(configs: list[TenantConfig]) -> list[str]:
            q = FairShareQueue(configs)
            q.submit(WorkItem("x1", "x"))
            q.submit(WorkItem("y1", "y"))
            return drain(q)

        first = run([TenantConfig("x"), TenantConfig("y")])
        second = run([TenantConfig("y"), TenantConfig("x")])
        self.assertEqual(first, second)

    def test_deterministic_repeat_runs(self) -> None:
        def run() -> list[str]:
            q = FairShareQueue([TenantConfig("a", weight=2, max_inflight=5),
                                TenantConfig("b", weight=3, max_inflight=5)])
            for i in range(10):
                q.submit(WorkItem(f"a{i}", "a", cost=1 + i % 3))
                q.submit(WorkItem(f"b{i}", "b", cost=2))
            return drain(q)

        self.assertEqual(run(), run())


class TestInflightCaps(unittest.TestCase):
    def test_cap_blocks_second_dispatch(self) -> None:
        q = FairShareQueue([TenantConfig("a", max_inflight=1)])
        q.submit(WorkItem("j1", "a"))
        q.submit(WorkItem("j2", "a"))
        self.assertEqual(q.dispatch().job_id, "j1")  # type: ignore[union-attr]
        self.assertIsNone(q.dispatch())

    def test_completion_reopens_cap(self) -> None:
        q = FairShareQueue([TenantConfig("a", max_inflight=1)])
        q.submit(WorkItem("j1", "a"))
        q.submit(WorkItem("j2", "a"))
        q.dispatch()
        q.complete("j1")
        self.assertEqual(q.dispatch().job_id, "j2")  # type: ignore[union-attr]

    def test_cap_two_allows_two_inflight(self) -> None:
        q = FairShareQueue([TenantConfig("a", max_inflight=2)])
        for i in range(3):
            q.submit(WorkItem(f"j{i}", "a"))
        self.assertIsNotNone(q.dispatch())
        self.assertIsNotNone(q.dispatch())
        self.assertIsNone(q.dispatch())
        self.assertEqual(q.inflight_count("a"), 2)

    def test_capped_tenant_does_not_block_others(self) -> None:
        q = FairShareQueue([TenantConfig("a", max_inflight=1), TenantConfig("b")])
        q.submit(WorkItem("a1", "a"))
        q.submit(WorkItem("a2", "a"))
        q.submit(WorkItem("b1", "b"))
        self.assertEqual(q.dispatch().job_id, "a1")  # type: ignore[union-attr]
        self.assertEqual(q.dispatch().job_id, "b1")  # type: ignore[union-attr]
        self.assertIsNone(q.dispatch())
        self.assertEqual(q.pending_count("a"), 1)

    def test_inflight_counts_per_tenant(self) -> None:
        q = FairShareQueue([TenantConfig("a", max_inflight=5), TenantConfig("b", max_inflight=5)])
        q.submit(WorkItem("a1", "a"))
        q.submit(WorkItem("b1", "b"))
        q.dispatch()
        q.dispatch()
        self.assertEqual(q.inflight_count("a"), 1)
        self.assertEqual(q.inflight_count("b"), 1)
        self.assertEqual(q.inflight_count(), 2)

    def test_inflight_never_exceeds_cap_under_drain(self) -> None:
        q = FairShareQueue([TenantConfig("a", max_inflight=2)])
        for i in range(5):
            q.submit(WorkItem(f"j{i}", "a"))
        running = []
        for _ in range(5):
            item = q.dispatch()
            self.assertIsNotNone(item)
            running.append(item.job_id)  # type: ignore[union-attr]
            self.assertLessEqual(q.inflight_count("a"), 2)
            if len(running) == 2:
                q.complete(running.pop(0))


class TestStarvationPrevention(unittest.TestCase):
    def test_default_limit_is_positive(self) -> None:
        self.assertGreaterEqual(DEFAULT_STARVATION_LIMIT, 1)

    def test_heavy_tenant_cannot_starve_light_one(self) -> None:
        # Without the starvation guard, a weight-1000 tenant would be served
        # 1000 times before the light tenant gets one turn.
        q = FairShareQueue([TenantConfig("heavy", weight=1000, max_inflight=999),
                            TenantConfig("light", weight=1, max_inflight=999)],
                           starvation_limit=3)
        for i in range(20):
            q.submit(WorkItem(f"h{i}", "heavy"))
        q.submit(WorkItem("l0", "light"))
        order = drain(q)
        self.assertLessEqual(order.index("l0"), 3)

    def test_skip_limit_is_respected_exactly(self) -> None:
        # "a" is served first (name tie-break) and then carries more virtual
        # time than "z", so only the starvation guard can bring "a" back.
        q = FairShareQueue([TenantConfig("a", weight=1, max_inflight=999),
                            TenantConfig("z", weight=1000, max_inflight=999)],
                           starvation_limit=2)
        for i in range(2):
            q.submit(WorkItem(f"a{i}", "a"))
        for i in range(10):
            q.submit(WorkItem(f"z{i}", "z"))
        self.assertEqual(drain(q)[:4], ["a0", "z0", "z1", "a1"])

    def test_starvation_limit_one_alternates_strictly(self) -> None:
        q = FairShareQueue([TenantConfig("heavy", weight=100, max_inflight=99),
                            TenantConfig("light", weight=1, max_inflight=99)],
                           starvation_limit=1)
        for i in range(3):
            q.submit(WorkItem(f"h{i}", "heavy"))
            q.submit(WorkItem(f"l{i}", "light"))
        order = drain(q)
        self.assertEqual(order[:4], ["h0", "l0", "h1", "l1"])

    def test_skip_counter_resets_after_dispatch(self) -> None:
        q = FairShareQueue([TenantConfig("a", weight=1, max_inflight=999),
                            TenantConfig("z", weight=1000, max_inflight=999)],
                           starvation_limit=2)
        for i in range(3):
            q.submit(WorkItem(f"a{i}", "a"))
        for i in range(10):
            q.submit(WorkItem(f"z{i}", "z"))
        self.assertEqual(drain(q)[:7], ["a0", "z0", "z1", "a1", "z2", "z3", "a2"])

    def test_skips_only_count_while_eligible(self) -> None:
        # A tenant blocked by its inflight cap is not "waiting", so it must not
        # accumulate skips and jump the queue when its cap reopens.
        q = FairShareQueue([TenantConfig("a", weight=1, max_inflight=1),
                            TenantConfig("b", weight=1, max_inflight=99)],
                           starvation_limit=1)
        q.submit(WorkItem("a1", "a"))
        q.submit(WorkItem("a2", "a"))
        for i in range(3):
            q.submit(WorkItem(f"b{i}", "b"))
        self.assertEqual(q.dispatch().job_id, "a1")  # type: ignore[union-attr]
        self.assertEqual(q.dispatch().job_id, "b0")  # type: ignore[union-attr]
        self.assertEqual(q.dispatch().job_id, "b1")  # type: ignore[union-attr]
        self.assertEqual(q.dispatch().job_id, "b2")  # type: ignore[union-attr]
        self.assertIsNone(q.dispatch())


class TestIdleTenantCredit(unittest.TestCase):
    def test_late_joiner_does_not_bank_credit(self) -> None:
        q = FairShareQueue([TenantConfig("a", max_inflight=99), TenantConfig("b", max_inflight=99)])
        for i in range(10):
            q.submit(WorkItem(f"a{i}", "a"))
        for _ in range(10):
            q.complete(q.dispatch().job_id)  # type: ignore[union-attr]
        for i in range(4):
            q.submit(WorkItem(f"b{i}", "b"))
            q.submit(WorkItem(f"a{10 + i}", "a"))
        order = drain(q)
        self.assertEqual(order[:4], ["b0", "a10", "b1", "a11"])

    def test_idle_tenant_service_time_lifted_on_submit(self) -> None:
        q = FairShareQueue([TenantConfig("a", max_inflight=9), TenantConfig("b")])
        q.submit(WorkItem("a1", "a", cost=5))
        q.submit(WorkItem("a2", "a", cost=1))
        q.dispatch()
        q.dispatch()  # system clock is now 5
        q.submit(WorkItem("b1", "b"))
        self.assertEqual(q.service_time("b"), Fraction(5))

    def test_idle_tenant_keeps_higher_service_time(self) -> None:
        q = FairShareQueue([TenantConfig("a"), TenantConfig("b", max_inflight=9)])
        q.submit(WorkItem("a1", "a", cost=10))
        q.complete(q.dispatch().job_id)  # type: ignore[union-attr]
        q.submit(WorkItem("b1", "b"))
        q.dispatch()  # system clock stays at 0 while b starts
        q.submit(WorkItem("a2", "a"))  # a was at 10, which is above the clock
        self.assertEqual(q.service_time("a"), Fraction(10))


class TestEdgeCases(unittest.TestCase):
    def test_single_tenant_drains_in_order(self) -> None:
        q = FairShareQueue([TenantConfig("only", max_inflight=1)])
        for i in range(4):
            q.submit(WorkItem(f"j{i}", "only"))
        self.assertEqual(drain(q), ["j0", "j1", "j2", "j3"])

    def test_empty_queue_after_drain(self) -> None:
        q = FairShareQueue([TenantConfig("a")])
        q.submit(WorkItem("j1", "a"))
        drain(q)
        self.assertEqual(q.pending_count(), 0)
        self.assertEqual(q.inflight_count(), 0)
        self.assertIsNone(q.dispatch())

    def test_huge_weight_and_cost_do_not_overflow(self) -> None:
        q = FairShareQueue([TenantConfig("a", weight=10**40, max_inflight=2)])
        q.submit(WorkItem("j1", "a", cost=10**40))
        q.dispatch()
        self.assertEqual(q.service_time("a"), Fraction(1))

    def test_weight_one_cost_one_service_time_is_integer(self) -> None:
        q = FairShareQueue([TenantConfig("a")])
        q.submit(WorkItem("j1", "a"))
        q.dispatch()
        self.assertEqual(q.service_time("a"), 1)

    def test_unicode_names_supported(self) -> None:
        q = FairShareQueue([TenantConfig("équipe"), TenantConfig("team")])
        q.submit(WorkItem("j1", "équipe"))
        q.submit(WorkItem("j2", "team"))
        self.assertEqual(drain(q), ["j2", "j1"])  # "team" < "équipe" by code point

    def test_non_mutating_queries(self) -> None:
        q = FairShareQueue([TenantConfig("a")])
        q.submit(WorkItem("j1", "a"))
        q.pending_count()
        q.inflight_count()
        q.tenant_names()
        self.assertEqual(q.pending_count("a"), 1)
        self.assertEqual(q.inflight_count("a"), 0)


if __name__ == "__main__":
    unittest.main()
