import unittest

from repo_ready.d28c_queue_fairshare_020 import (
    QueueFairshareError,
    TenantSpec,
    WorkItem,
    parse_items,
    parse_tenants,
    schedule,
)


def items(tenant, n, start=0, **kw):
    return [WorkItem(f"{tenant}{i}", tenant, enqueued_at=start, **kw) for i in range(n)]


class TestSchedule(unittest.TestCase):
    def test_empty(self):
        self.assertEqual(schedule([], [], slots=5), [])
        self.assertEqual(schedule([TenantSpec("a", 1, 1)], [], slots=0), [])

    def test_weighted_share(self):
        t = [TenantSpec("a", 2, 99), TenantSpec("b", 1, 99)]
        out = schedule(t, items("a", 6) + items("b", 6), slots=6)
        ids = [x.tenant for x in out]
        self.assertEqual(ids.count("a"), 4)
        self.assertEqual(ids.count("b"), 2)
        self.assertEqual([x.order for x in out], list(range(6)))

    def test_deterministic_tie_order(self):
        t = [TenantSpec("b", 1, 9), TenantSpec("a", 1, 9)]
        out = schedule(t, items("b", 2) + items("a", 2), slots=4)
        self.assertEqual([x.item_id for x in out], ["a0", "b0", "a1", "b1"])

    def test_inflight_cap(self):
        t = [TenantSpec("a", 5, 2), TenantSpec("b", 1, 9)]
        out = schedule(t, items("a", 5) + items("b", 5), slots=6)
        self.assertEqual(sum(x.tenant == "a" for x in out), 2)
        out = schedule(t, items("a", 5), slots=5, inflight={"a": 1})
        self.assertEqual(len(out), 1)
        self.assertEqual(schedule([TenantSpec("a", 1, 0)], items("a", 2), slots=2), [])

    def test_starvation(self):
        t = [TenantSpec("a", 100, 9), TenantSpec("b", 1, 9)]
        its = items("a", 3, start=10) + [WorkItem("old", "b", enqueued_at=0)]
        out = schedule(t, its, slots=2, now=10, starvation_after=10)
        self.assertEqual(out[0].item_id, "old")
        self.assertTrue(out[0].starved)
        self.assertFalse(out[1].starved)
        out = schedule(t, its, slots=1, now=10, starvation_after=11)
        self.assertEqual(out[0].tenant, "a")

    def test_fifo_within_tenant(self):
        t = [TenantSpec("a", 1, 9)]
        its = [WorkItem("z", "a", enqueued_at=1), WorkItem("y", "a", enqueued_at=2), WorkItem("x", "a", enqueued_at=1)]
        out = schedule(t, its, slots=3, now=5)
        self.assertEqual([x.item_id for x in out], ["x", "z", "y"])

    def test_cost_affects_share(self):
        t = [TenantSpec("a", 1, 9), TenantSpec("b", 1, 9)]
        its = [WorkItem("a0", "a", cost=3), WorkItem("a1", "a"), WorkItem("b0", "b"), WorkItem("b1", "b")]
        out = schedule(t, its, slots=3)
        self.assertEqual([x.item_id for x in out], ["a0", "b0", "b1"])


class TestValidation(unittest.TestCase):
    def test_bad_inputs(self):
        ok = [TenantSpec("a", 1, 1)]
        cases = [
            (ok, [], {"slots": -1}),
            (ok, [], {"slots": True}),
            (ok, [], {"slots": 1, "now": -1}),
            (ok, [], {"slots": 1, "starvation_after": 0}),
            (ok, [], {"slots": 1, "inflight": {"zz": 1}}),
            (ok, [], {"slots": 1, "inflight": {"a": -1}}),
            ([TenantSpec("a", 0, 1)], [], {"slots": 1}),
            ([TenantSpec("a", 1, -1)], [], {"slots": 1}),
            ([TenantSpec("a", 1.5, 1)], [], {"slots": 1}),
            ([TenantSpec("", 1, 1)], [], {"slots": 1}),
            (ok + ok, [], {"slots": 1}),
            (["a"], [], {"slots": 1}),
            (ok, [WorkItem("i", "nope")], {"slots": 1}),
            (ok, [WorkItem("i", "a"), WorkItem("i", "a")], {"slots": 1}),
            (ok, [WorkItem("i", "a", cost=0)], {"slots": 1}),
            (ok, [WorkItem("i", "a", enqueued_at=5)], {"slots": 1, "now": 1}),
            (ok, [WorkItem("", "a")], {"slots": 1}),
            (ok, ["x"], {"slots": 1}),
        ]
        for t, i, kw in cases:
            with self.subTest(t=t, i=i, kw=kw), self.assertRaises(QueueFairshareError):
                schedule(t, i, **kw)

    def test_parse(self):
        t = parse_tenants([{"name": "a", "weight": 1, "max_inflight": 2}])
        self.assertEqual(t, [TenantSpec("a", 1, 2)])
        i = parse_items([{"id": "x", "tenant": "a"}, {"id": "y", "tenant": "a", "cost": 2, "enqueued_at": 3}])
        self.assertEqual(i[1], WorkItem("y", "a", 2, 3))
        self.assertEqual(parse_items([]), [])

    def test_parse_malformed(self):
        for bad in ([{"name": "a", "weight": 1}], [{"name": "a", "weight": 1, "max_inflight": 1, "x": 1}], ["a"], "abc"):
            with self.subTest(bad=bad), self.assertRaises(QueueFairshareError):
                parse_tenants(bad)
        for bad in ([{"id": "a"}], [{"id": "a", "tenant": "t", "extra": 1}], [None], {"id": "a"}):
            with self.subTest(bad=bad), self.assertRaises(QueueFairshareError):
                parse_items(bad)
        with self.assertRaises(QueueFairshareError):
            schedule(parse_tenants([{"name": "a", "weight": "1", "max_inflight": 1}]), [], slots=1)


if __name__ == "__main__":
    unittest.main()
