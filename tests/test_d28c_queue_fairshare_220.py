import unittest

from repo_ready.d28c_queue_fairshare_220 import (
    Assignment,
    FairshareError,
    TenantSpec,
    WorkItem,
    parse_items,
    parse_tenants,
    schedule,
)

A = TenantSpec("a", 1, 10)
B = TenantSpec("b", 2, 10)


def items(tenant, n, at=0):
    return [WorkItem(f"{tenant}{k}", tenant, at) for k in range(n)]


class TestSchedule(unittest.TestCase):
    def ids(self, res):
        return [r.item_id for r in res]

    def test_empty(self):
        self.assertEqual(schedule([], [], capacity=5, now=0), [])
        self.assertEqual(schedule([A], [], capacity=5, now=0), [])
        self.assertEqual(schedule([A], items("a", 2), capacity=0, now=0), [])

    def test_weighted_share(self):
        res = schedule([A, B], items("a", 5) + items("b", 5), capacity=6, now=0)
        self.assertEqual(self.ids(res), ["b0", "a0", "b1", "b2", "a1", "b3"])
        self.assertTrue(all(r.reason == "fairshare" for r in res))

    def test_tie_by_name_and_deterministic(self):
        t = [TenantSpec("z", 1, 5), TenantSpec("m", 1, 5)]
        it = items("z", 2) + items("m", 2)
        res = schedule(t, it, capacity=4, now=0)
        self.assertEqual(self.ids(res), ["m0", "z0", "m1", "z1"])
        self.assertEqual(res, schedule(list(reversed(t)), list(reversed(it)), capacity=4, now=0))

    def test_inflight_cap(self):
        t = [TenantSpec("a", 1, 2), B]
        res = schedule(t, items("a", 5) + items("b", 1), capacity=10, now=0, inflight={"a": 1})
        self.assertEqual(sorted(self.ids(res)), ["a0", "b0"])

    def test_zero_cap_and_existing_inflight(self):
        t = [TenantSpec("a", 1, 0)]
        self.assertEqual(schedule(t, items("a", 2), capacity=3, now=0), [])
        t = [TenantSpec("a", 1, 2)]
        self.assertEqual(schedule(t, items("a", 2), capacity=3, now=0, inflight={"a": 2}), [])

    def test_fifo_within_tenant(self):
        it = [WorkItem("x", "a", 5), WorkItem("y", "a", 1), WorkItem("w", "a", 1)]
        self.assertEqual(self.ids(schedule([A], it, capacity=3, now=5)), ["w", "y", "x"])

    def test_starvation_promotes_old_items(self):
        t = [TenantSpec("a", 1, 5), TenantSpec("b", 100, 5)]
        it = [WorkItem("old", "a", 0)] + items("b", 3, at=9)
        res = schedule(t, it, capacity=2, now=10, starvation_after=10)
        self.assertEqual(res[0], Assignment("old", "a", "starvation"))
        self.assertEqual(res[1].reason, "fairshare")
        res = schedule(t, it, capacity=1, now=10, starvation_after=11)
        self.assertEqual(res[0].item_id, "b0")

    def test_starvation_respects_cap_and_capacity(self):
        t = [TenantSpec("a", 1, 1)]
        it = [WorkItem("o1", "a", 0), WorkItem("o2", "a", 1)]
        res = schedule(t, it, capacity=5, now=100, starvation_after=1)
        self.assertEqual(self.ids(res), ["o1"])
        res = schedule([A], it, capacity=1, now=100, starvation_after=1)
        self.assertEqual(self.ids(res), ["o1"])

    def test_does_not_mutate_inputs(self):
        it = items("a", 2)
        inf = {"a": 1}
        schedule([A], it, capacity=1, now=0, inflight=inf)
        self.assertEqual(len(it), 2)
        self.assertEqual(inf, {"a": 1})


class TestInvalid(unittest.TestCase):
    def bad(self, **kw):
        args = dict(tenants=[A], items=items("a", 1), capacity=1, now=0)
        args.update(kw)
        with self.assertRaises(FairshareError):
            schedule(**args)

    def test_scalars(self):
        for v in (-1, True, 1.5, "1", None):
            self.bad(capacity=v)
            self.bad(now=v)
        for v in (0, -1, True, 1.5, "1"):
            self.bad(starvation_after=v)

    def test_tenants(self):
        self.bad(tenants=[A, A])
        self.bad(tenants="ab")
        self.bad(tenants=[{"name": "a"}])
        self.bad(tenants=[TenantSpec("a", 0, 1)])
        self.bad(tenants=[TenantSpec("a", 1, -1)])
        self.bad(tenants=[TenantSpec("a", True, 1)])
        self.bad(tenants=[TenantSpec("", 1, 1)])
        self.bad(tenants=[TenantSpec(" a", 1, 1)])

    def test_items(self):
        self.bad(items=items("a", 1) + items("a", 1))
        self.bad(items=items("q", 1))
        self.bad(items=[WorkItem("i", "a", 5)])
        self.bad(items=[WorkItem("i", "a", -1)])
        self.bad(items=[WorkItem("", "a", 0)])
        self.bad(items=["x"])
        self.bad(items="x")

    def test_inflight(self):
        self.bad(inflight={"zz": 1})
        self.bad(inflight={"a": -1})
        self.bad(inflight={"a": True})
        self.bad(inflight=[("a", 1)])


class TestParse(unittest.TestCase):
    def test_happy(self):
        self.assertEqual(
            parse_tenants([{"name": "a", "weight": 2, "max_inflight": 3}]), [TenantSpec("a", 2, 3)]
        )
        self.assertEqual(
            parse_items([{"item_id": "i", "tenant": "a", "enqueued_at": 0}]), [WorkItem("i", "a", 0)]
        )
        self.assertEqual(parse_tenants([]), [])
        self.assertEqual(parse_items([]), [])

    def test_malformed(self):
        good = {"name": "a", "weight": 1, "max_inflight": 1}
        for rec in (
            "x",
            {"name": "a", "weight": 1},
            {**good, "extra": 1},
            {**good, "weight": 0},
            {**good, "weight": "1"},
            {**good, "name": ""},
        ):
            with self.assertRaises(FairshareError):
                parse_tenants([rec])
        with self.assertRaises(FairshareError):
            parse_tenants("abc")
        gi = {"item_id": "i", "tenant": "a", "enqueued_at": 0}
        for rec in (None, {"item_id": "i"}, {**gi, "x": 1}, {**gi, "enqueued_at": -1}, {**gi, "tenant": 3}):
            with self.assertRaises(FairshareError):
                parse_items([rec])
        with self.assertRaises(FairshareError):
            parse_items(None)


if __name__ == "__main__":
    unittest.main()
