import dataclasses
import unittest

from repo_ready.d28c_queue_fairshare_010 import (
    Assignment,
    QueueFairshareError,
    Task,
    Tenant,
    schedule,
)


def ids(result):
    return [a.task_id for a in result.assignments]


class TestSchedule(unittest.TestCase):
    def test_empty(self) -> None:
        self.assertEqual(schedule([], [], 5, 10, 3).assignments, ())
        self.assertEqual(schedule([Tenant("a", 1, 1)], [], 5, 10, 3).deferred, ())

    def test_zero_capacity(self) -> None:
        r = schedule([Tenant("a", 1, 5)], [Task("t1", "a", 0)], 0, 1, 100)
        self.assertEqual((r.assignments, r.deferred), ((), ("t1",)))

    def test_weighted_share(self) -> None:
        tenants = [Tenant("a", 2, 10), Tenant("b", 1, 10)]
        tasks = [Task(f"a{i}", "a", i) for i in range(6)] + [Task(f"b{i}", "b", i) for i in range(6)]
        r = schedule(tenants, tasks, 6, 5, 100)
        self.assertEqual(ids(r), ["a0", "b0", "a1", "a2", "b1", "a3"])
        self.assertEqual(len(r.deferred), 6)

    def test_inflight_cap(self) -> None:
        tenants = [Tenant("a", 5, 2, inflight=1), Tenant("b", 1, 5)]
        tasks = [Task("a0", "a", 0), Task("a1", "a", 1), Task("b0", "b", 2)]
        r = schedule(tenants, tasks, 5, 3, 100)
        self.assertEqual(ids(r), ["b0", "a0"])
        self.assertEqual(r.deferred, ("a1",))

    def test_full_cap_defers(self) -> None:
        r = schedule([Tenant("a", 1, 1, inflight=1)], [Task("x", "a", 0)], 3, 1, 50)
        self.assertEqual((r.assignments, r.deferred), ((), ("x",)))

    def test_starvation_first(self) -> None:
        tenants = [Tenant("a", 10, 5), Tenant("b", 1, 5)]
        tasks = [Task("a0", "a", 9), Task("b0", "b", 0)]
        r = schedule(tenants, tasks, 1, 10, 10)
        self.assertEqual(r.assignments, (Assignment("b0", "b", True),))

    def test_starvation_boundary(self) -> None:
        tenants = [Tenant("a", 10, 5), Tenant("b", 1, 5)]
        tasks = [Task("a0", "a", 5), Task("b0", "b", 1)]
        self.assertTrue(schedule(tenants, tasks, 1, 10, 9).assignments[0].starved)
        self.assertEqual(ids(schedule(tenants, tasks, 1, 10, 10)), ["a0"])

    def test_starved_respects_cap(self) -> None:
        r = schedule([Tenant("a", 1, 0)], [Task("x", "a", 0)], 3, 100, 1)
        self.assertEqual(r.deferred, ("x",))

    def test_deterministic_input_order(self) -> None:
        tenants = [Tenant("b", 1, 3), Tenant("a", 1, 3)]
        tasks = [Task("b1", "b", 0), Task("a1", "a", 0)]
        r1 = schedule(tenants, tasks, 2, 1, 50)
        r2 = schedule(reversed(tenants), reversed(tasks), 2, 1, 50)
        self.assertEqual(r1, r2)
        self.assertEqual(ids(r1), ["a1", "b1"])

    def test_frozen(self) -> None:
        with self.assertRaises(dataclasses.FrozenInstanceError):
            Tenant("a", 1, 1).weight = 2  # type: ignore[misc]


class TestValidation(unittest.TestCase):
    def bad(self, tenants, tasks, capacity=1, now=5, starve=3) -> None:
        with self.assertRaises(QueueFairshareError):
            schedule(tenants, tasks, capacity, now, starve)

    def test_error_is_value_error(self) -> None:
        self.assertTrue(issubclass(QueueFairshareError, ValueError))

    def test_tenants(self) -> None:
        a = Tenant("a", 1, 1)
        self.bad([Tenant("", 1, 1)], [])
        self.bad([Tenant("a", 0, 1)], [])
        self.bad([Tenant("a", 1, -1)], [])
        self.bad([Tenant("a", 1, 1, -1)], [])
        self.bad([Tenant("a", True, 1)], [])  # type: ignore[arg-type]
        self.bad([Tenant("a", 1.5, 1)], [])  # type: ignore[arg-type]
        self.bad([a, a], [])
        self.bad([{"name": "a"}], [])  # type: ignore[list-item]

    def test_tasks(self) -> None:
        a = [Tenant("a", 1, 1)]
        self.bad(a, [Task("", "a", 0)])
        self.bad(a, [Task("x", "zzz", 0)])
        self.bad(a, [Task("x", "a", -1)])
        self.bad(a, [Task("x", "a", 6)])
        self.bad(a, [Task("x", "a", 0), Task("x", "a", 1)])
        self.bad(a, [("x", "a", 0)])  # type: ignore[list-item]

    def test_params(self) -> None:
        a = [Tenant("a", 1, 1)]
        self.bad(a, [], capacity=-1)
        self.bad(a, [], now=-1)
        self.bad(a, [], starve=0)
        self.bad(a, [], capacity=True)  # type: ignore[arg-type]


if __name__ == "__main__":
    unittest.main()
