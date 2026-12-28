import unittest

from repo_ready.d28d_dag_exec_020 import (
    DagExecError,
    DagSchedule,
    DagTask,
    TaskResult,
    TaskStatus,
    parse_tasks,
    schedule_dag,
)

OK, FAILED, SKIPPED = TaskStatus.SUCCEEDED, TaskStatus.FAILED, TaskStatus.SKIPPED


def statuses(schedule: DagSchedule) -> dict[str, TaskStatus]:
    return {result.task_id: result.status for result in schedule.results}


class TestScheduling(unittest.TestCase):
    def test_empty(self) -> None:
        schedule = schedule_dag([], 1)
        self.assertEqual(schedule, DagSchedule((), (), 0))
        self.assertTrue(schedule.ok)
        self.assertEqual(parse_tasks([]), ())

    def test_diamond_timing(self) -> None:
        tasks = [
            DagTask("a"),
            DagTask("b", ("a",), duration=3),
            DagTask("c", ("a",)),
            DagTask("d", ("c", "b")),
        ]
        schedule = schedule_dag(tasks, 2)
        self.assertEqual(
            schedule.results,
            (
                TaskResult("a", OK, 0, 1),
                TaskResult("b", OK, 1, 4),
                TaskResult("c", OK, 1, 2),
                TaskResult("d", OK, 4, 5),
            ),
        )
        self.assertEqual(schedule.makespan, 5)
        self.assertTrue(schedule.ok)

    def test_concurrency_limit(self) -> None:
        tasks = [DagTask(name) for name in "abcde"]
        for limit, makespan in ((1, 5), (2, 3), (5, 1), (99, 1)):
            with self.subTest(limit=limit):
                schedule = schedule_dag(tasks, limit)
                self.assertEqual(schedule.makespan, makespan)
                for tick in range(makespan):
                    active = [r for r in schedule.results if r.start <= tick < r.finish]
                    self.assertLessEqual(len(active), limit)

    def test_ready_order_is_priority_then_id(self) -> None:
        tasks = [DagTask("b"), DagTask("c", priority=5), DagTask("a"), DagTask("d", priority=-1)]
        for ordering in (tasks, tasks[::-1]):
            self.assertEqual(schedule_dag(ordering, 1).start_order, ("c", "a", "b", "d"))

    def test_simultaneous_finishes_complete_before_next_start(self) -> None:
        tasks = [
            DagTask("a"),
            DagTask("b"),
            DagTask("low", ("a",)),
            DagTask("high", ("b",), priority=1),
        ]
        self.assertEqual(schedule_dag(tasks, 2).start_order, ("a", "b", "high", "low"))


class TestFailurePropagation(unittest.TestCase):
    def test_skips_descendants_only(self) -> None:
        tasks = [
            DagTask("a"),
            DagTask("b", ("a",)),
            DagTask("c", ("b", "x")),
            DagTask("x"),
            DagTask("y", ("x",)),
        ]
        schedule = schedule_dag(tasks, 1, failed=["a", "b"])
        self.assertEqual(
            statuses(schedule), {"a": FAILED, "b": SKIPPED, "c": SKIPPED, "x": OK, "y": OK}
        )
        self.assertEqual(schedule.results[1], TaskResult("b", SKIPPED, blocked_by=("a",)))
        self.assertEqual(schedule.results[2].blocked_by, ("b",))
        self.assertEqual(schedule.start_order, ("a", "x", "y"))
        self.assertEqual(schedule.makespan, 3)
        self.assertFalse(schedule.ok)

    def test_long_failed_chain_does_not_recurse(self) -> None:
        tasks = [DagTask("t0")] + [DagTask(f"t{i}", (f"t{i - 1}",)) for i in range(1, 3000)]
        schedule = schedule_dag(tasks, 1, failed={"t0"})
        self.assertEqual(schedule.start_order, ("t0",))
        self.assertEqual(len(schedule.results), 3000)


class TestValidation(unittest.TestCase):
    def test_bad_task_fields(self) -> None:
        bad = [
            {"task_id": ""},
            {"task_id": " a"},
            {"task_id": 1},
            {"task_id": "a", "deps": "b"},
            {"task_id": "a", "deps": None},
            {"task_id": "a", "deps": ("",)},
            {"task_id": "a", "deps": (["b"],)},
            {"task_id": "a", "deps": ("b", "b")},
            {"task_id": "a", "deps": ("a",)},
            {"task_id": "a", "priority": 1.0},
            {"task_id": "a", "priority": True},
            {"task_id": "a", "duration": 0},
            {"task_id": "a", "duration": -1},
            {"task_id": "a", "duration": 1.5},
            {"task_id": "a", "duration": True},
        ]
        for kwargs in bad:
            with self.subTest(kwargs=kwargs), self.assertRaises(DagExecError):
                DagTask(**kwargs)

    def test_bad_records(self) -> None:
        bad = [None, "a", {"task_id": "a"}, [None], [{}], [{"task_id": "a", "retry": 1}], [{1: 2}]]
        for records in bad:
            with self.subTest(records=records), self.assertRaises(DagExecError):
                parse_tasks(records)

    def test_parses_records(self) -> None:
        records = [{"task_id": "b", "deps": ["a"], "priority": 2, "duration": 4}]
        self.assertEqual(parse_tasks(records), (DagTask("b", ("a",), 2, 4),))

    def test_bad_schedule_arguments(self) -> None:
        a = DagTask("a")
        bad = [
            (([a], 0), {}),
            (([a], -1), {}),
            (([a], 1.0), {}),
            (([a], True), {}),
            ((None, 1), {}),
            ((["a"], 1), {}),
            (([a, a], 1), {}),
            (([DagTask("b", ("missing",))], 1), {}),
            (([a], 1), {"failed": "a"}),
            (([a], 1), {"failed": None}),
            (([a], 1), {"failed": ["z"]}),
            (([a], 1), {"failed": [["a"]]}),
            (([a], 1), {"failed": ["a", "a"]}),
        ]
        for args, kwargs in bad:
            with self.subTest(args=args, kwargs=kwargs), self.assertRaises(DagExecError):
                schedule_dag(*args, **kwargs)

    def test_cycle_message_names_only_the_loop(self) -> None:
        tasks = [DagTask("a", ("b",)), DagTask("b", ("c",)), DagTask("c", ("b",))]
        with self.assertRaises(DagExecError) as caught:
            schedule_dag(tasks, 1)
        self.assertEqual(str(caught.exception), "dependency cycle: 'b' -> 'c' -> 'b'")


if __name__ == "__main__":
    unittest.main()
