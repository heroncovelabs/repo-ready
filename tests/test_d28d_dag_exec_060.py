import unittest

from repo_ready.d28d_dag_exec_060 import (
    DagExecError,
    Schedule,
    SkippedTask,
    Task,
    TaskRun,
    parse_tasks,
    schedule_dag,
)


def started(schedule: Schedule) -> list[str]:
    return [run.task_id for run in schedule.runs]


class TestScheduleDag(unittest.TestCase):
    def test_empty_input(self) -> None:
        self.assertEqual(schedule_dag([]), Schedule((), (), 0, 0))
        self.assertEqual(parse_tasks([]), ())

    def test_diamond_respects_dependencies_and_limit(self) -> None:
        tasks = [
            Task("d", ("b", "c")),
            Task("c", ("a",), duration=3),
            Task("b", ("a",)),
            Task("a", duration=2),
        ]
        schedule = schedule_dag(tasks, max_concurrency=2)
        self.assertEqual(
            schedule.runs,
            (
                TaskRun("a", 0, 2, True),
                TaskRun("b", 2, 3, True),
                TaskRun("c", 2, 5, True),
                TaskRun("d", 5, 6, True),
            ),
        )
        self.assertEqual((schedule.makespan, schedule.peak_concurrency), (6, 2))
        self.assertEqual(schedule, schedule_dag(reversed(tasks), max_concurrency=2))

    def test_limit_boundaries(self) -> None:
        tasks = [Task("b"), Task("a"), Task("c")]
        serial = schedule_dag(tasks)
        self.assertEqual(started(serial), ["a", "b", "c"])
        self.assertEqual((serial.makespan, serial.peak_concurrency), (3, 1))
        wide = schedule_dag(tasks, max_concurrency=10)
        self.assertEqual((wide.makespan, wide.peak_concurrency), (1, 3))

    def test_priority_then_id(self) -> None:
        tasks = [Task("a", priority=-1), Task("c", priority=5), Task("b", priority=5), Task("d")]
        self.assertEqual(started(schedule_dag(tasks)), ["b", "c", "d", "a"])

    def test_simultaneous_finishes_settle_before_next_start(self) -> None:
        tasks = [Task("a"), Task("b"), Task("y", ("a",)), Task("z", ("b",), priority=1)]
        self.assertEqual(started(schedule_dag(tasks, max_concurrency=2)), ["a", "b", "z", "y"])

    def test_failure_propagates_transitively(self) -> None:
        tasks = [
            Task("a"),
            Task("b"),
            Task("c", ("a",)),
            Task("d", ("c", "b")),
            Task("e", ("b",)),
        ]
        schedule = schedule_dag(tasks, max_concurrency=2, failed=["a", "b"])
        self.assertEqual(schedule.runs, (TaskRun("a", 0, 1, False), TaskRun("b", 0, 1, False)))
        self.assertEqual(
            schedule.skipped,
            (
                SkippedTask("c", ("a",)),
                SkippedTask("d", ("a", "b")),
                SkippedTask("e", ("b",)),
            ),
        )

    def test_unrelated_tasks_continue_and_skipped_failure_is_not_a_cause(self) -> None:
        tasks = [Task("a"), Task("b", ("a",)), Task("c", ("b",)), Task("x")]
        schedule = schedule_dag(tasks, failed={"a", "b"})
        self.assertEqual(started(schedule), ["a", "x"])
        self.assertTrue(schedule.runs[1].succeeded)
        self.assertEqual(
            schedule.skipped, (SkippedTask("b", ("a",)), SkippedTask("c", ("a",)))
        )

    def test_long_chain_does_not_recurse(self) -> None:
        tasks = [Task("t0")] + [Task(f"t{i}", (f"t{i - 1}",)) for i in range(1, 3000)]
        self.assertEqual(schedule_dag(tasks).makespan, 3000)

    def test_rejects_bad_graphs_and_arguments(self) -> None:
        cases = [
            ([Task("a"), Task("a")], {}),
            ([Task("a", ("missing",))], {}),
            ([Task("a", ("b",)), Task("b", ("a",))], {}),
            (["a"], {}),
            ("a", {}),
            (None, {}),
            ([Task("a")], {"max_concurrency": 0}),
            ([Task("a")], {"max_concurrency": True}),
            ([Task("a")], {"max_concurrency": 1.5}),
            ([Task("a")], {"failed": ["zz"]}),
            ([Task("a")], {"failed": "a"}),
            ([Task("a")], {"failed": ["a", "a"]}),
            ([Task("a")], {"failed": [1]}),
        ]
        for tasks, kwargs in cases:
            with self.subTest(tasks=tasks, kwargs=kwargs), self.assertRaises(DagExecError):
                schedule_dag(tasks, **kwargs)


class TestParseTasks(unittest.TestCase):
    def test_parses_records(self) -> None:
        records = [{"task_id": "b", "depends_on": ["c", "a"], "priority": 2, "duration": 4}]
        self.assertEqual(parse_tasks(records), (Task("b", ("a", "c"), 2, 4),))
        self.assertEqual(parse_tasks([{"task_id": "a"}]), (Task("a"),))

    def test_rejects_malformed_records(self) -> None:
        bad = [
            "a",
            {},
            {"task_id": "a", "retries": 1},
            {"task_id": "a", 1: 2},
            {"task_id": ""},
            {"task_id": " a"},
            {"task_id": 1},
            {"task_id": "a", "depends_on": "b"},
            {"task_id": "a", "depends_on": None},
            {"task_id": "a", "depends_on": [""]},
            {"task_id": "a", "depends_on": [["b"]]},
            {"task_id": "a", "depends_on": ["b", "b"]},
            {"task_id": "a", "depends_on": ["a"]},
            {"task_id": "a", "priority": "1"},
            {"task_id": "a", "priority": False},
            {"task_id": "a", "duration": 0},
            {"task_id": "a", "duration": 1.0},
        ]
        for record in bad:
            with self.subTest(record=record), self.assertRaises(DagExecError):
                parse_tasks([record])
        for records in (None, "a", {"task_id": "a"}):
            with self.subTest(records=records), self.assertRaises(DagExecError):
                parse_tasks(records)


if __name__ == "__main__":
    unittest.main()
