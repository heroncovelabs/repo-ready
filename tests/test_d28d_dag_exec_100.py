import unittest

from repo_ready.d28d_dag_exec_100 import (
    DagExecError,
    Schedule,
    Task,
    TaskRun,
    TaskStatus,
    schedule,
    tasks_from_records,
)

DIAMOND = (
    Task("a", duration=2),
    Task("b", deps=("a",), duration=3),
    Task("c", deps=("a",), duration=1),
    Task("d", deps=("b", "c")),
)


class TestTask(unittest.TestCase):
    def test_defaults_and_normalized_deps(self) -> None:
        task = Task("x", deps=["z", "y"])
        self.assertEqual(task.deps, ("y", "z"))
        self.assertEqual((task.duration, task.priority), (1, 0))

    def test_boundary_values_are_accepted(self) -> None:
        self.assertEqual(Task("x", duration=1, priority=-5).priority, -5)

    def test_rejects_invalid_fields(self) -> None:
        bad = [
            {"task_id": ""},
            {"task_id": " x"},
            {"task_id": 3},
            {"deps": "ab"},
            {"deps": 5},
            {"deps": ("",)},
            {"deps": ("y", "y")},
            {"deps": ("x",)},
            {"duration": 0},
            {"duration": -1},
            {"duration": 1.5},
            {"duration": True},
            {"priority": "high"},
            {"priority": False},
        ]
        for overrides in bad:
            kwargs = {"task_id": "x", **overrides}
            with self.subTest(kwargs=kwargs), self.assertRaises(DagExecError):
                Task(**kwargs)


class TestSchedule(unittest.TestCase):
    def test_empty_graph(self) -> None:
        self.assertEqual(schedule([], max_concurrency=1), Schedule(runs=(), makespan=0, peak_concurrency=0))

    def test_single_task(self) -> None:
        result = schedule([Task("only", duration=4)], max_concurrency=1)
        self.assertEqual(result.runs, (TaskRun("only", TaskStatus.SUCCEEDED, 0, 4),))
        self.assertEqual(result.makespan, 4)

    def test_diamond_with_parallel_slots(self) -> None:
        result = schedule(DIAMOND, max_concurrency=2)
        self.assertEqual(
            result.runs,
            (
                TaskRun("a", TaskStatus.SUCCEEDED, 0, 2),
                TaskRun("b", TaskStatus.SUCCEEDED, 2, 5),
                TaskRun("c", TaskStatus.SUCCEEDED, 2, 3),
                TaskRun("d", TaskStatus.SUCCEEDED, 5, 6),
            ),
        )
        self.assertEqual((result.makespan, result.peak_concurrency), (6, 2))

    def test_serial_execution_with_one_slot(self) -> None:
        result = schedule(DIAMOND, max_concurrency=1)
        self.assertEqual(result.start_order, ("a", "b", "c", "d"))
        self.assertEqual([(run.start, run.end) for run in result.runs], [(0, 2), (2, 5), (5, 6), (6, 7)])
        self.assertEqual(result.peak_concurrency, 1)

    def test_concurrency_limit_is_respected(self) -> None:
        tasks = [Task(f"t{i}", duration=1 + i % 3) for i in range(7)]
        for limit in (1, 2, 3, 7, 100):
            with self.subTest(limit=limit):
                result = schedule(tasks, max_concurrency=limit)
                self.assertEqual(result.peak_concurrency, min(limit, 7))
                for moment in range(result.makespan):
                    in_flight = [run for run in result.runs if run.start <= moment < run.end]
                    self.assertLessEqual(len(in_flight), limit)

    def test_ready_order_uses_priority_then_id(self) -> None:
        tasks = [Task("c"), Task("a"), Task("b", priority=1), Task("d", priority=-1)]
        self.assertEqual(schedule(tasks, max_concurrency=1).start_order, ("b", "a", "c", "d"))

    def test_result_is_independent_of_input_order(self) -> None:
        forward = schedule(DIAMOND, max_concurrency=2, failures=["c"])
        backward = schedule(reversed(DIAMOND), max_concurrency=2, failures=("c",))
        self.assertEqual(forward, backward)

    def test_failure_skips_transitive_dependents(self) -> None:
        tasks = [*DIAMOND, Task("e", deps=("d",)), Task("f")]
        result = schedule(tasks, max_concurrency=2, failures={"c"})
        self.assertEqual(result.ids_with(TaskStatus.SUCCEEDED), ("a", "b", "f"))
        self.assertEqual(result.ids_with(TaskStatus.FAILED), ("c",))
        self.assertEqual(result.ids_with(TaskStatus.SKIPPED), ("d", "e"))
        self.assertEqual(result.run("e"), TaskRun("e", TaskStatus.SKIPPED, blocked_by=("c",)))
        self.assertEqual(result.start_order, ("a", "f", "b", "c"))
        self.assertEqual(result.makespan, 5)

    def test_blocked_by_collects_every_failed_ancestor(self) -> None:
        result = schedule(DIAMOND, max_concurrency=2, failures=["b", "c"])
        self.assertEqual(result.run("d").blocked_by, ("b", "c"))

    def test_failed_root_skips_everything_downstream(self) -> None:
        result = schedule(DIAMOND, max_concurrency=4, failures=["a"])
        self.assertEqual(result.start_order, ("a",))
        self.assertEqual(result.ids_with(TaskStatus.SKIPPED), ("b", "c", "d"))
        self.assertEqual(result.makespan, 2)

    def test_run_lookup_of_unknown_id(self) -> None:
        with self.assertRaises(KeyError):
            schedule(DIAMOND, max_concurrency=1).run("zzz")

    def test_rejects_invalid_graphs(self) -> None:
        cases = {
            "duplicate": [Task("a"), Task("a")],
            "unknown dep": [Task("a", deps=("ghost",))],
            "cycle": [Task("a", deps=("c",)), Task("b", deps=("a",)), Task("c", deps=("b",)), Task("d")],
            "not a task": [Task("a"), {"id": "b"}],
        }
        for name, tasks in cases.items():
            with self.subTest(name), self.assertRaises(DagExecError):
                schedule(tasks, max_concurrency=1)

    def test_cycle_message_names_cycle_members(self) -> None:
        tasks = [Task("x", deps=("y",)), Task("y", deps=("x",)), Task("free")]
        with self.assertRaisesRegex(DagExecError, r"cycle among tasks: x, y$"):
            schedule(tasks, max_concurrency=1)

    def test_rejects_invalid_options(self) -> None:
        cases = [
            {"max_concurrency": 0},
            {"max_concurrency": -2},
            {"max_concurrency": 1.0},
            {"max_concurrency": True},
            {"max_concurrency": 1, "failures": "a"},
            {"max_concurrency": 1, "failures": ["ghost"]},
            {"max_concurrency": 1, "failures": 7},
        ]
        for kwargs in cases:
            with self.subTest(kwargs=kwargs), self.assertRaises(DagExecError):
                schedule(DIAMOND, **kwargs)

    def test_rejects_non_iterable_tasks(self) -> None:
        for tasks in (None, "abc", 3):
            with self.subTest(tasks=tasks), self.assertRaises(DagExecError):
                schedule(tasks, max_concurrency=1)


class TestTasksFromRecords(unittest.TestCase):
    def test_builds_tasks_with_defaults(self) -> None:
        records = [{"id": "a"}, {"id": "b", "deps": ["a"], "duration": 3, "priority": 2}]
        self.assertEqual(tasks_from_records(records), (Task("a"), Task("b", ("a",), 3, 2)))

    def test_empty_records(self) -> None:
        self.assertEqual(tasks_from_records([]), ())

    def test_rejects_malformed_records(self) -> None:
        bad = [
            [{"deps": []}],
            [{"id": "a", "after": ["b"]}],
            [{"id": "a", "duration": "2"}],
            [{"id": "a", "deps": "b"}],
            [{"id": None}],
            ["a"],
            [None],
        ]
        for records in bad:
            with self.subTest(records=records), self.assertRaises(DagExecError):
                tasks_from_records(records)

    def test_rejects_non_iterable_records(self) -> None:
        for records in (None, "abc", {"id": "a"}):
            with self.subTest(records=records), self.assertRaises(DagExecError):
                tasks_from_records(records)

    def test_round_trip_through_schedule(self) -> None:
        records = [{"id": "build", "duration": 2}, {"id": "test", "deps": ["build"]}, {"id": "lint"}]
        result = schedule(tasks_from_records(records), max_concurrency=2)
        self.assertEqual(result.start_order, ("build", "lint", "test"))
        self.assertEqual(result.makespan, 3)


if __name__ == "__main__":
    unittest.main()
