import unittest

from repo_ready.d28d_dag_exec_140 import (
    FAILED,
    SKIPPED,
    SUCCEEDED,
    DagExecError,
    ExecutionResult,
    Task,
    TaskRun,
    execute,
    tasks_from_records,
    validate_dag,
)

DIAMOND = (
    Task("build"),
    Task("lint", duration=2),
    Task("test", deps=("build",), duration=3),
    Task("docs", deps=("build",)),
    Task("release", deps=("test", "docs", "lint")),
)


class TestTask(unittest.TestCase):
    def test_defaults_and_dep_normalization(self) -> None:
        task = Task("t", deps=["b", "a"])
        self.assertEqual(task.deps, ("a", "b"))
        self.assertEqual((task.duration, task.priority), (1, 0))

    def test_rejects_invalid_fields(self) -> None:
        bad = [
            {"name": ""},
            {"name": "  "},
            {"name": " a"},
            {"name": 3},
            {"name": "a", "deps": "b"},
            {"name": "a", "deps": None},
            {"name": "a", "deps": ("b", "b")},
            {"name": "a", "deps": ("a",)},
            {"name": "a", "deps": ("",)},
            {"name": "a", "duration": 0},
            {"name": "a", "duration": -1},
            {"name": "a", "duration": 1.5},
            {"name": "a", "duration": True},
            {"name": "a", "priority": "1"},
            {"name": "a", "priority": False},
        ]
        for kwargs in bad:
            with self.subTest(kwargs=kwargs), self.assertRaises(DagExecError):
                Task(**kwargs)


class TestValidateDag(unittest.TestCase):
    def test_returns_tasks_by_name(self) -> None:
        self.assertEqual(list(validate_dag(DIAMOND)), ["build", "lint", "test", "docs", "release"])
        self.assertEqual(validate_dag([]), {})

    def test_rejects_malformed_graphs(self) -> None:
        cases = {
            "duplicate": [Task("a"), Task("a")],
            "unknown dep": [Task("a", deps=("ghost",))],
            "cycle": [Task("a", deps=("c",)), Task("b", deps=("a",)), Task("c", deps=("b",)), Task("d")],
            "not a task": [Task("a"), {"name": "b"}],
        }
        for label, tasks in cases.items():
            with self.subTest(label), self.assertRaises(DagExecError):
                validate_dag(tasks)

    def test_cycle_message_lists_members(self) -> None:
        with self.assertRaisesRegex(DagExecError, r"cycle among: a, b$"):
            validate_dag([Task("b", deps=("a",)), Task("a", deps=("b",)), Task("root")])

    def test_rejects_non_iterables(self) -> None:
        for tasks in (None, "abc", {"a": Task("a")}, 5):
            with self.subTest(tasks=tasks), self.assertRaises(DagExecError):
                validate_dag(tasks)


class TestExecute(unittest.TestCase):
    def test_empty_graph(self) -> None:
        result = execute([], max_concurrency=1)
        self.assertEqual(result, ExecutionResult(runs=(), makespan=0))
        self.assertTrue(result.ok)

    def test_serial_execution_orders_by_name(self) -> None:
        result = execute(DIAMOND, max_concurrency=1)
        self.assertEqual(result.order, ("build", "docs", "lint", "test", "release"))
        self.assertEqual(result.makespan, 8)
        self.assertTrue(result.ok)
        self.assertEqual(result.succeeded, result.order)

    def test_parallel_execution_respects_dependencies(self) -> None:
        result = execute(DIAMOND, max_concurrency=2)
        self.assertEqual(
            result.runs,
            (
                TaskRun("build", SUCCEEDED, 0, 1),
                TaskRun("lint", SUCCEEDED, 0, 2),
                TaskRun("docs", SUCCEEDED, 1, 2),
                TaskRun("test", SUCCEEDED, 2, 5),
                TaskRun("release", SUCCEEDED, 5, 6),
            ),
        )
        self.assertEqual(result.makespan, 6)

    def test_concurrency_limit_is_never_exceeded(self) -> None:
        tasks = [Task(f"t{i}", duration=1 + i % 3) for i in range(7)]
        for limit in (1, 2, 3, 7, 100):
            with self.subTest(limit=limit):
                runs = execute(tasks, max_concurrency=limit).runs
                for instant in range(max(run.end for run in runs)):
                    active = sum(1 for run in runs if run.start <= instant < run.end)
                    self.assertLessEqual(active, limit)

    def test_unbounded_concurrency_equals_critical_path(self) -> None:
        self.assertEqual(execute(DIAMOND, max_concurrency=len(DIAMOND)).makespan, 5)

    def test_priority_beats_name_order(self) -> None:
        tasks = [Task("a"), Task("b", priority=5), Task("c", priority=5), Task("d", priority=-1)]
        self.assertEqual(execute(tasks, max_concurrency=1).order, ("b", "c", "a", "d"))

    def test_input_order_does_not_matter(self) -> None:
        forward = execute(DIAMOND, max_concurrency=2)
        backward = execute(tuple(reversed(DIAMOND)), max_concurrency=2)
        self.assertEqual(forward, backward)

    def test_failure_propagates_to_descendants_only(self) -> None:
        result = execute(DIAMOND, max_concurrency=2, failures={"build"})
        self.assertEqual(result.failed, ("build",))
        self.assertEqual(result.succeeded, ("lint",))
        self.assertEqual(result.skipped, ("docs", "release", "test"))
        self.assertEqual({run.blocked_by for run in result.runs if run.status == SKIPPED}, {"build"})
        self.assertEqual(result.runs[-3:][0], TaskRun("docs", SKIPPED, blocked_by="build"))
        self.assertEqual(result.makespan, 2)
        self.assertFalse(result.ok)

    def test_failed_task_still_occupies_its_slot(self) -> None:
        tasks = [Task("a", duration=3), Task("b")]
        result = execute(tasks, max_concurrency=1, failures=["a"])
        self.assertEqual(result.runs, (TaskRun("a", FAILED, 0, 3), TaskRun("b", SUCCEEDED, 3, 4)))

    def test_skip_blamed_on_first_failure(self) -> None:
        tasks = [Task("slow", duration=2), Task("fast"), Task("join", deps=("fast", "slow"))]
        result = execute(tasks, max_concurrency=2, failures=("slow", "fast"))
        self.assertEqual(result.failed, ("fast", "slow"))
        self.assertEqual(result.runs[-1], TaskRun("join", SKIPPED, blocked_by="fast"))

    def test_leaf_failure_skips_nothing(self) -> None:
        result = execute(DIAMOND, max_concurrency=3, failures=["release"])
        self.assertEqual(result.failed, ("release",))
        self.assertEqual(result.skipped, ())

    def test_rejects_bad_parameters(self) -> None:
        cases = [
            {"max_concurrency": 0},
            {"max_concurrency": -2},
            {"max_concurrency": 1.0},
            {"max_concurrency": True},
            {"max_concurrency": None},
            {"max_concurrency": 1, "failures": "build"},
            {"max_concurrency": 1, "failures": None},
            {"max_concurrency": 1, "failures": ["ghost"]},
        ]
        for kwargs in cases:
            with self.subTest(kwargs=kwargs), self.assertRaises(DagExecError):
                execute(DIAMOND, **kwargs)

    def test_rejects_invalid_graph(self) -> None:
        with self.assertRaises(DagExecError):
            execute([Task("a", deps=("b",)), Task("b", deps=("a",))], max_concurrency=1)


class TestTasksFromRecords(unittest.TestCase):
    def test_builds_tasks(self) -> None:
        records = [
            {"name": "a"},
            {"name": "b", "deps": ["a"], "duration": 2, "priority": 1},
        ]
        self.assertEqual(
            tasks_from_records(records),
            (Task("a"), Task("b", deps=("a",), duration=2, priority=1)),
        )
        self.assertEqual(tasks_from_records([]), ())

    def test_records_round_trip_through_execute(self) -> None:
        tasks = tasks_from_records([{"name": "x"}, {"name": "y", "deps": ["x"]}])
        self.assertEqual(execute(tasks, max_concurrency=1).order, ("x", "y"))

    def test_rejects_malformed_records(self) -> None:
        cases = [
            None,
            "name",
            {"name": "a"},
            [["a"]],
            [{}],
            [{"deps": []}],
            [{"name": "a", "timeout": 5}],
            [{"name": "a", "duration": "2"}],
            [{"name": None}],
        ]
        for records in cases:
            with self.subTest(records=records), self.assertRaises(DagExecError):
                tasks_from_records(records)


if __name__ == "__main__":
    unittest.main()
