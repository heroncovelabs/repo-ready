import dataclasses
import unittest

from repo_ready.d28d_dag_exec_130 import (
    DagExecError,
    ScheduleResult,
    Task,
    TaskRun,
    parse_tasks,
    schedule_dag,
)


def timeline(result: ScheduleResult) -> list[tuple[str, str, int | None, int | None]]:
    return [(run.name, run.status, run.start, run.end) for run in result.runs]


class TestHappyPath(unittest.TestCase):
    def test_empty_dag(self) -> None:
        self.assertEqual(schedule_dag([], 1), ScheduleResult((), 0, 0))

    def test_single_task(self) -> None:
        result = schedule_dag([Task("a", duration=3)], 1)
        self.assertEqual(result.runs, (TaskRun("a", "succeeded", 0, 3),))
        self.assertEqual(result.makespan, 3)
        self.assertEqual(result.max_parallel, 1)

    def test_chain_runs_sequentially(self) -> None:
        tasks = [Task("c", ("b",)), Task("b", ("a",)), Task("a")]
        result = schedule_dag(tasks, 4)
        self.assertEqual(
            timeline(result),
            [("a", "succeeded", 0, 1), ("b", "succeeded", 1, 2), ("c", "succeeded", 2, 3)],
        )
        self.assertEqual(result.succeeded, ("a", "b", "c"))

    def test_diamond_with_unlimited_capacity(self) -> None:
        tasks = [
            Task("root"),
            Task("left", ("root",), duration=2),
            Task("right", ("root",), duration=3),
            Task("join", ("left", "right")),
        ]
        result = schedule_dag(tasks, 10)
        self.assertEqual(
            timeline(result),
            [
                ("root", "succeeded", 0, 1),
                ("left", "succeeded", 1, 3),
                ("right", "succeeded", 1, 4),
                ("join", "succeeded", 4, 5),
            ],
        )
        self.assertEqual(result.makespan, 5)
        self.assertEqual(result.max_parallel, 2)

    def test_parse_tasks_then_schedule(self) -> None:
        records = [
            {"name": "build", "duration": 2},
            {"name": "test", "deps": ["build"], "priority": 1},
        ]
        tasks = parse_tasks(records)
        self.assertEqual(tasks, (Task("build", (), 2, 0), Task("test", ("build",), 1, 1)))
        self.assertEqual(schedule_dag(tasks, 1).makespan, 3)

    def test_parse_tasks_empty(self) -> None:
        self.assertEqual(parse_tasks([]), ())


class TestConcurrency(unittest.TestCase):
    def test_limit_of_one_serialises_independent_tasks(self) -> None:
        tasks = [Task(name) for name in ("c", "a", "b")]
        result = schedule_dag(tasks, 1)
        self.assertEqual(
            timeline(result),
            [("a", "succeeded", 0, 1), ("b", "succeeded", 1, 2), ("c", "succeeded", 2, 3)],
        )
        self.assertEqual(result.max_parallel, 1)

    def test_limit_bounds_parallelism(self) -> None:
        tasks = [Task(f"t{i}", duration=2) for i in range(5)]
        result = schedule_dag(tasks, 2)
        self.assertEqual(result.max_parallel, 2)
        self.assertEqual(result.makespan, 6)
        self.assertEqual([run.start for run in result.runs], [0, 0, 2, 2, 4])

    def test_freed_slot_is_reused_immediately(self) -> None:
        tasks = [Task("long", duration=5), Task("short1"), Task("short2"), Task("short3")]
        result = schedule_dag(tasks, 2)
        self.assertEqual(
            timeline(result),
            [
                ("long", "succeeded", 0, 5),
                ("short1", "succeeded", 0, 1),
                ("short2", "succeeded", 1, 2),
                ("short3", "succeeded", 2, 3),
            ],
        )

    def test_limit_larger_than_task_count(self) -> None:
        result = schedule_dag([Task("a"), Task("b")], 1000)
        self.assertEqual(result.max_parallel, 2)
        self.assertEqual(result.makespan, 1)


class TestOrdering(unittest.TestCase):
    def test_ties_break_by_name(self) -> None:
        tasks = [Task("zeta"), Task("alpha"), Task("mid")]
        self.assertEqual(schedule_dag(tasks, 1).succeeded, ("alpha", "mid", "zeta"))

    def test_priority_wins_over_name(self) -> None:
        tasks = [Task("a"), Task("b", priority=5), Task("c", priority=-1)]
        self.assertEqual(schedule_dag(tasks, 1).succeeded, ("b", "a", "c"))

    def test_runs_keep_start_order_for_same_start_time(self) -> None:
        tasks = [Task("a"), Task("b", priority=1)]
        self.assertEqual([run.name for run in schedule_dag(tasks, 2).runs], ["b", "a"])

    def test_newly_ready_task_competes_with_waiting_ones(self) -> None:
        tasks = [Task("a"), Task("b"), Task("urgent", ("a",), priority=9)]
        self.assertEqual(schedule_dag(tasks, 1).succeeded, ("a", "urgent", "b"))

    def test_input_order_does_not_matter(self) -> None:
        tasks = [Task("a"), Task("b", ("a",)), Task("c"), Task("d", ("b", "c"), duration=2)]
        first = schedule_dag(tasks, 2, failures=["c"])
        self.assertEqual(first, schedule_dag(list(reversed(tasks)), 2, failures=("c",)))


class TestFailurePropagation(unittest.TestCase):
    def test_failure_skips_transitive_dependents(self) -> None:
        tasks = [
            Task("a"),
            Task("b", ("a",)),
            Task("c", ("b",)),
            Task("other"),
        ]
        result = schedule_dag(tasks, 1, failures={"a"})
        self.assertEqual(
            timeline(result),
            [
                ("a", "failed", 0, 1),
                ("other", "succeeded", 1, 2),
                ("b", "skipped", None, None),
                ("c", "skipped", None, None),
            ],
        )
        self.assertEqual(result.failed, ("a",))
        self.assertEqual(result.skipped, ("b", "c"))
        self.assertEqual(result.makespan, 2)

    def test_join_skipped_when_any_parent_fails(self) -> None:
        tasks = [Task("a"), Task("b", duration=3), Task("join", ("a", "b"))]
        result = schedule_dag(tasks, 2, failures=["a"])
        self.assertEqual(result.succeeded, ("b",))
        self.assertEqual(result.skipped, ("join",))
        self.assertEqual(result.makespan, 3)

    def test_failed_leaf_does_not_affect_siblings(self) -> None:
        tasks = [Task("root"), Task("x", ("root",)), Task("y", ("root",))]
        result = schedule_dag(tasks, 2, failures=["x"])
        self.assertEqual(result.succeeded, ("root", "y"))
        self.assertEqual(result.failed, ("x",))
        self.assertEqual(result.skipped, ())

    def test_multiple_failures_share_descendant(self) -> None:
        tasks = [Task("a"), Task("b"), Task("c", ("a", "b"))]
        result = schedule_dag(tasks, 2, failures=["a", "b"])
        self.assertEqual(result.failed, ("a", "b"))
        self.assertEqual(result.skipped, ("c",))

    def test_everything_fails_at_root(self) -> None:
        tasks = [Task("root"), Task("a", ("root",)), Task("b", ("a",))]
        result = schedule_dag(tasks, 3, failures=["root"])
        self.assertEqual(result.runs[0], TaskRun("root", "failed", 0, 1))
        self.assertEqual(result.skipped, ("a", "b"))
        self.assertEqual(result.makespan, 1)


class TestResultTypes(unittest.TestCase):
    def test_dataclasses_are_frozen(self) -> None:
        result = schedule_dag([Task("a")], 1)
        with self.assertRaises(dataclasses.FrozenInstanceError):
            result.makespan = 9  # type: ignore[misc]
        with self.assertRaises(dataclasses.FrozenInstanceError):
            result.runs[0].status = "failed"  # type: ignore[misc]


class TestInvalidTasks(unittest.TestCase):
    def assert_error(self, tasks: object, message: str, max_concurrency: object = 1) -> None:
        with self.assertRaises(DagExecError) as ctx:
            schedule_dag(tasks, max_concurrency)  # type: ignore[arg-type]
        self.assertIn(message, str(ctx.exception))
        self.assertIsInstance(ctx.exception, ValueError)

    def test_tasks_not_a_sequence(self) -> None:
        self.assert_error("ab", "tasks must be a sequence")
        self.assert_error(None, "tasks must be a sequence")

    def test_element_not_a_task(self) -> None:
        self.assert_error([{"name": "a"}], "tasks[0] must be a Task")

    def test_bad_names(self) -> None:
        self.assert_error([Task("")], "tasks[0].name must be a non-empty string")
        self.assert_error([Task("  ")], "non-empty string")
        self.assert_error([Task(3)], "non-empty string")  # type: ignore[arg-type]

    def test_duplicate_names(self) -> None:
        self.assert_error([Task("a"), Task("a")], "duplicate task name: 'a'")

    def test_bad_deps(self) -> None:
        self.assert_error([Task("a", ["b"])], "deps must be a tuple")  # type: ignore[arg-type]
        self.assert_error([Task("a", ("",))], "dependency must be a non-empty string")
        self.assert_error([Task("b"), Task("a", ("b", "b"))], "lists a dependency twice")
        self.assert_error([Task("a", ("a",))], "depends on itself")
        self.assert_error([Task("a", ("y", "x"))], "unknown dependencies: x, y")

    def test_bad_duration(self) -> None:
        self.assert_error([Task("a", duration=0)], "duration must be >= 1")
        self.assert_error([Task("a", duration=-2)], "duration must be >= 1")
        self.assert_error([Task("a", duration=1.5)], "duration must be an integer")  # type: ignore[arg-type]
        self.assert_error([Task("a", duration=True)], "duration must be an integer")  # type: ignore[arg-type]

    def test_bad_priority(self) -> None:
        self.assert_error([Task("a", priority="high")], "priority must be an integer")  # type: ignore[arg-type]

    def test_cycle(self) -> None:
        tasks = [Task("a", ("c",)), Task("b", ("a",)), Task("c", ("b",)), Task("ok")]
        self.assert_error(tasks, "dependency cycle among: a, b, c")

    def test_bad_max_concurrency(self) -> None:
        self.assert_error([Task("a")], "max_concurrency must be >= 1", 0)
        self.assert_error([Task("a")], "max_concurrency must be an integer", 2.0)
        self.assert_error([Task("a")], "max_concurrency must be an integer", True)
        self.assert_error([], "max_concurrency must be >= 1", -1)

    def test_bad_failures(self) -> None:
        with self.assertRaisesRegex(DagExecError, "failures name unknown tasks: x"):
            schedule_dag([Task("a")], 1, failures=["x"])
        with self.assertRaisesRegex(DagExecError, "failures must be an iterable"):
            schedule_dag([Task("a")], 1, failures="a")
        with self.assertRaisesRegex(DagExecError, "failures must be an iterable"):
            schedule_dag([Task("a")], 1, failures=5)  # type: ignore[arg-type]
        with self.assertRaisesRegex(DagExecError, "failures entry must be a non-empty string"):
            schedule_dag([Task("a")], 1, failures=[None])  # type: ignore[list-item]


class TestMalformedRecords(unittest.TestCase):
    def assert_error(self, records: object, message: str) -> None:
        with self.assertRaises(DagExecError) as ctx:
            parse_tasks(records)  # type: ignore[arg-type]
        self.assertIn(message, str(ctx.exception))

    def test_records_not_a_sequence(self) -> None:
        self.assert_error({"name": "a"}, "records must be a sequence")
        self.assert_error("a", "records must be a sequence")

    def test_record_not_a_mapping(self) -> None:
        self.assert_error([["a"]], "records[0] must be a mapping")

    def test_missing_name(self) -> None:
        self.assert_error([{"deps": []}], "records[0] is missing 'name'")

    def test_unknown_keys(self) -> None:
        self.assert_error([{"name": "a", "timeout": 1, "after": []}], "unknown keys: after, timeout")

    def test_deps_not_a_sequence(self) -> None:
        self.assert_error([{"name": "a", "deps": "b"}], "records[0].deps must be a sequence")
        self.assert_error([{"name": "a", "deps": 7}], "records[0].deps must be a sequence")

    def test_record_values_are_validated(self) -> None:
        self.assert_error([{"name": "a", "duration": "1"}], "duration must be an integer")
        self.assert_error([{"name": "a", "deps": ["missing"]}], "unknown dependencies: missing")
        self.assert_error([{"name": None}], "name must be a non-empty string")


if __name__ == "__main__":
    unittest.main()
