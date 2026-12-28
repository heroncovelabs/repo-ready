import dataclasses
import unittest

from repo_ready.d28d_dag_exec_030 import (
    STATUS_FAILED,
    STATUS_SKIPPED,
    STATUS_SUCCEEDED,
    DagError,
    Schedule,
    Task,
    TaskRun,
    parse_tasks,
    schedule,
)


def timeline(result: Schedule) -> list[tuple[str, int | None, int | None]]:
    return [(run.name, run.start, run.end) for run in result.runs]


class TestTask(unittest.TestCase):
    def test_defaults_and_normalization(self) -> None:
        task = Task("build", ["fetch", "configure"])  # type: ignore[arg-type]
        self.assertEqual(task.deps, ("fetch", "configure"))
        self.assertEqual((task.duration, task.priority), (1, 0))

    def test_frozen(self) -> None:
        with self.assertRaises(dataclasses.FrozenInstanceError):
            Task("a").name = "b"  # type: ignore[misc]

    def test_invalid_fields(self) -> None:
        cases = [
            ({"name": ""}, "non-empty"),
            ({"name": "  "}, "non-empty"),
            ({"name": 3}, "non-empty"),
            ({"name": "a", "deps": "b"}, "sequence"),
            ({"name": "a", "deps": None}, "sequence"),
            ({"name": "a", "deps": ("b", "")}, "non-empty strings"),
            ({"name": "a", "deps": ("b", 1)}, "non-empty strings"),
            ({"name": "a", "deps": ("b", "b")}, "duplicate"),
            ({"name": "a", "deps": ("a",)}, "itself"),
            ({"name": "a", "duration": 0}, "duration"),
            ({"name": "a", "duration": -1}, "duration"),
            ({"name": "a", "duration": 1.5}, "duration"),
            ({"name": "a", "duration": True}, "duration"),
            ({"name": "a", "priority": "high"}, "priority"),
            ({"name": "a", "priority": False}, "priority"),
        ]
        for kwargs, message in cases:
            with self.subTest(kwargs=kwargs):
                with self.assertRaisesRegex(DagError, message):
                    Task(**kwargs)  # type: ignore[arg-type]

    def test_error_is_value_error(self) -> None:
        self.assertTrue(issubclass(DagError, ValueError))


class TestScheduleHappyPath(unittest.TestCase):
    def test_empty_dag(self) -> None:
        result = schedule([], max_concurrency=1)
        self.assertEqual(result, Schedule(runs=(), makespan=0))
        self.assertTrue(result.ok)

    def test_single_task(self) -> None:
        result = schedule([Task("a", duration=3)], 1)
        self.assertEqual(result.runs, (TaskRun("a", STATUS_SUCCEEDED, 0, 3),))
        self.assertEqual(result.makespan, 3)

    def test_chain_runs_sequentially(self) -> None:
        tasks = [Task("c", ("b",)), Task("b", ("a",), duration=2), Task("a")]
        result = schedule(tasks, 4)
        self.assertEqual(timeline(result), [("a", 0, 1), ("b", 1, 3), ("c", 3, 4)])
        self.assertEqual(result.succeeded, ("a", "b", "c"))

    def test_diamond(self) -> None:
        tasks = [
            Task("root"),
            Task("left", ("root",), duration=2),
            Task("right", ("root",), duration=3),
            Task("join", ("left", "right")),
        ]
        result = schedule(tasks, 2)
        self.assertEqual(
            timeline(result),
            [("root", 0, 1), ("left", 1, 3), ("right", 1, 4), ("join", 4, 5)],
        )
        self.assertEqual(result.makespan, 5)
        self.assertTrue(result.ok)

    def test_concurrency_limit_of_one_serializes(self) -> None:
        tasks = [Task(name, duration=2) for name in ("c", "a", "b")]
        result = schedule(tasks, 1)
        self.assertEqual(timeline(result), [("a", 0, 2), ("b", 2, 4), ("c", 4, 6)])

    def test_concurrency_limit_caps_in_flight(self) -> None:
        tasks = [Task(f"t{i}", duration=1 + i % 3) for i in range(7)]
        result = schedule(tasks, 3)
        for moment in range(result.makespan):
            in_flight = [r for r in result.runs if r.start <= moment < r.end]
            self.assertLessEqual(len(in_flight), 3)
        self.assertEqual(len(result.succeeded), 7)

    def test_limit_larger_than_dag(self) -> None:
        tasks = [Task("a"), Task("b"), Task("c")]
        result = schedule(tasks, 100)
        self.assertEqual(timeline(result), [("a", 0, 1), ("b", 0, 1), ("c", 0, 1)])


class TestReadyOrdering(unittest.TestCase):
    def test_priority_then_name(self) -> None:
        tasks = [Task("b"), Task("a"), Task("z", priority=5), Task("y", priority=5)]
        result = schedule(tasks, 1)
        self.assertEqual([run.name for run in result.runs], ["y", "z", "a", "b"])

    def test_negative_priority_runs_last(self) -> None:
        tasks = [Task("a", priority=-1), Task("b")]
        self.assertEqual([r.name for r in schedule(tasks, 1).runs], ["b", "a"])

    def test_newly_ready_task_competes_by_priority(self) -> None:
        tasks = [
            Task("first"),
            Task("waiting"),
            Task("urgent", ("first",), priority=10),
        ]
        result = schedule(tasks, 1)
        self.assertEqual(
            timeline(result), [("first", 0, 1), ("urgent", 1, 2), ("waiting", 2, 3)]
        )

    def test_simultaneous_finishes_release_in_name_order(self) -> None:
        tasks = [Task("b"), Task("a"), Task("after_b", ("b",)), Task("after_a", ("a",))]
        result = schedule(tasks, 2)
        self.assertEqual(
            timeline(result),
            [("a", 0, 1), ("b", 0, 1), ("after_a", 1, 2), ("after_b", 1, 2)],
        )

    def test_input_order_does_not_matter(self) -> None:
        tasks = [
            Task("a", duration=2),
            Task("b", ("a",)),
            Task("c", ("a",), priority=1),
            Task("d"),
            Task("e", ("b", "d"), duration=3),
        ]
        expected = schedule(tasks, 2)
        self.assertEqual(schedule(list(reversed(tasks)), 2), expected)
        self.assertEqual(schedule(tasks[2:] + tasks[:2], 2), expected)
        self.assertEqual(schedule(tuple(tasks), 2), expected)


class TestFailurePropagation(unittest.TestCase):
    def test_failure_skips_transitive_dependents(self) -> None:
        tasks = [
            Task("a"),
            Task("b", ("a",)),
            Task("c", ("b",)),
            Task("side"),
        ]
        result = schedule(tasks, 2, failures={"a"})
        self.assertEqual(
            result.runs,
            (
                TaskRun("a", STATUS_FAILED, 0, 1),
                TaskRun("side", STATUS_SUCCEEDED, 0, 1),
                TaskRun("b", STATUS_SKIPPED, blocked_by="a"),
                TaskRun("c", STATUS_SKIPPED, blocked_by="a"),
            ),
        )
        self.assertEqual(result.failed, ("a",))
        self.assertEqual(result.skipped, ("b", "c"))
        self.assertEqual(result.succeeded, ("side",))
        self.assertFalse(result.ok)

    def test_independent_branch_keeps_running(self) -> None:
        tasks = [
            Task("bad"),
            Task("good", duration=2),
            Task("after_good", ("good",)),
            Task("join", ("bad", "after_good")),
        ]
        result = schedule(tasks, 2, failures=["bad"])
        self.assertEqual(result.succeeded, ("good", "after_good"))
        self.assertEqual(result.skipped, ("join",))
        self.assertEqual(result.makespan, 3)

    def test_first_failure_is_reported_as_blocker(self) -> None:
        tasks = [
            Task("slow", duration=3),
            Task("fast"),
            Task("join", ("slow", "fast")),
        ]
        result = schedule(tasks, 2, failures=("slow", "fast"))
        self.assertEqual(result.failed, ("fast", "slow"))
        self.assertEqual(result.runs[-1], TaskRun("join", STATUS_SKIPPED, blocked_by="fast"))

    def test_failed_leaf_skips_nothing(self) -> None:
        result = schedule([Task("a"), Task("b", ("a",))], 1, failures={"b"})
        self.assertEqual(result.succeeded, ("a",))
        self.assertEqual(result.failed, ("b",))
        self.assertEqual(result.skipped, ())

    def test_failure_frees_capacity(self) -> None:
        tasks = [Task("a"), Task("b", ("a",), duration=5), Task("c", duration=2)]
        result = schedule(tasks, 1, failures={"a"})
        self.assertEqual(timeline(result), [("a", 0, 1), ("c", 1, 3), ("b", None, None)])
        self.assertEqual(result.makespan, 3)


class TestScheduleValidation(unittest.TestCase):
    def test_invalid_max_concurrency(self) -> None:
        for value in (0, -1, 1.0, True, "2", None):
            with self.subTest(value=value):
                with self.assertRaisesRegex(DagError, "max_concurrency"):
                    schedule([Task("a")], value)  # type: ignore[arg-type]

    def test_invalid_task_container(self) -> None:
        for value in ("abc", None, {Task("a")}):
            with self.subTest(value=value):
                with self.assertRaisesRegex(DagError, "sequence"):
                    schedule(value, 1)  # type: ignore[arg-type]

    def test_non_task_entries(self) -> None:
        with self.assertRaisesRegex(DagError, "Task instances"):
            schedule([Task("a"), {"name": "b"}], 1)  # type: ignore[list-item]

    def test_duplicate_names(self) -> None:
        with self.assertRaisesRegex(DagError, "duplicate task name 'a'"):
            schedule([Task("a"), Task("a", duration=2)], 1)

    def test_unknown_dependency(self) -> None:
        with self.assertRaisesRegex(DagError, "unknown dependencies x, y"):
            schedule([Task("a", ("y", "x"))], 1)

    def test_cycle(self) -> None:
        tasks = [Task("a", ("c",)), Task("b", ("a",)), Task("c", ("b",)), Task("d", ("c",))]
        with self.assertRaisesRegex(DagError, "cycle; unschedulable tasks: a, b, c, d"):
            schedule([Task("root"), *tasks], 1)

    def test_invalid_failures(self) -> None:
        with self.assertRaisesRegex(DagError, "unknown tasks ghost"):
            schedule([Task("a")], 1, failures={"ghost"})
        with self.assertRaisesRegex(DagError, "iterable of task names"):
            schedule([Task("a")], 1, failures="a")
        with self.assertRaisesRegex(DagError, "iterable of task names"):
            schedule([Task("a")], 1, failures=[["a"]])  # type: ignore[list-item]


class TestParseTasks(unittest.TestCase):
    def test_parses_records(self) -> None:
        tasks = parse_tasks(
            [
                {"name": "a"},
                {"name": "b", "deps": ["a"], "duration": 2, "priority": 1},
            ]
        )
        self.assertEqual(tasks, (Task("a"), Task("b", ("a",), 2, 1)))
        self.assertEqual(schedule(tasks, 1).makespan, 3)

    def test_empty_records(self) -> None:
        self.assertEqual(parse_tasks([]), ())

    def test_malformed_records(self) -> None:
        cases = [
            ([["a"]], "record 0: expected a mapping"),
            ([{"name": "a"}, {"deps": []}], "record 1: missing 'name'"),
            ([{"name": "a", "extra": 1, "cost": 2}], "record 0: unknown keys cost, extra"),
            ([{"name": "a", "duration": "1"}], "record 0: task 'a': duration"),
            ([{"name": None}], "record 0: task name"),
        ]
        for records, message in cases:
            with self.subTest(records=records):
                with self.assertRaisesRegex(DagError, message):
                    parse_tasks(records)  # type: ignore[arg-type]

    def test_rejects_non_iterable_of_mappings(self) -> None:
        for value in ("name", {"name": "a"}):
            with self.subTest(value=value):
                with self.assertRaisesRegex(DagError, "iterable of mappings"):
                    parse_tasks(value)  # type: ignore[arg-type]


if __name__ == "__main__":
    unittest.main()
