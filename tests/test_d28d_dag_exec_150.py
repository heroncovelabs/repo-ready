import dataclasses
import unittest

from repo_ready.d28d_dag_exec_150 import (
    DagExecError,
    Schedule,
    Task,
    TaskRun,
    parse_tasks,
    schedule,
)


def spans(result: Schedule) -> list[tuple[str, int, int]]:
    return [(run.name, run.start, run.end) for run in result.runs]


class TestTask(unittest.TestCase):
    def test_defaults_and_normalized_deps(self) -> None:
        task = Task("build", ["b", "a"])  # type: ignore[arg-type]
        self.assertEqual(task, Task("build", ("a", "b"), duration=1, priority=0, fails=False))

    def test_is_frozen(self) -> None:
        with self.assertRaises(dataclasses.FrozenInstanceError):
            Task("a").duration = 3  # type: ignore[misc]

    def test_boundary_values_accepted(self) -> None:
        self.assertEqual(Task("a", duration=1, priority=-5).priority, -5)

    def test_invalid_fields(self) -> None:
        cases = [
            ({"name": ""}, "task name must be a non-empty string"),
            ({"name": "  "}, "task name must be a non-empty string"),
            ({"name": 7}, "task name must be a non-empty string"),
            ({"name": "a", "deps": "b"}, "deps must be a sequence"),
            ({"name": "a", "deps": None}, "deps must be a sequence"),
            ({"name": "a", "deps": ("",)}, "dependency names must be non-empty"),
            ({"name": "a", "deps": (1,)}, "dependency names must be non-empty"),
            ({"name": "a", "deps": ("b", "b")}, "duplicate dependency"),
            ({"name": "a", "deps": ("a",)}, "depends on itself"),
            ({"name": "a", "duration": 0}, "duration must be an integer >= 1"),
            ({"name": "a", "duration": 1.5}, "duration must be an integer >= 1"),
            ({"name": "a", "duration": True}, "duration must be an integer >= 1"),
            ({"name": "a", "priority": "high"}, "priority must be an integer"),
            ({"name": "a", "priority": False}, "priority must be an integer"),
            ({"name": "a", "fails": 1}, "fails must be a bool"),
        ]
        for kwargs, message in cases:
            with self.subTest(kwargs=kwargs):
                with self.assertRaisesRegex(DagExecError, message):
                    Task(**kwargs)  # type: ignore[arg-type]

    def test_error_is_value_error(self) -> None:
        self.assertTrue(issubclass(DagExecError, ValueError))


class TestScheduleHappyPath(unittest.TestCase):
    def test_empty_dag(self) -> None:
        result = schedule([], 1)
        self.assertEqual(result, Schedule((), (), 0))
        self.assertTrue(result.ok)

    def test_single_task(self) -> None:
        result = schedule([Task("only", duration=3)], 1)
        self.assertEqual(result.runs, (TaskRun("only", 0, 3, "succeeded"),))
        self.assertEqual(result.makespan, 3)

    def test_chain_runs_sequentially(self) -> None:
        tasks = [Task("c", ("b",)), Task("b", ("a",), duration=2), Task("a")]
        result = schedule(tasks, 4)
        self.assertEqual(spans(result), [("a", 0, 1), ("b", 1, 3), ("c", 3, 4)])
        self.assertEqual(result.succeeded, ("a", "b", "c"))
        self.assertTrue(result.ok)

    def test_diamond_with_unlimited_width(self) -> None:
        tasks = [
            Task("root"),
            Task("left", ("root",), duration=2),
            Task("right", ("root",), duration=3),
            Task("join", ("left", "right")),
        ]
        result = schedule(tasks, 8)
        self.assertEqual(
            spans(result),
            [("root", 0, 1), ("left", 1, 3), ("right", 1, 4), ("join", 4, 5)],
        )
        self.assertEqual(result.makespan, 5)


class TestConcurrency(unittest.TestCase):
    def test_limit_of_one_serializes(self) -> None:
        tasks = [Task(name, duration=2) for name in ("c", "a", "b")]
        result = schedule(tasks, 1)
        self.assertEqual(spans(result), [("a", 0, 2), ("b", 2, 4), ("c", 4, 6)])

    def test_limit_caps_running_tasks(self) -> None:
        tasks = [Task(name) for name in "abcde"]
        result = schedule(tasks, 2)
        self.assertEqual(
            spans(result),
            [("a", 0, 1), ("b", 0, 1), ("c", 1, 2), ("d", 1, 2), ("e", 2, 3)],
        )
        for tick in range(result.makespan):
            active = [run for run in result.runs if run.start <= tick < run.end]
            self.assertLessEqual(len(active), 2)

    def test_limit_larger_than_dag(self) -> None:
        result = schedule([Task("a"), Task("b")], 100)
        self.assertEqual(spans(result), [("a", 0, 1), ("b", 0, 1)])

    def test_freed_slot_is_reused_immediately(self) -> None:
        tasks = [Task("long", duration=5), Task("short"), Task("next")]
        result = schedule(tasks, 2)
        self.assertEqual(spans(result), [("long", 0, 5), ("next", 0, 1), ("short", 1, 2)])


class TestReadyOrdering(unittest.TestCase):
    def test_priority_then_name(self) -> None:
        tasks = [Task("a"), Task("b", priority=2), Task("c", priority=2), Task("d", priority=-1)]
        result = schedule(tasks, 1)
        self.assertEqual([run.name for run in result.runs], ["b", "c", "a", "d"])

    def test_newly_ready_compete_with_waiting(self) -> None:
        tasks = [Task("a"), Task("z"), Task("b", ("a",), priority=1)]
        result = schedule(tasks, 1)
        self.assertEqual([run.name for run in result.runs], ["a", "b", "z"])

    def test_input_order_does_not_matter(self) -> None:
        tasks = [
            Task("a"),
            Task("b"),
            Task("c", ("a",)),
            Task("d", ("a", "b"), duration=2),
            Task("e", ("c", "d")),
        ]
        expected = schedule(tasks, 2)
        self.assertEqual(schedule(list(reversed(tasks)), 2), expected)
        self.assertEqual(schedule(tasks[2:] + tasks[:2], 2), expected)
        self.assertEqual(schedule(tuple(tasks), 2), expected)


class TestFailurePropagation(unittest.TestCase):
    def test_failure_skips_transitive_dependents(self) -> None:
        tasks = [
            Task("a", fails=True),
            Task("b", ("a",)),
            Task("c", ("b",)),
            Task("d"),
            Task("e", ("d",)),
        ]
        result = schedule(tasks, 1)
        self.assertEqual(spans(result), [("a", 0, 1), ("d", 1, 2), ("e", 2, 3)])
        self.assertEqual(result.runs[0].status, "failed")
        self.assertEqual(result.failed, ("a",))
        self.assertEqual(result.succeeded, ("d", "e"))
        self.assertEqual(result.skipped, ("b", "c"))
        self.assertFalse(result.ok)

    def test_join_is_skipped_if_any_parent_fails(self) -> None:
        tasks = [
            Task("good", duration=3),
            Task("bad", fails=True),
            Task("join", ("bad", "good")),
        ]
        result = schedule(tasks, 2)
        self.assertEqual(spans(result), [("bad", 0, 1), ("good", 0, 3)])
        self.assertEqual(result.skipped, ("join",))
        self.assertEqual(result.makespan, 3)

    def test_independent_failures(self) -> None:
        tasks = [Task("x", fails=True), Task("y", fails=True), Task("z", ("x", "y"))]
        result = schedule(tasks, 2)
        self.assertEqual(result.failed, ("x", "y"))
        self.assertEqual(result.skipped, ("z",))

    def test_failed_leaf_only_fails_itself(self) -> None:
        result = schedule([Task("a"), Task("b", ("a",), fails=True)], 1)
        self.assertEqual(result.failed, ("b",))
        self.assertEqual(result.skipped, ())
        self.assertFalse(result.ok)


class TestScheduleErrors(unittest.TestCase):
    def test_invalid_concurrency(self) -> None:
        for value in (0, -1, 1.0, True, "2", None):
            with self.subTest(value=value):
                with self.assertRaisesRegex(DagExecError, "max_concurrency must be an integer >= 1"):
                    schedule([Task("a")], value)  # type: ignore[arg-type]

    def test_tasks_must_be_sequence_of_tasks(self) -> None:
        with self.assertRaisesRegex(DagExecError, "tasks must be a sequence"):
            schedule("abc", 1)  # type: ignore[arg-type]
        with self.assertRaisesRegex(DagExecError, "tasks must be a sequence"):
            schedule({Task("a")}, 1)  # type: ignore[arg-type]
        with self.assertRaisesRegex(DagExecError, "only Task instances"):
            schedule([{"name": "a"}], 1)  # type: ignore[list-item]

    def test_duplicate_names(self) -> None:
        with self.assertRaisesRegex(DagExecError, "duplicate task name 'a'"):
            schedule([Task("a"), Task("a", duration=2)], 1)

    def test_unknown_dependency(self) -> None:
        with self.assertRaisesRegex(DagExecError, r"task 'a': unknown dependencies \['ghost'\]"):
            schedule([Task("a", ("ghost",))], 1)

    def test_cycle(self) -> None:
        tasks = [Task("root"), Task("a", ("c", "root")), Task("b", ("a",)), Task("c", ("b",))]
        with self.assertRaisesRegex(DagExecError, r"dependency cycle among tasks \['a', 'b', 'c'\]"):
            schedule(tasks, 1)


class TestParseTasks(unittest.TestCase):
    def test_parses_records(self) -> None:
        records = [
            {"name": "a"},
            {"name": "b", "deps": ["a"], "duration": 2, "priority": 3, "fails": True},
        ]
        self.assertEqual(
            parse_tasks(records),
            (Task("a"), Task("b", ("a",), duration=2, priority=3, fails=True)),
        )

    def test_empty_records(self) -> None:
        self.assertEqual(parse_tasks([]), ())

    def test_malformed_records(self) -> None:
        cases = [
            (None, "records must be an iterable of mappings"),
            ("abc", "records must be an iterable of mappings"),
            ({"name": "a"}, "records must be an iterable of mappings"),
            ([["a"]], "record 0: expected a mapping"),
            ([{"name": "a"}, {"deps": ()}], "record 1: missing 'name'"),
            ([{"name": "a", "timeout": 3}], r"record 0: unknown keys \['timeout'\]"),
            ([{"name": "a", "duration": -1}], "duration must be an integer >= 1"),
        ]
        for records, message in cases:
            with self.subTest(records=records):
                with self.assertRaisesRegex(DagExecError, message):
                    parse_tasks(records)  # type: ignore[arg-type]

    def test_round_trip_through_schedule(self) -> None:
        tasks = parse_tasks([{"name": "a"}, {"name": "b", "deps": ["a"]}])
        self.assertEqual(spans(schedule(tasks, 1)), [("a", 0, 1), ("b", 1, 2)])


if __name__ == "__main__":
    unittest.main()
