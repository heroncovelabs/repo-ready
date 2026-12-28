import dataclasses
import unittest

from repo_ready.d28d_dag_exec_010 import (
    DagExecError,
    Schedule,
    SkippedTask,
    Task,
    TaskRun,
    schedule,
    tasks_from_records,
)


def spans(result: Schedule) -> list[tuple[str, int, int]]:
    return [(run.task_id, run.start, run.end) for run in result.runs]


class TestTask(unittest.TestCase):
    def test_defaults_and_dep_normalization(self) -> None:
        task = Task("t", deps=["b", "a"])  # type: ignore[arg-type]
        self.assertEqual(task, Task("t", ("a", "b"), 1, 0))

    def test_is_frozen(self) -> None:
        with self.assertRaises(dataclasses.FrozenInstanceError):
            Task("t").duration = 2  # type: ignore[misc]

    def test_invalid_fields(self) -> None:
        cases = [
            ({"task_id": ""}, "task_id must be a non-empty string"),
            ({"task_id": "   "}, "task_id must be a non-empty string"),
            ({"task_id": 7}, "task_id must be a non-empty string"),
            ({"task_id": " t"}, "surrounding whitespace"),
            ({"task_id": "t", "deps": "ab"}, "must be an iterable of task ids"),
            ({"task_id": "t", "deps": 3}, "must be an iterable of task ids"),
            ({"task_id": "t", "deps": ("a", "")}, "dependency of 't' must be"),
            ({"task_id": "t", "deps": ("a", "a")}, "more than once"),
            ({"task_id": "t", "deps": ("t",)}, "depends on itself"),
            ({"task_id": "t", "duration": 0}, "duration of 't' must be >= 1, got 0"),
            ({"task_id": "t", "duration": 1.5}, "duration of 't' must be an integer"),
            ({"task_id": "t", "duration": True}, "duration of 't' must be an integer"),
            ({"task_id": "t", "priority": "high"}, "priority of 't' must be an integer"),
        ]
        for kwargs, message in cases:
            with self.subTest(kwargs=kwargs):
                with self.assertRaisesRegex(DagExecError, message):
                    Task(**kwargs)  # type: ignore[arg-type]

    def test_error_is_value_error(self) -> None:
        self.assertTrue(issubclass(DagExecError, ValueError))


class TestScheduleHappyPath(unittest.TestCase):
    def test_empty_graph(self) -> None:
        result = schedule([], max_concurrency=1)
        self.assertEqual(result, Schedule((), (), 0))
        self.assertTrue(result.ok)

    def test_single_task(self) -> None:
        result = schedule([Task("a", duration=3)], max_concurrency=1)
        self.assertEqual(result.runs, (TaskRun("a", 0, 3),))
        self.assertEqual(result.makespan, 3)
        self.assertEqual(result.succeeded, ("a",))

    def test_chain_runs_sequentially(self) -> None:
        tasks = [Task("c", ("b",)), Task("b", ("a",), duration=2), Task("a")]
        result = schedule(tasks, max_concurrency=4)
        self.assertEqual(spans(result), [("a", 0, 1), ("b", 1, 3), ("c", 3, 4)])
        self.assertEqual(result.makespan, 4)

    def test_diamond_with_unbounded_parallelism(self) -> None:
        tasks = [
            Task("root"),
            Task("left", ("root",), duration=2),
            Task("right", ("root",), duration=5),
            Task("join", ("left", "right")),
        ]
        result = schedule(tasks, max_concurrency=10)
        self.assertEqual(
            spans(result),
            [("root", 0, 1), ("left", 1, 3), ("right", 1, 6), ("join", 6, 7)],
        )
        self.assertTrue(result.ok)


class TestConcurrency(unittest.TestCase):
    def independent(self, count: int) -> list[Task]:
        return [Task(f"t{i}", duration=2) for i in range(count)]

    def test_limit_of_one_serializes(self) -> None:
        result = schedule(self.independent(3), max_concurrency=1)
        self.assertEqual(spans(result), [("t0", 0, 2), ("t1", 2, 4), ("t2", 4, 6)])

    def test_limit_batches_tasks(self) -> None:
        result = schedule(self.independent(5), max_concurrency=2)
        self.assertEqual([run.start for run in result.runs], [0, 0, 2, 2, 4])
        self.assertEqual(result.makespan, 6)

    def test_limit_never_exceeded(self) -> None:
        tasks = [Task(f"t{i}", duration=1 + i % 3) for i in range(12)]
        result = schedule(tasks, max_concurrency=3)
        for instant in range(result.makespan):
            active = [run for run in result.runs if run.start <= instant < run.end]
            self.assertLessEqual(len(active), 3)
        self.assertEqual(len(result.runs), 12)

    def test_limit_larger_than_graph(self) -> None:
        result = schedule(self.independent(2), max_concurrency=100)
        self.assertEqual(result.makespan, 2)

    def test_freed_slot_used_at_same_instant(self) -> None:
        tasks = [Task("a", duration=1), Task("b", duration=3), Task("c", ("a",))]
        result = schedule(tasks, max_concurrency=2)
        self.assertEqual(spans(result), [("a", 0, 1), ("b", 0, 3), ("c", 1, 2)])


class TestReadyOrdering(unittest.TestCase):
    def test_ties_broken_by_task_id(self) -> None:
        tasks = [Task("c"), Task("a"), Task("b")]
        result = schedule(tasks, max_concurrency=1)
        self.assertEqual(result.succeeded, ("a", "b", "c"))

    def test_priority_wins_over_id(self) -> None:
        tasks = [Task("a"), Task("b", priority=5), Task("c", priority=-1), Task("d", priority=5)]
        result = schedule(tasks, max_concurrency=1)
        self.assertEqual(result.succeeded, ("b", "d", "a", "c"))

    def test_newly_ready_task_competes_with_waiting_tasks(self) -> None:
        tasks = [Task("a"), Task("x"), Task("y"), Task("urgent", ("a",), priority=9)]
        result = schedule(tasks, max_concurrency=1)
        self.assertEqual(result.succeeded, ("a", "urgent", "x", "y"))

    def test_input_order_does_not_matter(self) -> None:
        tasks = [
            Task("a", duration=2),
            Task("b"),
            Task("c", ("a", "b")),
            Task("d", ("b",), priority=1),
            Task("e", ("c", "d")),
        ]
        expected = schedule(tasks, max_concurrency=2, failing=["d"])
        for shuffled in (tasks[::-1], tasks[2:] + tasks[:2], tasks[1::2] + tasks[::2]):
            with self.subTest(order=[t.task_id for t in shuffled]):
                self.assertEqual(schedule(shuffled, max_concurrency=2, failing=["d"]), expected)


class TestFailurePropagation(unittest.TestCase):
    def test_failure_skips_descendants_only(self) -> None:
        tasks = [
            Task("a"),
            Task("b", ("a",)),
            Task("c", ("b",)),
            Task("other"),
            Task("after_other", ("other",)),
        ]
        result = schedule(tasks, max_concurrency=2, failing={"a"})
        self.assertEqual(result.failed, ("a",))
        self.assertEqual(result.succeeded, ("other", "after_other"))
        self.assertEqual(
            result.skipped,
            (SkippedTask("b", ("a",)), SkippedTask("c", ("a",))),
        )
        self.assertFalse(result.ok)

    def test_failed_task_still_occupies_its_slot(self) -> None:
        result = schedule([Task("a", duration=4), Task("b")], max_concurrency=1, failing=["a"])
        self.assertEqual(result.runs, (TaskRun("a", 0, 4, failed=True), TaskRun("b", 4, 5)))

    def test_skip_waits_for_all_dependencies(self) -> None:
        tasks = [Task("bad"), Task("slow", duration=5), Task("join", ("bad", "slow"))]
        result = schedule(tasks, max_concurrency=2, failing=["bad"])
        self.assertEqual(result.succeeded, ("slow",))
        self.assertEqual(result.skipped, (SkippedTask("join", ("bad",)),))
        self.assertEqual(result.makespan, 5)

    def test_blockers_are_merged_and_sorted(self) -> None:
        tasks = [
            Task("z"),
            Task("y"),
            Task("mid", ("z",)),
            Task("sink", ("mid", "y")),
        ]
        result = schedule(tasks, max_concurrency=2, failing=["y", "z"])
        self.assertEqual(
            result.skipped,
            (SkippedTask("mid", ("z",)), SkippedTask("sink", ("y", "z"))),
        )

    def test_failing_leaf(self) -> None:
        result = schedule([Task("a"), Task("b", ("a",))], max_concurrency=1, failing=("b",))
        self.assertEqual(result.failed, ("b",))
        self.assertEqual(result.skipped, ())

    def test_empty_failing_is_ok(self) -> None:
        self.assertTrue(schedule([Task("a")], max_concurrency=1, failing=[]).ok)


class TestGraphValidation(unittest.TestCase):
    def test_duplicate_ids(self) -> None:
        with self.assertRaisesRegex(DagExecError, "duplicate task id 'a'"):
            schedule([Task("a"), Task("a")], max_concurrency=1)

    def test_unknown_dependency(self) -> None:
        with self.assertRaisesRegex(DagExecError, r"'a' depends on unknown task\(s\): ghost"):
            schedule([Task("a", ("ghost",))], max_concurrency=1)

    def test_cycle(self) -> None:
        tasks = [Task("a", ("c",)), Task("b", ("a",)), Task("c", ("b",)), Task("free")]
        with self.assertRaisesRegex(DagExecError, "dependency cycle involving: a, b, c$"):
            schedule(tasks, max_concurrency=1)

    def test_non_task_element(self) -> None:
        with self.assertRaisesRegex(DagExecError, "expected Task, got dict"):
            schedule([{"task_id": "a"}], max_concurrency=1)  # type: ignore[list-item]

    def test_tasks_not_iterable(self) -> None:
        for bad in (None, "abc", {"a": Task("a")}):
            with self.subTest(bad=bad):
                with self.assertRaisesRegex(DagExecError, "tasks must be an iterable"):
                    schedule(bad, max_concurrency=1)  # type: ignore[arg-type]

    def test_invalid_max_concurrency(self) -> None:
        for bad in (0, -1, 1.0, True, None, "2"):
            with self.subTest(bad=bad):
                with self.assertRaisesRegex(DagExecError, "max_concurrency must be"):
                    schedule([Task("a")], max_concurrency=bad)  # type: ignore[arg-type]

    def test_invalid_failing(self) -> None:
        with self.assertRaisesRegex(DagExecError, "failing must be an iterable"):
            schedule([Task("a")], max_concurrency=1, failing="a")
        with self.assertRaisesRegex(DagExecError, "failing task id must be"):
            schedule([Task("a")], max_concurrency=1, failing=[1])  # type: ignore[list-item]
        with self.assertRaisesRegex(DagExecError, r"failing names unknown task\(s\): x, y"):
            schedule([Task("a")], max_concurrency=1, failing=["y", "a", "x"])


class TestRecords(unittest.TestCase):
    def test_builds_tasks(self) -> None:
        records = [
            {"id": "a"},
            {"id": "b", "deps": ["a"], "duration": 3, "priority": 2},
        ]
        self.assertEqual(
            tasks_from_records(records),
            (Task("a"), Task("b", ("a",), 3, 2)),
        )

    def test_empty_records(self) -> None:
        self.assertEqual(tasks_from_records([]), ())

    def test_round_trip_through_schedule(self) -> None:
        tasks = tasks_from_records([{"id": "b", "deps": ["a"]}, {"id": "a", "duration": 2}])
        self.assertEqual(spans(schedule(tasks, max_concurrency=1)), [("a", 0, 2), ("b", 2, 3)])

    def test_malformed_records(self) -> None:
        cases = [
            ([["a"]], "record 0 must be a mapping"),
            ([{"id": "a"}, {"deps": []}], "record 1 is missing 'id'"),
            ([{"id": "a", "name": "x", "after": []}], "record 0 has unknown keys: after, name"),
            ([{"id": "a", "deps": "b"}], "record 0 'deps' must be a list"),
            ([{"id": "a", "duration": "2"}], "duration of 'a' must be an integer"),
            ([{"id": None}], "task_id must be a non-empty string"),
        ]
        for records, message in cases:
            with self.subTest(records=records):
                with self.assertRaisesRegex(DagExecError, message):
                    tasks_from_records(records)  # type: ignore[arg-type]

    def test_records_not_iterable(self) -> None:
        for bad in (None, "a", {"id": "a"}):
            with self.subTest(bad=bad):
                with self.assertRaisesRegex(DagExecError, "records must be an iterable"):
                    tasks_from_records(bad)  # type: ignore[arg-type]


if __name__ == "__main__":
    unittest.main()
