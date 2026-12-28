import dataclasses
import unittest

from repo_ready.d28d_dag_exec_170 import (
    FAILED,
    SKIPPED,
    SUCCEEDED,
    DagExecError,
    Schedule,
    Task,
    TaskResult,
    schedule_dag,
)


def timeline(schedule: Schedule) -> list[tuple[str, str, int | None, int | None]]:
    return [(r.name, r.status, r.start, r.end) for r in schedule.results]


class TestHappyPaths(unittest.TestCase):
    def test_empty_dag(self) -> None:
        schedule = schedule_dag([], max_concurrency=1)
        self.assertEqual(schedule, Schedule((), 0))
        self.assertTrue(schedule.ok)

    def test_single_task(self) -> None:
        schedule = schedule_dag([Task("a", duration=3)], max_concurrency=1)
        self.assertEqual(schedule.results, (TaskResult("a", SUCCEEDED, 0, 3),))
        self.assertEqual(schedule.makespan, 3)

    def test_chain_runs_sequentially(self) -> None:
        tasks = [Task("c", ("b",)), Task("b", ("a",)), Task("a")]
        schedule = schedule_dag(tasks, max_concurrency=4)
        self.assertEqual(
            timeline(schedule),
            [("a", SUCCEEDED, 0, 1), ("b", SUCCEEDED, 1, 2), ("c", SUCCEEDED, 2, 3)],
        )

    def test_diamond_with_parallel_middle(self) -> None:
        tasks = [
            Task("root"),
            Task("left", ("root",), duration=2),
            Task("right", ("root",), duration=3),
            Task("join", ("left", "right")),
        ]
        schedule = schedule_dag(tasks, max_concurrency=2)
        self.assertEqual(
            timeline(schedule),
            [
                ("root", SUCCEEDED, 0, 1),
                ("left", SUCCEEDED, 1, 3),
                ("right", SUCCEEDED, 1, 4),
                ("join", SUCCEEDED, 4, 5),
            ],
        )
        self.assertEqual(schedule.makespan, 5)
        self.assertEqual(schedule.succeeded, ("root", "left", "right", "join"))

    def test_from_record(self) -> None:
        task = Task.from_record({"name": "b", "deps": ["a"], "duration": 2, "priority": 5})
        self.assertEqual(task, Task("b", ("a",), 2, 5))
        self.assertEqual(Task.from_record({"name": "a"}), Task("a"))

    def test_results_are_frozen(self) -> None:
        schedule = schedule_dag([Task("a")], max_concurrency=1)
        with self.assertRaises(dataclasses.FrozenInstanceError):
            schedule.makespan = 9  # type: ignore[misc]


class TestConcurrency(unittest.TestCase):
    def test_limit_of_one_serializes_by_name(self) -> None:
        tasks = [Task("c"), Task("a"), Task("b")]
        schedule = schedule_dag(tasks, max_concurrency=1)
        self.assertEqual(
            timeline(schedule),
            [("a", SUCCEEDED, 0, 1), ("b", SUCCEEDED, 1, 2), ("c", SUCCEEDED, 2, 3)],
        )

    def test_limit_caps_running_tasks(self) -> None:
        tasks = [Task(name, duration=2) for name in "abcde"]
        schedule = schedule_dag(tasks, max_concurrency=2)
        for t in range(schedule.makespan):
            running = [r for r in schedule.results if r.start <= t < r.end]
            self.assertLessEqual(len(running), 2)
        self.assertEqual(schedule.makespan, 6)

    def test_limit_above_task_count(self) -> None:
        tasks = [Task(name) for name in "xyz"]
        schedule = schedule_dag(tasks, max_concurrency=100)
        self.assertEqual([r.start for r in schedule.results], [0, 0, 0])
        self.assertEqual(schedule.makespan, 1)

    def test_freed_slot_is_reused_immediately(self) -> None:
        tasks = [Task("a", duration=1), Task("b", duration=3), Task("c", duration=1)]
        schedule = schedule_dag(tasks, max_concurrency=2)
        self.assertEqual(
            timeline(schedule),
            [("a", SUCCEEDED, 0, 1), ("b", SUCCEEDED, 0, 3), ("c", SUCCEEDED, 1, 2)],
        )


class TestOrdering(unittest.TestCase):
    def test_priority_beats_name(self) -> None:
        tasks = [Task("a"), Task("b", priority=1), Task("c", priority=-1)]
        schedule = schedule_dag(tasks, max_concurrency=1)
        self.assertEqual([r.name for r in schedule.results], ["b", "a", "c"])

    def test_input_order_does_not_matter(self) -> None:
        tasks = [
            Task("a"),
            Task("b", ("a",), duration=2),
            Task("c", ("a",)),
            Task("d", ("b", "c")),
            Task("e"),
        ]
        expected = schedule_dag(tasks, max_concurrency=2, failures=["c"])
        self.assertEqual(schedule_dag(list(reversed(tasks)), 2, failures=("c",)), expected)
        self.assertEqual(schedule_dag(tasks, 2, failures={"c"}), expected)

    def test_simultaneous_completions_release_in_name_order(self) -> None:
        tasks = [Task("b"), Task("a"), Task("y", ("b",)), Task("x", ("a",))]
        schedule = schedule_dag(tasks, max_concurrency=2)
        self.assertEqual([r.name for r in schedule.results], ["a", "b", "x", "y"])


class TestFailures(unittest.TestCase):
    def test_failure_skips_transitive_dependents(self) -> None:
        tasks = [
            Task("a"),
            Task("b", ("a",)),
            Task("c", ("b",)),
            Task("d"),
        ]
        schedule = schedule_dag(tasks, max_concurrency=2, failures=["a"])
        self.assertEqual(
            schedule.results,
            (
                TaskResult("a", FAILED, 0, 1),
                TaskResult("d", SUCCEEDED, 0, 1),
                TaskResult("b", SKIPPED, None, None, "a"),
                TaskResult("c", SKIPPED, None, None, "a"),
            ),
        )
        self.assertEqual(schedule.failed, ("a",))
        self.assertEqual(schedule.skipped, ("b", "c"))
        self.assertFalse(schedule.ok)

    def test_independent_branch_keeps_running(self) -> None:
        tasks = [Task("bad"), Task("good", duration=4), Task("after", ("good",))]
        schedule = schedule_dag(tasks, max_concurrency=2, failures=["bad"])
        self.assertEqual(schedule.succeeded, ("good", "after"))
        self.assertEqual(schedule.makespan, 5)

    def test_skip_records_first_failure(self) -> None:
        tasks = [Task("fast"), Task("slow", duration=3), Task("join", ("fast", "slow"))]
        schedule = schedule_dag(tasks, max_concurrency=2, failures=["slow", "fast"])
        self.assertEqual(schedule.failed, ("fast", "slow"))
        self.assertEqual(schedule.results[-1], TaskResult("join", SKIPPED, None, None, "fast"))

    def test_failed_leaf_has_no_skips(self) -> None:
        schedule = schedule_dag([Task("a"), Task("b", ("a",))], 1, failures=["b"])
        self.assertEqual(schedule.succeeded, ("a",))
        self.assertEqual(schedule.failed, ("b",))
        self.assertEqual(schedule.skipped, ())


class TestTaskValidation(unittest.TestCase):
    def assert_invalid(self, message: str, **kwargs: object) -> None:
        fields = {"name": "a", **kwargs}
        with self.assertRaises(DagExecError) as ctx:
            Task(**fields)  # type: ignore[arg-type]
        self.assertIn(message, str(ctx.exception))
        self.assertIsInstance(ctx.exception, ValueError)

    def test_bad_names(self) -> None:
        for name in ("", "   ", None, 3):
            with self.subTest(name=name):
                self.assert_invalid("name must be a non-empty string", name=name)

    def test_bad_deps(self) -> None:
        self.assert_invalid("deps must be a tuple", deps=["b"])
        self.assert_invalid("dependency names must be non-empty strings", deps=("",))
        self.assert_invalid("dependency names must be non-empty strings", deps=(1,))
        self.assert_invalid("duplicate dependency", deps=("b", "b"))
        self.assert_invalid("depends on itself", deps=("a",))

    def test_bad_duration(self) -> None:
        self.assert_invalid("duration must be >= 1", duration=0)
        self.assert_invalid("duration must be >= 1", duration=-2)
        self.assert_invalid("duration must be an integer", duration=1.5)
        self.assert_invalid("duration must be an integer", duration=True)

    def test_bad_priority(self) -> None:
        self.assert_invalid("priority must be an integer", priority="high")
        self.assert_invalid("priority must be an integer", priority=False)

    def test_malformed_records(self) -> None:
        cases = [
            (["a"], "task record must be a mapping"),
            ({}, "missing 'name'"),
            ({"name": "a", "extra": 1}, "unknown keys: extra"),
            ({"name": "a", "deps": "b"}, "'deps' must be a list"),
            ({"name": "a", "deps": None}, "'deps' must be a list"),
            ({"name": "a", "duration": "2"}, "duration must be an integer"),
        ]
        for record, message in cases:
            with self.subTest(record=record):
                with self.assertRaises(DagExecError) as ctx:
                    Task.from_record(record)  # type: ignore[arg-type]
                self.assertIn(message, str(ctx.exception))


class TestScheduleValidation(unittest.TestCase):
    def assert_invalid(self, message: str, tasks: object, limit: object = 1, failures: object = ()) -> None:
        with self.assertRaises(DagExecError) as ctx:
            schedule_dag(tasks, limit, failures)  # type: ignore[arg-type]
        self.assertIn(message, str(ctx.exception))

    def test_bad_concurrency(self) -> None:
        self.assert_invalid("max_concurrency must be >= 1", [Task("a")], limit=0)
        self.assert_invalid("max_concurrency must be >= 1", [], limit=-1)
        self.assert_invalid("max_concurrency must be an integer", [], limit=2.0)
        self.assert_invalid("max_concurrency must be an integer", [], limit=True)

    def test_bad_task_collection(self) -> None:
        self.assert_invalid("sequence of Task", "ab")
        self.assert_invalid("sequence of Task", {Task("a")})
        self.assert_invalid("sequence of Task", [{"name": "a"}])

    def test_duplicate_names(self) -> None:
        self.assert_invalid("duplicate task name 'a'", [Task("a"), Task("a", duration=2)])

    def test_unknown_dependency(self) -> None:
        self.assert_invalid("'a' depends on unknown task 'zz'", [Task("a", ("zz",))])

    def test_cycles(self) -> None:
        tasks = [Task("a", ("c",)), Task("b", ("a",)), Task("c", ("b",)), Task("d"), Task("e", ("a",))]
        self.assert_invalid("dependency cycle among: a, b, c, e", tasks)

    def test_bad_failures(self) -> None:
        self.assert_invalid("failures name unknown tasks: x, y", [Task("a")], failures=["y", "x"])
        self.assert_invalid("failures must be an iterable", [Task("a")], failures="a")


if __name__ == "__main__":
    unittest.main()
