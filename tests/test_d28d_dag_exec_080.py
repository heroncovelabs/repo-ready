import unittest

from repo_ready.d28d_dag_exec_080 import (
    DagExecError,
    Schedule,
    Task,
    TaskResult,
    TaskStatus,
    schedule,
    tasks_from_records,
)

S, F, K = TaskStatus.SUCCEEDED, TaskStatus.FAILED, TaskStatus.SKIPPED


def diamond() -> list[Task]:
    return [
        Task("d", deps=("b", "c")),
        Task("c", deps=("a",), duration=3),
        Task("b", deps=("a",), duration=2),
        Task("a"),
    ]


class TestTask(unittest.TestCase):
    def test_deps_are_sorted_and_deduplicated(self) -> None:
        self.assertEqual(Task("x", deps=["b", "a", "b"]).deps, ("a", "b"))

    def test_defaults(self) -> None:
        task = Task("x")
        self.assertEqual((task.deps, task.duration, task.priority), ((), 1, 0))

    def test_rejects_invalid_fields(self) -> None:
        cases = [
            {"task_id": ""},
            {"task_id": "  "},
            {"task_id": " x"},
            {"task_id": 3},
            {"task_id": "x", "deps": "ab"},
            {"task_id": "x", "deps": 5},
            {"task_id": "x", "deps": ("",)},
            {"task_id": "x", "deps": (1,)},
            {"task_id": "x", "deps": ("x",)},
            {"task_id": "x", "duration": -1},
            {"task_id": "x", "duration": 1.5},
            {"task_id": "x", "duration": True},
            {"task_id": "x", "priority": "1"},
            {"task_id": "x", "priority": False},
        ]
        for kwargs in cases:
            with self.subTest(kwargs=kwargs), self.assertRaises(DagExecError):
                Task(**kwargs)


class TestScheduleHappyPath(unittest.TestCase):
    def test_empty_graph(self) -> None:
        self.assertEqual(schedule([], max_concurrency=1), Schedule((), 0))

    def test_single_task(self) -> None:
        result = schedule([Task("a", duration=4)], max_concurrency=1)
        self.assertEqual(result.results, (TaskResult("a", S, 0, 4),))
        self.assertEqual(result.makespan, 4)

    def test_diamond_runs_branches_in_parallel(self) -> None:
        result = schedule(diamond(), max_concurrency=2)
        self.assertEqual(
            result.results,
            (
                TaskResult("a", S, 0, 1),
                TaskResult("b", S, 1, 3),
                TaskResult("c", S, 1, 4),
                TaskResult("d", S, 4, 5),
            ),
        )
        self.assertEqual(result.makespan, 5)

    def test_concurrency_of_one_serializes(self) -> None:
        result = schedule(diamond(), max_concurrency=1)
        self.assertEqual(result.start_order, ("a", "b", "c", "d"))
        self.assertEqual(result.result_for("c"), TaskResult("c", S, 3, 6))
        self.assertEqual(result.makespan, 7)

    def test_concurrency_limit_is_respected(self) -> None:
        tasks = [Task(f"t{i}", duration=2) for i in range(5)]
        result = schedule(tasks, max_concurrency=2)
        self.assertEqual([r.start for r in result.results], [0, 0, 2, 2, 4])
        for t in range(result.makespan):
            in_flight = sum(1 for r in result.results if r.start <= t < r.end)
            self.assertLessEqual(in_flight, 2)

    def test_limit_above_task_count(self) -> None:
        tasks = [Task("a", duration=2), Task("b", duration=3)]
        result = schedule(tasks, max_concurrency=100)
        self.assertEqual([r.start for r in result.results], [0, 0])
        self.assertEqual(result.makespan, 3)

    def test_zero_duration_tasks(self) -> None:
        tasks = [Task("a", duration=0), Task("b", deps=("a",), duration=0), Task("c", deps=("b",))]
        result = schedule(tasks, max_concurrency=1)
        self.assertEqual([(r.start, r.end) for r in result.results], [(0, 0), (0, 0), (0, 1)])
        self.assertEqual(result.makespan, 1)

    def test_all_zero_duration_makespan(self) -> None:
        self.assertEqual(schedule([Task("a", duration=0)], max_concurrency=1).makespan, 0)


class TestDeterministicOrdering(unittest.TestCase):
    def test_ready_ties_break_by_id(self) -> None:
        tasks = [Task(name) for name in ("c", "a", "b")]
        self.assertEqual(schedule(tasks, max_concurrency=1).start_order, ("a", "b", "c"))

    def test_priority_beats_id(self) -> None:
        tasks = [Task("a"), Task("b", priority=5), Task("c", priority=-1), Task("d", priority=5)]
        self.assertEqual(schedule(tasks, max_concurrency=1).start_order, ("b", "d", "a", "c"))

    def test_input_order_does_not_matter(self) -> None:
        tasks = diamond()
        forward = schedule(tasks, max_concurrency=2)
        self.assertEqual(schedule(list(reversed(tasks)), max_concurrency=2), forward)
        self.assertEqual(schedule(tuple(tasks), max_concurrency=2), forward)

    def test_newly_ready_task_competes_with_waiting_ones(self) -> None:
        tasks = [Task("a"), Task("z", duration=5), Task("y"), Task("b", deps=("a",), priority=9)]
        result = schedule(tasks, max_concurrency=1)
        self.assertEqual(result.start_order, ("a", "b", "y", "z"))


class TestFailurePropagation(unittest.TestCase):
    def test_failure_skips_transitive_dependents(self) -> None:
        tasks = [
            Task("a"),
            Task("b", deps=("a",)),
            Task("c", deps=("b",)),
            Task("x", duration=3),
            Task("y", deps=("x",)),
        ]
        result = schedule(tasks, max_concurrency=2, failures={"a"})
        self.assertEqual(result.ids_with(F), ("a",))
        self.assertEqual(result.ids_with(S), ("x", "y"))
        self.assertEqual(result.ids_with(K), ("b", "c"))
        self.assertEqual(result.result_for("b"), TaskResult("b", K, blocked_by=("a",)))
        self.assertEqual(result.result_for("c"), TaskResult("c", K, blocked_by=("b",)))
        self.assertEqual(result.makespan, 4)

    def test_failed_task_still_records_timing(self) -> None:
        result = schedule([Task("a", duration=3)], max_concurrency=1, failures=["a"])
        self.assertEqual(result.results, (TaskResult("a", F, 0, 3),))
        self.assertEqual(result.makespan, 3)

    def test_join_blocked_by_lists_only_unsuccessful_deps(self) -> None:
        result = schedule(diamond(), max_concurrency=2, failures=("b",))
        self.assertEqual(result.ids_with(S), ("a", "c"))
        self.assertEqual(result.result_for("d"), TaskResult("d", K, blocked_by=("b",)))

    def test_skipped_tasks_listed_after_started_sorted_by_id(self) -> None:
        tasks = [Task("root"), Task("z", deps=("root",)), Task("m", deps=("root",)), Task("free", duration=2)]
        result = schedule(tasks, max_concurrency=1, failures=["root"])
        self.assertEqual([r.task_id for r in result.results], ["free", "root", "m", "z"])

    def test_failure_listed_for_skipped_task_is_still_skipped(self) -> None:
        tasks = [Task("a"), Task("b", deps=("a",))]
        result = schedule(tasks, max_concurrency=1, failures=["a", "b"])
        self.assertEqual(result.result_for("b").status, K)

    def test_skipped_tasks_free_capacity(self) -> None:
        tasks = [Task("a"), Task("b", deps=("a",), duration=10), Task("c", duration=2)]
        result = schedule(tasks, max_concurrency=1, failures=["a"])
        self.assertEqual(result.result_for("c"), TaskResult("c", S, 1, 3))
        self.assertEqual(result.makespan, 3)

    def test_result_for_unknown_id(self) -> None:
        with self.assertRaises(KeyError):
            schedule([], max_concurrency=1).result_for("nope")


class TestScheduleValidation(unittest.TestCase):
    def test_rejects_bad_concurrency(self) -> None:
        for value in (0, -1, 1.0, True, "2", None):
            with self.subTest(value=value), self.assertRaises(DagExecError):
                schedule([Task("a")], max_concurrency=value)

    def test_rejects_malformed_graphs(self) -> None:
        cases = {
            "not a sequence": {"a": Task("a")},
            "string": "abc",
            "non-task entry": [Task("a"), {"id": "b"}],
            "duplicate": [Task("a"), Task("a")],
            "unknown dep": [Task("a", deps=("missing",))],
            "two-cycle": [Task("a", deps=("b",)), Task("b", deps=("a",))],
            "cycle behind root": [Task("r"), Task("x", deps=("r", "z")), Task("z", deps=("x",))],
        }
        for name, tasks in cases.items():
            with self.subTest(name), self.assertRaises(DagExecError):
                schedule(tasks, max_concurrency=1)

    def test_cycle_message_names_members(self) -> None:
        tasks = [Task("ok"), Task("b", deps=("c",)), Task("c", deps=("b",))]
        with self.assertRaisesRegex(DagExecError, r"cycle among tasks: b, c$"):
            schedule(tasks, max_concurrency=1)

    def test_rejects_bad_failures(self) -> None:
        for failures in (["missing"], "a", 3):
            with self.subTest(failures=failures), self.assertRaises(DagExecError):
                schedule([Task("a")], max_concurrency=1, failures=failures)


class TestTasksFromRecords(unittest.TestCase):
    def test_builds_tasks_with_defaults(self) -> None:
        records = [{"id": "a"}, {"id": "b", "deps": ["a"], "duration": 3, "priority": 2}]
        self.assertEqual(
            tasks_from_records(records),
            [Task("a"), Task("b", deps=("a",), duration=3, priority=2)],
        )

    def test_empty_records(self) -> None:
        self.assertEqual(tasks_from_records([]), [])

    def test_round_trip_into_schedule(self) -> None:
        records = [{"id": "b", "deps": ["a"]}, {"id": "a", "duration": 2}]
        result = schedule(tasks_from_records(records), max_concurrency=1)
        self.assertEqual(result.results, (TaskResult("a", S, 0, 2), TaskResult("b", S, 2, 3)))

    def test_rejects_malformed_records(self) -> None:
        cases = [
            "abc",
            {"id": "a"},
            ["a"],
            [{}],
            [{"id": "a", "extra": 1}],
            [{"id": ""}],
            [{"id": "a", "deps": "b"}],
            [{"id": "a", "deps": {"b": 1}}],
            [{"id": "a", "duration": "2"}],
            [{"id": "a", "priority": None}],
        ]
        for records in cases:
            with self.subTest(records=records), self.assertRaises(DagExecError):
                tasks_from_records(records)

    def test_error_names_record_index(self) -> None:
        with self.assertRaisesRegex(DagExecError, r"^record 1: duration"):
            tasks_from_records([{"id": "a"}, {"id": "b", "duration": -5}])


if __name__ == "__main__":
    unittest.main()
