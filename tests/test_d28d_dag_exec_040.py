import unittest

from repo_ready.d28d_dag_exec_040 import (
    DagExecError,
    ScheduleResult,
    Task,
    TaskOutcome,
    TaskStatus,
    parse_tasks,
    schedule,
)

S, F, K = TaskStatus.SUCCEEDED, TaskStatus.FAILED, TaskStatus.SKIPPED


class TestTask(unittest.TestCase):
    def test_defaults_and_deps_normalized_to_tuple(self) -> None:
        task = Task("a", deps=["b", "c"])
        self.assertEqual(task.deps, ("b", "c"))
        self.assertEqual((task.duration, task.priority), (1, 0))
        self.assertEqual(Task("a", deps=["b"]), Task("a", deps=("b",)))

    def test_boundary_values_accepted(self) -> None:
        self.assertEqual(Task("a", duration=1).duration, 1)
        self.assertEqual(Task("a", priority=-5).priority, -5)

    def test_rejects_invalid_fields(self) -> None:
        bad = [
            {"task_id": ""},
            {"task_id": "  "},
            {"task_id": 1},
            {"task_id": "a", "deps": "b"},
            {"task_id": "a", "deps": 3},
            {"task_id": "a", "deps": ["b", "b"]},
            {"task_id": "a", "deps": [""]},
            {"task_id": "a", "deps": [None]},
            {"task_id": "a", "deps": ["a"]},
            {"task_id": "a", "duration": 0},
            {"task_id": "a", "duration": -1},
            {"task_id": "a", "duration": 1.5},
            {"task_id": "a", "duration": True},
            {"task_id": "a", "priority": "1"},
            {"task_id": "a", "priority": False},
        ]
        for kwargs in bad:
            with self.subTest(kwargs=kwargs), self.assertRaises(DagExecError):
                Task(**kwargs)


class TestParseTasks(unittest.TestCase):
    def test_builds_tasks_with_defaults(self) -> None:
        tasks = parse_tasks([{"id": "a"}, {"id": "b", "deps": ["a"], "duration": 3, "priority": 2}])
        self.assertEqual(tasks, (Task("a"), Task("b", deps=("a",), duration=3, priority=2)))

    def test_empty_records(self) -> None:
        self.assertEqual(parse_tasks([]), ())

    def test_rejects_malformed_records(self) -> None:
        bad = [
            "abc",
            {"id": "a"},
            None,
            [["id", "a"]],
            [{}],
            [{"id": "a", "extra": 1}],
            [{"id": "a", "deps": "b"}],
            [{"id": "a", "duration": "2"}],
            [{"id": None}],
        ]
        for records in bad:
            with self.subTest(records=records), self.assertRaises(DagExecError):
                parse_tasks(records)


class TestScheduleHappyPaths(unittest.TestCase):
    def test_empty_dag(self) -> None:
        self.assertEqual(schedule([], max_concurrency=1), ScheduleResult(outcomes=(), makespan=0))

    def test_single_task(self) -> None:
        result = schedule([Task("a", duration=4)], max_concurrency=1)
        self.assertEqual(result.outcomes, (TaskOutcome("a", S, start=0, end=4),))
        self.assertEqual(result.makespan, 4)

    def test_chain_runs_sequentially(self) -> None:
        tasks = [Task("c", deps=["b"]), Task("b", deps=["a"], duration=2), Task("a")]
        result = schedule(tasks, max_concurrency=8)
        self.assertEqual(result.start_order, ("a", "b", "c"))
        self.assertEqual([(o.start, o.end) for o in result.outcomes], [(0, 1), (1, 3), (3, 4)])
        self.assertEqual(result.makespan, 4)

    def test_diamond_with_parallel_middle(self) -> None:
        tasks = [
            Task("root"),
            Task("left", deps=["root"], duration=3),
            Task("right", deps=["root"], duration=1),
            Task("join", deps=["left", "right"]),
        ]
        result = schedule(tasks, max_concurrency=2)
        self.assertEqual(
            result.outcomes,
            (
                TaskOutcome("root", S, start=0, end=1),
                TaskOutcome("left", S, start=1, end=4),
                TaskOutcome("right", S, start=1, end=2),
                TaskOutcome("join", S, start=4, end=5),
            ),
        )
        self.assertEqual(result.ids_with(S), ("root", "left", "right", "join"))


class TestConcurrencyAndOrdering(unittest.TestCase):
    def test_concurrency_limit_is_respected(self) -> None:
        tasks = [Task(name, duration=2) for name in "abcde"]
        result = schedule(tasks, max_concurrency=2)
        self.assertEqual(
            [(o.task_id, o.start) for o in result.outcomes],
            [("a", 0), ("b", 0), ("c", 2), ("d", 2), ("e", 4)],
        )
        self.assertEqual(result.makespan, 6)
        for t in range(result.makespan):
            in_flight = sum(1 for o in result.outcomes if o.start <= t < o.end)
            self.assertLessEqual(in_flight, 2)

    def test_concurrency_one_serializes(self) -> None:
        result = schedule([Task("b"), Task("a"), Task("c")], max_concurrency=1)
        self.assertEqual(result.start_order, ("a", "b", "c"))
        self.assertEqual(result.makespan, 3)

    def test_concurrency_above_task_count(self) -> None:
        result = schedule([Task("a", duration=3), Task("b", duration=5)], max_concurrency=100)
        self.assertEqual([o.start for o in result.outcomes], [0, 0])
        self.assertEqual(result.makespan, 5)

    def test_ready_order_priority_then_id(self) -> None:
        tasks = [Task("a"), Task("b", priority=1), Task("c", priority=1), Task("d", priority=-1)]
        self.assertEqual(schedule(tasks, max_concurrency=1).start_order, ("b", "c", "a", "d"))

    def test_newly_ready_task_competes_by_priority(self) -> None:
        tasks = [Task("a"), Task("z", priority=0), Task("urgent", deps=["a"], priority=9)]
        self.assertEqual(schedule(tasks, max_concurrency=1).start_order, ("a", "urgent", "z"))

    def test_input_order_does_not_matter(self) -> None:
        tasks = [
            Task("a", duration=2),
            Task("b", deps=["a"]),
            Task("c", deps=["a"], priority=1),
            Task("d"),
            Task("e", deps=["b", "c"]),
        ]
        expected = schedule(tasks, max_concurrency=2)
        self.assertEqual(schedule(list(reversed(tasks)), max_concurrency=2), expected)
        self.assertEqual(schedule(tasks[2:] + tasks[:2], max_concurrency=2), expected)


class TestFailurePropagation(unittest.TestCase):
    def test_failure_skips_transitive_dependents(self) -> None:
        tasks = [
            Task("a"),
            Task("b", deps=["a"]),
            Task("c", deps=["b"]),
            Task("d"),
        ]
        result = schedule(tasks, max_concurrency=2, failures=["a"])
        self.assertEqual(
            result.outcomes,
            (
                TaskOutcome("a", F, start=0, end=1),
                TaskOutcome("d", S, start=0, end=1),
                TaskOutcome("b", K, blocked_by=("a",)),
                TaskOutcome("c", K, blocked_by=("a",)),
            ),
        )
        self.assertEqual(result.ids_with(F), ("a",))
        self.assertEqual(result.ids_with(K), ("b", "c"))
        self.assertEqual(result.makespan, 1)

    def test_independent_branches_keep_running(self) -> None:
        tasks = [Task("bad"), Task("good", duration=3), Task("after_good", deps=["good"])]
        result = schedule(tasks, max_concurrency=1, failures={"bad"})
        self.assertEqual(result.ids_with(S), ("good", "after_good"))
        self.assertEqual(result.makespan, 5)

    def test_multiple_failed_ancestors_recorded_sorted(self) -> None:
        tasks = [Task("y"), Task("x", duration=2), Task("join", deps=["x", "y"]), Task("tail", deps=["join"])]
        result = schedule(tasks, max_concurrency=2, failures=("y", "x"))
        skipped = {o.task_id: o for o in result.outcomes if o.status is K}
        self.assertEqual(skipped["join"].blocked_by, ("x", "y"))
        self.assertEqual(skipped["tail"].blocked_by, ("x", "y"))
        self.assertIsNone(skipped["join"].start)
        self.assertIsNone(skipped["join"].end)

    def test_partial_failure_of_join_dependency(self) -> None:
        tasks = [Task("ok"), Task("bad"), Task("join", deps=["ok", "bad"])]
        result = schedule(tasks, max_concurrency=2, failures=["bad"])
        self.assertEqual(result.ids_with(S), ("ok",))
        self.assertEqual(result.ids_with(K), ("join",))

    def test_failing_leaf_has_no_skips(self) -> None:
        result = schedule([Task("a"), Task("b", deps=["a"])], max_concurrency=1, failures=["b"])
        self.assertEqual(result.ids_with(F), ("b",))
        self.assertEqual(result.ids_with(K), ())

    def test_generator_failures_accepted(self) -> None:
        result = schedule([Task("a")], max_concurrency=1, failures=(name for name in ["a"]))
        self.assertEqual(result.ids_with(F), ("a",))


class TestScheduleValidation(unittest.TestCase):
    def test_rejects_bad_max_concurrency(self) -> None:
        for value in (0, -1, 1.0, "2", None, True):
            with self.subTest(value=value), self.assertRaises(DagExecError):
                schedule([Task("a")], max_concurrency=value)

    def test_rejects_malformed_graphs(self) -> None:
        bad = [
            [Task("a"), Task("a")],
            [Task("a", deps=["missing"])],
            [Task("a", deps=["b"]), Task("b", deps=["a"])],
            [Task("a"), {"id": "b"}],
            "ab",
            None,
        ]
        for tasks in bad:
            with self.subTest(tasks=tasks), self.assertRaises(DagExecError):
                schedule(tasks, max_concurrency=1)

    def test_cycle_error_names_members(self) -> None:
        tasks = [Task("ok"), Task("a", deps=["c"]), Task("b", deps=["a"]), Task("c", deps=["b", "ok"])]
        with self.assertRaisesRegex(DagExecError, r"cycle among: a, b, c$"):
            schedule(tasks, max_concurrency=1)

    def test_rejects_bad_failures(self) -> None:
        for failures in ("a", ["missing"], [1], [["a"]], None):
            with self.subTest(failures=failures), self.assertRaises(DagExecError):
                schedule([Task("a")], max_concurrency=1, failures=failures)


if __name__ == "__main__":
    unittest.main()
