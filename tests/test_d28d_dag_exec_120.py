import unittest

from repo_ready.d28d_dag_exec_120 import (
    STATUS_FAILED,
    STATUS_SKIPPED,
    STATUS_SUCCEEDED,
    DagExecError,
    Task,
    TaskResult,
    parse_tasks,
    schedule,
    topological_order,
    validate_dag,
)


def diamond() -> tuple[Task, ...]:
    return (
        Task("a", 2),
        Task("b", 3, ("a",)),
        Task("c", 1, ("a",)),
        Task("d", 1, ("b", "c")),
    )


class ScheduleTests(unittest.TestCase):
    def test_empty_input(self) -> None:
        result = schedule([], 1)
        self.assertEqual(result.results, ())
        self.assertEqual(result.makespan, 0)
        self.assertTrue(result.succeeded)

    def test_single_task(self) -> None:
        result = schedule([Task("only", 4)], 1)
        self.assertEqual(result.results, (TaskResult("only", STATUS_SUCCEEDED, 0, 4),))
        self.assertEqual(result.makespan, 4)

    def test_diamond_parallel(self) -> None:
        result = schedule(diamond(), 2)
        self.assertEqual(
            result.results,
            (
                TaskResult("a", STATUS_SUCCEEDED, 0, 2),
                TaskResult("b", STATUS_SUCCEEDED, 2, 5),
                TaskResult("c", STATUS_SUCCEEDED, 2, 3),
                TaskResult("d", STATUS_SUCCEEDED, 5, 6),
            ),
        )
        self.assertEqual(result.makespan, 6)
        self.assertEqual(result.max_concurrency, 2)

    def test_concurrency_one_is_serial(self) -> None:
        result = schedule(diamond(), 1)
        spans = [(r.task_id, r.start, r.end) for r in result.results]
        self.assertEqual(spans, [("a", 0, 2), ("b", 2, 5), ("c", 5, 6), ("d", 6, 7)])

    def test_concurrency_never_exceeded(self) -> None:
        tasks = [Task(f"t{i}", 1 + i % 3) for i in range(7)]
        result = schedule(tasks, 3)
        for tick in range(result.makespan):
            active = [r for r in result.results if r.start <= tick < r.end]
            self.assertLessEqual(len(active), 3)
        self.assertEqual(len(result.results), 7)

    def test_concurrency_larger_than_tasks(self) -> None:
        result = schedule([Task("x", 2), Task("y", 3)], 100)
        self.assertEqual([r.start for r in result.results], [0, 0])
        self.assertEqual(result.makespan, 3)

    def test_ready_order_by_priority_then_id(self) -> None:
        tasks = [Task("c"), Task("b"), Task("a"), Task("z", priority=5)]
        result = schedule(tasks, 1)
        self.assertEqual([r.task_id for r in result.results], ["z", "a", "b", "c"])

    def test_negative_priority_runs_last(self) -> None:
        tasks = [Task("a", priority=-1), Task("b")]
        result = schedule(tasks, 1)
        self.assertEqual([r.task_id for r in result.results], ["b", "a"])

    def test_input_order_does_not_matter(self) -> None:
        forward = schedule(diamond(), 2)
        backward = schedule(tuple(reversed(diamond())), 2)
        self.assertEqual(forward, backward)

    def test_failure_propagates_transitively(self) -> None:
        tasks = (*diamond(), Task("e", 1, ("d",)), Task("free", 1))
        result = schedule(tasks, 2, failures=["b"])
        by_id = result.by_id()
        self.assertEqual(by_id["b"], TaskResult("b", STATUS_FAILED, 2, 5))
        self.assertEqual(by_id["c"].status, STATUS_SUCCEEDED)
        self.assertEqual(by_id["free"].status, STATUS_SUCCEEDED)
        self.assertEqual(by_id["d"], TaskResult("d", STATUS_SKIPPED, None, None, ("b",)))
        self.assertEqual(by_id["e"], TaskResult("e", STATUS_SKIPPED, None, None, ("d",)))
        self.assertEqual(result.ids_with_status(STATUS_SKIPPED), ("d", "e"))
        self.assertEqual(result.results[-2:], (by_id["d"], by_id["e"]))
        self.assertFalse(result.succeeded)
        self.assertEqual(result.makespan, 5)

    def test_root_failure_skips_everything_downstream(self) -> None:
        result = schedule(diamond(), 4, failures={"a"})
        self.assertEqual(result.ids_with_status(STATUS_FAILED), ("a",))
        self.assertEqual(result.ids_with_status(STATUS_SKIPPED), ("b", "c", "d"))
        self.assertEqual(result.makespan, 2)

    def test_failed_leaf_has_no_skips(self) -> None:
        result = schedule(diamond(), 2, failures=("d",))
        self.assertEqual(result.ids_with_status(STATUS_FAILED), ("d",))
        self.assertEqual(result.ids_with_status(STATUS_SKIPPED), ())

    def test_deterministic_repeat(self) -> None:
        tasks = [Task(f"n{i}", 1 + i % 2, (f"n{i - 1}",) if i % 3 else ()) for i in range(9)]
        self.assertEqual(schedule(tasks, 2), schedule(list(tasks), 2))


class ValidationTests(unittest.TestCase):
    def test_invalid_max_concurrency(self) -> None:
        for value in (0, -1, True, 1.5, "2", None):
            with self.subTest(value=value), self.assertRaises(DagExecError):
                schedule([Task("a")], value)  # type: ignore[arg-type]

    def test_unknown_failure_id(self) -> None:
        with self.assertRaisesRegex(DagExecError, "unknown tasks"):
            schedule([Task("a")], 1, failures=["nope"])

    def test_failures_as_string_rejected(self) -> None:
        with self.assertRaises(DagExecError):
            schedule([Task("a")], 1, failures="a")

    def test_duplicate_task_id(self) -> None:
        with self.assertRaisesRegex(DagExecError, "duplicate task_id"):
            schedule([Task("a"), Task("a")], 1)

    def test_unknown_dependency(self) -> None:
        with self.assertRaisesRegex(DagExecError, "unknown dependencies"):
            validate_dag([Task("a", deps=("ghost",))])

    def test_cycle_detected(self) -> None:
        tasks = [Task("a", deps=("c",)), Task("b", deps=("a",)), Task("c", deps=("b",)), Task("d")]
        with self.assertRaisesRegex(DagExecError, r"cycle among \['a', 'b', 'c'\]"):
            schedule(tasks, 2)

    def test_non_task_rejected(self) -> None:
        with self.assertRaises(DagExecError):
            validate_dag([{"id": "a"}])  # type: ignore[list-item]

    def test_task_field_validation(self) -> None:
        bad = [
            dict(task_id=""),
            dict(task_id="  "),
            dict(task_id=3),
            dict(task_id="a", duration=0),
            dict(task_id="a", duration=True),
            dict(task_id="a", duration=1.0),
            dict(task_id="a", priority="high"),
            dict(task_id="a", deps=["b"]),
            dict(task_id="a", deps=("",)),
            dict(task_id="a", deps=("b", "b")),
            dict(task_id="a", deps=("a",)),
        ]
        for kwargs in bad:
            with self.subTest(kwargs=kwargs), self.assertRaises(DagExecError):
                Task(**kwargs)  # type: ignore[arg-type]

    def test_topological_order_breaks_ties_by_id(self) -> None:
        self.assertEqual(topological_order(diamond()), ("a", "b", "c", "d"))
        self.assertEqual(topological_order([Task("z"), Task("m"), Task("a")]), ("a", "m", "z"))
        self.assertEqual(topological_order([]), ())


class ParseTasksTests(unittest.TestCase):
    def test_parse_with_defaults(self) -> None:
        tasks = parse_tasks(
            [{"id": "a"}, {"id": "b", "duration": 2, "deps": ["a"], "priority": 3}]
        )
        self.assertEqual(tasks, (Task("a"), Task("b", 2, ("a",), 3)))

    def test_parse_empty(self) -> None:
        self.assertEqual(parse_tasks([]), ())

    def test_parse_then_schedule(self) -> None:
        tasks = parse_tasks([{"id": "a", "duration": 2}, {"id": "b", "deps": ("a",)}])
        self.assertEqual(schedule(tasks, 1).makespan, 3)

    def test_malformed_records(self) -> None:
        bad = [
            ["not a mapping"],
            [{"duration": 1}],
            [{"id": "a", "extra": 1}],
            [{"id": "a", "deps": "b"}],
            [{"id": "a", "duration": "1"}],
            [{"id": None}],
        ]
        for records in bad:
            with self.subTest(records=records), self.assertRaises(DagExecError):
                parse_tasks(records)  # type: ignore[arg-type]

    def test_records_container_type(self) -> None:
        for records in ("abc", b"abc", {"id": "a"}):
            with self.subTest(records=records), self.assertRaises(DagExecError):
                parse_tasks(records)  # type: ignore[arg-type]


if __name__ == "__main__":
    unittest.main()
