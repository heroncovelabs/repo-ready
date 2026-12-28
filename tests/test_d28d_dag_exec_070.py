import dataclasses
import unittest

from repo_ready.d28d_dag_exec_070 import (
    DagError,
    ScheduleEvent,
    ScheduleResult,
    TaskSpec,
    schedule_dag,
    validate_dag,
)


def T(name: str, *deps: str) -> TaskSpec:
    return TaskSpec(name, tuple(deps))


class TestValidateDag(unittest.TestCase):
    def test_empty_dag_is_valid(self) -> None:
        self.assertEqual(validate_dag([]), {})

    def test_returns_sorted_unique_deps(self) -> None:
        graph = validate_dag([T("a"), T("b"), T("c", "b", "a", "a")])
        self.assertEqual(graph, {"a": (), "b": (), "c": ("a", "b")})

    def test_rejects_non_taskspec(self) -> None:
        with self.assertRaises(DagError):
            validate_dag(["a"])  # type: ignore[list-item]

    def test_rejects_empty_or_blank_name(self) -> None:
        for bad in ("", "   "):
            with self.subTest(name=bad), self.assertRaises(DagError):
                validate_dag([T(bad)])

    def test_rejects_non_string_name(self) -> None:
        with self.assertRaises(DagError):
            validate_dag([TaskSpec(3, ())])  # type: ignore[arg-type]

    def test_rejects_non_tuple_deps(self) -> None:
        with self.assertRaises(DagError):
            validate_dag([TaskSpec("a", ["b"])])  # type: ignore[arg-type]

    def test_rejects_blank_dependency(self) -> None:
        with self.assertRaises(DagError):
            validate_dag([T("a", "")])

    def test_rejects_non_string_dependency_in_otherwise_valid_list(self) -> None:
        with self.assertRaisesRegex(DagError, "dependency of 'c' must be a string"):
            validate_dag([T("a"), T("b"), TaskSpec("c", ("a", 7))])  # type: ignore[arg-type]

    def test_rejects_duplicate_names(self) -> None:
        with self.assertRaisesRegex(DagError, "duplicate task name: 'a'"):
            validate_dag([T("a"), T("a")])

    def test_rejects_self_dependency(self) -> None:
        with self.assertRaisesRegex(DagError, "depends on itself"):
            validate_dag([T("a", "a")])

    def test_rejects_unknown_dependency(self) -> None:
        with self.assertRaisesRegex(DagError, "unknown task 'zzz'"):
            validate_dag([T("a", "zzz")])

    def test_rejects_cycle_with_path(self) -> None:
        with self.assertRaisesRegex(DagError, "a -> b -> c -> a"):
            validate_dag([T("a", "b"), T("b", "c"), T("c", "a")])

    def test_rejects_two_node_cycle(self) -> None:
        with self.assertRaises(DagError):
            validate_dag([T("x", "y"), T("y", "x")])

    def test_error_is_value_error(self) -> None:
        self.assertTrue(issubclass(DagError, ValueError))

    def test_taskspec_is_frozen(self) -> None:
        with self.assertRaises(dataclasses.FrozenInstanceError):
            T("a").name = "b"  # type: ignore[misc]


class TestScheduleBasics(unittest.TestCase):
    def test_empty_dag(self) -> None:
        result = schedule_dag([], max_concurrency=1)
        self.assertEqual(result, ScheduleResult((), {}, (), 0))

    def test_chain_with_concurrency_one(self) -> None:
        result = schedule_dag([T("c", "b"), T("b", "a"), T("a")], max_concurrency=1)
        self.assertEqual(result.order, ("a", "b", "c"))
        self.assertEqual(result.statuses, {"a": "succeeded", "b": "succeeded", "c": "succeeded"})
        self.assertEqual(result.max_running, 1)
        self.assertEqual(
            result.events,
            (
                ScheduleEvent(1, "start", "a"),
                ScheduleEvent(2, "finish", "a", "succeeded"),
                ScheduleEvent(3, "start", "b"),
                ScheduleEvent(4, "finish", "b", "succeeded"),
                ScheduleEvent(5, "start", "c"),
                ScheduleEvent(6, "finish", "c", "succeeded"),
            ),
        )

    def test_concurrency_limits_parallel_starts(self) -> None:
        tasks = [T("a"), T("b"), T("c"), T("d")]
        result = schedule_dag(tasks, max_concurrency=2)
        self.assertEqual(result.max_running, 2)
        self.assertEqual(result.order, ("a", "b", "c", "d"))
        self.assertEqual(
            [(e.action, e.name) for e in result.events[:4]],
            [("start", "a"), ("start", "b"), ("finish", "a"), ("start", "c")],
        )

    def test_large_concurrency_runs_all_ready_at_once(self) -> None:
        result = schedule_dag([T("a"), T("b"), T("c")], max_concurrency=10)
        self.assertEqual(result.max_running, 3)

    def test_diamond_respects_dependencies(self) -> None:
        tasks = [T("top"), T("left", "top"), T("right", "top"), T("join", "left", "right")]
        result = schedule_dag(tasks, max_concurrency=2)
        self.assertEqual(result.order, ("top", "left", "right", "join"))
        self.assertEqual(result.max_running, 2)

    def test_deterministic_ready_order_ignores_input_order(self) -> None:
        a = schedule_dag([T("z"), T("m"), T("a")], max_concurrency=1)
        b = schedule_dag([T("a"), T("z"), T("m")], max_concurrency=1)
        self.assertEqual(a, b)
        self.assertEqual(a.order, ("a", "m", "z"))

    def test_result_statuses_sorted_by_name(self) -> None:
        result = schedule_dag([T("b"), T("a")], max_concurrency=1)
        self.assertEqual(list(result.statuses), ["a", "b"])


class TestFailurePropagation(unittest.TestCase):
    def test_failure_skips_transitive_dependents(self) -> None:
        tasks = [T("a"), T("b", "a"), T("c", "b"), T("d")]
        result = schedule_dag(tasks, max_concurrency=1, outcomes={"a": False})
        self.assertEqual(
            result.statuses,
            {"a": "failed", "b": "skipped", "c": "skipped", "d": "succeeded"},
        )
        self.assertEqual(result.order, ("a", "d"))

    def test_failure_does_not_block_unrelated_tasks(self) -> None:
        result = schedule_dag(
            [T("a"), T("b"), T("c", "b")], max_concurrency=2, outcomes={"a": False}
        )
        self.assertEqual(result.statuses["b"], "succeeded")
        self.assertEqual(result.statuses["c"], "succeeded")
        self.assertEqual(result.statuses["a"], "failed")

    def test_skip_event_emitted(self) -> None:
        result = schedule_dag([T("a"), T("b", "a")], max_concurrency=1, outcomes={"a": False})
        self.assertIn(ScheduleEvent(3, "skip", "b", "skipped"), result.events)
        self.assertEqual(result.order, ("a",))

    def test_failure_with_multiple_fan_out(self) -> None:
        tasks = [T("root"), T("x", "root"), T("y", "root"), T("z", "x")]
        result = schedule_dag(tasks, max_concurrency=4, outcomes={"root": False})
        self.assertEqual(
            result.statuses,
            {"root": "failed", "x": "skipped", "y": "skipped", "z": "skipped"},
        )
        self.assertEqual(result.max_running, 1)

    def test_all_succeed_when_outcomes_true_or_missing(self) -> None:
        full = schedule_dag([T("a"), T("b", "a")], max_concurrency=1, outcomes={"a": True})
        missing = schedule_dag([T("a"), T("b", "a")], max_concurrency=1)
        self.assertEqual(full, missing)
        self.assertEqual(set(full.statuses.values()), {"succeeded"})

    def test_transitive_skip_through_two_paths(self) -> None:
        # a fails -> b skipped -> c skipped; d depends on a and c, still skipped.
        tasks = [T("a"), T("b", "a"), T("c", "b"), T("d", "a", "c")]
        result = schedule_dag(tasks, max_concurrency=2, outcomes={"a": False})
        self.assertEqual(
            result.statuses,
            {"a": "failed", "b": "skipped", "c": "skipped", "d": "skipped"},
        )
        self.assertEqual(result.order, ("a",))

    def test_failed_leaf_only_affects_itself(self) -> None:
        result = schedule_dag([T("a"), T("b", "a")], max_concurrency=1, outcomes={"b": False})
        self.assertEqual(result.statuses, {"a": "succeeded", "b": "failed"})


class TestScheduleErrors(unittest.TestCase):
    def test_concurrency_must_be_int(self) -> None:
        for bad in (1.0, "2", None):
            with self.subTest(value=bad), self.assertRaises(DagError):
                schedule_dag([], max_concurrency=bad)  # type: ignore[arg-type]

    def test_concurrency_rejects_bool(self) -> None:
        with self.assertRaises(DagError):
            schedule_dag([], max_concurrency=True)

    def test_concurrency_must_be_positive(self) -> None:
        for bad in (0, -1):
            with self.subTest(value=bad), self.assertRaisesRegex(DagError, "at least 1"):
                schedule_dag([], max_concurrency=bad)

    def test_invalid_dag_propagates(self) -> None:
        with self.assertRaises(DagError):
            schedule_dag([T("a", "b"), T("b", "a")], max_concurrency=1)

    def test_outcome_for_unknown_task(self) -> None:
        with self.assertRaisesRegex(DagError, "unknown task 'nope'"):
            schedule_dag([T("a")], max_concurrency=1, outcomes={"nope": True})

    def test_outcome_must_be_bool(self) -> None:
        for bad in (1, "yes", None):
            with self.subTest(value=bad), self.assertRaisesRegex(DagError, "must be a bool"):
                schedule_dag([T("a")], max_concurrency=1, outcomes={"a": bad})  # type: ignore[dict-item]


if __name__ == "__main__":
    unittest.main()
