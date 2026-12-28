import dataclasses
import unittest

from repo_ready.d28d_dag_exec_090 import (
    DagError,
    Schedule,
    ScheduleEntry,
    TaskSpec,
    TaskStatus,
    schedule_dag,
    topological_order,
    validate_dag,
)


def T(name: str, *deps: str) -> TaskSpec:
    return TaskSpec(name, tuple(deps))


class TestTaskSpec(unittest.TestCase):
    def test_defaults_and_tuple_normalisation(self) -> None:
        self.assertEqual(TaskSpec("a").dependencies, ())
        self.assertEqual(TaskSpec("b", ["a"]).dependencies, ("a",))

    def test_rejects_non_str_name(self) -> None:
        with self.assertRaises(TypeError):
            TaskSpec(3)  # type: ignore[arg-type]

    def test_rejects_empty_or_blank_name(self) -> None:
        for bad in ("", "   "):
            with self.subTest(name=bad), self.assertRaises(DagError):
                TaskSpec(bad)

    def test_rejects_non_sequence_dependencies(self) -> None:
        with self.assertRaises(TypeError):
            TaskSpec("a", "b")  # type: ignore[arg-type]
        with self.assertRaises(TypeError):
            TaskSpec("a", {"b"})  # type: ignore[arg-type]

    def test_rejects_non_str_dependency_element(self) -> None:
        with self.assertRaises(TypeError):
            TaskSpec("a", [["b"]])  # type: ignore[list-item]

    def test_rejects_blank_dependency(self) -> None:
        with self.assertRaises(DagError):
            TaskSpec("a", ("",))

    def test_rejects_self_dependency(self) -> None:
        with self.assertRaises(DagError):
            TaskSpec("a", ("a",))

    def test_rejects_duplicate_dependency(self) -> None:
        with self.assertRaises(DagError):
            TaskSpec("a", ("b", "b"))

    def test_is_frozen(self) -> None:
        spec = T("a")
        with self.assertRaises(dataclasses.FrozenInstanceError):
            spec.name = "z"  # type: ignore[misc]


class TestValidateDag(unittest.TestCase):
    def test_empty_input_is_valid(self) -> None:
        self.assertEqual(validate_dag([]), ())

    def test_returns_sorted_tuple(self) -> None:
        result = validate_dag([T("c"), T("a"), T("b", "a")])
        self.assertEqual([s.name for s in result], ["a", "b", "c"])

    def test_accepts_generator(self) -> None:
        result = validate_dag(T(n) for n in "ba")
        self.assertEqual([s.name for s in result], ["a", "b"])

    def test_rejects_string_input(self) -> None:
        with self.assertRaises(TypeError):
            validate_dag("ab")  # type: ignore[arg-type]

    def test_rejects_non_iterable(self) -> None:
        with self.assertRaises(TypeError):
            validate_dag(None)  # type: ignore[arg-type]

    def test_rejects_non_taskspec_item(self) -> None:
        for bad in ("a", ("a",), None, 1):
            with self.subTest(item=bad), self.assertRaises(TypeError):
                validate_dag([T("a"), bad])  # type: ignore[list-item]

    def test_rejects_duplicate_names(self) -> None:
        with self.assertRaises(DagError):
            validate_dag([T("a"), T("a")])

    def test_rejects_unknown_dependency(self) -> None:
        with self.assertRaises(DagError):
            validate_dag([T("a", "ghost")])

    def test_rejects_cycle(self) -> None:
        with self.assertRaises(DagError) as ctx:
            validate_dag([T("a", "c"), T("b", "a"), T("c", "b"), T("d")])
        self.assertIn("a, b, c", str(ctx.exception))

    def test_rejects_two_node_cycle(self) -> None:
        with self.assertRaises(DagError):
            validate_dag([T("a", "b"), T("b", "a")])

    def test_dag_error_is_value_error(self) -> None:
        self.assertTrue(issubclass(DagError, ValueError))


class TestTopologicalOrder(unittest.TestCase):
    def test_empty(self) -> None:
        self.assertEqual(topological_order([]), ())

    def test_dependencies_come_first(self) -> None:
        order = topological_order([T("deploy", "build", "test"), T("test", "build"), T("build")])
        self.assertEqual(order, ("build", "test", "deploy"))

    def test_ties_broken_by_name(self) -> None:
        order = topological_order([T("z"), T("m"), T("a")])
        self.assertEqual(order, ("a", "m", "z"))

    def test_is_deterministic_regardless_of_input_order(self) -> None:
        a = [T("x", "r"), T("y", "r"), T("r")]
        b = list(reversed(a))
        self.assertEqual(topological_order(a), topological_order(b))

    def test_cycle_raises(self) -> None:
        with self.assertRaises(DagError):
            topological_order([T("a", "b"), T("b", "a")])


class TestScheduleBasics(unittest.TestCase):
    def test_empty_graph_gives_empty_schedule(self) -> None:
        result = schedule_dag([], 1)
        self.assertEqual(result, Schedule(entries=(), start_order=(), makespan=0))

    def test_single_task(self) -> None:
        result = schedule_dag([T("a")], 1)
        self.assertEqual(result.entries, (ScheduleEntry("a", TaskStatus.SUCCEEDED, 0, 1),))
        self.assertEqual(result.start_order, ("a",))
        self.assertEqual(result.makespan, 1)

    def test_chain_is_serial_even_with_spare_workers(self) -> None:
        result = schedule_dag([T("a"), T("b", "a"), T("c", "b")], 8)
        self.assertEqual(result.start_order, ("a", "b", "c"))
        self.assertEqual(result.makespan, 3)
        self.assertEqual(result.entries[2], ScheduleEntry("c", TaskStatus.SUCCEEDED, 2, 3))

    def test_independent_tasks_run_in_parallel_when_allowed(self) -> None:
        result = schedule_dag([T("a"), T("b"), T("c")], 3)
        self.assertEqual(result.makespan, 1)
        self.assertEqual({e.start for e in result.entries}, {0})

    def test_concurrency_limit_is_respected(self) -> None:
        result = schedule_dag([T("a"), T("b"), T("c"), T("d")], 2)
        self.assertEqual(result.start_order, ("a", "b", "c", "d"))
        self.assertEqual(result.makespan, 2)
        starts = {e.name: e.start for e in result.entries}
        self.assertEqual(starts, {"a": 0, "b": 0, "c": 1, "d": 1})

    def test_concurrency_one_serialises_everything(self) -> None:
        result = schedule_dag([T("a"), T("b"), T("c")], 1)
        self.assertEqual(result.makespan, 3)
        self.assertEqual(result.start_order, ("a", "b", "c"))

    def test_huge_concurrency_is_accepted(self) -> None:
        result = schedule_dag([T("a"), T("b")], 10**30)
        self.assertEqual(result.makespan, 1)

    def test_entries_sorted_by_name(self) -> None:
        result = schedule_dag([T("z"), T("a")], 1)
        self.assertEqual([e.name for e in result.entries], ["a", "z"])

    def test_ready_ordering_is_by_name_not_input_order(self) -> None:
        result = schedule_dag([T("c"), T("b"), T("a")], 1)
        self.assertEqual(result.start_order, ("a", "b", "c"))

    def test_status_of(self) -> None:
        result = schedule_dag([T("a"), T("b", "a")], 1, outcomes={"a": False})
        self.assertEqual(result.status_of("a"), TaskStatus.FAILED)
        self.assertEqual(result.status_of("b"), TaskStatus.SKIPPED)
        with self.assertRaises(KeyError):
            result.status_of("nope")

    def test_is_deterministic(self) -> None:
        tasks = [T("d", "b", "c"), T("b", "a"), T("c", "a"), T("a")]
        first = schedule_dag(tasks, 2, durations={"b": 3})
        second = schedule_dag(list(reversed(tasks)), 2, durations={"b": 3})
        self.assertEqual(first, second)


class TestDurations(unittest.TestCase):
    def test_durations_change_finish_times(self) -> None:
        result = schedule_dag([T("a"), T("b", "a")], 1, durations={"a": 5, "b": 2})
        self.assertEqual(result.entries[0], ScheduleEntry("a", TaskStatus.SUCCEEDED, 0, 5))
        self.assertEqual(result.entries[1], ScheduleEntry("b", TaskStatus.SUCCEEDED, 5, 7))
        self.assertEqual(result.makespan, 7)

    def test_long_task_blocks_worker(self) -> None:
        result = schedule_dag([T("slow"), T("x"), T("y")], 2, durations={"slow": 10})
        starts = {e.name: e.start for e in result.entries}
        self.assertEqual(starts, {"slow": 0, "x": 0, "y": 1})
        self.assertEqual(result.makespan, 10)

    def test_rejects_zero_duration(self) -> None:
        with self.assertRaises(DagError):
            schedule_dag([T("a")], 1, durations={"a": 0})

    def test_rejects_negative_duration(self) -> None:
        with self.assertRaises(DagError):
            schedule_dag([T("a")], 1, durations={"a": -1})

    def test_rejects_float_duration(self) -> None:
        with self.assertRaises(TypeError):
            schedule_dag([T("a")], 1, durations={"a": 1.0})  # type: ignore[dict-item]

    def test_rejects_bool_duration(self) -> None:
        with self.assertRaises(TypeError):
            schedule_dag([T("a")], 1, durations={"a": True})  # type: ignore[dict-item]

    def test_rejects_unknown_duration_key_even_if_unused(self) -> None:
        with self.assertRaises(DagError):
            schedule_dag([T("a")], 1, durations={"ghost": 1})

    def test_rejects_non_str_duration_key(self) -> None:
        with self.assertRaises(TypeError):
            schedule_dag([T("a")], 1, durations={1: 1})  # type: ignore[dict-item]

    def test_rejects_non_mapping_durations(self) -> None:
        with self.assertRaises(TypeError):
            schedule_dag([T("a")], 1, durations=[("a", 1)])  # type: ignore[arg-type]

    def test_empty_mapping_is_accepted(self) -> None:
        self.assertEqual(schedule_dag([T("a")], 1, durations={}).makespan, 1)


class TestFailurePropagation(unittest.TestCase):
    def test_failed_task_skips_transitive_dependents(self) -> None:
        tasks = [T("a"), T("b", "a"), T("c", "b"), T("d")]
        result = schedule_dag(tasks, 2, outcomes={"a": False})
        self.assertEqual(result.status_of("a"), TaskStatus.FAILED)
        self.assertEqual(result.status_of("b"), TaskStatus.SKIPPED)
        self.assertEqual(result.status_of("c"), TaskStatus.SKIPPED)
        self.assertEqual(result.status_of("d"), TaskStatus.SUCCEEDED)

    def test_skipped_tasks_never_start(self) -> None:
        result = schedule_dag([T("a"), T("b", "a")], 1, outcomes={"a": False})
        self.assertEqual(result.start_order, ("a",))
        skipped = result.entries[1]
        self.assertEqual((skipped.start, skipped.finish), (None, None))

    def test_join_with_one_failed_parent_is_skipped(self) -> None:
        tasks = [T("a"), T("b"), T("c", "a", "b")]
        result = schedule_dag(tasks, 2, outcomes={"b": False})
        self.assertEqual(result.status_of("c"), TaskStatus.SKIPPED)
        self.assertEqual(result.status_of("a"), TaskStatus.SUCCEEDED)

    def test_failure_does_not_stop_independent_work(self) -> None:
        result = schedule_dag([T("a"), T("b")], 1, outcomes={"a": False})
        self.assertEqual(result.status_of("b"), TaskStatus.SUCCEEDED)
        self.assertEqual(result.makespan, 2)

    def test_failed_task_still_occupies_its_worker(self) -> None:
        result = schedule_dag([T("a"), T("b")], 1, outcomes={"a": False}, durations={"a": 4})
        self.assertEqual(result.entries[1].start, 4)

    def test_all_success_when_outcomes_absent_or_true(self) -> None:
        for outcomes in (None, {}, {"a": True}):
            with self.subTest(outcomes=outcomes):
                result = schedule_dag([T("a"), T("b", "a")], 1, outcomes=outcomes)
                self.assertTrue(all(e.status is TaskStatus.SUCCEEDED for e in result.entries))

    def test_rejects_non_bool_outcome(self) -> None:
        for bad in (0, 1, "false", None):
            with self.subTest(value=bad), self.assertRaises(TypeError):
                schedule_dag([T("a")], 1, outcomes={"a": bad})  # type: ignore[dict-item]

    def test_rejects_unknown_outcome_key(self) -> None:
        with self.assertRaises(DagError):
            schedule_dag([T("a")], 1, outcomes={"ghost": False})

    def test_rejects_non_mapping_outcomes(self) -> None:
        with self.assertRaises(TypeError):
            schedule_dag([T("a")], 1, outcomes=["a"])  # type: ignore[arg-type]


class TestSchedulerInputValidation(unittest.TestCase):
    def test_rejects_zero_concurrency(self) -> None:
        with self.assertRaises(DagError):
            schedule_dag([T("a")], 0)

    def test_rejects_negative_concurrency(self) -> None:
        with self.assertRaises(DagError):
            schedule_dag([T("a")], -2)

    def test_rejects_float_concurrency(self) -> None:
        with self.assertRaises(TypeError):
            schedule_dag([T("a")], 2.0)  # type: ignore[arg-type]

    def test_rejects_bool_concurrency(self) -> None:
        with self.assertRaises(TypeError):
            schedule_dag([T("a")], True)  # type: ignore[arg-type]

    def test_rejects_none_concurrency(self) -> None:
        with self.assertRaises(TypeError):
            schedule_dag([T("a")], None)  # type: ignore[arg-type]

    def test_rejects_cycle(self) -> None:
        with self.assertRaises(DagError):
            schedule_dag([T("a", "b"), T("b", "a")], 1)

    def test_rejects_unknown_dependency(self) -> None:
        with self.assertRaises(DagError):
            schedule_dag([T("a", "missing")], 1)

    def test_rejects_non_taskspec(self) -> None:
        with self.assertRaises(TypeError):
            schedule_dag(["a"], 1)  # type: ignore[list-item]

    def test_rejects_unhashable_dependency_element_before_hashing(self) -> None:
        bad = TaskSpec("a")
        object.__setattr__(bad, "dependencies", (["b"],))
        with self.assertRaises(TypeError):
            schedule_dag([bad], 1)

    def test_huge_duration_is_accepted(self) -> None:
        result = schedule_dag([T("a")], 1, durations={"a": 10**40})
        self.assertEqual(result.makespan, 10**40)


if __name__ == "__main__":
    unittest.main()
