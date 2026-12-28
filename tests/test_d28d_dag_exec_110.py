import dataclasses
import unittest

from repo_ready.d28d_dag_exec_110 import ScheduleResult, Task, schedule_dag


class TestTask(unittest.TestCase):
    def test_defaults_and_deps_normalised_to_tuple(self) -> None:
        self.assertEqual(Task("a").deps, ())
        self.assertEqual(Task("b", ["a"]).deps, ("a",))

    def test_name_must_be_string(self) -> None:
        with self.assertRaises(TypeError):
            Task(3)  # type: ignore[arg-type]

    def test_blank_name_rejected(self) -> None:
        with self.assertRaises(ValueError):
            Task("   ")

    def test_deps_must_be_sequence_not_string(self) -> None:
        with self.assertRaises(TypeError):
            Task("b", "a")  # type: ignore[arg-type]

    def test_dep_must_be_string(self) -> None:
        with self.assertRaises(TypeError):
            Task("b", (1,))  # type: ignore[arg-type]

    def test_blank_dep_rejected(self) -> None:
        with self.assertRaises(ValueError):
            Task("b", ("",))

    def test_self_dependency_rejected(self) -> None:
        with self.assertRaises(ValueError):
            Task("a", ("a",))

    def test_duplicate_deps_rejected(self) -> None:
        with self.assertRaises(ValueError):
            Task("c", ("a", "a"))

    def test_task_is_frozen(self) -> None:
        task = Task("a")
        with self.assertRaises(dataclasses.FrozenInstanceError):
            task.name = "b"  # type: ignore[misc]


class TestScheduleBasics(unittest.TestCase):
    def test_empty_input_gives_empty_result(self) -> None:
        result = schedule_dag([], max_concurrency=1)
        self.assertEqual(result, ScheduleResult((), (), (), ()))

    def test_linear_chain_runs_one_per_wave(self) -> None:
        tasks = [Task("a"), Task("b", ("a",)), Task("c", ("b",))]
        result = schedule_dag(tasks, max_concurrency=4)
        self.assertEqual(result.waves, (("a",), ("b",), ("c",)))
        self.assertEqual(result.completed, ("a", "b", "c"))
        self.assertEqual(result.failed, ())
        self.assertEqual(result.skipped, ())

    def test_independent_tasks_run_in_name_order(self) -> None:
        tasks = [Task("d"), Task("b"), Task("a"), Task("c")]
        result = schedule_dag(tasks, max_concurrency=10)
        self.assertEqual(result.waves, (("a", "b", "c", "d"),))

    def test_concurrency_limit_splits_waves(self) -> None:
        tasks = [Task(n) for n in ("e", "d", "c", "b", "a")]
        result = schedule_dag(tasks, max_concurrency=2)
        self.assertEqual(result.waves, (("a", "b"), ("c", "d"), ("e",)))

    def test_concurrency_of_one_is_serial(self) -> None:
        tasks = [Task("b"), Task("a")]
        result = schedule_dag(tasks, max_concurrency=1)
        self.assertEqual(result.waves, (("a",), ("b",)))

    def test_diamond_waves(self) -> None:
        tasks = [
            Task("root"),
            Task("left", ("root",)),
            Task("right", ("root",)),
            Task("join", ("left", "right")),
        ]
        result = schedule_dag(tasks, max_concurrency=8)
        self.assertEqual(result.waves, (("root",), ("left", "right"), ("join",)))

    def test_input_order_does_not_change_result(self) -> None:
        tasks = [Task("x"), Task("y", ("x",)), Task("z")]
        forward = schedule_dag(tasks, max_concurrency=2)
        backward = schedule_dag(list(reversed(tasks)), max_concurrency=2)
        self.assertEqual(forward, backward)

    def test_accepts_generator_input(self) -> None:
        tasks = (Task(n) for n in ("b", "a"))
        self.assertEqual(schedule_dag(tasks, max_concurrency=1).waves, (("a",), ("b",)))

    def test_accepts_iterable_failing(self) -> None:
        result = schedule_dag([Task("a")], max_concurrency=1, failing=iter(["a"]))
        self.assertEqual(result.failed, ("a",))


class TestFailurePropagation(unittest.TestCase):
    def test_failed_task_skips_dependents_transitively(self) -> None:
        tasks = [Task("a"), Task("b", ("a",)), Task("c", ("b",)), Task("d")]
        result = schedule_dag(tasks, max_concurrency=4, failing={"a"})
        self.assertEqual(result.waves, (("a", "d"),))
        self.assertEqual(result.failed, ("a",))
        self.assertEqual(result.completed, ("d",))
        self.assertEqual(result.skipped, ("b", "c"))

    def test_failure_does_not_block_independent_branch(self) -> None:
        tasks = [Task("a"), Task("b", ("a",)), Task("x"), Task("y", ("x",))]
        result = schedule_dag(tasks, max_concurrency=1, failing=["a"])
        self.assertEqual(result.waves, (("a",), ("x",), ("y",)))
        self.assertEqual(result.completed, ("x", "y"))
        self.assertEqual(result.skipped, ("b",))

    def test_join_skipped_if_any_dependency_fails(self) -> None:
        tasks = [
            Task("left"),
            Task("right"),
            Task("join", ("left", "right")),
        ]
        result = schedule_dag(tasks, max_concurrency=2, failing=["right"])
        self.assertEqual(result.failed, ("right",))
        self.assertEqual(result.completed, ("left",))
        self.assertEqual(result.skipped, ("join",))

    def test_no_failures_means_nothing_skipped(self) -> None:
        result = schedule_dag([Task("a"), Task("b", ("a",))], max_concurrency=1)
        self.assertEqual(result.failed, ())
        self.assertEqual(result.skipped, ())

    def test_every_task_failing_skips_nothing_else(self) -> None:
        tasks = [Task("a"), Task("b")]
        result = schedule_dag(tasks, max_concurrency=2, failing=["a", "b"])
        self.assertEqual(result.failed, ("a", "b"))
        self.assertEqual(result.completed, ())
        self.assertEqual(result.skipped, ())

    def test_skipped_sorted_by_name(self) -> None:
        tasks = [Task("a"), Task("z", ("a",)), Task("m", ("a",))]
        result = schedule_dag(tasks, max_concurrency=2, failing=["a"])
        self.assertEqual(result.skipped, ("m", "z"))


class TestErrors(unittest.TestCase):
    def test_max_concurrency_must_be_int(self) -> None:
        for bad in (1.0, "2", None, True):
            with self.subTest(bad=bad), self.assertRaises(TypeError):
                schedule_dag([], max_concurrency=bad)  # type: ignore[arg-type]

    def test_max_concurrency_must_be_positive(self) -> None:
        for bad in (0, -1):
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                schedule_dag([], max_concurrency=bad)

    def test_failing_must_not_be_string(self) -> None:
        with self.assertRaises(TypeError):
            schedule_dag([Task("a")], max_concurrency=1, failing="a")

    def test_failing_entries_must_be_strings(self) -> None:
        with self.assertRaises(TypeError):
            schedule_dag([Task("a")], max_concurrency=1, failing=[1])  # type: ignore[list-item]

    def test_failing_unknown_name_rejected(self) -> None:
        with self.assertRaises(ValueError):
            schedule_dag([Task("a")], max_concurrency=1, failing=["b"])

    def test_tasks_must_be_task_records(self) -> None:
        with self.assertRaises(TypeError):
            schedule_dag(["a"], max_concurrency=1)  # type: ignore[list-item]

    def test_duplicate_task_names_rejected(self) -> None:
        with self.assertRaises(ValueError):
            schedule_dag([Task("a"), Task("a")], max_concurrency=1)

    def test_unknown_dependency_rejected(self) -> None:
        with self.assertRaises(ValueError):
            schedule_dag([Task("b", ("a",))], max_concurrency=1)

    def test_cycle_rejected(self) -> None:
        tasks = [Task("a", ("c",)), Task("b", ("a",)), Task("c", ("b",))]
        with self.assertRaises(ValueError):
            schedule_dag(tasks, max_concurrency=1)

    def test_cycle_beside_valid_tasks_rejected(self) -> None:
        tasks = [Task("ok"), Task("x", ("y",)), Task("y", ("x",))]
        with self.assertRaises(ValueError):
            schedule_dag(tasks, max_concurrency=2)


if __name__ == "__main__":
    unittest.main()


class TestBoundaryCases(unittest.TestCase):
    def test_wave_exactly_filling_limit_is_one_wave(self) -> None:
        tasks = [Task("a"), Task("b"), Task("c")]
        result = schedule_dag(tasks, max_concurrency=3)
        self.assertEqual(result.waves, (("a", "b", "c"),))

    def test_skipped_dependent_does_not_take_a_slot(self) -> None:
        tasks = [Task("a"), Task("b", ("a",)), Task("c")]
        result = schedule_dag(tasks, max_concurrency=1, failing=["a"])
        self.assertEqual(result.waves, (("a",), ("c",)))
        self.assertEqual(result.skipped, ("b",))

    def test_skip_cascades_through_chain_of_skipped_tasks(self) -> None:
        tasks = [Task("a"), Task("b", ("a",)), Task("c", ("b",)), Task("d", ("c",))]
        result = schedule_dag(tasks, max_concurrency=2, failing=["a"])
        self.assertEqual(result.waves, (("a",),))
        self.assertEqual(result.skipped, ("b", "c", "d"))
        self.assertEqual(result.completed, ())

    def test_list_of_empty_deps_is_accepted(self) -> None:
        self.assertEqual(Task("a", []).deps, ())
        result = schedule_dag([Task("a", [])], max_concurrency=1)
        self.assertEqual(result.waves, (("a",),))

    def test_empty_failing_collection_means_no_failures(self) -> None:
        result = schedule_dag([Task("a")], max_concurrency=1, failing=[])
        self.assertEqual(result.failed, ())
        self.assertEqual(result.completed, ("a",))


if __name__ == "__main__":
    unittest.main()
