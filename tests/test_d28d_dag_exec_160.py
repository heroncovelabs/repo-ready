import unittest

from repo_ready.d28d_dag_exec_160 import (
    DagExecError,
    SchedulePlan,
    SkippedTask,
    Task,
    parse_tasks,
    schedule_dag,
)

DIAMOND = (Task("a"), Task("b", ("a",)), Task("c", ("a",)), Task("d", ("b", "c")))


class TestTask(unittest.TestCase):
    def test_dependencies_are_stored_sorted(self) -> None:
        for deps in (["b", "a"], ("b", "a"), {"b", "a"}, frozenset({"b", "a"})):
            with self.subTest(deps=deps):
                self.assertEqual(Task("c", deps).depends_on, ("a", "b"))

    def test_rejects_bad_ids(self) -> None:
        for task_id in ("", " ", " a", "a\n", None, 1, b"a"):
            with self.subTest(task_id=task_id), self.assertRaises(DagExecError):
                Task(task_id)

    def test_rejects_bad_dependencies(self) -> None:
        for deps in ("a", None, 1, {"a": 1}, [""], [" a"], [1], [["a"]], ["a", "a"], ["x"]):
            with self.subTest(deps=deps), self.assertRaises(DagExecError):
                Task("x", deps)


class TestParseTasks(unittest.TestCase):
    def test_parses_records(self) -> None:
        records = [{"task_id": "a"}, {"task_id": "b", "depends_on": ["a"]}]
        self.assertEqual(parse_tasks(records), (Task("a"), Task("b", ("a",))))
        self.assertEqual(parse_tasks([]), ())

    def test_rejects_malformed_records(self) -> None:
        bad = [
            None,
            "a",
            {"task_id": "a"},
            [None],
            [["task_id", "a"]],
            [{}],
            [{"depends_on": []}],
            [{"task_id": "a", "deps": []}],
            [{"task_id": "a", 1: 2}],
            [{"task_id": "a", "depends_on": None}],
            [{"task_id": ""}],
        ]
        for records in bad:
            with self.subTest(records=records), self.assertRaises(DagExecError):
                parse_tasks(records)


class TestScheduleDag(unittest.TestCase):
    def test_empty_graph(self) -> None:
        plan = schedule_dag([], max_concurrency=1)
        self.assertEqual(plan, SchedulePlan((), (), (), ()))
        self.assertTrue(plan.ok)

    def test_diamond_respects_dependencies(self) -> None:
        plan = schedule_dag(DIAMOND, max_concurrency=2)
        self.assertEqual(plan.waves, (("a",), ("b", "c"), ("d",)))
        self.assertEqual(plan.succeeded, ("a", "b", "c", "d"))
        self.assertTrue(plan.ok)

    def test_concurrency_limit_boundaries(self) -> None:
        tasks = [Task("c"), Task("a"), Task("b")]
        expected = {
            1: (("a",), ("b",), ("c",)),
            2: (("a", "b"), ("c",)),
            3: (("a", "b", "c"),),
            100: (("a", "b", "c"),),
        }
        for limit, waves in expected.items():
            with self.subTest(limit=limit):
                self.assertEqual(schedule_dag(tasks, max_concurrency=limit).waves, waves)

    def test_newly_ready_tasks_are_ordered_by_id(self) -> None:
        tasks = [Task("z"), Task("m"), Task("b", ("m",))]
        plan = schedule_dag(tasks, max_concurrency=1)
        self.assertEqual(plan.waves, (("m",), ("b",), ("z",)))

    def test_input_order_does_not_matter(self) -> None:
        self.assertEqual(
            schedule_dag(reversed(DIAMOND), max_concurrency=2),
            schedule_dag(DIAMOND, max_concurrency=2),
        )

    def test_failure_skips_descendants_only(self) -> None:
        tasks = [*DIAMOND, Task("e", ("d",)), Task("f", ("c",))]
        plan = schedule_dag(tasks, max_concurrency=5, failed=["b"])
        self.assertEqual(plan.waves, (("a",), ("b", "c"), ("f",)))
        self.assertEqual(plan.succeeded, ("a", "c", "f"))
        self.assertEqual(plan.failed, ("b",))
        self.assertEqual(plan.skipped, (SkippedTask("d", ("b",)), SkippedTask("e", ("b",))))
        self.assertFalse(plan.ok)

    def test_skip_records_every_failed_cause(self) -> None:
        plan = schedule_dag(DIAMOND, max_concurrency=1, failed={"c", "b"})
        self.assertEqual(plan.skipped, (SkippedTask("d", ("b", "c")),))

    def test_skipped_task_listed_as_failed_stays_skipped(self) -> None:
        plan = schedule_dag(DIAMOND, max_concurrency=2, failed=("a", "d"))
        self.assertEqual(plan.failed, ("a",))
        self.assertEqual([item.task_id for item in plan.skipped], ["b", "c", "d"])
        self.assertEqual(plan.waves, (("a",),))

    def test_long_chain_skips_without_recursion(self) -> None:
        tasks = [Task("t0")] + [Task(f"t{i}", (f"t{i - 1}",)) for i in range(1, 3000)]
        plan = schedule_dag(tasks, max_concurrency=1, failed=["t0"])
        self.assertEqual(len(plan.skipped), 2999)

    def test_rejects_bad_limit(self) -> None:
        for limit in (0, -1, True, 1.0, "1", None):
            with self.subTest(limit=limit), self.assertRaises(DagExecError):
                schedule_dag([], max_concurrency=limit)

    def test_rejects_bad_tasks(self) -> None:
        for tasks in (None, 1, "", b"", {}, [{"task_id": "a"}]):
            with self.subTest(tasks=tasks), self.assertRaises(DagExecError):
                schedule_dag(tasks, max_concurrency=1)

    def test_rejects_bad_graphs(self) -> None:
        cases = {
            "duplicate task id": [Task("a"), Task("a")],
            "unknown task": [Task("a", ("missing",))],
            "cycle": [Task("root"), Task("a", ("b",)), Task("b", ("a",))],
        }
        for message, tasks in cases.items():
            with self.subTest(message=message), self.assertRaisesRegex(DagExecError, message):
                schedule_dag(tasks, max_concurrency=1)

    def test_rejects_bad_failed_ids(self) -> None:
        for failed in ("a", None, ["zz"], ["a", "a"], [""], [1]):
            with self.subTest(failed=failed), self.assertRaises(DagExecError):
                schedule_dag(DIAMOND, max_concurrency=1, failed=failed)


if __name__ == "__main__":
    unittest.main()
