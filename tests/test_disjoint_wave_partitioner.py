import unittest

from repo_ready.disjoint_wave_partitioner import (
    Task,
    Wave,
    WavePartitionError,
    build_conflict_graph,
    partition_waves,
    tasks_conflict,
    verify_waves,
)


def ids(waves):
    return [w.task_ids for w in waves]


class TestTask(unittest.TestCase):
    def test_normalizes_paths(self) -> None:
        t = Task("a", ("./src//b.py", "src/a.py", "src/a.py"))
        self.assertEqual(t.allowed_paths, ("src/a.py", "src/b.py"))

    def test_rejects_bad_input(self) -> None:
        with self.assertRaises(WavePartitionError):
            Task("  ")
        with self.assertRaises(WavePartitionError):
            Task("a", "src/a.py")  # type: ignore[arg-type]
        with self.assertRaises(WavePartitionError):
            Task("a", (5,))  # type: ignore[arg-type]


class TestConflicts(unittest.TestCase):
    def test_prefix_and_glob(self) -> None:
        self.assertTrue(tasks_conflict(Task("a", ("src",)), Task("b", ("src/x.py",))))
        self.assertTrue(tasks_conflict(Task("a", ("src/*.py",)), Task("b", ("src/x.py",))))
        self.assertFalse(tasks_conflict(Task("a", ("src/a",)), Task("b", ("src/b",))))

    def test_graph_symmetric(self) -> None:
        g = build_conflict_graph([Task("a", ("x",)), Task("b", ("x/y",)), Task("c", ("z",))])
        self.assertEqual(g["a"], frozenset({"b"}))
        self.assertEqual(g["b"], frozenset({"a"}))
        self.assertEqual(g["c"], frozenset())


class TestPartition(unittest.TestCase):
    def test_empty(self) -> None:
        self.assertEqual(partition_waves([]), ())

    def test_all_disjoint_single_wave(self) -> None:
        tasks = [Task("c", ("c.py",)), Task("a", ("a.py",)), Task("b", ("b.py",))]
        self.assertEqual(ids(partition_waves(tasks)), [("a", "b", "c")])

    def test_all_conflicting_one_per_wave(self) -> None:
        tasks = [Task(n, ("shared.py",)) for n in "cab"]
        waves = partition_waves(tasks)
        self.assertEqual(ids(waves), [("a",), ("b",), ("c",)])
        self.assertEqual([w.index for w in waves], [0, 1, 2])

    def test_empty_paths_never_conflict(self) -> None:
        tasks = [Task("a"), Task("b"), Task("c", ("x",))]
        self.assertEqual(ids(partition_waves(tasks)), [("a", "b", "c")])

    def test_high_degree_first(self) -> None:
        tasks = [
            Task("hub", ("src",)),
            Task("a", ("src/a.py",)),
            Task("b", ("src/b.py",)),
        ]
        self.assertEqual(ids(partition_waves(tasks)), [("hub",), ("a", "b")])

    def test_deterministic_under_input_order(self) -> None:
        tasks = [
            Task("t1", ("a",)),
            Task("t2", ("a/b",)),
            Task("t3", ("c",)),
            Task("t4", ("c/d",)),
            Task("t5", ("e",)),
        ]
        first = partition_waves(tasks)
        self.assertEqual(first, partition_waves(list(reversed(tasks))))
        self.assertTrue(verify_waves(tasks, first))
        self.assertEqual(len(first), 2)

    def test_max_wave_size(self) -> None:
        tasks = [Task(n, (n + ".py",)) for n in "abcde"]
        waves = partition_waves(tasks, max_wave_size=2)
        self.assertEqual(ids(waves), [("a", "b"), ("c", "d"), ("e",)])
        self.assertTrue(verify_waves(tasks, waves))

    def test_invalid_options(self) -> None:
        for bad in (0, -1, True, 1.5):
            with self.assertRaises(WavePartitionError):
                partition_waves([], max_wave_size=bad)  # type: ignore[arg-type]
        with self.assertRaises(WavePartitionError):
            partition_waves([Task("a"), Task("a")])
        with self.assertRaises(WavePartitionError):
            partition_waves(["a"])  # type: ignore[list-item]


class TestVerify(unittest.TestCase):
    def test_detects_problems(self) -> None:
        tasks = [Task("a", ("x",)), Task("b", ("x",))]
        self.assertFalse(verify_waves(tasks, [Wave(0, ("a", "b"))]))
        self.assertFalse(verify_waves(tasks, [Wave(0, ("a",))]))
        self.assertFalse(verify_waves(tasks, [Wave(0, ("a",)), Wave(1, ("zz",))]))
        self.assertTrue(verify_waves(tasks, [Wave(0, ("a",)), Wave(1, ("b",))]))


if __name__ == "__main__":
    unittest.main()
