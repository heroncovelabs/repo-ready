import dataclasses
import itertools
import unittest

from repo_ready.worktree_plan import (
    TaskSpec,
    partition_into_parallel_waves,
    paths_overlap,
)


def waves(*tasks: TaskSpec, **kwargs) -> tuple[tuple[str, ...], ...]:
    return partition_into_parallel_waves(tasks, **kwargs)


class TestTaskSpec(unittest.TestCase):
    def test_normalizes_and_sorts_fields(self) -> None:
        task = TaskSpec("t", ["src/b/", "src\\a", "./src/a", "docs"], ["z", "a", "z"])
        self.assertEqual(task.allowed_paths, ("docs", "src/a", "src/b"))
        self.assertEqual(task.depends_on, ("a", "z"))

    def test_defaults_are_empty_and_root_is_dot(self) -> None:
        self.assertEqual(TaskSpec("t"), TaskSpec("t", (), ()))
        self.assertEqual(TaskSpec("t", ["."]).allowed_paths, (".",))

    def test_is_frozen(self) -> None:
        task = TaskSpec("t")
        with self.assertRaises(dataclasses.FrozenInstanceError):
            task.id = "u"  # type: ignore[misc]

    def test_rejects_invalid_ids(self) -> None:
        for bad in ("", "   ", None, 3):
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                TaskSpec(bad)  # type: ignore[arg-type]

    def test_rejects_malformed_paths(self) -> None:
        for bad in ("/etc/passwd", "C:\\x", "C:x", "../up", "a/../../b", "", "  "):
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                TaskSpec("t", [bad])

    def test_rejects_wrong_container_types(self) -> None:
        with self.assertRaises(TypeError):
            TaskSpec("t", "src")  # type: ignore[arg-type]
        with self.assertRaises(TypeError):
            TaskSpec("t", None)  # type: ignore[arg-type]
        with self.assertRaises(TypeError):
            TaskSpec("t", [1])  # type: ignore[list-item]
        with self.assertRaises(TypeError):
            TaskSpec("t", (), "a")  # type: ignore[arg-type]
        with self.assertRaises(ValueError):
            TaskSpec("t", (), [""])

    def test_error_messages_do_not_echo_paths(self) -> None:
        with self.assertRaises(ValueError) as ctx:
            TaskSpec("t", ["/home/user/.ssh/id_rsa"])
        self.assertNotIn("id_rsa", str(ctx.exception))


class TestPathsOverlap(unittest.TestCase):
    def test_overlapping_pairs(self) -> None:
        for a, b in [
            ("src", "src"),
            ("src", "src/a.py"),
            ("src/pkg/", "src/pkg/mod.py"),
            (".", "anything/here"),
            ("src/*.py", "src/a.py"),
            ("src/**", "src/deep/x"),
            ("**/*.md", "docs/readme.md"),
            ("src\\a", "src/a/b"),
            ("./src", "src"),
        ]:
            with self.subTest(a=a, b=b):
                self.assertTrue(paths_overlap(a, b))
                self.assertTrue(paths_overlap(b, a))

    def test_disjoint_pairs(self) -> None:
        for a, b in [
            ("src/a", "src/ab"),
            ("src/a.py", "src/b.py"),
            ("src", "tests"),
            ("src/*.py", "tests/a.py"),
            ("Src", "src"),
        ]:
            with self.subTest(a=a, b=b):
                self.assertFalse(paths_overlap(a, b))
                self.assertFalse(paths_overlap(b, a))

    def test_invalid_input(self) -> None:
        with self.assertRaises(TypeError):
            paths_overlap("src", None)  # type: ignore[arg-type]
        with self.assertRaises(ValueError):
            paths_overlap("/abs", "src")
        with self.assertRaises(ValueError):
            paths_overlap("src", "../escape")


class TestPartition(unittest.TestCase):
    def test_empty_input(self) -> None:
        self.assertEqual(partition_into_parallel_waves([]), ())
        self.assertEqual(partition_into_parallel_waves(iter(())), ())

    def test_disjoint_tasks_share_one_wave(self) -> None:
        self.assertEqual(
            waves(TaskSpec("b", ["src/b"]), TaskSpec("a", ["src/a"]), TaskSpec("c")),
            (("a", "b", "c"),),
        )

    def test_overlapping_paths_are_split(self) -> None:
        self.assertEqual(
            waves(
                TaskSpec("a", ["src"]),
                TaskSpec("b", ["src/x.py"]),
                TaskSpec("c", ["docs"]),
            ),
            (("a", "c"), ("b",)),
        )

    def test_dependencies_order_waves(self) -> None:
        self.assertEqual(
            waves(
                TaskSpec("c", ["c"], ["b"]),
                TaskSpec("b", ["b"], ["a"]),
                TaskSpec("a", ["a"]),
                TaskSpec("d", ["d"], ["a"]),
            ),
            (("a",), ("b", "d"), ("c",)),
        )

    def test_dependent_joins_earliest_compatible_wave(self) -> None:
        # "w" and "z" each conflict with earlier tasks, opening waves 1 and 2;
        # "y" only needs to follow "a" and fits beside "w" in wave 1.
        self.assertEqual(
            waves(
                TaskSpec("a", ["shared"]),
                TaskSpec("b", ["other"]),
                TaskSpec("w", ["shared/z/w", "other"]),
                TaskSpec("y", ["shared/y"], ["a"]),
                TaskSpec("z", ["shared/z"]),
            ),
            (("a", "b"), ("w", "y"), ("z",)),
        )

    def test_max_parallel_caps_wave_size(self) -> None:
        tasks = [TaskSpec(f"t{i}", [f"p{i}"]) for i in range(5)]
        self.assertEqual(
            partition_into_parallel_waves(tasks),
            (("t0", "t1", "t2", "t3"), ("t4",)),
        )
        self.assertEqual(
            partition_into_parallel_waves(tasks, max_parallel=2),
            (("t0", "t1"), ("t2", "t3"), ("t4",)),
        )
        self.assertEqual(
            partition_into_parallel_waves(tasks, max_parallel=1),
            tuple((f"t{i}",) for i in range(5)),
        )

    def test_root_path_task_runs_alone(self) -> None:
        self.assertEqual(
            waves(TaskSpec("all", ["."]), TaskSpec("a", ["a"]), TaskSpec("b", ["b"])),
            (("a", "b"), ("all",)),
        )

    def test_deterministic_across_input_orders(self) -> None:
        tasks = [
            TaskSpec("a", ["src/core"]),
            TaskSpec("b", ["src/core/x.py"]),
            TaskSpec("c", ["docs"], ["a"]),
            TaskSpec("d", ["tests"]),
            TaskSpec("e", ["lib/*.py"], ["d"]),
        ]
        expected = partition_into_parallel_waves(tasks)
        for perm in itertools.permutations(tasks):
            with self.subTest(order=[t.id for t in perm]):
                self.assertEqual(partition_into_parallel_waves(perm), expected)
        self.assertEqual(expected, (("a", "d"), ("b", "c", "e")))

    def test_waves_are_conflict_free(self) -> None:
        tasks = [
            TaskSpec(f"t{i:02d}", [f"pkg{i % 3}/mod{i % 4}"], [f"t{i - 5:02d}"] if i >= 5 else [])
            for i in range(20)
        ]
        result = partition_into_parallel_waves(tasks, max_parallel=3)
        by_id = {t.id: t for t in tasks}
        wave_of = {tid: n for n, wave in enumerate(result) for tid in wave}
        self.assertEqual(sorted(wave_of), sorted(by_id))
        for wave in result:
            self.assertLessEqual(len(wave), 3)
            self.assertEqual(list(wave), sorted(wave))
            for x, y in itertools.combinations(wave, 2):
                for p, q in itertools.product(by_id[x].allowed_paths, by_id[y].allowed_paths):
                    self.assertFalse(paths_overlap(p, q))
        for task in tasks:
            for dep in task.depends_on:
                self.assertLess(wave_of[dep], wave_of[task.id])

    def test_long_dependency_chain_does_not_recurse(self) -> None:
        count = 3000
        tasks = [TaskSpec("t0")] + [
            TaskSpec(f"t{i}", (), [f"t{i - 1}"]) for i in range(1, count)
        ]
        result = partition_into_parallel_waves(reversed(tasks))
        self.assertEqual(len(result), count)
        self.assertEqual(result[-1], (f"t{count - 1}",))

    def test_rejects_bad_max_parallel(self) -> None:
        with self.assertRaises(ValueError):
            waves(TaskSpec("a"), max_parallel=0)
        with self.assertRaises(ValueError):
            waves(TaskSpec("a"), max_parallel=-1)
        for bad in (True, 2.0, "4", None):
            with self.subTest(bad=bad), self.assertRaises(TypeError):
                waves(TaskSpec("a"), max_parallel=bad)

    def test_rejects_malformed_task_lists(self) -> None:
        with self.assertRaises(TypeError):
            partition_into_parallel_waves([TaskSpec("a"), {"id": "b"}])  # type: ignore[list-item]
        with self.assertRaises(TypeError):
            partition_into_parallel_waves("abc")  # type: ignore[arg-type]
        with self.assertRaisesRegex(ValueError, "duplicate"):
            waves(TaskSpec("a"), TaskSpec("a", ["x"]))
        with self.assertRaisesRegex(ValueError, "unknown"):
            waves(TaskSpec("a", (), ["missing"]))

    def test_rejects_cycles(self) -> None:
        with self.assertRaisesRegex(ValueError, "cycle"):
            waves(TaskSpec("self", (), ["self"]))
        with self.assertRaisesRegex(ValueError, "cycle.*a, b"):
            waves(TaskSpec("a", (), ["b"]), TaskSpec("b", (), ["a"]), TaskSpec("c"))


if __name__ == "__main__":
    unittest.main()
