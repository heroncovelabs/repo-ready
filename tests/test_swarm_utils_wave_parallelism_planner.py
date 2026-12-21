import itertools
import json
import unittest

from repo_ready.swarm_utils_wave_parallelism_planner import (
    DependencyCycleError,
    PlannedTask,
    WavePlannerError,
    locks_conflict,
    normalize_lock,
    plan_waves,
)


def _task(task_id, depends_on=(), locks=()):
    return PlannedTask(task_id=task_id, depends_on=tuple(depends_on), locks=tuple(locks))


def _ids(plan):
    return [list(wave.task_ids) for wave in plan.waves]


class TestPlannedTask(unittest.TestCase):
    def test_fields_are_normalized_sorted_and_deduplicated(self) -> None:
        task = _task("t", ["b", "a", "b"], ["src\\pkg\\b.py", "./src/pkg/a.py", "src/pkg/a.py"])
        self.assertEqual(task.depends_on, ("a", "b"))
        self.assertEqual(task.locks, ("src/pkg/a.py", "src/pkg/b.py"))

    def test_rejects_invalid_task_id(self) -> None:
        for bad in ("", "   ", None, 3):
            with self.subTest(bad=bad), self.assertRaises(WavePlannerError):
                PlannedTask(task_id=bad)  # type: ignore[arg-type]

    def test_rejects_self_dependency(self) -> None:
        with self.assertRaisesRegex(WavePlannerError, "depends on itself"):
            _task("a", ["a"])

    def test_rejects_bare_string_and_non_string_entries(self) -> None:
        with self.assertRaises(WavePlannerError):
            PlannedTask(task_id="a", depends_on="b")  # type: ignore[arg-type]
        with self.assertRaises(WavePlannerError):
            PlannedTask(task_id="a", locks="src/a.py")  # type: ignore[arg-type]
        with self.assertRaises(WavePlannerError):
            PlannedTask(task_id="a", locks=(1,))  # type: ignore[arg-type]
        with self.assertRaises(WavePlannerError):
            PlannedTask(task_id="a", depends_on=None)  # type: ignore[arg-type]
        with self.assertRaises(WavePlannerError):
            _task("a", [" "])

    def test_rejects_unsafe_lock_paths(self) -> None:
        for bad in ("", "  ", "/etc/passwd", "C:/repo/a.py", "src/../a.py", "../a.py"):
            with self.subTest(bad=bad), self.assertRaises(WavePlannerError):
                _task("a", locks=[bad])


class TestLocks(unittest.TestCase):
    def test_normalize_lock(self) -> None:
        self.assertEqual(normalize_lock("t", " ./src//a.py "), "src/a.py")
        self.assertEqual(normalize_lock("t", "."), ".")
        self.assertEqual(normalize_lock("t", "docs\\public repo\\README.md"), "docs/public repo/README.md")

    def test_conflicts(self) -> None:
        self.assertTrue(locks_conflict("src/a.py", "src/a.py"))
        self.assertTrue(locks_conflict("src", "src/a.py"))
        self.assertTrue(locks_conflict("src/a.py", "src"))
        self.assertTrue(locks_conflict(".", "docs/a.md"))
        self.assertFalse(locks_conflict("src/a.py", "src/a.pyc"))
        self.assertFalse(locks_conflict("src/ab", "src/a"))
        self.assertFalse(locks_conflict("src/a.py", "tests/a.py"))


class TestPlanWaves(unittest.TestCase):
    def test_empty_plan(self) -> None:
        plan = plan_waves([])
        self.assertEqual(plan.waves, ())
        self.assertEqual(plan.task_count, 0)
        self.assertEqual(plan.max_parallelism, 0)
        self.assertEqual(plan.critical_path_length, 0)

    def test_independent_disjoint_tasks_share_one_wave(self) -> None:
        plan = plan_waves([_task("c", locks=["c.py"]), _task("a", locks=["a.py"]), _task("b")])
        self.assertEqual(_ids(plan), [["a", "b", "c"]])
        self.assertEqual(plan.waves[0].locks, ("a.py", "c.py"))
        self.assertEqual(plan.max_parallelism, 3)

    def test_dependencies_form_levels(self) -> None:
        tasks = [
            _task("scan"),
            _task("fix-public-repo", ["scan"]),
            _task("fix-private-repo", ["scan"]),
            _task("graded-review", ["fix-public-repo", "fix-private-repo"]),
        ]
        plan = plan_waves(tasks)
        self.assertEqual(
            _ids(plan), [["scan"], ["fix-private-repo", "fix-public-repo"], ["graded-review"]]
        )
        self.assertEqual(plan.critical_path_length, 3)
        self.assertEqual(plan.wave_of("graded-review"), 2)

    def test_lock_conflict_splits_wave(self) -> None:
        plan = plan_waves([_task("a", locks=["src/x.py"]), _task("b", locks=["src/x.py"])])
        self.assertEqual(_ids(plan), [["a"], ["b"]])

    def test_directory_lock_conflicts_with_nested_file(self) -> None:
        plan = plan_waves(
            [_task("a", locks=["src/pkg"]), _task("b", locks=["src/pkg/mod.py"]), _task("c", locks=["docs"])]
        )
        self.assertEqual(_ids(plan), [["a", "c"], ["b"]])

    def test_root_lock_runs_alone(self) -> None:
        plan = plan_waves([_task("all", locks=["."]), _task("a", locks=["a.py"]), _task("b")])
        self.assertEqual(_ids(plan), [["a", "b"], ["all"]])

    def test_critical_path_is_scheduled_first_under_contention(self) -> None:
        tasks = [
            _task("a", locks=["shared.py"]),
            _task("z", locks=["shared.py"]),
            _task("z2", ["z"]),
            _task("z3", ["z2"]),
        ]
        plan = plan_waves(tasks)
        self.assertEqual(_ids(plan), [["z"], ["a", "z2"], ["z3"]])
        self.assertEqual(len(plan.waves), plan.critical_path_length)

    def test_max_parallel_caps_wave_size(self) -> None:
        tasks = [_task(name) for name in "abcde"]
        plan = plan_waves(tasks, max_parallel=2)
        self.assertEqual(_ids(plan), [["a", "b"], ["c", "d"], ["e"]])
        self.assertEqual(plan.max_parallelism, 2)

    def test_invalid_max_parallel(self) -> None:
        for bad in (0, -1, True, 1.5, "2"):
            with self.subTest(bad=bad), self.assertRaises(WavePlannerError):
                plan_waves([_task("a")], max_parallel=bad)  # type: ignore[arg-type]

    def test_rejects_duplicate_unknown_and_foreign_tasks(self) -> None:
        with self.assertRaisesRegex(WavePlannerError, "duplicate"):
            plan_waves([_task("a"), _task("a")])
        with self.assertRaisesRegex(WavePlannerError, "unknown task 'ghost'"):
            plan_waves([_task("a", ["ghost"])])
        with self.assertRaises(WavePlannerError):
            plan_waves([{"task_id": "a"}])  # type: ignore[list-item]

    def test_cycle_detection_reports_blocked_tasks(self) -> None:
        tasks = [_task("ok"), _task("a", ["c"]), _task("b", ["a"]), _task("c", ["b"]), _task("d", ["c"])]
        with self.assertRaises(DependencyCycleError) as caught:
            plan_waves(tasks)
        self.assertEqual(caught.exception.task_ids, ("a", "b", "c", "d"))
        self.assertIsInstance(caught.exception, ValueError)

    def test_wave_of_unknown_task(self) -> None:
        with self.assertRaises(WavePlannerError):
            plan_waves([_task("a")]).wave_of("b")

    def test_plan_is_independent_of_input_order(self) -> None:
        tasks = [
            _task("a", locks=["src/a.py"]),
            _task("b", ["a"], ["src/b.py"]),
            _task("c", locks=["src/a.py"]),
            _task("d", ["b", "c"], ["src"]),
            _task("e", locks=["docs"]),
        ]
        expected = plan_waves(tasks).to_dict()
        for permutation in itertools.permutations(tasks):
            self.assertEqual(plan_waves(permutation, max_parallel=None).to_dict(), expected)

    def test_plan_invariants_hold(self) -> None:
        tasks = [
            _task(f"t{index}", [f"t{dep}" for dep in range(index) if (index + dep) % 3 == 0],
                  [f"src/m{index % 4}.py"])
            for index in range(12)
        ]
        plan = plan_waves(tasks, max_parallel=3)
        self.assertEqual(plan.task_count, len(tasks))
        for task in tasks:
            for dependency in task.depends_on:
                self.assertLess(plan.wave_of(dependency), plan.wave_of(task.task_id))
        for wave in plan.waves:
            self.assertLessEqual(len(wave.task_ids), 3)
            self.assertEqual(len(wave.locks), len(set(wave.locks)))

    def test_to_dict_is_json_ready(self) -> None:
        plan = plan_waves([_task("a", locks=["a.py"]), _task("b", ["a"])])
        payload = json.loads(json.dumps(plan.to_dict()))
        self.assertEqual(
            payload,
            {
                "task_count": 2,
                "wave_count": 2,
                "max_parallelism": 1,
                "critical_path_length": 2,
                "waves": [
                    {"index": 0, "task_ids": ["a"], "locks": ["a.py"]},
                    {"index": 1, "task_ids": ["b"], "locks": []},
                ],
            },
        )


if __name__ == "__main__":
    unittest.main()
