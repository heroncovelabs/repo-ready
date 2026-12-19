import dataclasses
import itertools
import json
import unittest

from repo_ready.swarm_jigsaw_planner import (
    GRADING,
    JIGSAW_MODE,
    JigsawTask,
    PlannedChange,
    SwarmPlan,
    check_swarm_plan,
    plan_jigsaw_swarm,
)


def change(path: str, *deps: str) -> PlannedChange:
    return PlannedChange(path, deps)


def large_plan() -> list[PlannedChange]:
    changes = [change(f"src/core/m{i:02d}.py") for i in range(10)]
    changes += [change(f"src/api/h{i:02d}.py", f"src/core/m{i:02d}.py") for i in range(6)]
    changes += [change(f"docs/p{i}.md") for i in range(5)]
    changes.append(change("tests/test_api.py", "src/api/h00.py", "src/api/h05.py"))
    return changes


class TestPlannedChange(unittest.TestCase):
    def test_normalizes_path_and_dependencies(self) -> None:
        item = PlannedChange("./src\\a.py", ["src/c.py", "src/b.py ", "src/c.py"])
        self.assertEqual(item.path, "src/a.py")
        self.assertEqual(item.depends_on, ("src/b.py", "src/c.py"))

    def test_is_frozen(self) -> None:
        with self.assertRaises(dataclasses.FrozenInstanceError):
            change("a.py").path = "b.py"  # type: ignore[misc]

    def test_rejects_malformed_paths(self) -> None:
        for bad in ("", " ", ".", "/etc/x", "C:\\x", "../up", "a/../../b", "src/*.py", "a?.py"):
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                PlannedChange(bad)

    def test_rejects_non_string_values(self) -> None:
        for bad in (None, 3, b"a.py"):
            with self.subTest(bad=bad), self.assertRaises(TypeError):
                PlannedChange(bad)  # type: ignore[arg-type]
        with self.assertRaises(TypeError):
            PlannedChange("a.py", "b.py")  # type: ignore[arg-type]
        with self.assertRaises(TypeError):
            PlannedChange("a.py", [1])  # type: ignore[list-item]

    def test_rejects_self_dependency(self) -> None:
        with self.assertRaises(ValueError):
            PlannedChange("a.py", ["./a.py"])


class TestPlanJigsawSwarm(unittest.TestCase):
    def test_empty_plan(self) -> None:
        plan = plan_jigsaw_swarm([], workers=3)
        self.assertEqual(plan, SwarmPlan(3, (), (), ()))
        self.assertEqual(check_swarm_plan(plan), ())

    def test_single_change(self) -> None:
        plan = plan_jigsaw_swarm([change("README.md")])
        self.assertEqual(plan.tasks, (JigsawTask("jigsaw-001", 0, ("README.md",)),))
        self.assertEqual(plan.waves, (("jigsaw-001",),))
        self.assertEqual(plan.merge_order, ("jigsaw-001",))

    def test_groups_by_directory_and_chunks(self) -> None:
        changes = [change(f"src/f{i}.py") for i in range(5)] + [change("docs/a.md")]
        plan = plan_jigsaw_swarm(changes, workers=2, max_files_per_task=2)
        self.assertEqual(
            [task.allowed_paths for task in plan.tasks],
            [
                ("docs/a.md",),
                ("src/f0.py", "src/f1.py"),
                ("src/f2.py", "src/f3.py"),
                ("src/f4.py",),
            ],
        )
        self.assertEqual(
            plan.waves,
            (("jigsaw-001", "jigsaw-002"), ("jigsaw-003", "jigsaw-004")),
        )
        self.assertTrue(all(task.depends_on == () for task in plan.tasks))

    def test_dependencies_become_task_dependencies(self) -> None:
        plan = plan_jigsaw_swarm(
            [
                change("lib/a.py"),
                change("lib/b.py", "lib/a.py"),
                change("app/main.py", "lib/b.py", "lib/a.py"),
            ]
        )
        by_paths = {task.allowed_paths: task for task in plan.tasks}
        a, b, main = by_paths[("lib/a.py",)], by_paths[("lib/b.py",)], by_paths[("app/main.py",)]
        self.assertEqual(b.depends_on, (a.id,))
        self.assertEqual(main.depends_on, tuple(sorted((a.id, b.id))))
        self.assertEqual((a.wave, b.wave, main.wave), (0, 1, 2))
        self.assertEqual(plan.merge_order, (a.id, b.id, main.id))

    def test_dependent_files_never_share_a_task(self) -> None:
        plan = plan_jigsaw_swarm(
            [change("src/a.py"), change("src/b.py", "src/a.py")], max_files_per_task=10
        )
        self.assertEqual(
            [task.allowed_paths for task in plan.tasks], [("src/a.py",), ("src/b.py",)]
        )

    def test_workers_cap_wave_size(self) -> None:
        changes = [change(f"d{i}/f.py") for i in range(7)]
        for workers in (1, 2, 3, 7, 50):
            with self.subTest(workers=workers):
                plan = plan_jigsaw_swarm(changes, workers=workers)
                self.assertTrue(all(len(wave) <= workers for wave in plan.waves))
                self.assertEqual(len(plan.waves), -(-7 // workers))

    def test_large_plan_satisfies_guarantees(self) -> None:
        changes = large_plan()
        plan = plan_jigsaw_swarm(changes, workers=3, max_files_per_task=4)
        self.assertEqual(check_swarm_plan(plan), ())
        covered = [path for task in plan.tasks for path in task.allowed_paths]
        self.assertEqual(sorted(covered), sorted(c.path for c in changes))
        self.assertEqual(len(covered), len(set(covered)))
        self.assertEqual(plan.merge_order, tuple(task.id for task in plan.tasks))
        self.assertEqual(
            plan.merge_order, tuple(task_id for wave in plan.waves for task_id in wave)
        )
        self.assertTrue(all(t.mode == JIGSAW_MODE and t.grading == GRADING for t in plan.tasks))

    def test_independent_of_input_order(self) -> None:
        changes = large_plan()
        expected = plan_jigsaw_swarm(changes, workers=3, max_files_per_task=4)
        for perm in itertools.islice(itertools.permutations(changes[-5:]), 20):
            ordered = changes[:-5] + list(perm)
            with self.subTest(perm=[c.path for c in perm]):
                self.assertEqual(
                    plan_jigsaw_swarm(reversed(ordered), workers=3, max_files_per_task=4),
                    expected,
                )

    def test_ids_are_zero_padded_and_prefixed(self) -> None:
        changes = [change(f"d{i:04d}/f.py") for i in range(1001)]
        plan = plan_jigsaw_swarm(changes, workers=1000, id_prefix=" job ")
        self.assertEqual(plan.tasks[0].id, "job-0001")
        self.assertEqual(plan.tasks[-1].id, "job-1001")
        self.assertEqual(list(plan.merge_order), sorted(plan.merge_order))

    def test_accepts_generators(self) -> None:
        plan = plan_jigsaw_swarm(change(f"f{i}.py") for i in range(3))
        self.assertEqual(plan.tasks[0].allowed_paths, ("f0.py", "f1.py", "f2.py"))

    def test_to_dict_is_json_serializable(self) -> None:
        plan = plan_jigsaw_swarm([change("a.py"), change("b/c.py", "a.py")], workers=2)
        data = json.loads(json.dumps(plan.to_dict()))
        self.assertEqual(data["workers"], 2)
        self.assertEqual(data["merge_order"], ["jigsaw-001", "jigsaw-002"])
        self.assertEqual(data["waves"], [["jigsaw-001"], ["jigsaw-002"]])
        self.assertEqual(
            data["tasks"][1],
            {
                "id": "jigsaw-002",
                "mode": "jigsaw",
                "grading": "graded",
                "wave": 1,
                "allowed_paths": ["b/c.py"],
                "depends_on": ["jigsaw-001"],
            },
        )

    def test_rejects_invalid_limits(self) -> None:
        for kwargs in ({"workers": 0}, {"max_files_per_task": 0}, {"id_prefix": " "}):
            with self.subTest(kwargs=kwargs), self.assertRaises(ValueError):
                plan_jigsaw_swarm([], **kwargs)
        for kwargs in ({"workers": True}, {"workers": 2.0}, {"max_files_per_task": "3"}):
            with self.subTest(kwargs=kwargs), self.assertRaises(TypeError):
                plan_jigsaw_swarm([], **kwargs)

    def test_rejects_invalid_changes(self) -> None:
        with self.assertRaises(TypeError):
            plan_jigsaw_swarm("a.py")  # type: ignore[arg-type]
        with self.assertRaises(TypeError):
            plan_jigsaw_swarm(["a.py"])  # type: ignore[list-item]

    def test_rejects_duplicate_and_nested_paths(self) -> None:
        with self.assertRaisesRegex(ValueError, "duplicate"):
            plan_jigsaw_swarm([change("a.py"), change("./a.py")])
        with self.assertRaisesRegex(ValueError, "nested"):
            plan_jigsaw_swarm([change("src"), change("src/a.py")])
        plan = plan_jigsaw_swarm([change("src"), change("src-x/a.py"), change("srcx")])
        self.assertEqual(check_swarm_plan(plan), ())

    def test_rejects_unknown_dependency(self) -> None:
        with self.assertRaisesRegex(ValueError, "unplanned"):
            plan_jigsaw_swarm([change("a.py", "missing.py")])

    def test_rejects_cycles(self) -> None:
        with self.assertRaisesRegex(ValueError, "cycle"):
            plan_jigsaw_swarm([change("a.py", "b.py"), change("b.py", "a.py"), change("c.py")])


class TestCheckSwarmPlan(unittest.TestCase):
    def test_reports_overlapping_paths(self) -> None:
        plan = SwarmPlan(
            2,
            (JigsawTask("t1", 0, ("a.py",)), JigsawTask("t2", 0, ("a.py",))),
            (("t1", "t2"),),
            ("t1", "t2"),
        )
        self.assertEqual(check_swarm_plan(plan), ("'a.py' is allowed for both t1 and t2",))

    def test_reports_bad_merge_order_and_waves(self) -> None:
        plan = SwarmPlan(
            1,
            (JigsawTask("t1", 0, ("a.py",)), JigsawTask("t2", 0, ("b.py",), ("t1",))),
            (("t1", "t2"),),
            ("t2", "t1"),
        )
        self.assertEqual(
            check_swarm_plan(plan),
            (
                "wave 0 has 2 tasks for 1 workers",
                "t2 merges before its dependency t1",
            ),
        )

    def test_reports_inconsistent_structure(self) -> None:
        plan = SwarmPlan(
            2,
            (JigsawTask("t1", 1, ("a.py",)), JigsawTask("t2", 0, ("b.py",), ("t1",))),
            (("t1", "ghost"),),
            ("t1", "t2", "t2"),
        )
        self.assertEqual(
            check_swarm_plan(plan),
            (
                "t1 is in wave 0 but records wave 1",
                "wave 0 names unknown task ghost",
                "merge_order must list every task exactly once",
                "t2 runs no later than its dependency t1",
                "t2 runs no later than its dependency t1",
            ),
        )


if __name__ == "__main__":
    unittest.main()
