import tempfile
import textwrap
import unittest
from pathlib import Path

from repo_ready.migration_dependency_graph import MigrationPlan, plan_migration, plan_migration_for_tree


class TestAcyclicGraphs(unittest.TestCase):
    def test_empty_graph(self) -> None:
        self.assertEqual(
            plan_migration({}), MigrationPlan(order=(), waves=(), cycles=(), blocked=(), blocked_by={})
        )
        self.assertTrue(plan_migration({}).is_acyclic)

    def test_chain_is_ordered_dependencies_first(self) -> None:
        plan = plan_migration({"app": ["service"], "service": ["db"], "db": []})
        self.assertEqual(plan.order, ("db", "service", "app"))
        self.assertEqual(plan.waves, (("db",), ("service",), ("app",)))
        self.assertEqual(plan.cycles, ())
        self.assertEqual(plan.blocked, ())
        self.assertEqual(plan.blocked_by, {})
        self.assertTrue(plan.is_acyclic)

    def test_plan_is_hashable(self) -> None:
        plan = plan_migration({"a": ["b"], "b": ["a"]})
        self.assertEqual(hash(plan), hash(plan_migration({"b": ["a"], "a": ["b"]})))

    def test_diamond_groups_independent_tasks_into_one_wave(self) -> None:
        plan = plan_migration({"top": ["left", "right"], "left": ["base"], "right": ["base"]})
        self.assertEqual(plan.order, ("base", "left", "right", "top"))
        self.assertEqual(plan.waves, (("base",), ("left", "right"), ("top",)))

    def test_wave_is_one_past_deepest_dependency(self) -> None:
        plan = plan_migration({"a": ["b", "d"], "b": ["c"], "c": ["d"], "d": []})
        self.assertEqual(plan.waves, (("d",), ("c",), ("b",), ("a",)))

    def test_order_respects_every_edge(self) -> None:
        imports = {"m1": ["m4", "m2"], "m2": ["m3"], "m5": ["m3", "m1"], "m6": []}
        plan = plan_migration(imports)
        position = {module: i for i, module in enumerate(plan.order)}
        for module, deps in imports.items():
            for dep in deps:
                self.assertLess(position[dep], position[module])
        self.assertEqual(sorted(plan.order), ["m1", "m2", "m3", "m4", "m5", "m6"])

    def test_imported_only_modules_become_tasks(self) -> None:
        plan = plan_migration({"app": ["legacy.utils"]})
        self.assertEqual(plan.order, ("legacy.utils", "app"))

    def test_self_import_is_ignored(self) -> None:
        plan = plan_migration({"solo": ["solo"]})
        self.assertEqual(plan.order, ("solo",))
        self.assertEqual(plan.cycles, ())

    def test_duplicate_dependencies_are_counted_once(self) -> None:
        plan = plan_migration({"a": ["b", "b"], "b": ()})
        self.assertEqual(plan.order, ("b", "a"))

    def test_result_is_independent_of_input_order(self) -> None:
        first = plan_migration({"z": ["y", "x"], "y": ["w"], "x": ["w"], "w": []})
        second = plan_migration({"w": [], "x": ["w"], "y": ["w"], "z": ["x", "y"]})
        self.assertEqual(first, second)
        self.assertEqual(first.order, ("w", "x", "y", "z"))

    def test_accepts_sets_and_generators(self) -> None:
        plan = plan_migration({"a": {"b"}, "b": (dep for dep in ["c"])})
        self.assertEqual(plan.order, ("c", "b", "a"))


class TestCircularBlockers(unittest.TestCase):
    def test_two_module_cycle_blocks_both(self) -> None:
        plan = plan_migration({"a": ["b"], "b": ["a"]})
        self.assertEqual(plan.order, ())
        self.assertEqual(plan.waves, ())
        self.assertEqual(plan.cycles, (("a", "b"),))
        self.assertEqual(plan.blocked, ("a", "b"))
        self.assertFalse(plan.is_acyclic)

    def test_dependents_of_a_cycle_are_blocked_but_dependencies_are_not(self) -> None:
        plan = plan_migration({"app": ["x"], "x": ["y", "base"], "y": ["x"], "base": [], "other": ["base"]})
        self.assertEqual(plan.cycles, (("x", "y"),))
        self.assertEqual(plan.blocked, ("app", "x", "y"))
        self.assertEqual(plan.order, ("base", "other"))
        self.assertEqual(plan.waves, (("base",), ("other",)))

    def test_multiple_cycles_are_reported_sorted(self) -> None:
        plan = plan_migration({"q": ["r"], "r": ["s"], "s": ["q"], "b": ["a"], "a": ["b"]})
        self.assertEqual(plan.cycles, (("a", "b"), ("q", "r", "s")))
        self.assertEqual(plan.blocked, ("a", "b", "q", "r", "s"))

    def test_blocked_by_traces_each_blocked_module_to_its_cycles(self) -> None:
        plan = plan_migration(
            {"app": ["x", "p"], "x": ["y"], "y": ["x"], "p": ["q"], "q": ["p"], "tool": ["x"], "base": []}
        )
        self.assertEqual(
            plan.blocked_by,
            {
                "app": (("p", "q"), ("x", "y")),
                "p": (("p", "q"),),
                "q": (("p", "q"),),
                "tool": (("x", "y"),),
                "x": (("x", "y"),),
                "y": (("x", "y"),),
            },
        )
        self.assertEqual(tuple(plan.blocked_by), plan.blocked)

    def test_transitive_dependents_are_traced_to_the_cycle(self) -> None:
        plan = plan_migration({"top": ["mid"], "mid": ["a"], "a": ["b"], "b": ["a"]})
        self.assertEqual(plan.blocked_by["top"], (("a", "b"),))
        self.assertEqual(plan.blocked_by["mid"], (("a", "b"),))

    def test_overlapping_loops_form_one_blocker(self) -> None:
        plan = plan_migration({"a": ["b"], "b": ["a", "c"], "c": ["a"]})
        self.assertEqual(plan.cycles, (("a", "b", "c"),))

    def test_long_cycle_does_not_hit_recursion_limit(self) -> None:
        size = 5000
        imports = {f"m{i:05d}": [f"m{(i + 1) % size:05d}"] for i in range(size)}
        plan = plan_migration(imports)
        self.assertEqual(len(plan.cycles), 1)
        self.assertEqual(len(plan.cycles[0]), size)
        self.assertEqual(plan.order, ())

    def test_long_chain_is_fully_ordered(self) -> None:
        size = 5000
        imports = {f"m{i:05d}": [f"m{i + 1:05d}"] for i in range(size - 1)}
        plan = plan_migration(imports)
        self.assertEqual(plan.order, tuple(f"m{i:05d}" for i in reversed(range(size))))
        self.assertEqual(len(plan.waves), size)


class TestValidation(unittest.TestCase):
    def test_non_string_module_name(self) -> None:
        with self.assertRaises(TypeError):
            plan_migration({1: []})
        with self.assertRaises(TypeError):
            plan_migration({"a": [None]})

    def test_empty_module_name(self) -> None:
        with self.assertRaises(ValueError):
            plan_migration({"": []})
        with self.assertRaises(ValueError):
            plan_migration({"a": [""]})

    def test_bare_string_dependencies_are_rejected(self) -> None:
        with self.assertRaises(TypeError):
            plan_migration({"a": "bc"})


class TestPlanForTree(unittest.TestCase):
    def setUp(self) -> None:
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name).resolve()

    def write(self, rel: str, text: str = "") -> None:
        path = self.root / rel
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(textwrap.dedent(text), encoding="utf-8")

    def test_plans_from_source_imports(self) -> None:
        self.write("src/pkg/__init__.py")
        self.write("src/pkg/core.py", "import os\nfrom . import util\n")
        self.write("src/pkg/util.py")
        self.write("src/pkg/cli.py", "from pkg.core import run\n")
        plan = plan_migration_for_tree(self.root)
        self.assertTrue(plan.is_acyclic)
        self.assertEqual(plan.waves, (("pkg", "pkg.util"), ("pkg.core",), ("pkg.cli",)))

    def test_detects_circular_imports_in_source(self) -> None:
        self.write("lib/pkg/__init__.py")
        self.write("lib/pkg/a.py", "from pkg import b\n")
        self.write("lib/pkg/b.py", "def f():\n    from pkg import a\n")
        plan = plan_migration_for_tree(self.root, package_dir="lib")
        self.assertEqual(plan.cycles, (("pkg.a", "pkg.b"),))
        self.assertEqual(plan.blocked, ("pkg.a", "pkg.b"))
        self.assertEqual(plan.order, ("pkg",))

    def test_missing_package_dir_raises(self) -> None:
        with self.assertRaises(NotADirectoryError):
            plan_migration_for_tree(self.root)


if __name__ == "__main__":
    unittest.main()
