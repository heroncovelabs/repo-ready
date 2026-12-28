import unittest
from collections import OrderedDict

from repo_ready.d28b_dep_graph_164 import (
    BuildPlan,
    DependencyCycleError,
    find_cycles,
    normalize_dependencies,
    plan_build,
    topological_order,
)

DIAMOND = {"app": ["lib", "utils"], "lib": ["core"], "utils": ["core"], "core": []}


class TestNormalizeDependencies(unittest.TestCase):
    def test_adds_implicit_leaves_and_deduplicates(self) -> None:
        self.assertEqual(
            normalize_dependencies({"app": ["lib", "lib"], "cli": ("lib", "fmt")}),
            {
                "app": frozenset({"lib"}),
                "cli": frozenset({"lib", "fmt"}),
                "lib": frozenset(),
                "fmt": frozenset(),
            },
        )

    def test_accepts_any_non_string_iterable(self) -> None:
        graph = normalize_dependencies({"a": {"b"}, "b": frozenset(), "c": iter(["a"])})
        self.assertEqual(graph["c"], frozenset({"a"}))

    def test_empty_map(self) -> None:
        self.assertEqual(normalize_dependencies({}), {})

    def test_rejects_malformed_containers(self) -> None:
        for value in (None, [("a", ["b"])], "a", 3):
            with self.subTest(value=value), self.assertRaises(TypeError):
                normalize_dependencies(value)
        for requirements in ("lib", b"lib", None, 3):
            with self.subTest(requirements=requirements), self.assertRaises(TypeError):
                normalize_dependencies({"app": requirements})

    def test_rejects_non_string_names(self) -> None:
        for dependencies in ({1: []}, {None: []}, {"app": [1]}, {"app": [b"lib"]}, {("a",): []}):
            with self.subTest(dependencies=dependencies), self.assertRaises(TypeError):
                normalize_dependencies(dependencies)

    def test_rejects_blank_or_padded_names(self) -> None:
        for dependencies in ({"": []}, {"   ": []}, {"app": [""]}, {" app": []}, {"app": ["lib\n"]}):
            with self.subTest(dependencies=dependencies), self.assertRaises(ValueError):
                normalize_dependencies(dependencies)


class TestPlanBuild(unittest.TestCase):
    def test_diamond_layers(self) -> None:
        plan = plan_build(DIAMOND)
        self.assertEqual(plan.layers, (("core",), ("lib", "utils"), ("app",)))
        self.assertEqual(plan.order, ("core", "lib", "utils", "app"))

    def test_empty_map_gives_empty_plan(self) -> None:
        plan = plan_build({})
        self.assertEqual(plan, BuildPlan(layers=()))
        self.assertEqual(plan.order, ())

    def test_single_package(self) -> None:
        self.assertEqual(plan_build({"solo": []}).layers, (("solo",),))

    def test_implicit_dependencies_are_built_first(self) -> None:
        self.assertEqual(plan_build({"app": ["requests"]}).layers, (("requests",), ("app",)))

    def test_independent_packages_share_a_layer_sorted(self) -> None:
        self.assertEqual(plan_build({"z": [], "a": [], "m": []}).layers, (("a", "m", "z"),))

    def test_layer_is_longest_dependency_chain(self) -> None:
        plan = plan_build({"top": ["a", "c"], "a": ["b"], "b": ["c"], "c": []})
        self.assertEqual(plan.layers, (("c",), ("b",), ("a",), ("top",)))

    def test_every_package_follows_its_dependencies(self) -> None:
        dependencies = {f"p{i:02d}": [f"p{j:02d}" for j in range(i) if (i + j) % 3 == 0] for i in range(30)}
        plan = plan_build(dependencies)
        position = {name: index for index, name in enumerate(plan.order)}
        self.assertEqual(sorted(position), sorted(dependencies))
        for package, names in dependencies.items():
            for name in names:
                self.assertLess(position[name], position[package])
                self.assertLess(plan.layer_of(name), plan.layer_of(package))

    def test_deterministic_regardless_of_input_order(self) -> None:
        reordered = OrderedDict(reversed(list(DIAMOND.items())))
        reordered["app"] = ["utils", "lib", "utils"]
        self.assertEqual(plan_build(reordered), plan_build(DIAMOND))

    def test_long_chain_does_not_hit_recursion_limit(self) -> None:
        dependencies = {f"n{i}": [f"n{i + 1}"] for i in range(5000)}
        order = topological_order(dependencies)
        self.assertEqual(len(order), 5001)
        self.assertEqual((order[0], order[-1]), ("n5000", "n0"))

    def test_layer_of(self) -> None:
        plan = plan_build(DIAMOND)
        self.assertEqual([plan.layer_of(name) for name in ("core", "lib", "app")], [0, 1, 2])
        with self.assertRaises(KeyError):
            plan.layer_of("missing")

    def test_plan_is_immutable(self) -> None:
        plan = plan_build(DIAMOND)
        with self.assertRaises(AttributeError):
            plan.layers = ()  # type: ignore[misc]

    def test_cycle_raises_with_cycle_members(self) -> None:
        with self.assertRaises(DependencyCycleError) as caught:
            plan_build({"app": ["lib"], "lib": ["core"], "core": ["lib"], "x": ["x"]})
        self.assertEqual(caught.exception.cycles, (("core", "lib"), ("x",)))
        self.assertEqual(str(caught.exception), "dependency cycle detected: core, lib; x")
        self.assertIsInstance(caught.exception, ValueError)

    def test_validation_errors_propagate(self) -> None:
        with self.assertRaises(TypeError):
            plan_build({"app": "lib"})
        with self.assertRaises(ValueError):
            topological_order({"app": [" "]})


class TestTopologicalOrder(unittest.TestCase):
    def test_matches_plan_order(self) -> None:
        self.assertEqual(topological_order(DIAMOND), plan_build(DIAMOND).order)

    def test_empty(self) -> None:
        self.assertEqual(topological_order({}), ())

    def test_cycle_raises(self) -> None:
        with self.assertRaises(DependencyCycleError):
            topological_order({"a": ["b"], "b": ["a"]})


class TestFindCycles(unittest.TestCase):
    def test_acyclic_and_empty(self) -> None:
        self.assertEqual(find_cycles(DIAMOND), ())
        self.assertEqual(find_cycles({}), ())

    def test_self_dependency(self) -> None:
        self.assertEqual(find_cycles({"a": ["a"]}), (("a",),))

    def test_multiple_cycles_sorted(self) -> None:
        dependencies = {
            "z1": ["z2"],
            "z2": ["z1"],
            "c": ["a"],
            "a": ["b"],
            "b": ["c", "leaf"],
            "user": ["a"],
        }
        self.assertEqual(find_cycles(dependencies), (("a", "b", "c"), ("z1", "z2")))

    def test_nested_cycles_merge_into_one_component(self) -> None:
        self.assertEqual(find_cycles({"a": ["b"], "b": ["a", "c"], "c": ["a"]}), (("a", "b", "c"),))

    def test_rejects_invalid_input(self) -> None:
        with self.assertRaises(TypeError):
            find_cycles(["a"])


if __name__ == "__main__":
    unittest.main()
