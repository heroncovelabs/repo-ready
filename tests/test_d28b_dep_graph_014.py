import dataclasses
import unittest
from types import MappingProxyType

from repo_ready.d28b_dep_graph_014 import (
    BuildPlan,
    DependencyCycleError,
    DependencyGraphError,
    build_layers,
    find_cycle,
    normalize_dependencies,
    plan_build,
    topological_order,
)

DIAMOND = {"app": ["web", "cli"], "web": ["core"], "cli": ["core"], "core": []}


class TestNormalize(unittest.TestCase):
    def test_empty_map(self) -> None:
        self.assertEqual(normalize_dependencies({}), {})

    def test_sorts_dedupes_and_adds_implicit_packages(self) -> None:
        result = normalize_dependencies({"b": ["z", "a", "z"], "a": ()})
        self.assertEqual(result, {"a": (), "b": ("a", "z"), "z": ()})
        self.assertEqual(list(result), ["a", "b", "z"])

    def test_accepts_any_mapping_and_iterable(self) -> None:
        deps = MappingProxyType({"a": iter(["b"]), "b": frozenset()})
        self.assertEqual(normalize_dependencies(deps), {"a": ("b",), "b": ()})

    def test_rejects_non_mapping(self) -> None:
        for bad in (None, [("a", [])], "a"):
            with self.subTest(bad=bad), self.assertRaises(DependencyGraphError):
                normalize_dependencies(bad)  # type: ignore[arg-type]

    def test_rejects_string_or_non_iterable_values(self) -> None:
        for bad in ("bc", b"bc", None, 3):
            with self.subTest(bad=bad), self.assertRaises(DependencyGraphError) as ctx:
                normalize_dependencies({"a": bad})  # type: ignore[dict-item]
            self.assertEqual(str(ctx.exception), "dependencies of 'a' must be an iterable of names")

    def test_rejects_invalid_names(self) -> None:
        for bad in ("", " a", "a\n", "\t"):
            with self.subTest(bad=bad):
                with self.assertRaises(DependencyGraphError):
                    normalize_dependencies({bad: []})
                with self.assertRaises(DependencyGraphError):
                    normalize_dependencies({"a": [bad]})

    def test_rejects_non_string_names(self) -> None:
        with self.assertRaises(DependencyGraphError) as ctx:
            normalize_dependencies({1: []})  # type: ignore[dict-item]
        self.assertEqual(str(ctx.exception), "package name must be a string, got int")
        with self.assertRaises(DependencyGraphError) as ctx:
            normalize_dependencies({"a": [None]})  # type: ignore[list-item]
        self.assertEqual(str(ctx.exception), "dependency of 'a' must be a string, got NoneType")

    def test_errors_are_value_errors(self) -> None:
        self.assertTrue(issubclass(DependencyGraphError, ValueError))
        self.assertTrue(issubclass(DependencyCycleError, DependencyGraphError))


class TestLayers(unittest.TestCase):
    def test_empty_map_has_no_layers(self) -> None:
        self.assertEqual(build_layers({}), ())
        self.assertEqual(topological_order({}), ())
        self.assertEqual(plan_build({}), BuildPlan((), ()))

    def test_single_package(self) -> None:
        self.assertEqual(build_layers({"solo": []}), (("solo",),))

    def test_diamond(self) -> None:
        self.assertEqual(build_layers(DIAMOND), (("core",), ("cli", "web"), ("app",)))
        self.assertEqual(topological_order(DIAMOND), ("core", "cli", "web", "app"))

    def test_independent_packages_share_a_layer(self) -> None:
        self.assertEqual(build_layers({"c": [], "a": [], "b": []}), (("a", "b", "c"),))

    def test_implicit_dependencies_are_built_first(self) -> None:
        self.assertEqual(build_layers({"app": ["requests", "attrs"]}), (("attrs", "requests"), ("app",)))

    def test_layer_waits_for_deepest_dependency(self) -> None:
        deps = {"top": ["a", "c"], "a": [], "b": ["a"], "c": ["b"]}
        self.assertEqual(build_layers(deps), (("a",), ("b",), ("c",), ("top",)))

    def test_long_chain_does_not_recurse(self) -> None:
        deps = {f"p{i:05d}": [f"p{i + 1:05d}"] for i in range(5000)}
        order = topological_order(deps)
        self.assertEqual(len(order), 5001)
        self.assertEqual(order[0], "p05000")
        self.assertEqual(order[-1], "p00000")

    def test_order_respects_every_dependency(self) -> None:
        deps = {"e": ["d", "a"], "d": ["b", "c"], "c": ["a"], "b": ["a"], "f": []}
        position = {name: i for i, name in enumerate(topological_order(deps))}
        for package, requires in deps.items():
            for name in requires:
                self.assertLess(position[name], position[package])

    def test_deterministic_across_insertion_order(self) -> None:
        reordered = {key: list(reversed(DIAMOND[key])) for key in reversed(list(DIAMOND))}
        self.assertEqual(plan_build(reordered), plan_build(DIAMOND))

    def test_plan_build(self) -> None:
        plan = plan_build(DIAMOND)
        self.assertEqual(plan.order, ("core", "cli", "web", "app"))
        self.assertEqual(plan.layers, (("core",), ("cli", "web"), ("app",)))
        with self.assertRaises(dataclasses.FrozenInstanceError):
            plan.order = ()  # type: ignore[misc]

    def test_input_is_not_mutated(self) -> None:
        deps = {"a": ["b", "b"]}
        build_layers(deps)
        self.assertEqual(deps, {"a": ["b", "b"]})

    def test_invalid_input_raises(self) -> None:
        for function in (build_layers, topological_order, plan_build, find_cycle):
            with self.subTest(function=function.__name__), self.assertRaises(DependencyGraphError):
                function({"a": "b"})  # type: ignore[dict-item]


class TestCycles(unittest.TestCase):
    def test_acyclic_maps(self) -> None:
        self.assertIsNone(find_cycle({}))
        self.assertIsNone(find_cycle(DIAMOND))

    def test_self_dependency(self) -> None:
        self.assertEqual(find_cycle({"a": ["a"]}), ("a", "a"))

    def test_cycle_starts_at_smallest_member(self) -> None:
        deps = {"x": ["c"], "c": ["b"], "b": ["d"], "d": ["c"]}
        self.assertEqual(find_cycle(deps), ("b", "d", "c", "b"))

    def test_first_cycle_in_sorted_order_is_reported(self) -> None:
        deps = {"m": ["n"], "n": ["m"], "a": ["b"], "b": ["a"]}
        self.assertEqual(find_cycle(deps), ("a", "b", "a"))

    def test_shared_dependency_is_not_a_cycle(self) -> None:
        self.assertIsNone(find_cycle({"a": ["b", "c"], "b": ["c"], "c": []}))

    def test_layers_raise_cycle_error(self) -> None:
        deps = {"ok": [], "a": ["b", "ok"], "b": ["c"], "c": ["a"]}
        for function in (build_layers, topological_order, plan_build):
            with self.subTest(function=function.__name__):
                with self.assertRaises(DependencyCycleError) as ctx:
                    function(deps)
                self.assertEqual(ctx.exception.cycle, ("a", "b", "c", "a"))
                self.assertEqual(str(ctx.exception), "dependency cycle: a -> b -> c -> a")

    def test_dependent_of_cycle_reports_cycle(self) -> None:
        with self.assertRaises(DependencyCycleError) as ctx:
            build_layers({"app": ["lib"], "lib": ["lib"]})
        self.assertEqual(ctx.exception.cycle, ("lib", "lib"))


if __name__ == "__main__":
    unittest.main()
