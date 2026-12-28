import dataclasses
import unittest
from types import MappingProxyType

from repo_ready.d28b_dep_graph_064 import (
    BuildPlan,
    DependencyCycleError,
    build_layers,
    find_cycle,
    normalize_dependencies,
    plan_build,
    topological_order,
)

DIAMOND = {
    "app": ["web", "cli"],
    "web": ["core"],
    "cli": ["core"],
    "core": [],
}


class TestNormalizeDependencies(unittest.TestCase):
    def test_empty_map(self) -> None:
        self.assertEqual(normalize_dependencies({}), {})

    def test_adds_undeclared_dependencies_as_leaves(self) -> None:
        graph = normalize_dependencies({"app": ["lib"]})
        self.assertEqual(graph, {"app": frozenset({"lib"}), "lib": frozenset()})

    def test_collapses_duplicates_and_accepts_collection_types(self) -> None:
        graph = normalize_dependencies(
            {"a": ("b", "b"), "b": {"c"}, "c": frozenset(), "d": ["c", "c"]}
        )
        self.assertEqual(graph["a"], frozenset({"b"}))
        self.assertEqual(graph["d"], frozenset({"c"}))

    def test_accepts_any_mapping(self) -> None:
        graph = normalize_dependencies(MappingProxyType({"a": ["b"]}))
        self.assertEqual(set(graph), {"a", "b"})

    def test_rejects_non_mapping(self) -> None:
        for bad in (None, [("a", ["b"])], "a", 3):
            with self.subTest(bad=bad), self.assertRaises(TypeError):
                normalize_dependencies(bad)  # type: ignore[arg-type]

    def test_rejects_non_string_names(self) -> None:
        for bad in ({1: []}, {None: []}, {"a": [1]}, {"a": [None]}, {b"a": []}):
            with self.subTest(bad=bad), self.assertRaises(TypeError):
                normalize_dependencies(bad)  # type: ignore[arg-type]

    def test_rejects_blank_names(self) -> None:
        for bad in ({"": []}, {"   ": []}, {"a": [""]}, {"a": ["\t\n"]}):
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                normalize_dependencies(bad)

    def test_rejects_unsupported_dependency_collections(self) -> None:
        for bad in ("core", b"core", None, 5, {"core": True}, iter(["core"])):
            with self.subTest(bad=bad), self.assertRaises(TypeError):
                normalize_dependencies({"app": bad})  # type: ignore[dict-item]


class TestFindCycle(unittest.TestCase):
    def test_no_cycle(self) -> None:
        self.assertIsNone(find_cycle({}))
        self.assertIsNone(find_cycle(DIAMOND))

    def test_self_dependency(self) -> None:
        self.assertEqual(find_cycle({"a": ["a"]}), ("a", "a"))

    def test_two_node_cycle(self) -> None:
        self.assertEqual(find_cycle({"b": ["a"], "a": ["b"]}), ("a", "b", "a"))

    def test_cycle_reached_through_acyclic_prefix(self) -> None:
        graph = {"a": ["b"], "b": ["c"], "c": ["d"], "d": ["b"]}
        self.assertEqual(find_cycle(graph), ("b", "c", "d", "b"))

    def test_cycle_is_independent_of_input_order(self) -> None:
        forward = {"x": ["y", "z"], "y": ["x"], "z": ["x"]}
        backward = {"z": ["x"], "y": ["x"], "x": ["z", "y"]}
        self.assertEqual(find_cycle(forward), ("x", "y", "x"))
        self.assertEqual(find_cycle(backward), ("x", "y", "x"))

    def test_validates_input(self) -> None:
        with self.assertRaises(TypeError):
            find_cycle({"a": "b"})  # type: ignore[dict-item]


class TestBuildLayers(unittest.TestCase):
    def test_empty_map(self) -> None:
        self.assertEqual(build_layers({}), ())

    def test_single_package(self) -> None:
        self.assertEqual(build_layers({"solo": []}), (("solo",),))

    def test_independent_packages_share_a_sorted_layer(self) -> None:
        self.assertEqual(build_layers({"c": [], "a": [], "b": []}), (("a", "b", "c"),))

    def test_diamond(self) -> None:
        self.assertEqual(build_layers(DIAMOND), (("core",), ("cli", "web"), ("app",)))

    def test_package_waits_for_its_deepest_dependency(self) -> None:
        graph = {"top": ["base", "mid"], "mid": ["base"]}
        self.assertEqual(build_layers(graph), (("base",), ("mid",), ("top",)))

    def test_long_chain_does_not_recurse(self) -> None:
        size = 5000
        graph = {f"p{i:05d}": [f"p{i + 1:05d}"] for i in range(size)}
        layers = build_layers(graph)
        self.assertEqual(len(layers), size + 1)
        self.assertEqual(layers[0], (f"p{size:05d}",))
        self.assertEqual(layers[-1], ("p00000",))

    def test_is_independent_of_input_order(self) -> None:
        reordered = {key: list(reversed(DIAMOND[key])) for key in reversed(list(DIAMOND))}
        self.assertEqual(build_layers(reordered), build_layers(DIAMOND))

    def test_raises_on_cycle(self) -> None:
        with self.assertRaises(DependencyCycleError) as caught:
            build_layers({"app": ["lib"], "lib": ["util"], "util": ["lib"]})
        self.assertEqual(caught.exception.cycle, ("lib", "util", "lib"))
        self.assertIn("lib -> util -> lib", str(caught.exception))
        self.assertIsInstance(caught.exception, ValueError)

    def test_does_not_mutate_input(self) -> None:
        graph = {"a": ["b"], "b": []}
        build_layers(graph)
        self.assertEqual(graph, {"a": ["b"], "b": []})


class TestTopologicalOrderAndPlan(unittest.TestCase):
    def test_empty_map(self) -> None:
        self.assertEqual(topological_order({}), ())
        self.assertEqual(plan_build({}), BuildPlan(order=(), layers=()))

    def test_order_respects_dependencies(self) -> None:
        graph = {"d": ["b", "c"], "c": ["a"], "b": ["a"], "e": []}
        order = topological_order(graph)
        self.assertEqual(order, ("a", "e", "b", "c", "d"))
        position = {name: index for index, name in enumerate(order)}
        for package, requires in graph.items():
            for dependency in requires:
                self.assertLess(position[dependency], position[package])

    def test_plan_build_matches_layers(self) -> None:
        plan = plan_build(DIAMOND)
        self.assertEqual(plan.layers, (("core",), ("cli", "web"), ("app",)))
        self.assertEqual(plan.order, ("core", "cli", "web", "app"))

    def test_build_plan_is_frozen(self) -> None:
        plan = plan_build(DIAMOND)
        with self.assertRaises(dataclasses.FrozenInstanceError):
            plan.order = ()  # type: ignore[misc]

    def test_raises_on_cycle(self) -> None:
        with self.assertRaises(DependencyCycleError):
            topological_order({"a": ["a"]})
        with self.assertRaises(DependencyCycleError):
            plan_build({"a": ["b"], "b": ["a"]})

    def test_raises_on_malformed_input(self) -> None:
        with self.assertRaises(TypeError):
            topological_order([("a", "b")])  # type: ignore[arg-type]
        with self.assertRaises(ValueError):
            plan_build({"a": [" "]})


if __name__ == "__main__":
    unittest.main()
