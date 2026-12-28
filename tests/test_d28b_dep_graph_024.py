import dataclasses
import unittest

from repo_ready.d28b_dep_graph_024 import (
    BuildPlan,
    DependencyCycleError,
    build_layers,
    find_cycle,
    normalize_graph,
    plan_build,
    topological_order,
)

DIAMOND = {"app": ["web", "cli"], "web": ["core"], "cli": ["core"], "core": []}


class TestNormalizeGraph(unittest.TestCase):
    def test_sorts_dedupes_and_adds_undeclared_dependencies(self) -> None:
        self.assertEqual(
            normalize_graph({"b": ["z", "a", "z"], "a": ()}),
            {"a": (), "b": ("a", "z"), "z": ()},
        )

    def test_accepts_any_iterable_of_names(self) -> None:
        graph = normalize_graph({"a": {"b"}, "c": iter(["b"]), "d": frozenset()})
        self.assertEqual(graph, {"a": ("b",), "b": (), "c": ("b",), "d": ()})

    def test_empty_map(self) -> None:
        self.assertEqual(normalize_graph({}), {})

    def test_rejects_malformed_inputs(self) -> None:
        cases = [
            (None, TypeError),
            ([("a", [])], TypeError),
            ({"a": "b"}, TypeError),
            ({"a": b"b"}, TypeError),
            ({"a": None}, TypeError),
            ({"a": 3}, TypeError),
            ({1: []}, TypeError),
            ({"a": [None]}, TypeError),
            ({"": []}, ValueError),
            ({" a": []}, ValueError),
            ({"a": ["b "]}, ValueError),
            ({"a": [""]}, ValueError),
        ]
        for dependencies, error in cases:
            with self.subTest(dependencies=dependencies), self.assertRaises(error):
                normalize_graph(dependencies)


class TestBuildLayers(unittest.TestCase):
    def test_diamond(self) -> None:
        self.assertEqual(build_layers(DIAMOND), (("core",), ("cli", "web"), ("app",)))

    def test_empty_map_has_no_layers(self) -> None:
        self.assertEqual(build_layers({}), ())

    def test_single_package(self) -> None:
        self.assertEqual(build_layers({"solo": []}), (("solo",),))

    def test_independent_packages_share_a_layer(self) -> None:
        self.assertEqual(build_layers({"c": [], "a": [], "b": []}), (("a", "b", "c"),))

    def test_package_waits_for_its_deepest_dependency(self) -> None:
        graph = {"top": ["leaf", "mid"], "mid": ["leaf"]}
        self.assertEqual(build_layers(graph), (("leaf",), ("mid",), ("top",)))

    def test_undeclared_dependency_is_built_first(self) -> None:
        self.assertEqual(build_layers({"app": ["requests"]}), (("requests",), ("app",)))

    def test_independent_of_input_order(self) -> None:
        reordered = {"core": [], "cli": ["core"], "web": ["core"], "app": ["cli", "web"]}
        self.assertEqual(build_layers(reordered), build_layers(DIAMOND))

    def test_long_chain_does_not_recurse(self) -> None:
        size = 5000
        chain = {f"p{i:05d}": [f"p{i + 1:05d}"] for i in range(size)}
        layers = build_layers(chain)
        self.assertEqual(len(layers), size + 1)
        self.assertEqual(layers[0], (f"p{size:05d}",))
        self.assertEqual(layers[-1], ("p00000",))

    def test_cycle_raises(self) -> None:
        with self.assertRaises(DependencyCycleError) as caught:
            build_layers({"a": ["b"], "b": ["c"], "c": ["a"], "d": []})
        self.assertEqual(caught.exception.cycle, ("a", "b", "c"))
        self.assertEqual(str(caught.exception), "dependency cycle: a -> b -> c -> a")
        self.assertIsInstance(caught.exception, ValueError)

    def test_cycle_behind_acyclic_dependents_is_reported(self) -> None:
        with self.assertRaises(DependencyCycleError) as caught:
            build_layers({"app": ["x"], "x": ["y"], "y": ["x"], "lib": []})
        self.assertEqual(caught.exception.cycle, ("x", "y"))


class TestFindCycle(unittest.TestCase):
    def test_acyclic_graphs(self) -> None:
        for graph in ({}, {"a": []}, DIAMOND):
            with self.subTest(graph=graph):
                self.assertIsNone(find_cycle(graph))

    def test_self_dependency(self) -> None:
        self.assertEqual(find_cycle({"a": ["a"]}), ("a",))

    def test_cycle_starts_with_smallest_member(self) -> None:
        self.assertEqual(find_cycle({"z": ["m"], "m": ["b"], "b": ["z"]}), ("b", "z", "m"))

    def test_is_deterministic_across_input_order(self) -> None:
        first = {"a": ["b"], "b": ["a"], "c": ["d"], "d": ["c"]}
        second = {"d": ["c"], "c": ["d"], "b": ["a"], "a": ["b"]}
        self.assertEqual(find_cycle(first), ("a", "b"))
        self.assertEqual(find_cycle(second), ("a", "b"))

    def test_validates_input(self) -> None:
        with self.assertRaises(TypeError):
            find_cycle({"a": "b"})


class TestTopologicalOrderAndPlan(unittest.TestCase):
    def test_order_puts_dependencies_first(self) -> None:
        order = topological_order(DIAMOND)
        self.assertEqual(order, ("core", "cli", "web", "app"))
        for package, requires in DIAMOND.items():
            for name in requires:
                self.assertLess(order.index(name), order.index(package))

    def test_empty_order(self) -> None:
        self.assertEqual(topological_order({}), ())

    def test_plan_build(self) -> None:
        plan = plan_build(DIAMOND)
        self.assertEqual(plan, BuildPlan(layers=(("core",), ("cli", "web"), ("app",))))
        self.assertEqual(plan.order, topological_order(DIAMOND))

    def test_plan_is_frozen(self) -> None:
        with self.assertRaises(dataclasses.FrozenInstanceError):
            plan_build({}).layers = ()

    def test_cycles_raise(self) -> None:
        for function in (topological_order, plan_build):
            with self.subTest(function=function.__name__), self.assertRaises(DependencyCycleError):
                function({"a": ["b"], "b": ["a"]})


if __name__ == "__main__":
    unittest.main()
