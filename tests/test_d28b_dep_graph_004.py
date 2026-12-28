import unittest
from types import MappingProxyType

from repo_ready.d28b_dep_graph_004 import (
    BuildPlan,
    DependencyCycleError,
    build_layers,
    find_cycle,
    normalize_dependencies,
    plan_build,
    topological_sort,
)

DIAMOND = {"app": ["web", "db"], "web": ["core"], "db": ["core"], "core": []}


class TestNormalizeDependencies(unittest.TestCase):
    def test_adds_leaves_sorts_and_deduplicates(self) -> None:
        self.assertEqual(
            normalize_dependencies({"b": ("z", "a", "a"), "a": set()}),
            {"a": (), "b": ("a", "z"), "z": ()},
        )

    def test_empty_map(self) -> None:
        self.assertEqual(normalize_dependencies({}), {})

    def test_accepts_any_mapping_and_iterable(self) -> None:
        graph = MappingProxyType({"x": (name for name in ["y"])})
        self.assertEqual(normalize_dependencies(graph), {"x": ("y",), "y": ()})

    def test_rejects_wrong_types(self) -> None:
        cases = [
            [("a", ["b"])],
            None,
            {"a": "b"},
            {"a": b"b"},
            {"a": 3},
            {"a": None},
            {1: []},
            {"a": [None]},
            {"a": [["b"]]},
        ]
        for dependencies in cases:
            with self.subTest(dependencies=dependencies), self.assertRaises(TypeError):
                normalize_dependencies(dependencies)

    def test_rejects_bad_names(self) -> None:
        cases = [{"": []}, {"  ": []}, {"a": [""]}, {" a": []}, {"a": ["b\n"]}]
        for dependencies in cases:
            with self.subTest(dependencies=dependencies), self.assertRaises(ValueError):
                normalize_dependencies(dependencies)


class TestBuildLayers(unittest.TestCase):
    def test_diamond(self) -> None:
        self.assertEqual(build_layers(DIAMOND), (("core",), ("db", "web"), ("app",)))

    def test_empty_map(self) -> None:
        self.assertEqual(build_layers({}), ())

    def test_single_package_without_dependencies(self) -> None:
        self.assertEqual(build_layers({"solo": []}), (("solo",),))

    def test_dependency_only_names_are_leaves(self) -> None:
        self.assertEqual(build_layers({"a": ["b", "c"]}), (("b", "c"), ("a",)))

    def test_layer_is_longest_dependency_chain(self) -> None:
        graph = {"top": ["mid", "base"], "mid": ["base"]}
        self.assertEqual(build_layers(graph), (("base",), ("mid",), ("top",)))

    def test_disconnected_components_share_layers(self) -> None:
        graph = {"b2": ["b1"], "a2": ["a1"], "c": []}
        self.assertEqual(build_layers(graph), (("a1", "b1", "c"), ("a2", "b2")))

    def test_independent_of_input_order(self) -> None:
        reordered = {"core": [], "db": ["core"], "web": ["core"], "app": ["db", "web"]}
        self.assertEqual(build_layers(reordered), build_layers(DIAMOND))

    def test_long_chain(self) -> None:
        graph = {f"p{i:03d}": [f"p{i + 1:03d}"] for i in range(200)}
        layers = build_layers(graph)
        self.assertEqual(len(layers), 201)
        self.assertEqual(layers[0], ("p200",))
        self.assertEqual(layers[-1], ("p000",))

    def test_cycle_raises(self) -> None:
        with self.assertRaises(DependencyCycleError) as caught:
            build_layers({"a": ["b"], "b": ["c"], "c": ["a"], "d": []})
        self.assertEqual(caught.exception.cycle, ("a", "b", "c"))
        self.assertEqual(str(caught.exception), "dependency cycle: a -> b -> c -> a")
        self.assertIsInstance(caught.exception, ValueError)

    def test_self_dependency_raises(self) -> None:
        with self.assertRaises(DependencyCycleError) as caught:
            build_layers({"a": ["a"]})
        self.assertEqual(caught.exception.cycle, ("a",))

    def test_validation_errors_propagate(self) -> None:
        with self.assertRaises(TypeError):
            build_layers({"a": "b"})


class TestFindCycle(unittest.TestCase):
    def test_acyclic_and_empty(self) -> None:
        self.assertIsNone(find_cycle(DIAMOND))
        self.assertIsNone(find_cycle({}))

    def test_cycle_rotated_to_smallest_name(self) -> None:
        self.assertEqual(find_cycle({"z": ["m"], "m": ["b"], "b": ["z"]}), ("b", "z", "m"))

    def test_cycle_behind_acyclic_prefix(self) -> None:
        graph = {"app": ["lib"], "lib": ["x"], "x": ["y"], "y": ["x"]}
        self.assertEqual(find_cycle(graph), ("x", "y"))

    def test_deterministic_among_several_cycles(self) -> None:
        graph = {"d": ["c"], "c": ["d"], "b": ["a"], "a": ["b"]}
        self.assertEqual(find_cycle(graph), ("a", "b"))
        self.assertEqual(find_cycle(dict(reversed(list(graph.items())))), ("a", "b"))

    def test_shared_dependency_is_not_a_cycle(self) -> None:
        self.assertIsNone(find_cycle({"a": ["b", "c"], "b": ["c"]}))


class TestPlanBuild(unittest.TestCase):
    def test_plan_order_and_layers(self) -> None:
        plan = plan_build(DIAMOND)
        self.assertEqual(plan, BuildPlan(layers=(("core",), ("db", "web"), ("app",))))
        self.assertEqual(plan.order, ("core", "db", "web", "app"))
        self.assertEqual(plan.layer_of("web"), 1)
        with self.assertRaises(KeyError):
            plan.layer_of("missing")

    def test_plan_is_frozen(self) -> None:
        with self.assertRaises(AttributeError):
            plan_build({}).layers = ()

    def test_topological_sort(self) -> None:
        order = topological_sort(DIAMOND)
        self.assertEqual(order, ("core", "db", "web", "app"))
        for package, requires in DIAMOND.items():
            for dependency in requires:
                self.assertLess(order.index(dependency), order.index(package))
        self.assertEqual(topological_sort({}), ())

    def test_topological_sort_rejects_cycles(self) -> None:
        with self.assertRaises(DependencyCycleError):
            topological_sort({"a": ["b"], "b": ["a"]})


if __name__ == "__main__":
    unittest.main()
