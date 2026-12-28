import unittest

from repo_ready.d28b_dep_graph_144 import (
    BuildPlan,
    DependencyCycleError,
    DependencyGraphError,
    build_layers,
    find_cycle,
    normalize_dependencies,
    plan_build,
    topological_order,
)

DIAMOND = {"app": ["lib", "log"], "lib": ["core"], "log": ["core"], "core": []}


class TestNormalizeDependencies(unittest.TestCase):
    def test_adds_implicit_leaves_and_collapses_duplicates(self) -> None:
        self.assertEqual(
            normalize_dependencies({"app": ["lib", "lib", "util"]}),
            {"app": frozenset({"lib", "util"}), "lib": frozenset(), "util": frozenset()},
        )

    def test_accepts_any_iterable_including_generators(self) -> None:
        graph = normalize_dependencies({"a": (name for name in ["b"]), "b": {"c"}, "c": ()})
        self.assertEqual(graph, {"a": frozenset({"b"}), "b": frozenset({"c"}), "c": frozenset()})

    def test_empty_map(self) -> None:
        self.assertEqual(normalize_dependencies({}), {})

    def test_rejects_wrong_types(self) -> None:
        cases = [
            [("a", [])],
            None,
            {1: []},
            {"a": "b"},
            {"a": b"b"},
            {"a": None},
            {"a": 3},
            {"a": [None]},
            {"a": ["b", 2]},
        ]
        for dependencies in cases:
            with self.subTest(dependencies=dependencies), self.assertRaises(TypeError):
                normalize_dependencies(dependencies)

    def test_rejects_bad_names(self) -> None:
        cases = [{"": []}, {" a": []}, {"a\n": []}, {"a": [""]}, {"a": ["b "]}, {"a": ["  "]}]
        for dependencies in cases:
            with self.subTest(dependencies=dependencies), self.assertRaises(DependencyGraphError):
                normalize_dependencies(dependencies)


class TestBuildLayers(unittest.TestCase):
    def test_diamond(self) -> None:
        self.assertEqual(build_layers(DIAMOND), (("core",), ("lib", "log"), ("app",)))

    def test_empty_map_has_no_layers(self) -> None:
        self.assertEqual(build_layers({}), ())

    def test_single_package_without_dependencies(self) -> None:
        self.assertEqual(build_layers({"solo": []}), (("solo",),))

    def test_independent_packages_share_one_sorted_layer(self) -> None:
        self.assertEqual(build_layers({"zeta": [], "alpha": [], "Mid": []}), (("Mid", "alpha", "zeta"),))

    def test_package_waits_for_its_deepest_dependency(self) -> None:
        graph = {"top": ["a", "c"], "a": [], "c": ["b"], "b": ["a"]}
        self.assertEqual(build_layers(graph), (("a",), ("b",), ("c",), ("top",)))

    def test_implicit_leaves_are_built_first(self) -> None:
        self.assertEqual(build_layers({"app": ["requests", "attrs"]}), (("attrs", "requests"), ("app",)))

    def test_independent_of_input_order(self) -> None:
        reordered = {"core": [], "log": ["core"], "app": ["log", "lib", "log"], "lib": ["core"]}
        self.assertEqual(build_layers(reordered), build_layers(DIAMOND))

    def test_long_chain(self) -> None:
        graph = {f"p{i:03d}": [f"p{i + 1:03d}"] for i in range(200)}
        layers = build_layers(graph)
        self.assertEqual(len(layers), 201)
        self.assertEqual(layers[0], ("p200",))
        self.assertEqual(layers[-1], ("p000",))

    def test_cycle_raises(self) -> None:
        with self.assertRaises(DependencyCycleError) as caught:
            build_layers({"app": ["a"], "a": ["b"], "b": ["a"]})
        self.assertEqual(caught.exception.cycle, ("a", "b", "a"))
        self.assertIn("a -> b -> a", str(caught.exception))
        self.assertIsInstance(caught.exception, ValueError)

    def test_self_dependency_raises(self) -> None:
        with self.assertRaises(DependencyCycleError) as caught:
            build_layers({"a": ["a"]})
        self.assertEqual(caught.exception.cycle, ("a", "a"))

    def test_invalid_input_raises(self) -> None:
        with self.assertRaises(TypeError):
            build_layers({"a": "b"})


class TestFindCycle(unittest.TestCase):
    def test_acyclic_graphs(self) -> None:
        for dependencies in ({}, {"a": []}, DIAMOND):
            with self.subTest(dependencies=dependencies):
                self.assertIsNone(find_cycle(dependencies))

    def test_reports_deterministic_cycle(self) -> None:
        graph = {"c": ["a"], "b": ["c"], "a": ["b"], "x": ["a"]}
        self.assertEqual(find_cycle(graph), ("a", "b", "c", "a"))
        self.assertEqual(find_cycle(dict(reversed(list(graph.items())))), ("a", "b", "c", "a"))

    def test_cycle_behind_acyclic_prefix(self) -> None:
        self.assertEqual(find_cycle({"a": ["b"], "b": ["c"], "c": ["d"], "d": ["c"]}), ("c", "d", "c"))

    def test_self_loop(self) -> None:
        self.assertEqual(find_cycle({"a": [], "b": ["b"]}), ("b", "b"))

    def test_shared_dependency_is_not_a_cycle(self) -> None:
        self.assertIsNone(find_cycle({"a": ["c"], "b": ["c"], "c": []}))


class TestPlanAndOrder(unittest.TestCase):
    def test_plan_build(self) -> None:
        plan = plan_build(DIAMOND)
        self.assertIsInstance(plan, BuildPlan)
        self.assertEqual(plan.layers, (("core",), ("lib", "log"), ("app",)))
        self.assertEqual(plan.order, ("core", "lib", "log", "app"))
        self.assertEqual(plan.depth, 3)

    def test_empty_plan(self) -> None:
        plan = plan_build({})
        self.assertEqual((plan.layers, plan.order, plan.depth), ((), (), 0))

    def test_topological_order_puts_dependencies_first(self) -> None:
        graph = {"web": ["api", "ui"], "ui": ["design"], "api": ["db", "design"]}
        order = topological_order(graph)
        self.assertEqual(order, ("db", "design", "api", "ui", "web"))
        for package, requires in graph.items():
            for name in requires:
                self.assertLess(order.index(name), order.index(package))

    def test_topological_order_rejects_cycles(self) -> None:
        with self.assertRaises(DependencyCycleError):
            topological_order({"a": ["b"], "b": ["a"]})

    def test_plan_is_immutable(self) -> None:
        plan = plan_build({"a": []})
        with self.assertRaises(AttributeError):
            plan.layers = ()  # type: ignore[misc]


if __name__ == "__main__":
    unittest.main()
