import itertools
import unittest

from repo_ready.d28b_dep_graph_124 import (
    BuildPlan,
    DependencyCycleError,
    DependencyGraphError,
    build_layers,
    find_cycles,
    normalize_dependencies,
    plan_build,
    topological_sort,
)

DIAMOND = {"app": ["web", "cli"], "web": ["core"], "cli": ["core"], "core": []}


class TestNormalizeDependencies(unittest.TestCase):
    def test_adds_undeclared_dependencies_as_leaves(self) -> None:
        self.assertEqual(
            normalize_dependencies({"app": ("lib", "lib")}),
            {"app": frozenset({"lib"}), "lib": frozenset()},
        )

    def test_empty_map(self) -> None:
        self.assertEqual(normalize_dependencies({}), {})

    def test_accepts_any_iterable(self) -> None:
        graph = normalize_dependencies({"a": iter(["b"]), "b": {"c"}, "c": frozenset()})
        self.assertEqual(graph, {"a": frozenset({"b"}), "b": frozenset({"c"}), "c": frozenset()})

    def test_rejects_malformed_inputs(self) -> None:
        bad = [
            None,
            [("a", "b")],
            "a",
            {1: []},
            {"": []},
            {" a": []},
            {"a\n": []},
            {"a": "b"},
            {"a": b"b"},
            {"a": None},
            {"a": 3},
            {"a": [None]},
            {"a": [""]},
            {"a": ["   "]},
            {"a": ["b "]},
        ]
        for dependencies in bad:
            with self.subTest(dependencies=dependencies), self.assertRaises(DependencyGraphError):
                normalize_dependencies(dependencies)


class TestBuildLayers(unittest.TestCase):
    def test_diamond(self) -> None:
        self.assertEqual(build_layers(DIAMOND), (("core",), ("cli", "web"), ("app",)))

    def test_empty_map(self) -> None:
        self.assertEqual(build_layers({}), ())

    def test_single_package(self) -> None:
        self.assertEqual(build_layers({"solo": []}), (("solo",),))

    def test_independent_packages_share_a_layer(self) -> None:
        self.assertEqual(build_layers({"b": [], "c": [], "a": []}), (("a", "b", "c"),))

    def test_layer_is_one_past_deepest_dependency(self) -> None:
        dependencies = {"top": ["mid", "base"], "mid": ["base"], "base": []}
        self.assertEqual(build_layers(dependencies), (("base",), ("mid",), ("top",)))

    def test_long_chain(self) -> None:
        dependencies = {f"p{i:03d}": [f"p{i - 1:03d}"] for i in range(1, 200)}
        layers = build_layers(dependencies)
        self.assertEqual(len(layers), 200)
        self.assertEqual(layers[0], ("p000",))
        self.assertEqual(layers[-1], ("p199",))

    def test_independent_of_input_order(self) -> None:
        expected = build_layers(DIAMOND)
        for keys in itertools.permutations(DIAMOND):
            shuffled = {key: list(reversed(DIAMOND[key])) for key in keys}
            with self.subTest(keys=keys):
                self.assertEqual(build_layers(shuffled), expected)

    def test_does_not_mutate_input(self) -> None:
        dependencies = {"a": ["b"], "b": []}
        build_layers(dependencies)
        self.assertEqual(dependencies, {"a": ["b"], "b": []})

    def test_cycle_raises_with_all_cycles(self) -> None:
        dependencies = {"a": ["b"], "b": ["a"], "c": ["c"], "d": ["a"], "e": []}
        with self.assertRaises(DependencyCycleError) as caught:
            build_layers(dependencies)
        self.assertEqual(caught.exception.cycles, (("a", "b"), ("c",)))
        self.assertEqual(str(caught.exception), "dependency cycles detected: a, b; c")
        self.assertIsInstance(caught.exception, DependencyGraphError)
        self.assertIsInstance(caught.exception, ValueError)


class TestTopologicalSort(unittest.TestCase):
    def test_dependencies_come_first(self) -> None:
        order = topological_sort(DIAMOND)
        self.assertEqual(order, ("core", "cli", "web", "app"))
        for package, requirements in DIAMOND.items():
            for requirement in requirements:
                self.assertLess(order.index(requirement), order.index(package))

    def test_empty_map(self) -> None:
        self.assertEqual(topological_sort({}), ())

    def test_cycle_raises(self) -> None:
        with self.assertRaises(DependencyCycleError):
            topological_sort({"a": ["b"], "b": ["c"], "c": ["a"]})


class TestPlanBuild(unittest.TestCase):
    def test_plan(self) -> None:
        plan = plan_build({"app": ["lib"]})
        self.assertEqual(plan, BuildPlan(layers=(("lib",), ("app",))))
        self.assertEqual(plan.order, ("lib", "app"))

    def test_empty_plan(self) -> None:
        plan = plan_build({})
        self.assertEqual((plan.layers, plan.order), ((), ()))

    def test_plan_is_frozen(self) -> None:
        plan = plan_build({"a": []})
        with self.assertRaises(AttributeError):
            plan.layers = ()  # type: ignore[misc]


class TestFindCycles(unittest.TestCase):
    def test_acyclic(self) -> None:
        self.assertEqual(find_cycles(DIAMOND), ())
        self.assertEqual(find_cycles({}), ())

    def test_self_loop(self) -> None:
        self.assertEqual(find_cycles({"a": ["a"]}), (("a",),))

    def test_multiple_cycles_sorted(self) -> None:
        dependencies = {"z": ["y"], "y": ["z"], "c": ["b"], "b": ["a"], "a": ["c"], "x": ["a"]}
        self.assertEqual(find_cycles(dependencies), (("a", "b", "c"), ("y", "z")))

    def test_nested_cycles_form_one_component(self) -> None:
        dependencies = {"a": ["b"], "b": ["a", "c"], "c": ["b"]}
        self.assertEqual(find_cycles(dependencies), (("a", "b", "c"),))

    def test_deep_cycle_does_not_recurse(self) -> None:
        size = 5000
        dependencies = {f"n{i}": [f"n{(i + 1) % size}"] for i in range(size)}
        (cycle,) = find_cycles(dependencies)
        self.assertEqual(len(cycle), size)

    def test_rejects_malformed_input(self) -> None:
        with self.assertRaises(DependencyGraphError):
            find_cycles({"a": [1]})


if __name__ == "__main__":
    unittest.main()
