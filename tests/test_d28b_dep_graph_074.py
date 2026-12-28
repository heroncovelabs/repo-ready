import itertools
import unittest

from repo_ready.d28b_dep_graph_074 import (
    BuildPlan,
    DependencyCycleError,
    find_cycle,
    plan_build,
    topological_sort,
)


class TestPlanBuild(unittest.TestCase):
    def test_chain_gives_one_package_per_layer(self) -> None:
        plan = plan_build({"app": ["lib"], "lib": ["core"], "core": []})
        self.assertEqual(plan.layers, (("core",), ("lib",), ("app",)))

    def test_independent_packages_share_layer_sorted(self) -> None:
        plan = plan_build({"zeta": [], "alpha": [], "mid": ["alpha"]})
        self.assertEqual(plan.layers, (("alpha", "zeta"), ("mid",)))

    def test_diamond(self) -> None:
        plan = plan_build({"top": ["left", "right"], "left": ["base"], "right": ["base"]})
        self.assertEqual(plan.layers, (("base",), ("left", "right"), ("top",)))

    def test_implicit_dependency_nodes_are_included(self) -> None:
        plan = plan_build({"app": ["ghost"]})
        self.assertEqual(plan.layers, (("ghost",), ("app",)))

    def test_duplicate_dependencies_collapse(self) -> None:
        plan = plan_build({"app": ["lib", "lib", "lib"], "lib": []})
        self.assertEqual(plan.layers, (("lib",), ("app",)))

    def test_empty_graph(self) -> None:
        plan = plan_build({})
        self.assertEqual(plan, BuildPlan(layers=()))
        self.assertEqual(plan.order, ())

    def test_package_with_empty_dependency_iterable(self) -> None:
        self.assertEqual(plan_build({"solo": ()}).layers, (("solo",),))

    def test_order_is_independent_of_input_order(self) -> None:
        items = [("a", ["c"]), ("b", ["c"]), ("c", []), ("d", ["a", "b"])]
        expected = plan_build(dict(items))
        for permutation in itertools.permutations(items):
            self.assertEqual(plan_build(dict(permutation)), expected)

    def test_accepts_any_iterable_of_dependencies(self) -> None:
        plan = plan_build({"app": iter(["lib"]), "lib": frozenset()})
        self.assertEqual(plan.layers, (("lib",), ("app",)))

    def test_plan_is_frozen(self) -> None:
        plan = plan_build({"a": []})
        with self.assertRaises(AttributeError):
            plan.layers = ()  # type: ignore[misc]


class TestTopologicalSort(unittest.TestCase):
    def test_dependencies_come_first(self) -> None:
        order = topological_sort({"app": ["lib", "util"], "lib": ["util"], "util": []})
        self.assertEqual(order, ("util", "lib", "app"))

    def test_empty_graph(self) -> None:
        self.assertEqual(topological_sort({}), ())

    def test_deterministic_across_calls(self) -> None:
        graph = {"x": ["b", "a"], "y": ["a"], "a": [], "b": []}
        self.assertEqual(topological_sort(graph), topological_sort(dict(reversed(graph.items()))))


class TestCycles(unittest.TestCase):
    def test_two_node_cycle(self) -> None:
        with self.assertRaises(DependencyCycleError) as ctx:
            plan_build({"a": ["b"], "b": ["a"]})
        self.assertEqual(ctx.exception.cycle, ("a", "b", "a"))
        self.assertEqual(str(ctx.exception), "dependency cycle: a -> b -> a")

    def test_self_dependency_is_cycle(self) -> None:
        with self.assertRaises(DependencyCycleError) as ctx:
            topological_sort({"a": ["a"]})
        self.assertEqual(ctx.exception.cycle, ("a", "a"))

    def test_cycle_is_error_subclass_of_value_error(self) -> None:
        with self.assertRaises(ValueError):
            plan_build({"a": ["b"], "b": ["a"]})

    def test_cycle_reachable_from_acyclic_prefix(self) -> None:
        graph = {"top": ["c"], "c": ["d"], "d": ["e"], "e": ["c"], "base": []}
        with self.assertRaises(DependencyCycleError) as ctx:
            plan_build(graph)
        self.assertEqual(ctx.exception.cycle, ("c", "d", "e", "c"))

    def test_cycle_path_is_closed_and_follows_edges(self) -> None:
        graph = {"a": ["b"], "b": ["c"], "c": ["a", "z"], "z": []}
        cycle = find_cycle(graph)
        assert cycle is not None
        self.assertEqual(cycle[0], cycle[-1])
        for left, right in zip(cycle, cycle[1:]):
            self.assertIn(right, graph[left])

    def test_find_cycle_none_when_acyclic(self) -> None:
        self.assertIsNone(find_cycle({"a": ["b"], "b": []}))
        self.assertIsNone(find_cycle({}))

    def test_find_cycle_returns_cycle(self) -> None:
        self.assertEqual(find_cycle({"a": ["b"], "b": ["a"]}), ("a", "b", "a"))


class TestValidation(unittest.TestCase):
    def test_graph_must_be_mapping(self) -> None:
        for bad in (None, [("a", [])], "a", 3):
            with self.subTest(bad=bad):
                with self.assertRaises(TypeError):
                    plan_build(bad)  # type: ignore[arg-type]
                with self.assertRaises(TypeError):
                    find_cycle(bad)  # type: ignore[arg-type]

    def test_package_name_must_be_str(self) -> None:
        with self.assertRaises(TypeError):
            plan_build({1: []})  # type: ignore[dict-item]

    def test_dependencies_must_not_be_none(self) -> None:
        with self.assertRaises(TypeError):
            plan_build({"a": None})  # type: ignore[dict-item]

    def test_dependencies_must_not_be_bare_string(self) -> None:
        with self.assertRaises(TypeError):
            plan_build({"a": "b"})  # type: ignore[dict-item]

    def test_dependencies_must_not_be_bytes(self) -> None:
        with self.assertRaises(TypeError):
            plan_build({"a": b"b"})  # type: ignore[dict-item]

    def test_dependency_items_must_be_str(self) -> None:
        with self.assertRaises(TypeError):
            plan_build({"a": [None]})  # type: ignore[list-item]
        with self.assertRaises(TypeError):
            plan_build({"a": [0]})  # type: ignore[list-item]

    def test_blank_names_rejected(self) -> None:
        for bad in ("", "   ", "\t"):
            with self.subTest(bad=bad):
                with self.assertRaises(ValueError):
                    plan_build({bad: []})
                with self.assertRaises(ValueError):
                    plan_build({"a": [bad]})

    def test_padded_names_rejected(self) -> None:
        with self.assertRaises(ValueError):
            plan_build({" a": []})
        with self.assertRaises(ValueError):
            plan_build({"a": ["b "]})

    def test_non_iterable_dependencies_rejected(self) -> None:
        with self.assertRaises(TypeError):
            plan_build({"a": 5})  # type: ignore[dict-item]


if __name__ == "__main__":
    unittest.main()
