import dataclasses
import unittest
from collections import OrderedDict

from repo_ready.d28b_dep_graph_114 import (
    BuildPlan,
    DependencyCycleError,
    find_cycle,
    plan_build,
    topological_order,
)


class TestPlanBuild(unittest.TestCase):
    def test_empty_mapping(self) -> None:
        plan = plan_build({})
        self.assertEqual(plan, BuildPlan(()))
        self.assertEqual(plan.order, ())

    def test_single_package_without_dependencies(self) -> None:
        self.assertEqual(plan_build({"solo": []}).layers, (("solo",),))

    def test_chain(self) -> None:
        plan = plan_build({"app": ["lib"], "lib": ["core"], "core": []})
        self.assertEqual(plan.layers, (("core",), ("lib",), ("app",)))
        self.assertEqual(plan.order, ("core", "lib", "app"))

    def test_diamond_layers_sorted_by_name(self) -> None:
        deps = {"app": ["web", "cli"], "web": ["core"], "cli": ["core"], "core": []}
        self.assertEqual(plan_build(deps).layers, (("core",), ("cli", "web"), ("app",)))

    def test_layer_follows_deepest_dependency(self) -> None:
        deps = {"app": ["core", "lib"], "lib": ["core"]}
        self.assertEqual(plan_build(deps).layers, (("core",), ("lib",), ("app",)))

    def test_undeclared_dependencies_are_leaves(self) -> None:
        self.assertEqual(plan_build({"app": ["zlib", "attrs"]}).layers, (("attrs", "zlib"), ("app",)))

    def test_disconnected_components(self) -> None:
        deps = {"b": ["a"], "y": ["x"], "solo": []}
        self.assertEqual(plan_build(deps).layers, (("a", "solo", "x"), ("b", "y")))

    def test_duplicate_dependencies_collapse(self) -> None:
        self.assertEqual(plan_build({"app": ["lib", "lib"]}).layers, (("lib",), ("app",)))

    def test_accepts_any_iterable_of_names(self) -> None:
        deps = {"app": ("lib",), "lib": frozenset({"core"}), "core": iter(())}
        self.assertEqual(plan_build(deps).order, ("core", "lib", "app"))

    def test_order_independent_of_input_order(self) -> None:
        forward = OrderedDict([("a", ["c", "b"]), ("b", ["d"]), ("c", ["d"]), ("d", [])])
        backward = OrderedDict(reversed(list(forward.items())))
        backward["a"] = ["b", "c"]
        self.assertEqual(plan_build(forward), plan_build(backward))
        self.assertEqual(plan_build(forward).layers, (("d",), ("b", "c"), ("a",)))

    def test_does_not_mutate_input(self) -> None:
        deps = {"app": ["lib"]}
        plan_build(deps)
        self.assertEqual(deps, {"app": ["lib"]})

    def test_plan_is_frozen(self) -> None:
        plan = plan_build({"a": []})
        with self.assertRaises(dataclasses.FrozenInstanceError):
            plan.layers = ()  # type: ignore[misc]

    def test_topological_order_matches_plan(self) -> None:
        deps = {"app": ["web", "cli"], "web": ["core"], "cli": ["core"]}
        self.assertEqual(topological_order(deps), ("core", "cli", "web", "app"))
        self.assertEqual(topological_order({}), ())


class TestCycles(unittest.TestCase):
    def test_self_dependency(self) -> None:
        with self.assertRaises(DependencyCycleError) as ctx:
            plan_build({"a": ["a"]})
        self.assertEqual(ctx.exception.cycle, ("a",))
        self.assertEqual(str(ctx.exception), "dependency cycle detected: a -> a")

    def test_two_node_cycle(self) -> None:
        with self.assertRaises(DependencyCycleError) as ctx:
            topological_order({"b": ["a"], "a": ["b"]})
        self.assertEqual(ctx.exception.cycle, ("a", "b"))
        self.assertIsInstance(ctx.exception, ValueError)

    def test_cycle_rotated_to_smallest_member(self) -> None:
        deps = {"z": ["m"], "m": ["c"], "c": ["z"]}
        self.assertEqual(find_cycle(deps), ("c", "z", "m"))

    def test_cycle_reported_past_acyclic_prefix(self) -> None:
        deps = {"app": ["x"], "x": ["y"], "y": ["x"], "lib": []}
        self.assertEqual(find_cycle(deps), ("x", "y"))

    def test_package_depending_on_cycle(self) -> None:
        deps = {"a": ["b"], "b": ["c"], "c": ["b"]}
        with self.assertRaises(DependencyCycleError) as ctx:
            plan_build(deps)
        self.assertEqual(ctx.exception.cycle, ("b", "c"))

    def test_find_cycle_deterministic_with_multiple_cycles(self) -> None:
        deps = {"q": ["r"], "r": ["q"], "b": ["a"], "a": ["b"]}
        self.assertEqual(find_cycle(deps), ("a", "b"))
        self.assertEqual(find_cycle(dict(reversed(list(deps.items())))), ("a", "b"))

    def test_find_cycle_none_for_acyclic(self) -> None:
        self.assertIsNone(find_cycle({}))
        self.assertIsNone(find_cycle({"app": ["lib"], "lib": []}))


class TestValidation(unittest.TestCase):
    def test_non_mapping(self) -> None:
        for bad in (None, [("a", [])], "a"):
            with self.subTest(bad=bad), self.assertRaises(TypeError):
                plan_build(bad)  # type: ignore[arg-type]

    def test_non_string_package_name(self) -> None:
        with self.assertRaises(TypeError):
            plan_build({1: []})  # type: ignore[dict-item]

    def test_non_string_dependency(self) -> None:
        for bad in ([None], [1], [["lib"]]):
            with self.subTest(bad=bad), self.assertRaises(TypeError):
                plan_build({"app": bad})  # type: ignore[dict-item]

    def test_bare_string_dependencies_rejected(self) -> None:
        for bad in ("lib", b"lib"):
            with self.subTest(bad=bad), self.assertRaises(TypeError):
                plan_build({"app": bad})  # type: ignore[dict-item]

    def test_non_iterable_dependencies_rejected(self) -> None:
        for bad in (None, 3):
            with self.subTest(bad=bad), self.assertRaises(TypeError):
                plan_build({"app": bad})  # type: ignore[dict-item]

    def test_blank_names(self) -> None:
        for deps in ({"": []}, {"   ": []}, {"app": [""]}, {"app": ["\t"]}):
            with self.subTest(deps=deps), self.assertRaisesRegex(ValueError, "blank"):
                plan_build(deps)

    def test_surrounding_whitespace(self) -> None:
        for deps in ({" app": []}, {"app": ["lib\n"]}):
            with self.subTest(deps=deps), self.assertRaisesRegex(ValueError, "whitespace"):
                plan_build(deps)

    def test_find_cycle_validates(self) -> None:
        with self.assertRaises(TypeError):
            find_cycle({"app": "lib"})  # type: ignore[dict-item]


if __name__ == "__main__":
    unittest.main()
