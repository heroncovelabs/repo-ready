import dataclasses
import unittest
from types import MappingProxyType

from repo_ready.d28b_dep_graph_034 import (
    BuildPlan,
    DependencyCycleError,
    find_cycle,
    plan_build,
    topological_order,
)


class TestPlanBuild(unittest.TestCase):
    def test_empty_map(self) -> None:
        plan = plan_build({})
        self.assertEqual(plan, BuildPlan(()))
        self.assertEqual(plan.order, ())
        self.assertEqual(topological_order({}), ())
        self.assertIsNone(find_cycle({}))

    def test_single_package_without_dependencies(self) -> None:
        self.assertEqual(plan_build({"solo": []}).layers, (("solo",),))

    def test_chain(self) -> None:
        plan = plan_build({"app": ["lib"], "lib": ["core"], "core": []})
        self.assertEqual(plan.layers, (("core",), ("lib",), ("app",)))
        self.assertEqual(plan.order, ("core", "lib", "app"))

    def test_diamond_layers_are_sorted(self) -> None:
        deps = {"app": ["right", "left"], "right": ["base"], "left": ["base"], "base": []}
        self.assertEqual(
            plan_build(deps).layers,
            (("base",), ("left", "right"), ("app",)),
        )

    def test_package_waits_for_deepest_dependency(self) -> None:
        deps = {"app": ["core", "lib"], "lib": ["core"]}
        self.assertEqual(plan_build(deps).layers, (("core",), ("lib",), ("app",)))

    def test_undeclared_dependencies_are_leaves(self) -> None:
        plan = plan_build({"app": ["requests", "attrs"]})
        self.assertEqual(plan.layers, (("attrs", "requests"), ("app",)))

    def test_independent_components_share_layers(self) -> None:
        deps = {"b2": ["b1"], "a2": ["a1"], "a1": [], "b1": []}
        self.assertEqual(plan_build(deps).layers, (("a1", "b1"), ("a2", "b2")))

    def test_duplicate_dependencies_collapse(self) -> None:
        self.assertEqual(plan_build({"app": ["lib", "lib"]}).order, ("lib", "app"))

    def test_accepts_any_mapping_and_iterable(self) -> None:
        deps = MappingProxyType({"app": ("lib",), "lib": frozenset(), "cli": iter(["app"])})
        self.assertEqual(topological_order(deps), ("lib", "app", "cli"))

    def test_order_independent_of_input_order(self) -> None:
        forward = {"a": ["c", "b"], "b": ["d"], "c": ["d"], "d": []}
        backward = {"d": [], "c": ["d"], "b": ["d"], "a": ["b", "c"]}
        self.assertEqual(plan_build(forward), plan_build(backward))
        self.assertEqual(plan_build(forward), plan_build(forward))

    def test_names_are_case_sensitive_and_kept_verbatim(self) -> None:
        self.assertEqual(plan_build({"B": [], "a": [], " x": []}).layers, ((" x", "B", "a"),))

    def test_input_is_not_mutated(self) -> None:
        deps = {"app": ["lib"], "lib": []}
        plan_build(deps)
        self.assertEqual(deps, {"app": ["lib"], "lib": []})

    def test_plan_is_frozen(self) -> None:
        plan = plan_build({"a": []})
        with self.assertRaises(dataclasses.FrozenInstanceError):
            plan.layers = ()  # type: ignore[misc]

    def test_acyclic_graph_has_no_cycle(self) -> None:
        self.assertIsNone(find_cycle({"app": ["lib"], "lib": []}))


class TestCycles(unittest.TestCase):
    def test_self_dependency(self) -> None:
        with self.assertRaises(DependencyCycleError) as ctx:
            plan_build({"a": ["a"]})
        self.assertEqual(ctx.exception.cycle, ("a",))
        self.assertEqual(str(ctx.exception), "dependency cycle detected: a -> a")
        self.assertIsInstance(ctx.exception, ValueError)

    def test_two_node_cycle(self) -> None:
        self.assertEqual(find_cycle({"b": ["a"], "a": ["b"]}), ("a", "b"))

    def test_cycle_starts_at_smallest_member(self) -> None:
        deps = {"z": ["m"], "m": ["q"], "q": ["z"]}
        with self.assertRaises(DependencyCycleError) as ctx:
            topological_order(deps)
        self.assertEqual(ctx.exception.cycle, ("m", "q", "z"))
        self.assertEqual(str(ctx.exception), "dependency cycle detected: m -> q -> z -> m")

    def test_cycle_behind_acyclic_prefix(self) -> None:
        deps = {"app": ["x"], "x": ["y"], "y": ["x"], "leaf": []}
        self.assertEqual(find_cycle(deps), ("x", "y"))

    def test_cycle_report_is_deterministic(self) -> None:
        first = {"a": ["b", "c"], "b": ["a"], "c": ["a"]}
        second = {"c": ["a"], "b": ["a"], "a": ["c", "b"]}
        self.assertEqual(find_cycle(first), ("a", "b"))
        self.assertEqual(find_cycle(second), ("a", "b"))


class TestValidation(unittest.TestCase):
    def assert_type_error(self, deps: object) -> None:
        with self.assertRaises(TypeError):
            plan_build(deps)  # type: ignore[arg-type]

    def assert_value_error(self, deps: object) -> None:
        with self.assertRaises(ValueError) as ctx:
            plan_build(deps)  # type: ignore[arg-type]
        self.assertNotIsInstance(ctx.exception, DependencyCycleError)

    def test_non_mapping(self) -> None:
        for deps in (None, [("a", [])], "a", 3):
            with self.subTest(deps=deps):
                self.assert_type_error(deps)

    def test_non_string_package_name(self) -> None:
        self.assert_type_error({1: []})
        self.assert_type_error({None: []})

    def test_dependency_list_is_string(self) -> None:
        self.assert_type_error({"app": "lib"})
        self.assert_type_error({"app": b"lib"})

    def test_dependency_list_not_iterable(self) -> None:
        self.assert_type_error({"app": None})
        self.assert_type_error({"app": 5})

    def test_non_string_dependency(self) -> None:
        self.assert_type_error({"app": [1]})
        self.assert_type_error({"app": [["lib"]]})

    def test_blank_names(self) -> None:
        self.assert_value_error({"": []})
        self.assert_value_error({"   ": []})
        self.assert_value_error({"app": [""]})
        self.assert_value_error({"app": ["\t"]})

    def test_error_names_the_problem(self) -> None:
        with self.assertRaisesRegex(TypeError, r"dependency of 'app' must be a string, got int"):
            plan_build({"app": [1]})  # type: ignore[list-item]
        with self.assertRaisesRegex(ValueError, r"package name must not be blank"):
            plan_build({"": []})


if __name__ == "__main__":
    unittest.main()
