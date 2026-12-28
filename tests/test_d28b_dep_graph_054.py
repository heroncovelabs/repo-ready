import dataclasses
import unittest

from repo_ready.d28b_dep_graph_054 import (
    BuildPlan,
    DependencyCycleError,
    build_layers,
    find_cycle,
    plan_build,
    topological_order,
)


class TestHappyPath(unittest.TestCase):
    def test_diamond_layers(self) -> None:
        deps = {"app": ["lib", "util"], "lib": ["core"], "util": ["core"], "core": []}
        self.assertEqual(build_layers(deps), (("core",), ("lib", "util"), ("app",)))
        self.assertEqual(topological_order(deps), ("core", "lib", "util", "app"))

    def test_plan_build_returns_frozen_plan(self) -> None:
        plan = plan_build({"b": ["a"]})
        self.assertEqual(plan, BuildPlan((("a",), ("b",))))
        self.assertEqual(plan.order, ("a", "b"))
        with self.assertRaises(dataclasses.FrozenInstanceError):
            plan.layers = ()  # type: ignore[misc]

    def test_undeclared_dependencies_are_leaves(self) -> None:
        self.assertEqual(build_layers({"app": ["requests", "attrs"]}), (("attrs", "requests"), ("app",)))

    def test_package_waits_for_deepest_dependency(self) -> None:
        deps = {"d": ["a", "c"], "c": ["b"], "b": ["a"]}
        self.assertEqual(build_layers(deps), (("a",), ("b",), ("c",), ("d",)))

    def test_independent_packages_share_a_layer(self) -> None:
        self.assertEqual(build_layers({"z": [], "m": (), "a": set()}), (("a", "m", "z"),))

    def test_accepts_tuples_sets_and_duplicates(self) -> None:
        deps = {"app": ("lib", "lib"), "lib": frozenset({"core"})}
        self.assertEqual(topological_order(deps), ("core", "lib", "app"))

    def test_order_respects_every_edge(self) -> None:
        deps = {f"p{i}": [f"p{j}" for j in range(i) if (i * j) % 3 == 1] for i in range(30)}
        order = topological_order(deps)
        position = {name: index for index, name in enumerate(order)}
        self.assertEqual(len(order), 30)
        for package, package_deps in deps.items():
            for dep in package_deps:
                self.assertLess(position[dep], position[package])

    def test_find_cycle_none_when_acyclic(self) -> None:
        self.assertIsNone(find_cycle({"a": ["b"], "b": []}))


class TestEdgeCases(unittest.TestCase):
    def test_empty_map(self) -> None:
        self.assertEqual(plan_build({}), BuildPlan(()))
        self.assertEqual(topological_order({}), ())
        self.assertIsNone(find_cycle({}))

    def test_single_package(self) -> None:
        self.assertEqual(build_layers({"solo": []}), (("solo",),))

    def test_deterministic_regardless_of_input_order(self) -> None:
        forward = {"a": ["c", "b"], "b": ["d"], "c": ["d"], "d": []}
        backward = {"d": [], "c": ["d"], "b": ["d"], "a": ["b", "c"]}
        self.assertEqual(plan_build(forward), plan_build(backward))

    def test_long_chain_has_no_recursion_limit(self) -> None:
        deps = {f"n{i:05d}": [f"n{i - 1:05d}"] for i in range(1, 5000)}
        order = topological_order(deps)
        self.assertEqual(order[0], "n00000")
        self.assertEqual(order[-1], "n04999")
        self.assertEqual(len(build_layers(deps)), 5000)

    def test_does_not_mutate_input(self) -> None:
        deps = {"a": ["b"]}
        plan_build(deps)
        self.assertEqual(deps, {"a": ["b"]})


class TestCycles(unittest.TestCase):
    def test_self_dependency(self) -> None:
        with self.assertRaises(DependencyCycleError) as ctx:
            plan_build({"a": ["a"]})
        self.assertEqual(ctx.exception.cycle, ("a",))
        self.assertEqual(str(ctx.exception), "dependency cycle: a -> a")

    def test_two_node_cycle(self) -> None:
        self.assertEqual(find_cycle({"b": ["a"], "a": ["b"]}), ("a", "b"))

    def test_cycle_rotated_to_smallest_member(self) -> None:
        deps = {"x": ["c"], "c": ["m"], "m": ["b"], "b": ["c"]}
        self.assertEqual(find_cycle(deps), ("b", "c", "m"))
        with self.assertRaises(DependencyCycleError) as ctx:
            topological_order(deps)
        self.assertEqual(str(ctx.exception), "dependency cycle: b -> c -> m -> b")

    def test_cycle_downstream_of_acyclic_part(self) -> None:
        deps = {"core": [], "a": ["core", "b"], "b": ["a"], "app": ["a"]}
        self.assertEqual(find_cycle(deps), ("a", "b"))

    def test_cycle_error_is_value_error(self) -> None:
        with self.assertRaises(ValueError):
            build_layers({"a": ["b"], "b": ["a"]})

    def test_cycle_detection_is_deterministic(self) -> None:
        deps = {"a": ["b"], "b": ["a"], "c": ["d"], "d": ["c"]}
        reordered = {"d": ["c"], "c": ["d"], "b": ["a"], "a": ["b"]}
        self.assertEqual(find_cycle(deps), ("a", "b"))
        self.assertEqual(find_cycle(reordered), ("a", "b"))


class TestInvalidInput(unittest.TestCase):
    def test_non_mapping(self) -> None:
        for bad in (None, [("a", "b")], "a"):
            with self.subTest(bad=bad), self.assertRaises(TypeError):
                plan_build(bad)  # type: ignore[arg-type]

    def test_non_string_package_name(self) -> None:
        with self.assertRaisesRegex(TypeError, "package name must be str, not int"):
            plan_build({1: []})  # type: ignore[dict-item]

    def test_non_string_dependency(self) -> None:
        with self.assertRaisesRegex(TypeError, "dependency of 'a' must be str, not NoneType"):
            plan_build({"a": [None]})  # type: ignore[list-item]

    def test_dependencies_must_be_collection_not_string(self) -> None:
        for bad in ("b", b"b", None, 3, iter(["b"])):
            with self.subTest(bad=bad), self.assertRaises(TypeError):
                plan_build({"a": bad})  # type: ignore[dict-item]

    def test_blank_names(self) -> None:
        for deps in ({"": []}, {"  ": []}, {"a": [""]}, {"a": ["\t"]}):
            with self.subTest(deps=deps), self.assertRaisesRegex(ValueError, "must not be blank"):
                plan_build(deps)

    def test_whitespace_padded_names(self) -> None:
        for deps in ({" a": []}, {"a": ["b "]}):
            with self.subTest(deps=deps), self.assertRaisesRegex(ValueError, "surrounding whitespace"):
                plan_build(deps)

    def test_find_cycle_validates_input(self) -> None:
        with self.assertRaises(TypeError):
            find_cycle({"a": "b"})  # type: ignore[dict-item]


if __name__ == "__main__":
    unittest.main()
