import dataclasses
import unittest
from types import MappingProxyType

from repo_ready.d28b_dep_graph_154 import (
    BuildPlan,
    DependencyCycleError,
    build_layers,
    find_cycle,
    normalize_dependencies,
    plan_build,
    topological_order,
)


class TestNormalize(unittest.TestCase):
    def test_adds_undeclared_dependencies_and_collapses_duplicates(self) -> None:
        graph = normalize_dependencies({"app": ["lib", "lib", "util"]})
        self.assertEqual(
            graph,
            {"app": frozenset({"lib", "util"}), "lib": frozenset(), "util": frozenset()},
        )

    def test_accepts_any_mapping_and_iterable(self) -> None:
        deps = MappingProxyType({"a": ("b",), "b": iter(["c"]), "c": set()})
        self.assertEqual(normalize_dependencies(deps)["b"], frozenset({"c"}))

    def test_empty(self) -> None:
        self.assertEqual(normalize_dependencies({}), {})


class TestPlanBuild(unittest.TestCase):
    def test_empty_map(self) -> None:
        plan = plan_build({})
        self.assertEqual(plan, BuildPlan(()))
        self.assertEqual(plan.order, ())

    def test_single_package(self) -> None:
        self.assertEqual(build_layers({"solo": []}), (("solo",),))

    def test_diamond(self) -> None:
        deps = {"app": ["web", "cli"], "web": ["core"], "cli": ["core"], "core": []}
        plan = plan_build(deps)
        self.assertEqual(plan.layers, (("core",), ("cli", "web"), ("app",)))
        self.assertEqual(plan.order, ("core", "cli", "web", "app"))

    def test_layer_waits_for_deepest_dependency(self) -> None:
        deps = {"top": ["a", "c"], "a": ["b"], "b": ["c"]}
        self.assertEqual(build_layers(deps), (("c",), ("b",), ("a",), ("top",)))

    def test_disconnected_components_sorted_by_name(self) -> None:
        deps = {"z": [], "y": ["x"], "b": [], "a": ["b"]}
        self.assertEqual(build_layers(deps), (("b", "x", "z"), ("a", "y")))

    def test_order_respects_dependencies(self) -> None:
        deps = {f"p{i}": [f"p{j}" for j in range(i) if (i + j) % 3 == 0] for i in range(30)}
        order = topological_order(deps)
        position = {name: index for index, name in enumerate(order)}
        self.assertEqual(sorted(order), sorted(deps))
        for name, requires in deps.items():
            for dep in requires:
                self.assertLess(position[dep], position[name])

    def test_deterministic_regardless_of_input_order(self) -> None:
        forward = {"a": ["c", "b"], "b": ["d"], "c": ["d"], "d": []}
        backward = {"d": [], "c": ["d"], "b": ["d"], "a": ["b", "c"]}
        self.assertEqual(plan_build(forward), plan_build(backward))
        self.assertEqual(topological_order(forward), ("d", "b", "c", "a"))

    def test_long_chain_does_not_recurse(self) -> None:
        deps = {f"n{i:05d}": [f"n{i + 1:05d}"] for i in range(5000)}
        order = topological_order(deps)
        self.assertEqual(len(order), 5001)
        self.assertEqual(order[0], "n05000")
        self.assertEqual(order[-1], "n00000")

    def test_does_not_mutate_input(self) -> None:
        deps = {"a": ["b"], "b": []}
        plan_build(deps)
        self.assertEqual(deps, {"a": ["b"], "b": []})

    def test_plan_is_frozen(self) -> None:
        with self.assertRaises(dataclasses.FrozenInstanceError):
            plan_build({}).layers = ()  # type: ignore[misc]


class TestCycles(unittest.TestCase):
    def test_acyclic_returns_none(self) -> None:
        self.assertIsNone(find_cycle({}))
        self.assertIsNone(find_cycle({"a": ["b"], "b": []}))

    def test_self_dependency(self) -> None:
        self.assertEqual(find_cycle({"a": ["a"]}), ("a",))

    def test_cycle_rotated_to_smallest_name(self) -> None:
        deps = {"root": ["c"], "c": ["b"], "b": ["d"], "d": ["c"]}
        self.assertEqual(find_cycle(deps), ("b", "d", "c"))

    def test_first_cycle_is_deterministic(self) -> None:
        deps = {"x": ["y"], "y": ["x"], "a": ["b"], "b": ["a"]}
        self.assertEqual(find_cycle(deps), ("a", "b"))
        self.assertEqual(find_cycle(dict(reversed(list(deps.items())))), ("a", "b"))

    def test_plan_build_raises_cycle_error(self) -> None:
        with self.assertRaises(DependencyCycleError) as ctx:
            plan_build({"a": ["b"], "b": ["c"], "c": ["a"], "d": []})
        self.assertEqual(ctx.exception.cycle, ("a", "b", "c"))
        self.assertEqual(str(ctx.exception), "dependency cycle: a -> b -> c -> a")
        self.assertIsInstance(ctx.exception, ValueError)

    def test_layers_and_order_raise_on_cycle(self) -> None:
        for func in (build_layers, topological_order):
            with self.subTest(func=func.__name__), self.assertRaises(DependencyCycleError):
                func({"a": ["a"]})


class TestInvalidInput(unittest.TestCase):
    def test_non_mapping(self) -> None:
        for bad in (None, [("a", [])], "a"):
            with self.subTest(bad=bad), self.assertRaises(TypeError):
                plan_build(bad)  # type: ignore[arg-type]

    def test_non_string_package_name(self) -> None:
        with self.assertRaisesRegex(TypeError, "package name must be a str, got int"):
            plan_build({1: []})  # type: ignore[dict-item]

    def test_blank_or_padded_names(self) -> None:
        for bad in ("", "   ", " a", "a\n"):
            with self.subTest(name=bad):
                with self.assertRaises(ValueError):
                    plan_build({bad: []})
                with self.assertRaises(ValueError):
                    plan_build({"ok": [bad]})

    def test_string_dependency_list_rejected(self) -> None:
        for bad in ("lib", b"lib"):
            with self.subTest(bad=bad), self.assertRaisesRegex(TypeError, "iterable of str"):
                plan_build({"app": bad})  # type: ignore[dict-item]

    def test_non_iterable_dependency_list(self) -> None:
        with self.assertRaisesRegex(TypeError, "got NoneType"):
            plan_build({"app": None})  # type: ignore[dict-item]

    def test_non_string_dependency(self) -> None:
        with self.assertRaisesRegex(TypeError, "dependency of 'app' must be a str"):
            plan_build({"app": ["lib", 3]})  # type: ignore[list-item]

    def test_invalid_input_is_not_a_cycle_error(self) -> None:
        with self.assertRaises(ValueError) as ctx:
            find_cycle({"": []})
        self.assertNotIsInstance(ctx.exception, DependencyCycleError)


if __name__ == "__main__":
    unittest.main()
