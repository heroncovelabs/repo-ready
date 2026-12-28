import dataclasses
import unittest

from repo_ready.d28b_dep_graph_094 import (
    BuildPlan,
    DependencyCycleError,
    build_layers,
    find_cycle,
    normalize_dependencies,
    plan_build,
    topological_sort,
)


class TestNormalize(unittest.TestCase):
    def test_empty_map(self) -> None:
        self.assertEqual(normalize_dependencies({}), {})

    def test_adds_leaf_dependencies_and_sorts(self) -> None:
        graph = normalize_dependencies({"b": ["z", "a", "z"], "a": ()})
        self.assertEqual(graph, {"a": (), "b": ("a", "z"), "z": ()})
        self.assertEqual(list(graph), ["a", "b", "z"])

    def test_accepts_any_iterable_of_names(self) -> None:
        graph = normalize_dependencies({"app": {"lib"}, "lib": iter(["core"])})
        self.assertEqual(graph, {"app": ("lib",), "core": (), "lib": ("core",)})


class TestBuildLayers(unittest.TestCase):
    def test_empty_map_has_no_layers(self) -> None:
        self.assertEqual(build_layers({}), ())
        self.assertEqual(topological_sort({}), ())
        self.assertEqual(plan_build({}).depth, 0)

    def test_single_package(self) -> None:
        self.assertEqual(build_layers({"solo": []}), (("solo",),))

    def test_chain(self) -> None:
        deps = {"app": ["lib"], "lib": ["core"], "core": []}
        self.assertEqual(build_layers(deps), (("core",), ("lib",), ("app",)))
        self.assertEqual(topological_sort(deps), ("core", "lib", "app"))

    def test_diamond_layers_are_sorted(self) -> None:
        deps = {"top": ["right", "left"], "right": ["base"], "left": ["base"]}
        self.assertEqual(build_layers(deps), (("base",), ("left", "right"), ("top",)))

    def test_package_waits_for_deepest_dependency(self) -> None:
        deps = {"app": ["core", "lib"], "lib": ["core"]}
        self.assertEqual(build_layers(deps), (("core",), ("lib",), ("app",)))

    def test_disconnected_components(self) -> None:
        deps = {"y": ["x"], "b": ["a"], "solo": []}
        self.assertEqual(build_layers(deps), (("a", "solo", "x"), ("b", "y")))

    def test_order_independent_of_input_order(self) -> None:
        deps = {"d": ["b", "c"], "c": ["a"], "b": ["a"], "e": []}
        reordered = {key: list(reversed(deps[key])) for key in reversed(list(deps))}
        self.assertEqual(build_layers(deps), build_layers(reordered))
        self.assertEqual(topological_sort(deps), ("a", "e", "b", "c", "d"))

    def test_every_dependency_precedes_dependent(self) -> None:
        deps = {f"p{i}": [f"p{j}" for j in range(i) if (i + j) % 3 == 0] for i in range(30)}
        position = {name: index for index, name in enumerate(topological_sort(deps))}
        for name, targets in deps.items():
            for target in targets:
                self.assertLess(position[target], position[name])

    def test_deep_chain_does_not_recurse(self) -> None:
        deps = {f"n{i:05d}": [f"n{i - 1:05d}"] for i in range(1, 5000)}
        order = topological_sort(deps)
        self.assertEqual(len(order), 5000)
        self.assertEqual(order[0], "n00000")
        self.assertEqual(order[-1], "n04999")


class TestBuildPlan(unittest.TestCase):
    def test_plan_fields(self) -> None:
        plan = plan_build({"app": ["lib"], "lib": []})
        self.assertEqual(plan, BuildPlan((("lib",), ("app",))))
        self.assertEqual(plan.order, ("lib", "app"))
        self.assertEqual(plan.depth, 2)

    def test_plan_is_frozen(self) -> None:
        plan = plan_build({})
        with self.assertRaises(dataclasses.FrozenInstanceError):
            plan.layers = ()  # type: ignore[misc]


class TestCycles(unittest.TestCase):
    def test_no_cycle(self) -> None:
        self.assertIsNone(find_cycle({}))
        self.assertIsNone(find_cycle({"a": ["b"], "c": ["b"]}))

    def test_self_dependency(self) -> None:
        self.assertEqual(find_cycle({"a": ["a"]}), ("a",))

    def test_cycle_rotated_to_smallest_member(self) -> None:
        deps = {"c": ["a"], "b": ["c"], "a": ["b"], "x": ["c"]}
        self.assertEqual(find_cycle(deps), ("a", "b", "c"))

    def test_first_cycle_in_name_order(self) -> None:
        deps = {"y": ["z"], "z": ["y"], "b": ["c"], "c": ["b"]}
        self.assertEqual(find_cycle(deps), ("b", "c"))

    def test_build_layers_raises_cycle_error(self) -> None:
        deps = {"app": ["lib"], "lib": ["core"], "core": ["lib"]}
        with self.assertRaises(DependencyCycleError) as ctx:
            build_layers(deps)
        self.assertEqual(ctx.exception.cycle, ("core", "lib"))
        self.assertEqual(str(ctx.exception), "dependency cycle detected: core -> lib -> core")
        self.assertIsInstance(ctx.exception, ValueError)

    def test_topological_sort_and_plan_raise_on_self_loop(self) -> None:
        for function in (topological_sort, plan_build):
            with self.assertRaises(DependencyCycleError) as ctx:
                function({"a": ["a"]})
            self.assertEqual(str(ctx.exception), "dependency cycle detected: a -> a")


class TestInvalidInput(unittest.TestCase):
    def assert_rejected(self, deps: object, error: type, message: str) -> None:
        for function in (normalize_dependencies, build_layers, find_cycle, topological_sort, plan_build):
            with self.assertRaises(error) as ctx:
                function(deps)  # type: ignore[arg-type]
            self.assertEqual(str(ctx.exception), message)

    def test_non_mapping(self) -> None:
        self.assert_rejected([("a", [])], TypeError, "dependencies must be a mapping, not list")
        self.assert_rejected(None, TypeError, "dependencies must be a mapping, not NoneType")

    def test_non_string_package(self) -> None:
        self.assert_rejected({1: []}, TypeError, "package 0 must be str, not int")

    def test_blank_package(self) -> None:
        self.assert_rejected({"ok": [], "": []}, ValueError, "package 1 must not be blank")
        self.assert_rejected({"  ": []}, ValueError, "package 0 must not be blank")

    def test_padded_package(self) -> None:
        self.assert_rejected({" a": []}, ValueError, "package 0 must not have surrounding whitespace")

    def test_string_dependency_list(self) -> None:
        self.assert_rejected({"a": "b"}, TypeError, "dependencies of package 0 must be an iterable of names")
        self.assert_rejected({"a": b"b"}, TypeError, "dependencies of package 0 must be an iterable of names")

    def test_non_iterable_dependency_list(self) -> None:
        self.assert_rejected({"a": None}, TypeError, "dependencies of package 0 must be an iterable of names")

    def test_bad_dependency_names(self) -> None:
        self.assert_rejected({"a": ["b", 3]}, TypeError, "dependency 1 of package 0 must be str, not int")
        self.assert_rejected({"a": ["\t"]}, ValueError, "dependency 0 of package 0 must not be blank")
        self.assert_rejected({"a": ["b\n"]}, ValueError, "dependency 0 of package 0 must not have surrounding whitespace")

    def test_messages_do_not_leak_values(self) -> None:
        with self.assertRaises(ValueError) as ctx:
            build_layers({"hunter2 ": []})
        self.assertNotIn("hunter2", str(ctx.exception))


if __name__ == "__main__":
    unittest.main()
