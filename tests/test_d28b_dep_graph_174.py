import dataclasses
import unittest

from repo_ready.d28b_dep_graph_174 import (
    BuildPlan,
    DependencyCycleError,
    build_layers,
    find_cycle,
    normalize_dependencies,
    plan_build,
    topological_order,
)

DIAMOND = {"app": ["web", "cli"], "web": ["core"], "cli": ["core"], "core": []}


class TestNormalize(unittest.TestCase):
    def test_sorts_dedupes_and_adds_implicit_leaves(self) -> None:
        result = normalize_dependencies({"b": ["z", "a", "z"], "a": ()})
        self.assertEqual(result, {"a": (), "b": ("a", "z"), "z": ()})
        self.assertEqual(list(result), ["a", "b", "z"])

    def test_empty_mapping(self) -> None:
        self.assertEqual(normalize_dependencies({}), {})

    def test_accepts_any_iterable(self) -> None:
        deps = {"a": {"b"}, "b": iter(["c"]), "c": frozenset()}
        self.assertEqual(normalize_dependencies(deps), {"a": ("b",), "b": ("c",), "c": ()})

    def test_rejects_non_mapping(self) -> None:
        for bad in (None, [("a", ["b"])], "a"):
            with self.subTest(bad=bad), self.assertRaises(TypeError):
                normalize_dependencies(bad)  # type: ignore[arg-type]

    def test_rejects_non_string_names(self) -> None:
        for bad in ({1: []}, {"a": [None]}, {"a": [b"b"]}):
            with self.subTest(bad=bad), self.assertRaises(TypeError):
                normalize_dependencies(bad)  # type: ignore[arg-type]

    def test_rejects_bad_dependency_lists(self) -> None:
        for bad in ({"a": "b"}, {"a": b"b"}, {"a": None}, {"a": 3}):
            with self.subTest(bad=bad), self.assertRaises(TypeError):
                normalize_dependencies(bad)  # type: ignore[arg-type]

    def test_rejects_blank_or_padded_names(self) -> None:
        for bad in ({"": []}, {"   ": []}, {"a": [""]}, {" a": []}, {"a": ["b\n"]}):
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                normalize_dependencies(bad)


class TestFindCycle(unittest.TestCase):
    def test_acyclic_returns_none(self) -> None:
        self.assertIsNone(find_cycle(DIAMOND))
        self.assertIsNone(find_cycle({}))

    def test_self_dependency(self) -> None:
        self.assertEqual(find_cycle({"a": ["a"]}), ("a", "a"))

    def test_two_node_cycle(self) -> None:
        self.assertEqual(find_cycle({"b": ["a"], "a": ["b"]}), ("a", "b", "a"))

    def test_cycle_behind_acyclic_prefix(self) -> None:
        deps = {"app": ["x"], "x": ["y"], "y": ["z"], "z": ["x"]}
        self.assertEqual(find_cycle(deps), ("x", "y", "z", "x"))

    def test_deterministic_regardless_of_input_order(self) -> None:
        a = {"a": ["b", "c"], "b": ["a"], "c": ["a"]}
        b = {"c": ["a"], "b": ["a"], "a": ["c", "b"]}
        self.assertEqual(find_cycle(a), ("a", "b", "a"))
        self.assertEqual(find_cycle(b), find_cycle(a))

    def test_deep_chain_does_not_recurse(self) -> None:
        deps = {f"n{i:05d}": [f"n{i + 1:05d}"] for i in range(5000)}
        self.assertIsNone(find_cycle(deps))
        deps["n05000"] = ["n00000"]
        cycle = find_cycle(deps)
        assert cycle is not None
        self.assertEqual((cycle[0], cycle[-1], len(cycle)), ("n00000", "n00000", 5002))

    def test_validates_input(self) -> None:
        with self.assertRaises(TypeError):
            find_cycle({"a": "b"})  # type: ignore[dict-item]


class TestBuildLayers(unittest.TestCase):
    def test_diamond(self) -> None:
        self.assertEqual(build_layers(DIAMOND), (("core",), ("cli", "web"), ("app",)))

    def test_empty(self) -> None:
        self.assertEqual(build_layers({}), ())

    def test_single_package(self) -> None:
        self.assertEqual(build_layers({"solo": []}), (("solo",),))

    def test_independent_packages_share_a_layer(self) -> None:
        self.assertEqual(build_layers({"c": [], "a": [], "b": []}), (("a", "b", "c"),))

    def test_implicit_leaf_dependency(self) -> None:
        self.assertEqual(build_layers({"app": ["requests"]}), (("requests",), ("app",)))

    def test_package_placed_after_deepest_dependency(self) -> None:
        deps = {"top": ["a", "c"], "a": [], "b": ["a"], "c": ["b"]}
        self.assertEqual(build_layers(deps), (("a",), ("b",), ("c",), ("top",)))

    def test_input_order_does_not_matter(self) -> None:
        reordered = {key: list(reversed(DIAMOND[key])) for key in reversed(list(DIAMOND))}
        self.assertEqual(build_layers(reordered), build_layers(DIAMOND))

    def test_cycle_raises(self) -> None:
        deps = {"app": ["a"], "a": ["b"], "b": ["a"], "leaf": []}
        with self.assertRaises(DependencyCycleError) as ctx:
            build_layers(deps)
        self.assertEqual(ctx.exception.cycle, ("a", "b", "a"))
        self.assertEqual(str(ctx.exception), "dependency cycle detected: a -> b -> a")
        self.assertIsInstance(ctx.exception, ValueError)

    def test_self_dependency_raises(self) -> None:
        with self.assertRaises(DependencyCycleError) as ctx:
            build_layers({"a": ["a"]})
        self.assertEqual(ctx.exception.cycle, ("a", "a"))


class TestOrderAndPlan(unittest.TestCase):
    def test_topological_order(self) -> None:
        self.assertEqual(topological_order(DIAMOND), ("core", "cli", "web", "app"))

    def test_order_respects_every_edge(self) -> None:
        deps = {"e": ["d", "a"], "d": ["c"], "c": ["b", "a"], "b": ["a"], "f": []}
        order = topological_order(deps)
        self.assertEqual(sorted(order), ["a", "b", "c", "d", "e", "f"])
        position = {name: index for index, name in enumerate(order)}
        for package, targets in deps.items():
            for dep in targets:
                self.assertLess(position[dep], position[package])

    def test_plan_build(self) -> None:
        plan = plan_build(DIAMOND)
        self.assertEqual(
            plan,
            BuildPlan(
                layers=(("core",), ("cli", "web"), ("app",)),
                order=("core", "cli", "web", "app"),
            ),
        )

    def test_plan_is_frozen(self) -> None:
        plan = plan_build({})
        self.assertEqual(plan, BuildPlan((), ()))
        with self.assertRaises(dataclasses.FrozenInstanceError):
            plan.order = ("x",)  # type: ignore[misc]

    def test_cycle_and_invalid_input_raise(self) -> None:
        with self.assertRaises(DependencyCycleError):
            topological_order({"a": ["b"], "b": ["a"]})
        with self.assertRaises(DependencyCycleError):
            plan_build({"a": ["a"]})
        with self.assertRaises(ValueError):
            plan_build({"a": [""]})

    def test_does_not_mutate_input(self) -> None:
        deps = {"a": ["c", "b"], "b": []}
        plan_build(deps)
        self.assertEqual(deps, {"a": ["c", "b"], "b": []})


if __name__ == "__main__":
    unittest.main()
