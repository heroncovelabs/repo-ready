import dataclasses
import unittest

from repo_ready.d28b_dep_graph_194 import (
    BuildPlan,
    CycleError,
    DepGraphError,
    build_layers,
    find_cycle,
    normalize_dependencies,
    plan_build,
    topological_order,
)

DIAMOND = {"app": ["lib", "util"], "lib": ["core"], "util": ["core"], "core": []}


class TestNormalize(unittest.TestCase):
    def test_empty(self) -> None:
        self.assertEqual(normalize_dependencies({}), {})

    def test_sorts_dedupes_and_adds_implicit_leaves(self) -> None:
        result = normalize_dependencies({"b": ["z", "a", "z"], "a": ()})
        self.assertEqual(result, {"a": (), "b": ("a", "z"), "z": ()})
        self.assertEqual(list(result), ["a", "b", "z"])

    def test_accepts_sets_and_frozensets(self) -> None:
        result = normalize_dependencies({"x": {"b", "a"}, "y": frozenset({"x"})})
        self.assertEqual(result, {"a": (), "b": (), "x": ("a", "b"), "y": ("x",)})

    def test_does_not_mutate_input(self) -> None:
        deps = {"a": ["c", "b"]}
        normalize_dependencies(deps)
        self.assertEqual(deps, {"a": ["c", "b"]})

    def test_rejects_non_mapping(self) -> None:
        for bad in (None, [("a", [])], "a"):
            with self.subTest(bad=bad), self.assertRaises(TypeError):
                normalize_dependencies(bad)  # type: ignore[arg-type]

    def test_rejects_non_string_names(self) -> None:
        for bad in ({1: []}, {"a": [None]}, {"a": [b"b"]}):
            with self.subTest(bad=bad), self.assertRaises(TypeError):
                normalize_dependencies(bad)  # type: ignore[arg-type]

    def test_rejects_bad_dependency_containers(self) -> None:
        for bad in ({"a": "bc"}, {"a": None}, {"a": {"b": 1}}, {"a": iter(["b"])}):
            with self.subTest(bad=bad), self.assertRaises(TypeError):
                normalize_dependencies(bad)  # type: ignore[arg-type]

    def test_rejects_blank_or_padded_names(self) -> None:
        for bad in ({"": []}, {"   ": []}, {"a ": []}, {"a": [""]}, {"a": ["\tb"]}):
            with self.subTest(bad=bad), self.assertRaises(DepGraphError) as ctx:
                normalize_dependencies(bad)
            self.assertIsInstance(ctx.exception, ValueError)


class TestBuildLayers(unittest.TestCase):
    def test_empty(self) -> None:
        self.assertEqual(build_layers({}), ())
        self.assertEqual(topological_order({}), ())

    def test_single_package(self) -> None:
        self.assertEqual(build_layers({"solo": []}), (("solo",),))

    def test_independent_packages_share_a_layer(self) -> None:
        self.assertEqual(build_layers({"c": [], "a": [], "b": []}), (("a", "b", "c"),))

    def test_diamond(self) -> None:
        self.assertEqual(build_layers(DIAMOND), (("core",), ("lib", "util"), ("app",)))

    def test_chain(self) -> None:
        deps = {"d": ["c"], "c": ["b"], "b": ["a"]}
        self.assertEqual(build_layers(deps), (("a",), ("b",), ("c",), ("d",)))

    def test_package_waits_for_deepest_dependency(self) -> None:
        deps = {"top": ["leaf", "mid"], "mid": ["leaf"]}
        self.assertEqual(build_layers(deps), (("leaf",), ("mid",), ("top",)))

    def test_independent_of_input_order(self) -> None:
        reordered = {"core": (), "util": ("core",), "app": ("util", "lib"), "lib": {"core"}}
        self.assertEqual(build_layers(reordered), build_layers(DIAMOND))


class TestTopologicalOrder(unittest.TestCase):
    def test_dependencies_come_first(self) -> None:
        order = topological_order(DIAMOND)
        self.assertEqual(order, ("core", "lib", "util", "app"))
        for package, requirements in DIAMOND.items():
            for requirement in requirements:
                self.assertLess(order.index(requirement), order.index(package))

    def test_includes_implicit_leaves(self) -> None:
        self.assertEqual(topological_order({"app": ["ext"]}), ("ext", "app"))

    def test_deterministic(self) -> None:
        deps = {f"p{i}": [f"p{j}" for j in range(i)] for i in range(10, 0, -1)}
        first = topological_order(deps)
        self.assertEqual(first, tuple(f"p{i}" for i in range(11)))
        self.assertEqual(first, topological_order(dict(reversed(deps.items()))))


class TestCycles(unittest.TestCase):
    def test_acyclic_returns_none(self) -> None:
        self.assertIsNone(find_cycle({}))
        self.assertIsNone(find_cycle(DIAMOND))

    def test_self_dependency(self) -> None:
        self.assertEqual(find_cycle({"a": ["a"]}), ("a", "a"))
        with self.assertRaises(CycleError) as ctx:
            build_layers({"a": ["a"]})
        self.assertEqual(ctx.exception.cycle, ("a", "a"))

    def test_two_node_cycle(self) -> None:
        self.assertEqual(find_cycle({"b": ["a"], "a": ["b"]}), ("a", "b", "a"))

    def test_cycle_behind_acyclic_prefix(self) -> None:
        deps = {"app": ["x"], "x": ["y"], "y": ["z"], "z": ["x"], "ok": []}
        self.assertEqual(find_cycle(deps), ("x", "y", "z", "x"))

    def test_shared_dependency_is_not_a_cycle(self) -> None:
        self.assertIsNone(find_cycle({"a": ["b", "c"], "b": ["c"]}))

    def test_cycle_error_details(self) -> None:
        deps = {"core": [], "a": ["core", "b"], "b": ["c"], "c": ["a"]}
        for func in (build_layers, topological_order, plan_build):
            with self.subTest(func=func.__name__), self.assertRaises(CycleError) as ctx:
                func(deps)
            self.assertEqual(ctx.exception.cycle, ("a", "b", "c", "a"))
            self.assertEqual(str(ctx.exception), "dependency cycle: a -> b -> c -> a")
            self.assertIsInstance(ctx.exception, DepGraphError)
            self.assertIsInstance(ctx.exception, ValueError)

    def test_find_cycle_validates_input(self) -> None:
        with self.assertRaises(TypeError):
            find_cycle({"a": "b"})  # type: ignore[dict-item]

    def test_long_chain_does_not_recurse(self) -> None:
        deps = {f"n{i}": [f"n{i + 1}"] for i in range(5000)}
        deps["n5000"] = ["n0"]
        cycle = find_cycle(deps)
        assert cycle is not None
        self.assertEqual(len(cycle), 5002)
        self.assertEqual(cycle[0], cycle[-1])


class TestPlanBuild(unittest.TestCase):
    def test_plan(self) -> None:
        plan = plan_build(DIAMOND)
        self.assertEqual(
            plan,
            BuildPlan(
                layers=(("core",), ("lib", "util"), ("app",)),
                order=("core", "lib", "util", "app"),
            ),
        )

    def test_empty_plan(self) -> None:
        self.assertEqual(plan_build({}), BuildPlan(layers=(), order=()))

    def test_plan_is_frozen(self) -> None:
        plan = plan_build({})
        with self.assertRaises(dataclasses.FrozenInstanceError):
            plan.order = ("x",)  # type: ignore[misc]


if __name__ == "__main__":
    unittest.main()
