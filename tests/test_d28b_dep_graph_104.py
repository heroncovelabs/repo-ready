import unittest

from repo_ready.d28b_dep_graph_104 import (
    BuildPlan,
    CycleError,
    DependencyGraphError,
    build_layers,
    find_cycle,
    plan_builds,
    topological_sort,
)


class TestEmptyAndBoundary(unittest.TestCase):
    def test_empty_map_gives_empty_plan(self) -> None:
        plan = plan_builds({})
        self.assertEqual(plan, BuildPlan(layers=(), order=()))
        self.assertEqual(topological_sort({}), ())
        self.assertEqual(build_layers({}), ())
        self.assertIsNone(find_cycle({}))

    def test_single_package_without_deps(self) -> None:
        self.assertEqual(build_layers({"a": []}), (("a",),))

    def test_empty_dependency_lists_are_all_one_layer(self) -> None:
        self.assertEqual(build_layers({"b": (), "a": [], "c": frozenset()}), (("a", "b", "c"),))

    def test_self_dependency_is_cycle(self) -> None:
        with self.assertRaises(CycleError) as ctx:
            plan_builds({"a": ["a"]})
        self.assertEqual(ctx.exception.cycle, ("a",))
        self.assertEqual(find_cycle({"a": ["a"]}), ("a",))

    def test_single_character_and_long_names_are_accepted(self) -> None:
        name = "x" * 5000
        self.assertEqual(topological_sort({name: ["y"], "y": []}), ("y", name))

    def test_dependency_not_a_key_is_included(self) -> None:
        self.assertEqual(topological_sort({"app": ["lib"]}), ("lib", "app"))
        self.assertEqual(build_layers({"app": ["lib"]}), (("lib",), ("app",)))

    def test_duplicate_dependencies_collapse(self) -> None:
        self.assertEqual(build_layers({"a": ["b", "b"], "b": []}), (("b",), ("a",)))


class TestHappyPath(unittest.TestCase):
    def test_diamond_layers(self) -> None:
        deps = {"app": ["core", "web"], "web": ["core"], "core": [], "util": []}
        self.assertEqual(build_layers(deps), (("core", "util"), ("web",), ("app",)))

    def test_order_is_flattened_layers(self) -> None:
        deps = {"app": ["core", "web"], "web": ["core"], "core": [], "util": []}
        plan = plan_builds(deps)
        self.assertEqual(plan.order, ("core", "util", "web", "app"))
        self.assertEqual(topological_sort(deps), plan.order)

    def test_layers_are_name_sorted_within_layer(self) -> None:
        self.assertEqual(build_layers({"z": [], "m": [], "a": []}), (("a", "m", "z"),))

    def test_insertion_order_does_not_change_result(self) -> None:
        first = {"c": ["a"], "b": ["a"], "a": []}
        second = {"a": [], "b": ["a"], "c": ["a"]}
        self.assertEqual(plan_builds(first), plan_builds(second))

    def test_every_dependency_precedes_dependent(self) -> None:
        deps = {"d": ["b", "c"], "c": ["a"], "b": ["a"], "a": [], "e": ["d", "a"]}
        position = {name: i for i, name in enumerate(topological_sort(deps))}
        for name, targets in deps.items():
            for target in targets:
                self.assertLess(position[target], position[name])

    def test_accepts_set_and_frozenset_dependencies(self) -> None:
        self.assertEqual(build_layers({"a": {"b"}, "b": frozenset()}), (("b",), ("a",)))

    def test_plan_is_frozen_dataclass(self) -> None:
        plan = plan_builds({"a": []})
        with self.assertRaises(AttributeError):
            plan.order = ()  # type: ignore[misc]


class TestCycles(unittest.TestCase):
    def test_two_node_cycle(self) -> None:
        with self.assertRaises(CycleError) as ctx:
            topological_sort({"a": ["b"], "b": ["a"]})
        self.assertEqual(ctx.exception.cycle, ("a", "b"))
        self.assertIn("a -> b -> a", str(ctx.exception))

    def test_cycle_is_deterministic_and_starts_at_min(self) -> None:
        self.assertEqual(find_cycle({"z": ["m"], "m": ["z"]}), ("m", "z"))

    def test_cycle_reachable_from_acyclic_prefix(self) -> None:
        deps = {"top": ["x"], "x": ["y"], "y": ["z"], "z": ["y"], "base": []}
        self.assertEqual(find_cycle(deps), ("y", "z"))

    def test_cycle_detected_by_build_layers(self) -> None:
        with self.assertRaises(CycleError):
            build_layers({"a": ["b"], "b": ["c"], "c": ["a"]})

    def test_find_cycle_none_for_dag(self) -> None:
        self.assertIsNone(find_cycle({"a": ["b"], "b": []}))

    def test_cycle_error_is_dependency_graph_error(self) -> None:
        self.assertTrue(issubclass(CycleError, DependencyGraphError))
        self.assertTrue(issubclass(DependencyGraphError, ValueError))


class TestInvalidInput(unittest.TestCase):
    def assert_invalid(self, deps: object) -> None:
        with self.assertRaises(DependencyGraphError):
            plan_builds(deps)  # type: ignore[arg-type]

    def test_non_mapping_top_level(self) -> None:
        self.assert_invalid(None)
        self.assert_invalid([("a", [])])
        self.assert_invalid("a")

    def test_non_string_package_name(self) -> None:
        self.assert_invalid({1: []})
        self.assert_invalid({("a",): []})
        self.assert_invalid({None: []})

    def test_blank_or_padded_package_name(self) -> None:
        self.assert_invalid({"": []})
        self.assert_invalid({"   ": []})
        self.assert_invalid({" a": []})
        self.assert_invalid({"a ": []})

    def test_dependency_list_must_be_collection(self) -> None:
        self.assert_invalid({"a": "b"})
        self.assert_invalid({"a": b"b"})
        self.assert_invalid({"a": None})
        self.assert_invalid({"a": 0})
        self.assert_invalid({"a": False})
        self.assert_invalid({"a": {"b": []}})

    def test_dependency_entries_must_be_valid_names(self) -> None:
        self.assert_invalid({"a": [["b"]]})
        self.assert_invalid({"a": [1]})
        self.assert_invalid({"a": [None]})
        self.assert_invalid({"a": [""]})
        self.assert_invalid({"a": [" b"]})

    def test_unhashable_dependency_entry_is_rejected_cleanly(self) -> None:
        self.assert_invalid({"a": [{"b": 1}]})
        self.assert_invalid({"a": [[[]]]})

    def test_error_messages_name_the_problem(self) -> None:
        with self.assertRaisesRegex(DependencyGraphError, "Mapping"):
            plan_builds(["a"])  # type: ignore[arg-type]
        with self.assertRaisesRegex(DependencyGraphError, "list, tuple, set or frozenset"):
            plan_builds({"a": "b"})


if __name__ == "__main__":
    unittest.main()
