import unittest

from repo_ready.d28b_dep_graph_184 import (
    CycleError,
    DepGraphError,
    DepGraphResult,
    analyze,
    build_layers,
    find_cycle,
    topological_sort,
    validate_graph,
)


class TestDepGraph(unittest.TestCase):
    def test_empty(self) -> None:
        self.assertEqual(topological_sort({}), ())
        self.assertEqual(build_layers({}), ())
        self.assertIsNone(find_cycle({}))

    def test_layers_and_order(self) -> None:
        deps = {"app": ["lib", "util"], "lib": ["core"], "util": ["core"], "core": [], "alone": []}
        self.assertEqual(build_layers(deps), (("alone", "core"), ("lib", "util"), ("app",)))
        self.assertEqual(topological_sort(deps), ("alone", "core", "lib", "util", "app"))
        self.assertEqual(analyze(deps), DepGraphResult(topological_sort(deps), build_layers(deps)))

    def test_deterministic_regardless_of_input_order(self) -> None:
        a = {"b": ["a"], "a": [], "c": ["a"]}
        b = {"c": ["a"], "a": [], "b": ["a"]}
        self.assertEqual(analyze(a), analyze(b))

    def test_cycle(self) -> None:
        deps = {"a": ["b"], "b": ["c"], "c": ["a"], "d": []}
        self.assertEqual(find_cycle(deps), ("a", "b", "c", "a"))
        with self.assertRaises(CycleError) as ctx:
            topological_sort(deps)
        self.assertEqual(ctx.exception.cycle, ("a", "b", "c", "a"))

    def test_self_cycle(self) -> None:
        self.assertEqual(find_cycle({"a": ["a"]}), ("a", "a"))

    def test_diamond_is_not_cycle(self) -> None:
        self.assertIsNone(find_cycle({"a": ["b", "c"], "b": ["d"], "c": ["d"], "d": []}))

    def test_invalid_inputs(self) -> None:
        bad = [
            [],
            None,
            {1: []},
            {"": []},
            {"a b": []},
            {" a": []},
            {"a": "b"},
            {"a": None},
            {"a": [1]},
            {"a": [""]},
            {"a": ["missing"]},
            {"a": ["b", "b"], "b": []},
        ]
        for case in bad:
            with self.subTest(case=case), self.assertRaises(DepGraphError):
                validate_graph(case)  # type: ignore[arg-type]

    def test_cycle_error_is_dep_graph_error(self) -> None:
        self.assertTrue(issubclass(CycleError, DepGraphError))

    def test_input_not_mutated(self) -> None:
        deps = {"b": ["a"], "a": []}
        build_layers(deps)
        self.assertEqual(deps, {"b": ["a"], "a": []})


if __name__ == "__main__":
    unittest.main()
