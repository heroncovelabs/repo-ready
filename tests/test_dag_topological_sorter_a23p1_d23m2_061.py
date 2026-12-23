import unittest

from repo_ready.dag_topological_sorter_a23p1_d23m2_061 import (
    Cycle,
    CycleError,
    SortResult,
    require_topological_order,
    topological_sort,
)


class TestOrdering(unittest.TestCase):
    def test_empty_graph(self) -> None:
        result = topological_sort({})
        self.assertEqual(result, SortResult(order=(), unsorted=(), cycles=()))
        self.assertTrue(result.is_acyclic)

    def test_dependencies_come_first(self) -> None:
        result = topological_sort({"a": ["b"], "b": ["c"], "c": []})
        self.assertEqual(result.order, ("c", "b", "a"))

    def test_ties_are_broken_lexicographically(self) -> None:
        result = topological_sort({"b": [], "a10": [], "a2": [], "B": []})
        self.assertEqual(result.order, ("B", "a10", "a2", "b"))

    def test_newly_ready_node_competes_with_waiting_nodes(self) -> None:
        result = topological_sort({"a": ["b"], "b": [], "c": []})
        self.assertEqual(result.order, ("b", "a", "c"))

    def test_result_is_independent_of_input_order(self) -> None:
        first = topological_sort({"z": ["y", "x"], "y": ["w"], "x": ["w"]})
        second = topological_sort({"x": ["w"], "y": ["w"], "z": ["x", "y"]})
        self.assertEqual(first, second)
        self.assertEqual(first.order, ("w", "x", "y", "z"))

    def test_dependency_only_nodes_duplicates_and_generators(self) -> None:
        result = topological_sort({"a": (dep for dep in ["b", "b"])})
        self.assertEqual(result.order, ("b", "a"))

    def test_long_chain_does_not_hit_recursion_limit(self) -> None:
        names = [f"n{i:05d}" for i in range(5000)]
        result = topological_sort({a: [b] for a, b in zip(names, names[1:])})
        self.assertEqual(result.order, tuple(reversed(names)))


class TestCycles(unittest.TestCase):
    def test_self_dependency_is_a_cycle(self) -> None:
        result = topological_sort({"a": ["a"], "b": []})
        self.assertEqual(result.cycles, (Cycle(("a",), ("a", "a")),))
        self.assertEqual(result.order, ("b",))
        self.assertEqual(result.unsorted, ("a",))
        self.assertFalse(result.is_acyclic)

    def test_path_follows_dependency_direction(self) -> None:
        result = topological_sort({"c": ["a"], "a": ["b"], "b": ["c"]})
        self.assertEqual(result.cycles, (Cycle(("a", "b", "c"), ("a", "b", "c", "a")),))

    def test_dependents_are_unsorted_but_not_cycle_members(self) -> None:
        result = topological_sort({"app": ["x"], "x": ["y", "base"], "y": ["x"], "other": ["base"]})
        self.assertEqual(result.order, ("base", "other"))
        self.assertEqual(result.unsorted, ("app", "x", "y"))
        self.assertEqual(result.cycles, (Cycle(("x", "y"), ("x", "y", "x")),))

    def test_multiple_cycles_are_sorted(self) -> None:
        result = topological_sort({"q": ["r"], "r": ["q"], "b": ["a"], "a": ["b"]})
        self.assertEqual([cycle.members for cycle in result.cycles], [("a", "b"), ("q", "r")])

    def test_path_is_shortest_with_lexicographic_tie_break(self) -> None:
        graph = {"a": ["d", "c", "b"], "b": ["e"], "c": ["a"], "d": ["a"], "e": ["a"]}
        (cycle,) = topological_sort(graph).cycles
        self.assertEqual(cycle.members, ("a", "b", "c", "d", "e"))
        self.assertEqual(cycle.path, ("a", "c", "a"))

    def test_long_cycle_does_not_hit_recursion_limit(self) -> None:
        names = [f"n{i:05d}" for i in range(5000)]
        result = topological_sort({a: [b] for a, b in zip(names, names[1:] + names[:1])})
        self.assertEqual(result.cycles[0].path, (*names, names[0]))
        self.assertEqual(result.order, ())


class TestRequireOrder(unittest.TestCase):
    def test_returns_order_when_acyclic(self) -> None:
        self.assertEqual(require_topological_order({"a": ["b"]}), ("b", "a"))

    def test_raises_with_cycle_details(self) -> None:
        with self.assertRaises(CycleError) as caught:
            require_topological_order({"a": ["b"], "b": ["a"]})
        self.assertEqual(caught.exception.cycles, (Cycle(("a", "b"), ("a", "b", "a")),))
        self.assertEqual(str(caught.exception), "dependency cycle detected: 'a' -> 'b' -> 'a'")


class TestValidation(unittest.TestCase):
    def test_non_string_names(self) -> None:
        for graph in ({1: []}, {"a": [None]}):
            with self.subTest(graph=graph), self.assertRaises(TypeError):
                topological_sort(graph)

    def test_empty_names(self) -> None:
        for graph in ({"": []}, {"a": [""]}):
            with self.subTest(graph=graph), self.assertRaises(ValueError):
                topological_sort(graph)

    def test_string_or_bytes_dependency_list(self) -> None:
        for deps in ("bc", b"bc"):
            with self.subTest(deps=deps), self.assertRaises(TypeError):
                topological_sort({"a": deps})


if __name__ == "__main__":
    unittest.main()
