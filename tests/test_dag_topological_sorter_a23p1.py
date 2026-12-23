import itertools
import unittest
from types import MappingProxyType

from repo_ready.dag_topological_sorter_a23p1 import (
    CycleError,
    InvalidGraphError,
    TopologicalSortError,
    topological_sort,
)


class TestTopologicalSortHappyPaths(unittest.TestCase):
    def test_empty_graph(self) -> None:
        self.assertEqual(topological_sort({}), [])

    def test_single_isolated_node(self) -> None:
        self.assertEqual(topological_sort({"a": []}), ["a"])

    def test_linear_chain(self) -> None:
        graph = {"c": ["d"], "b": ["c"], "a": ["b"]}
        self.assertEqual(topological_sort(graph), ["a", "b", "c", "d"])

    def test_isolated_nodes_sorted_lexicographically(self) -> None:
        self.assertEqual(topological_sort({"z": [], "m": [], "a": []}), ["a", "m", "z"])

    def test_lexicographic_tie_breaking_after_release(self) -> None:
        # "b" becomes ready only after "x"; "c" is ready from the start.
        graph = {"x": ["b"], "c": []}
        self.assertEqual(topological_sort(graph), ["c", "x", "b"])

    def test_ready_queue_prefers_smallest_newly_released_node(self) -> None:
        graph = {"root": ["zeta", "alpha", "mid"], "alpha": ["omega"]}
        self.assertEqual(
            topological_sort(graph), ["root", "alpha", "mid", "omega", "zeta"]
        )

    def test_diamond(self) -> None:
        graph = {"a": ["c", "b"], "b": ["d"], "c": ["d"]}
        self.assertEqual(topological_sort(graph), ["a", "b", "c", "d"])

    def test_successor_only_nodes_are_included(self) -> None:
        self.assertEqual(topological_sort({"a": ["b", "c"]}), ["a", "b", "c"])

    def test_duplicate_edges_are_ignored(self) -> None:
        self.assertEqual(topological_sort({"a": ["b", "b", "b"]}), ["a", "b"])

    def test_case_sensitive_ordinal_ordering(self) -> None:
        self.assertEqual(topological_sort({"b": [], "B": [], "a": []}), ["B", "a", "b"])

    def test_accepts_any_mapping_and_iterable(self) -> None:
        graph = MappingProxyType({"a": ("b",), "b": frozenset({"c"}), "c": iter([])})
        self.assertEqual(topological_sort(graph), ["a", "b", "c"])

    def test_does_not_mutate_input(self) -> None:
        graph = {"a": ["b"], "b": []}
        topological_sort(graph)
        self.assertEqual(graph, {"a": ["b"], "b": []})

    def test_result_is_independent_of_insertion_order(self) -> None:
        edges = [("a", "c"), ("b", "c"), ("c", "e"), ("d", "e"), ("b", "d")]
        expected = topological_sort({"a": ["c"], "b": ["c", "d"], "c": ["e"], "d": ["e"]})
        self.assertEqual(expected, ["a", "b", "c", "d", "e"])
        for permutation in itertools.permutations(edges):
            graph: dict[str, list[str]] = {}
            for source, target in permutation:
                graph.setdefault(source, []).append(target)
            self.assertEqual(topological_sort(graph), expected)

    def test_order_respects_every_edge(self) -> None:
        graph = {
            "app": ["deploy"],
            "lib": ["app", "tests"],
            "core": ["lib", "cli"],
            "cli": ["deploy"],
            "tests": ["deploy"],
        }
        order = topological_sort(graph)
        index = {node: position for position, node in enumerate(order)}
        for source, targets in graph.items():
            for target in targets:
                self.assertLess(index[source], index[target])
        self.assertEqual(order, ["core", "cli", "lib", "app", "tests", "deploy"])


class TestTopologicalSortCycles(unittest.TestCase):
    def assert_cycle(
        self, graph: dict[str, list[str]], cycle: tuple[str, ...], remaining: tuple[str, ...]
    ) -> CycleError:
        with self.assertRaises(CycleError) as ctx:
            topological_sort(graph)
        self.assertEqual(ctx.exception.cycle, cycle)
        self.assertEqual(ctx.exception.remaining, remaining)
        return ctx.exception

    def test_self_loop(self) -> None:
        self.assert_cycle({"a": ["a"]}, ("a", "a"), ("a",))

    def test_two_node_cycle(self) -> None:
        error = self.assert_cycle({"b": ["a"], "a": ["b"]}, ("a", "b", "a"), ("a", "b"))
        self.assertIn("a -> b -> a", str(error))

    def test_cycle_rotated_to_smallest_node_and_in_edge_order(self) -> None:
        graph = {"c": ["a"], "a": ["b"], "b": ["c"]}
        self.assert_cycle(graph, ("a", "b", "c", "a"), ("a", "b", "c"))

    def test_cycle_with_acyclic_prefix_and_tail(self) -> None:
        graph = {"start": ["x"], "x": ["y"], "y": ["x", "tail"]}
        self.assert_cycle(graph, ("x", "y", "x"), ("tail", "x", "y"))

    def test_cycle_reachable_only_through_downstream_node(self) -> None:
        # "a" is left over only because it depends on the cycle; it is not on it.
        graph = {"m": ["n", "a"], "n": ["m"]}
        self.assert_cycle(graph, ("m", "n", "m"), ("a", "m", "n"))

    def test_reported_cycle_is_made_of_real_edges(self) -> None:
        graph = {"a": ["b"], "b": ["c", "d"], "c": ["a"], "d": ["b"]}
        with self.assertRaises(CycleError) as ctx:
            topological_sort(graph)
        cycle = ctx.exception.cycle
        self.assertEqual(cycle[0], cycle[-1])
        for source, target in zip(cycle, cycle[1:]):
            self.assertIn(target, graph[source])
        self.assertEqual(ctx.exception.remaining, ("a", "b", "c", "d"))

    def test_cycle_report_is_deterministic(self) -> None:
        first = {"q": ["p"], "p": ["q"], "r": ["s"], "s": ["r"]}
        second = {"s": ["r"], "r": ["s"], "p": ["q"], "q": ["p"]}
        errors = []
        for graph in (first, second):
            with self.assertRaises(CycleError) as ctx:
                topological_sort(graph)
            errors.append((ctx.exception.cycle, ctx.exception.remaining))
        self.assertEqual(errors[0], errors[1])
        self.assertEqual(errors[0], (("p", "q", "p"), ("p", "q", "r", "s")))

    def test_cycle_error_is_a_value_error(self) -> None:
        with self.assertRaises(ValueError):
            topological_sort({"a": ["a"]})


class TestTopologicalSortInvalidInput(unittest.TestCase):
    def assert_invalid(self, graph: object, message: str) -> None:
        with self.assertRaises(InvalidGraphError) as ctx:
            topological_sort(graph)  # type: ignore[arg-type]
        self.assertIn(message, str(ctx.exception))
        self.assertIsInstance(ctx.exception, TopologicalSortError)
        self.assertIsInstance(ctx.exception, ValueError)

    def test_rejects_non_mapping(self) -> None:
        self.assert_invalid([("a", "b")], "graph must be a mapping, got list")
        self.assert_invalid(None, "graph must be a mapping, got NoneType")

    def test_rejects_non_string_node(self) -> None:
        self.assert_invalid({1: []}, "node name must be a string, got int")

    def test_rejects_empty_or_blank_node(self) -> None:
        self.assert_invalid({"": []}, "node name must be a non-empty string")
        self.assert_invalid({"   ": []}, "node name must be a non-empty string")

    def test_rejects_string_successors(self) -> None:
        self.assert_invalid({"a": "bc"}, "successors of 'a' must be an iterable of names")
        self.assert_invalid({"a": b"bc"}, "successors of 'a' must be an iterable of names")

    def test_rejects_non_iterable_successors(self) -> None:
        self.assert_invalid({"a": None}, "got NoneType")
        self.assert_invalid({"a": 3}, "got int")

    def test_rejects_non_string_successor(self) -> None:
        self.assert_invalid({"a": ["b", 2]}, "successor of 'a' must be a string, got int")

    def test_rejects_blank_successor(self) -> None:
        self.assert_invalid({"a": [""]}, "successor of 'a' must be a non-empty string")


if __name__ == "__main__":
    unittest.main()
