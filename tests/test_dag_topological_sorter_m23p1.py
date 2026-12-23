import itertools
import unittest

from repo_ready.dag_topological_sorter_m23p1 import (
    CycleError,
    TopologicalSortError,
    topological_sort,
)


class TestTopologicalSortHappyPaths(unittest.TestCase):
    def test_empty_graph(self) -> None:
        self.assertEqual(topological_sort([]), ())

    def test_isolated_nodes_are_sorted_lexicographically(self) -> None:
        self.assertEqual(topological_sort([], nodes=["c", "a", "b"]), ("a", "b", "c"))

    def test_chain(self) -> None:
        edges = [("c", "d"), ("a", "b"), ("b", "c")]
        self.assertEqual(topological_sort(edges), ("a", "b", "c", "d"))

    def test_edge_direction_overrides_name_order(self) -> None:
        self.assertEqual(topological_sort([("z", "a")]), ("z", "a"))

    def test_lexicographic_tie_breaking_among_ready_nodes(self) -> None:
        edges = [("root", "b"), ("root", "a"), ("root", "c"), ("a", "z")]
        self.assertEqual(
            topological_sort(edges), ("root", "a", "b", "c", "z")
        )

    def test_newly_ready_node_competes_with_waiting_nodes(self) -> None:
        # "b" becomes ready after "a" and must precede the waiting "c".
        edges = [("a", "b")]
        self.assertEqual(
            topological_sort(edges, nodes=["c"]), ("a", "b", "c")
        )

    def test_diamond(self) -> None:
        edges = [("a", "c"), ("a", "b"), ("b", "d"), ("c", "d")]
        self.assertEqual(topological_sort(edges), ("a", "b", "c", "d"))

    def test_extra_nodes_are_merged_with_edge_nodes(self) -> None:
        edges = [("b", "d")]
        self.assertEqual(
            topological_sort(edges, nodes=["a", "d", "c"]), ("a", "b", "c", "d")
        )

    def test_ordering_is_case_sensitive_codepoint_order(self) -> None:
        self.assertEqual(topological_sort([], nodes=["b", "B", "a"]), ("B", "a", "b"))

    def test_duplicate_edges_and_nodes_are_ignored(self) -> None:
        edges = [("a", "b"), ("a", "b"), ("b", "c")]
        self.assertEqual(
            topological_sort(edges, nodes=["a", "a", "c"]), ("a", "b", "c")
        )

    def test_accepts_generators(self) -> None:
        edges = ((f"n{i}", f"n{i + 1}") for i in range(3))
        nodes = (name for name in ["x"])
        self.assertEqual(
            topological_sort(edges, nodes), ("n0", "n1", "n2", "n3", "x")
        )

    def test_output_is_independent_of_input_order(self) -> None:
        edges = [("a", "c"), ("b", "c"), ("c", "e"), ("d", "e"), ("f", "a")]
        expected = ("b", "d", "f", "a", "c", "e")
        for permutation in itertools.permutations(edges):
            with self.subTest(permutation=permutation):
                self.assertEqual(topological_sort(permutation), expected)

    def test_every_edge_is_respected(self) -> None:
        edges = [
            ("build", "test"),
            ("lint", "test"),
            ("test", "package"),
            ("docs", "package"),
            ("package", "release"),
            ("lint", "docs"),
        ]
        order = topological_sort(edges)
        position = {node: index for index, node in enumerate(order)}
        for before, after in edges:
            self.assertLess(position[before], position[after])
        self.assertEqual(
            order, ("build", "lint", "docs", "test", "package", "release")
        )


class TestTopologicalSortCycles(unittest.TestCase):
    def test_self_loop(self) -> None:
        with self.assertRaises(CycleError) as ctx:
            topological_sort([("a", "a")], nodes=["b"])
        self.assertEqual(ctx.exception.cycle, ("a", "a"))
        self.assertEqual(ctx.exception.ordered, ("b",))
        self.assertEqual(ctx.exception.remaining, ("a",))
        self.assertEqual(str(ctx.exception), "graph contains a cycle: a -> a")

    def test_two_node_cycle(self) -> None:
        with self.assertRaises(CycleError) as ctx:
            topological_sort([("b", "a"), ("a", "b")])
        self.assertEqual(ctx.exception.cycle, ("a", "b", "a"))
        self.assertEqual(ctx.exception.ordered, ())

    def test_cycle_follows_edge_direction_from_smallest_node(self) -> None:
        edges = [("c", "b"), ("b", "a"), ("a", "c")]
        with self.assertRaises(CycleError) as ctx:
            topological_sort(edges)
        self.assertEqual(ctx.exception.cycle, ("a", "c", "b", "a"))
        self.assertEqual(
            str(ctx.exception), "graph contains a cycle: a -> c -> b -> a"
        )

    def test_reports_partial_order_and_blocked_nodes(self) -> None:
        edges = [
            ("start", "x"),
            ("x", "y"),
            ("y", "x"),
            ("y", "after"),
            ("start", "free"),
        ]
        with self.assertRaises(CycleError) as ctx:
            topological_sort(edges)
        error = ctx.exception
        self.assertEqual(error.cycle, ("x", "y", "x"))
        self.assertEqual(error.ordered, ("start", "free"))
        # Downstream nodes are blocked but are not part of the cycle.
        self.assertEqual(error.remaining, ("after", "x", "y"))

    def test_cycle_reached_only_through_blocked_node(self) -> None:
        # "a" is blocked by the cycle but is not on it; the reported cycle
        # must still be a real cycle.
        edges = [("q", "p"), ("p", "q"), ("p", "a")]
        with self.assertRaises(CycleError) as ctx:
            topological_sort(edges)
        self.assertEqual(ctx.exception.cycle, ("p", "q", "p"))
        self.assertEqual(ctx.exception.remaining, ("a", "p", "q"))

    def test_multiple_cycles_report_is_deterministic(self) -> None:
        edges = [("m", "n"), ("n", "m"), ("b", "c"), ("c", "b")]
        cycles = set()
        for permutation in itertools.permutations(edges):
            with self.assertRaises(CycleError) as ctx:
                topological_sort(permutation)
            cycles.add(ctx.exception.cycle)
        self.assertEqual(cycles, {("b", "c", "b")})

    def test_reported_cycle_consists_of_real_edges(self) -> None:
        edges = [("a", "b"), ("b", "c"), ("c", "d"), ("d", "b"), ("c", "a")]
        with self.assertRaises(CycleError) as ctx:
            topological_sort(edges)
        cycle = ctx.exception.cycle
        self.assertEqual(cycle[0], cycle[-1])
        for before, after in zip(cycle, cycle[1:]):
            self.assertIn((before, after), edges)
        self.assertEqual(cycle, ("a", "b", "c", "a"))

    def test_cycle_error_is_a_topological_sort_error(self) -> None:
        self.assertTrue(issubclass(CycleError, TopologicalSortError))
        self.assertTrue(issubclass(TopologicalSortError, ValueError))


class TestTopologicalSortInvalidInput(unittest.TestCase):
    def test_rejects_non_string_node(self) -> None:
        with self.assertRaisesRegex(TopologicalSortError, "must be strings, got int"):
            topological_sort([], nodes=[1])  # type: ignore[list-item]

    def test_rejects_empty_node_name(self) -> None:
        for name in ["", "   "]:
            with self.subTest(name=name):
                with self.assertRaisesRegex(TopologicalSortError, "non-empty"):
                    topological_sort([], nodes=[name])

    def test_rejects_non_string_edge_endpoint(self) -> None:
        with self.assertRaisesRegex(TopologicalSortError, "got NoneType"):
            topological_sort([("a", None)])  # type: ignore[list-item]

    def test_rejects_empty_edge_endpoint(self) -> None:
        with self.assertRaisesRegex(TopologicalSortError, "non-empty"):
            topological_sort([("", "a")])

    def test_rejects_malformed_edges(self) -> None:
        for edge in [("a",), ("a", "b", "c"), ["a", "b"], "ab", None]:
            with self.subTest(edge=edge):
                with self.assertRaisesRegex(
                    TopologicalSortError, r"\(before, after\) tuples"
                ):
                    topological_sort([edge])  # type: ignore[list-item]


if __name__ == "__main__":
    unittest.main()
