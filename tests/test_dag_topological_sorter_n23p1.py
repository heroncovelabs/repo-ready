import itertools
import unittest

from repo_ready.dag_topological_sorter_n23p1 import (
    CycleError,
    TopologicalSortError,
    topological_sort,
)


class TestTopologicalSortHappyPaths(unittest.TestCase):
    def test_linear_chain(self) -> None:
        edges = [("a", "b"), ("b", "c"), ("c", "d")]
        self.assertEqual(topological_sort(["d", "c", "b", "a"], edges), ("a", "b", "c", "d"))

    def test_independent_nodes_sorted_lexicographically(self) -> None:
        self.assertEqual(topological_sort(["pear", "apple", "fig"]), ("apple", "fig", "pear"))

    def test_lexicographic_tie_breaking_overrides_alphabetical_when_constrained(self) -> None:
        edges = [("z", "a"), ("b", "a")]
        self.assertEqual(topological_sort(["a", "b", "z", "c"], edges), ("b", "c", "z", "a"))

    def test_diamond(self) -> None:
        edges = [("root", "left"), ("root", "right"), ("left", "sink"), ("right", "sink")]
        self.assertEqual(
            topological_sort(["sink", "right", "left", "root"], edges),
            ("root", "left", "right", "sink"),
        )

    def test_newly_ready_node_competes_with_waiting_nodes(self) -> None:
        # After "a" is emitted, "b" becomes ready and must precede waiting "c".
        edges = [("a", "b")]
        self.assertEqual(topological_sort(["c", "b", "a"], edges), ("a", "b", "c"))

    def test_ordering_is_case_sensitive_codepoint_order(self) -> None:
        self.assertEqual(topological_sort(["b", "B", "a", "A"]), ("A", "B", "a", "b"))

    def test_duplicate_edges_are_ignored(self) -> None:
        edges = [("a", "b"), ("a", "b"), ("a", "b")]
        self.assertEqual(topological_sort(["b", "a"], edges), ("a", "b"))

    def test_result_independent_of_input_order(self) -> None:
        nodes = ["a", "b", "c", "d", "e"]
        edges = [("a", "c"), ("b", "c"), ("c", "e"), ("d", "e")]
        expected = topological_sort(nodes, edges)
        self.assertEqual(expected, ("a", "b", "c", "d", "e"))
        for node_perm in itertools.permutations(nodes):
            for edge_perm in itertools.permutations(edges):
                self.assertEqual(topological_sort(node_perm, edge_perm), expected)

    def test_every_edge_respected(self) -> None:
        nodes = [f"n{i:02d}" for i in range(20)]
        edges = [(nodes[i], nodes[j]) for i in range(20) for j in range(i + 1, 20) if (i * j) % 3 == 0]
        order = topological_sort(reversed(nodes), edges)
        index = {node: pos for pos, node in enumerate(order)}
        self.assertEqual(sorted(order), nodes)
        for before, after in edges:
            self.assertLess(index[before], index[after])

    def test_accepts_generators(self) -> None:
        nodes = (name for name in ["b", "a"])
        edges = (edge for edge in [("b", "a")])
        self.assertEqual(topological_sort(nodes, edges), ("b", "a"))

    def test_returns_tuple(self) -> None:
        self.assertIsInstance(topological_sort(["a"]), tuple)


class TestTopologicalSortEdgeCases(unittest.TestCase):
    def test_empty_graph(self) -> None:
        self.assertEqual(topological_sort([]), ())

    def test_single_node(self) -> None:
        self.assertEqual(topological_sort(["only"]), ("only",))

    def test_disconnected_components(self) -> None:
        edges = [("x", "y"), ("b", "a")]
        self.assertEqual(topological_sort(["y", "x", "a", "b"], edges), ("b", "a", "x", "y"))


class TestTopologicalSortCycles(unittest.TestCase):
    def test_self_loop(self) -> None:
        with self.assertRaises(CycleError) as ctx:
            topological_sort(["a", "b"], [("a", "a")])
        self.assertEqual(ctx.exception.cycle, ("a", "a"))
        self.assertEqual(ctx.exception.unresolved, ("a",))
        self.assertEqual(str(ctx.exception), "cycle detected: a -> a")

    def test_two_node_cycle(self) -> None:
        with self.assertRaises(CycleError) as ctx:
            topological_sort(["b", "a"], [("b", "a"), ("a", "b")])
        self.assertEqual(ctx.exception.cycle, ("a", "b", "a"))
        self.assertEqual(ctx.exception.unresolved, ("a", "b"))

    def test_cycle_reported_in_edge_direction_from_smallest_node(self) -> None:
        edges = [("c", "a"), ("a", "b"), ("b", "c")]
        with self.assertRaises(CycleError) as ctx:
            topological_sort(["c", "b", "a"], edges)
        self.assertEqual(ctx.exception.cycle, ("a", "b", "c", "a"))
        self.assertEqual(str(ctx.exception), "cycle detected: a -> b -> c -> a")

    def test_reverse_direction_cycle(self) -> None:
        edges = [("a", "c"), ("c", "b"), ("b", "a")]
        with self.assertRaises(CycleError) as ctx:
            topological_sort(["a", "b", "c"], edges)
        self.assertEqual(ctx.exception.cycle, ("a", "c", "b", "a"))

    def test_unresolved_includes_downstream_but_not_upstream_nodes(self) -> None:
        edges = [("start", "x"), ("x", "y"), ("y", "x"), ("y", "tail")]
        with self.assertRaises(CycleError) as ctx:
            topological_sort(["start", "x", "y", "tail", "free"], edges)
        self.assertEqual(ctx.exception.cycle, ("x", "y", "x"))
        self.assertEqual(ctx.exception.unresolved, ("tail", "x", "y"))

    def test_reported_cycle_consists_of_real_edges(self) -> None:
        edges = [("a", "b"), ("b", "c"), ("c", "d"), ("d", "b"), ("c", "e"), ("e", "a")]
        with self.assertRaises(CycleError) as ctx:
            topological_sort(["a", "b", "c", "d", "e"], edges)
        cycle = ctx.exception.cycle
        self.assertEqual(cycle[0], cycle[-1])
        self.assertEqual(len(set(cycle[:-1])), len(cycle) - 1)
        for before, after in zip(cycle, cycle[1:]):
            self.assertIn((before, after), edges)

    def test_cycle_report_is_deterministic(self) -> None:
        nodes = ["a", "b", "c", "d"]
        edges = [("a", "b"), ("b", "a"), ("c", "d"), ("d", "c")]
        reports = set()
        for edge_perm in itertools.permutations(edges):
            with self.assertRaises(CycleError) as ctx:
                topological_sort(reversed(nodes), edge_perm)
            reports.add((ctx.exception.cycle, ctx.exception.unresolved))
        self.assertEqual(reports, {(("a", "b", "a"), ("a", "b", "c", "d"))})

    def test_cycle_error_is_topological_sort_error(self) -> None:
        self.assertTrue(issubclass(CycleError, TopologicalSortError))
        self.assertTrue(issubclass(TopologicalSortError, ValueError))


class TestTopologicalSortInvalidInput(unittest.TestCase):
    def test_duplicate_node(self) -> None:
        with self.assertRaisesRegex(TopologicalSortError, "duplicate node: 'a'"):
            topological_sort(["a", "b", "a"])

    def test_empty_node_name(self) -> None:
        with self.assertRaisesRegex(TopologicalSortError, "non-empty strings"):
            topological_sort(["a", ""])

    def test_non_string_node(self) -> None:
        for bad in (1, None, ("a",)):
            with self.subTest(bad=bad):
                with self.assertRaisesRegex(TopologicalSortError, "non-empty strings"):
                    topological_sort(["a", bad])  # type: ignore[list-item]

    def test_nodes_given_as_string(self) -> None:
        with self.assertRaisesRegex(TopologicalSortError, "not a string"):
            topological_sort("abc")

    def test_edges_given_as_string(self) -> None:
        with self.assertRaisesRegex(TopologicalSortError, "not a string"):
            topological_sort(["a", "b"], "ab")  # type: ignore[arg-type]

    def test_edge_not_a_pair(self) -> None:
        for bad in (("a",), ("a", "b", "c"), ["a", "b"], "ab"):
            with self.subTest(bad=bad):
                with self.assertRaisesRegex(TopologicalSortError, r"\(before, after\) tuple"):
                    topological_sort(["a", "b", "c"], [bad])  # type: ignore[list-item]

    def test_edge_with_non_string_endpoint(self) -> None:
        with self.assertRaisesRegex(TopologicalSortError, "endpoints must be strings"):
            topological_sort(["a"], [("a", 1)])  # type: ignore[list-item]

    def test_edge_with_unknown_node(self) -> None:
        with self.assertRaisesRegex(TopologicalSortError, "unknown node 'ghost'"):
            topological_sort(["a"], [("a", "ghost")])
        with self.assertRaisesRegex(TopologicalSortError, "unknown node 'ghost'"):
            topological_sort(["a"], [("ghost", "a")])


if __name__ == "__main__":
    unittest.main()
