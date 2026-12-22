import unittest

from repo_ready.dag_topological_sorter import (
    CycleError,
    DagError,
    topological_sort,
)


class TestTopologicalSort(unittest.TestCase):
    def test_empty(self) -> None:
        self.assertEqual(topological_sort([]), [])

    def test_isolated_sorted(self) -> None:
        self.assertEqual(topological_sort(["c", "a", "b"]), ["a", "b", "c"])

    def test_chain(self) -> None:
        self.assertEqual(
            topological_sort(["a", "b", "c"], [("c", "b"), ("b", "a")]),
            ["c", "b", "a"],
        )

    def test_tie_break(self) -> None:
        edges = [("z", "m"), ("a", "m")]
        self.assertEqual(topological_sort(["m", "z", "a", "b"], edges), ["a", "b", "z", "m"])

    def test_edge_only_nodes_and_duplicates(self) -> None:
        self.assertEqual(
            topological_sort(["a", "a"], [("a", "b"), ("a", "b")]), ["a", "b"]
        )

    def test_input_order_independent(self) -> None:
        e = [("d", "a"), ("b", "c"), ("a", "c")]
        self.assertEqual(
            topological_sort("abcd", e), topological_sort("dcba", reversed(e))
        )
        self.assertEqual(topological_sort("abcd", e), ["b", "d", "a", "c"])

    def test_cycle(self) -> None:
        with self.assertRaises(CycleError) as ctx:
            topological_sort(["x", "a", "b", "c"], [("a", "b"), ("b", "c"), ("c", "b")])
        self.assertEqual(ctx.exception.cycle, ["b", "c", "b"])
        self.assertEqual(ctx.exception.remaining, ["b", "c"])
        self.assertIn("b -> c -> b", str(ctx.exception))

    def test_self_loop(self) -> None:
        with self.assertRaises(CycleError) as ctx:
            topological_sort(["a"], [("a", "a")])
        self.assertEqual(ctx.exception.cycle, ["a", "a"])

    def test_downstream_of_cycle_not_in_cycle(self) -> None:
        with self.assertRaises(CycleError) as ctx:
            topological_sort([], [("a", "b"), ("b", "a"), ("b", "z")])
        self.assertEqual(ctx.exception.cycle, ["a", "b", "a"])
        self.assertEqual(ctx.exception.remaining, ["a", "b", "z"])

    def test_cycle_is_dag_error(self) -> None:
        self.assertTrue(issubclass(CycleError, DagError))

    def test_invalid_input(self) -> None:
        for nodes, edges in [
            ([""], []),
            ([1], []),
            (["a"], [("a", "")]),
            (["a"], [("a", None)]),
            (["a"], [("a",)]),
            (["a"], [["a", "b"]]),
            (["a"], [("a", "b", "c")]),
        ]:
            with self.subTest(nodes=nodes, edges=edges):
                with self.assertRaises(DagError):
                    topological_sort(nodes, edges)  # type: ignore[arg-type]


if __name__ == "__main__":
    unittest.main()
