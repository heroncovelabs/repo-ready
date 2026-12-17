import itertools
import unittest

from repo_ready.dep_graph_mermaid import render_mermaid_graph


def cycle_lines(output: str) -> list[str]:
    return [line.strip() for line in output.splitlines() if line.strip().startswith("%% cycle")]


class TestRendering(unittest.TestCase):
    def test_simple_chain(self) -> None:
        self.assertEqual(
            render_mermaid_graph([("app", "lib"), ("lib", "core")]),
            "flowchart LR\n"
            '    app["app"]\n'
            '    core["core"]\n'
            '    lib["lib"]\n'
            "    app --> lib\n"
            "    lib --> core\n"
            "    %% cycles: none\n",
        )

    def test_empty_edges(self) -> None:
        self.assertEqual(render_mermaid_graph([]), "flowchart LR\n    %% cycles: none\n")
        self.assertEqual(render_mermaid_graph((), direction="TB"), "flowchart TB\n    %% cycles: none\n")

    def test_direction_is_normalized(self) -> None:
        for direction in ("TB", "TD", "BT", "LR", "RL", "td"):
            output = render_mermaid_graph([("a", "b")], direction=direction)
            self.assertEqual(output.splitlines()[0], f"flowchart {direction.upper()}")

    def test_duplicate_edges_and_whitespace_are_collapsed(self) -> None:
        output = render_mermaid_graph([("a", "b"), (" a ", "b\t"), ("a", "b")])
        self.assertEqual(output.count("a --> b"), 1)
        self.assertEqual(output.count('a["a"]'), 1)

    def test_list_edges_are_accepted(self) -> None:
        self.assertEqual(
            render_mermaid_graph([["a", "b"]]),  # type: ignore[list-item]
            render_mermaid_graph([("a", "b")]),
        )


class TestSanitizing(unittest.TestCase):
    def test_unsafe_names_get_safe_ids_and_escaped_labels(self) -> None:
        output = render_mermaid_graph([("@scope/pkg-a", 'my "lib"<v2>#1')])
        self.assertIn('    n__scope_pkg_a["@scope/pkg-a"]\n', output)
        self.assertIn('    my__lib__v2__1["my #quot;lib#quot;#lt;v2#gt;#35;1"]\n', output)
        self.assertIn("    n__scope_pkg_a --> my__lib__v2__1\n", output)

    def test_digit_leading_reserved_and_unicode_names(self) -> None:
        output = render_mermaid_graph([("1st", "end"), ("End", "naïve")])
        self.assertIn('n_1st["1st"]', output)
        self.assertIn('n_end["end"]', output)
        self.assertIn('n_End["End"]', output)
        self.assertIn('na_ve["naïve"]', output)

    def test_colliding_ids_are_disambiguated(self) -> None:
        output = render_mermaid_graph([("a-b", "a.b"), ("a_b", "a b")])
        self.assertIn('a_b["a b"]', output)
        self.assertIn('a_b_2["a-b"]', output)
        self.assertIn('a_b_3["a.b"]', output)
        self.assertIn('a_b_4["a_b"]', output)
        self.assertIn("a_b_2 --> a_b_3", output)
        self.assertIn("a_b_4 --> a_b", output)

    def test_suffix_does_not_clash_with_existing_id(self) -> None:
        output = render_mermaid_graph([("a_b_2", "a-b"), ("a.b", "x")])
        ids = [line.split("[", 1)[0].strip() for line in output.splitlines() if '["' in line]
        self.assertEqual(len(ids), len(set(ids)))

    def test_control_characters_cannot_break_lines(self) -> None:
        output = render_mermaid_graph([("evil\nflowchart TB", "b\r\x00c")])
        self.assertIn('["evil flowchart TB"]', output)
        self.assertIn('["b c"]', output)
        lines = output.splitlines()
        self.assertEqual(lines[0], "flowchart LR")
        self.assertTrue(all(line.startswith("    ") for line in lines[1:]))
        self.assertEqual(len(lines), 5)


class TestCycles(unittest.TestCase):
    def test_two_node_cycle(self) -> None:
        output = render_mermaid_graph([("b", "a"), ("a", "b"), ("b", "c")])
        self.assertIn("    class a,b cycle;\n", output)
        self.assertEqual(cycle_lines(output), ["%% cycles: 1", "%% cycle 1: a, b"])

    def test_self_loop_is_a_cycle(self) -> None:
        output = render_mermaid_graph([("a", "a"), ("a", "b")])
        self.assertIn("a --> a", output)
        self.assertEqual(cycle_lines(output), ["%% cycles: 1", "%% cycle 1: a"])

    def test_multiple_cycles_are_sorted(self) -> None:
        edges = [("z", "y"), ("y", "z"), ("c", "d"), ("d", "e"), ("e", "c"), ("e", "z"), ("q", "c")]
        self.assertEqual(
            cycle_lines(render_mermaid_graph(edges)),
            ["%% cycles: 2", "%% cycle 1: c, d, e", "%% cycle 2: y, z"],
        )

    def test_diamond_is_acyclic(self) -> None:
        output = render_mermaid_graph([("a", "b"), ("a", "c"), ("b", "d"), ("c", "d")])
        self.assertEqual(cycle_lines(output), ["%% cycles: none"])
        self.assertNotIn("classDef cycle", output)

    def test_cycle_labels_are_escaped(self) -> None:
        output = render_mermaid_graph([('x"\ny', "b"), ("b", 'x"\ny')])
        self.assertEqual(cycle_lines(output)[1], "%% cycle 1: b, x#quot; y")

    def test_deep_chain_does_not_hit_recursion_limit(self) -> None:
        size = 5000
        edges = [(f"n{i}", f"n{i + 1}") for i in range(size)]
        edges.append((f"n{size}", "n0"))
        lines = cycle_lines(render_mermaid_graph(edges))
        self.assertEqual(lines[0], "%% cycles: 1")
        self.assertEqual(len(lines[1].split(": ", 1)[1].split(", ")), size + 1)


class TestHighlight(unittest.TestCase):
    def test_highlight_known_nodes_and_ignore_unknown(self) -> None:
        output = render_mermaid_graph(
            [("a", "b"), ("b", "c")], highlight_nodes=["c", "missing", " a "]
        )
        self.assertIn("    classDef highlight", output)
        self.assertIn("    class a,c highlight;\n", output)
        self.assertNotIn("missing", output)

    def test_no_highlight_section_without_matches(self) -> None:
        output = render_mermaid_graph([("a", "b")], highlight_nodes=("zzz",))
        self.assertNotIn("highlight", output)

    def test_highlight_follows_cycle_class(self) -> None:
        output = render_mermaid_graph([("a", "b"), ("b", "a")], highlight_nodes=["a"])
        self.assertLess(output.index("class a,b cycle;"), output.index("class a highlight;"))


class TestDeterminism(unittest.TestCase):
    def test_output_is_independent_of_edge_order(self) -> None:
        edges = [("a", "b"), ("b", "c"), ("c", "a"), ("x-y", "x_y"), ("c", "d")]
        outputs = {render_mermaid_graph(list(perm)) for perm in itertools.permutations(edges)}
        self.assertEqual(len(outputs), 1)

    def test_repeated_calls_are_identical(self) -> None:
        edges = [("b", "a"), ("a", "b"), ("1", "end")]
        self.assertEqual(
            render_mermaid_graph(edges, highlight_nodes=["end"]),
            render_mermaid_graph(edges, highlight_nodes=["end"]),
        )


class TestErrors(unittest.TestCase):
    def test_invalid_direction(self) -> None:
        for direction in ("", "UP", "LR ", None):
            with self.assertRaises(ValueError):
                render_mermaid_graph([("a", "b")], direction=direction)  # type: ignore[arg-type]

    def test_edges_must_be_a_sequence_of_pairs(self) -> None:
        for edges in ("ab", None, {("a", "b")}, [("a",)], [("a", "b", "c")], ["ab"], [None]):
            with self.assertRaises(TypeError):
                render_mermaid_graph(edges)  # type: ignore[arg-type]

    def test_node_names_must_be_non_blank_strings(self) -> None:
        with self.assertRaises(TypeError):
            render_mermaid_graph([("a", 1)])  # type: ignore[list-item]
        with self.assertRaises(TypeError):
            render_mermaid_graph([(b"a", "b")])  # type: ignore[list-item]
        for edge in (("", "b"), ("a", "   ")):
            with self.assertRaises(ValueError):
                render_mermaid_graph([edge])

    def test_highlight_nodes_validation(self) -> None:
        with self.assertRaises(TypeError):
            render_mermaid_graph([("a", "b")], highlight_nodes="a")
        with self.assertRaises(TypeError):
            render_mermaid_graph([("a", "b")], highlight_nodes=[1])  # type: ignore[list-item]
        with self.assertRaises(ValueError):
            render_mermaid_graph([("a", "b")], highlight_nodes=[" "])

    def test_error_messages_do_not_echo_values(self) -> None:
        secret = "token-ghp_SECRET"
        with self.assertRaises(TypeError) as ctx:
            render_mermaid_graph([(secret, 42)])  # type: ignore[list-item]
        self.assertNotIn(secret, str(ctx.exception))
        self.assertIn("edge 0 target", str(ctx.exception))


if __name__ == "__main__":
    unittest.main()
