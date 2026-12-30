import math
import unittest
from dataclasses import FrozenInstanceError

from repo_ready.d30b_table_align_035 import Column, render_table


class TestColumn(unittest.TestCase):
    def test_defaults(self) -> None:
        col = Column("name")
        self.assertEqual((col.name, col.align, col.max_width), ("name", "left", None))

    def test_frozen(self) -> None:
        with self.assertRaises(FrozenInstanceError):
            Column("name").align = "right"  # type: ignore[misc]

    def test_name_must_be_str(self) -> None:
        with self.assertRaises(TypeError):
            Column(1)  # type: ignore[arg-type]

    def test_name_must_not_be_empty(self) -> None:
        with self.assertRaises(ValueError):
            Column("")

    def test_name_rejects_control_characters(self) -> None:
        with self.assertRaises(ValueError):
            Column("a\nb")
        with self.assertRaises(ValueError):
            Column("a\tb")

    def test_align_must_be_str(self) -> None:
        with self.assertRaises(TypeError):
            Column("a", align=["left"])  # type: ignore[arg-type]

    def test_align_must_be_known(self) -> None:
        with self.assertRaises(ValueError):
            Column("a", align="justify")

    def test_max_width_rejects_bool(self) -> None:
        with self.assertRaises(TypeError):
            Column("a", max_width=True)  # type: ignore[arg-type]

    def test_max_width_rejects_non_int(self) -> None:
        with self.assertRaises(TypeError):
            Column("a", max_width=3.0)  # type: ignore[arg-type]

    def test_max_width_must_be_positive(self) -> None:
        with self.assertRaises(ValueError):
            Column("a", max_width=0)
        with self.assertRaises(ValueError):
            Column("a", max_width=-2)


class TestRenderAscii(unittest.TestCase):
    def test_basic_grid(self) -> None:
        cols = [Column("name"), Column("count", align="right")]
        rows = [{"name": "alpha", "count": 3}, {"name": "b", "count": 120}]
        expected = "\n".join(
            [
                "+-------+-------+",
                "| name  | count |",
                "+-------+-------+",
                "| alpha |     3 |",
                "| b     |   120 |",
                "+-------+-------+",
            ]
        )
        self.assertEqual(render_table(cols, rows), expected)

    def test_center_alignment_extra_space_goes_right(self) -> None:
        cols = [Column("x", align="center")]
        out = render_table(cols, [{"x": "ab"}, {"x": "abcd"}])
        self.assertEqual(out.splitlines()[3], "|  ab  |")

    def test_center_alignment_odd_gap(self) -> None:
        cols = [Column("x", align="center")]
        out = render_table(cols, [{"x": "a"}, {"x": "abcd"}])
        self.assertEqual(out.splitlines()[3], "|  a   |")

    def test_empty_rows_render_header_only(self) -> None:
        out = render_table([Column("id")], [])
        self.assertEqual(out, "+----+\n| id |\n+----+\n+----+")

    def test_none_and_bool_cells(self) -> None:
        cols = [Column("a"), Column("b")]
        out = render_table(cols, [{"a": None, "b": True}, {"a": False, "b": None}])
        self.assertIn("|       | true |", out)
        self.assertIn("| false |      |", out)

    def test_float_cell_uses_repr(self) -> None:
        out = render_table([Column("v")], [{"v": 0.5}])
        self.assertIn("| 0.5 |", out)

    def test_int_zero_renders(self) -> None:
        out = render_table([Column("v")], [{"v": 0}])
        self.assertIn("| 0 |", out)

    def test_non_ascii_becomes_question_mark(self) -> None:
        out = render_table([Column("v")], [{"v": "caf\u00e9"}])
        self.assertTrue(out.isascii())
        self.assertIn("| caf? |", out)

    def test_control_whitespace_becomes_space(self) -> None:
        out = render_table([Column("v")], [{"v": "a\nb\tc\r\nd"}])
        self.assertIn("| a b c d |", out)

    def test_other_control_character_rejected(self) -> None:
        with self.assertRaises(ValueError):
            render_table([Column("v")], [{"v": "a\x01b"}])

    def test_del_character_rejected(self) -> None:
        with self.assertRaises(ValueError):
            render_table([Column("v")], [{"v": "a\x7fb"}])

    def test_pipe_not_escaped_in_ascii(self) -> None:
        out = render_table([Column("v")], [{"v": "a|b"}])
        self.assertIn("| a|b |", out)

    def test_no_trailing_newline(self) -> None:
        out = render_table([Column("v")], [{"v": "x"}])
        self.assertFalse(out.endswith("\n"))


class TestRenderMarkdown(unittest.TestCase):
    def test_basic_table_with_alignment_markers(self) -> None:
        cols = [
            Column("name"),
            Column("count", align="right"),
            Column("mid", align="center"),
        ]
        rows = [{"name": "alpha", "count": 3, "mid": "x"}]
        expected = "\n".join(
            [
                "| name  | count | mid |",
                "| :---- | ----: | :-: |",
                "| alpha |     3 |  x  |",
            ]
        )
        self.assertEqual(render_table(cols, rows, style="markdown"), expected)

    def test_separator_minimum_width_three(self) -> None:
        out = render_table([Column("a")], [{"a": "x"}], style="markdown")
        self.assertEqual(out.splitlines()[1], "| :-- |")

    def test_pipe_is_escaped(self) -> None:
        out = render_table([Column("v")], [{"v": "a|b"}], style="markdown")
        self.assertIn("| a\\|b |", out)

    def test_backslash_is_escaped(self) -> None:
        out = render_table([Column("v")], [{"v": "C:\\x"}], style="markdown")
        self.assertIn("| C:\\\\x |", out)

    def test_backslash_before_pipe_is_escaped_both(self) -> None:
        out = render_table([Column("v")], [{"v": "a\\|b"}], style="markdown")
        self.assertIn("a\\\\\\|b", out)

    def test_header_is_escaped(self) -> None:
        out = render_table([Column("a|b")], [], style="markdown")
        self.assertEqual(out.splitlines()[0], "| a\\|b |")

    def test_non_ascii_kept(self) -> None:
        out = render_table([Column("v")], [{"v": "caf\u00e9"}], style="markdown")
        self.assertIn("caf\u00e9", out)

    def test_empty_rows_header_and_separator(self) -> None:
        out = render_table([Column("a"), Column("b")], [], style="markdown")
        self.assertEqual(out, "| a   | b   |\n| :-- | :-- |")


class TestTruncation(unittest.TestCase):
    def test_truncates_with_ellipsis(self) -> None:
        cols = [Column("v", max_width=6)]
        out = render_table(cols, [{"v": "abcdefghij"}])
        self.assertIn("| abc... |", out)

    def test_exact_width_not_truncated(self) -> None:
        cols = [Column("v", max_width=6)]
        out = render_table(cols, [{"v": "abcdef"}])
        self.assertIn("| abcdef |", out)

    def test_max_width_three_has_no_ellipsis(self) -> None:
        out = render_table([Column("v", max_width=3)], [{"v": "abcdef"}])
        self.assertIn("| abc |", out)

    def test_max_width_one_and_two(self) -> None:
        self.assertIn("| a |", render_table([Column("v", max_width=1)], [{"v": "abc"}]))
        self.assertIn("| ab |", render_table([Column("v", max_width=2)], [{"v": "abc"}]))

    def test_truncation_applies_to_markdown(self) -> None:
        out = render_table([Column("v", max_width=4)], [{"v": "abcdef"}], style="markdown")
        self.assertIn("| a... |", out)

    def test_header_not_truncated(self) -> None:
        out = render_table([Column("longheader", max_width=3)], [{"longheader": "x"}])
        self.assertIn("| longheader |", out)

    def test_truncate_before_width_measure(self) -> None:
        cols = [Column("v", max_width=5)]
        out = render_table(cols, [{"v": "abcdefgh"}, {"v": "z"}])
        self.assertEqual(out.splitlines()[1], "| v     |")
        self.assertIn("| ab... |", out)


class TestOrdering(unittest.TestCase):
    def test_input_order_kept_without_sort(self) -> None:
        cols = [Column("k")]
        out = render_table(cols, [{"k": "b"}, {"k": "a"}])
        self.assertLess(out.index("| b"), out.index("| a"))

    def test_sort_by_single_column(self) -> None:
        cols = [Column("k"), Column("v")]
        rows = [{"k": "b", "v": 1}, {"k": "a", "v": 2}]
        out = render_table(cols, rows, sort_by=["k"])
        self.assertLess(out.index("| a"), out.index("| b"))

    def test_sort_by_multiple_columns_and_stable_ties(self) -> None:
        cols = [Column("g"), Column("n")]
        rows = [
            {"g": "y", "n": "2"},
            {"g": "x", "n": "9"},
            {"g": "y", "n": "1"},
            {"g": "x", "n": "9"},
        ]
        out = render_table(cols, rows, sort_by=("g", "n"))
        lines = out.splitlines()[3:-1]
        self.assertEqual(
            [line.split("|")[1].strip() + line.split("|")[2].strip() for line in lines],
            ["x9", "x9", "y1", "y2"],
        )

    def test_sort_is_deterministic_across_calls(self) -> None:
        cols = [Column("k")]
        rows = [{"k": "c"}, {"k": "a"}, {"k": "b"}]
        self.assertEqual(
            render_table(cols, rows, sort_by=["k"]),
            render_table(cols, list(reversed(rows)), sort_by=["k"]),
        )

    def test_sort_does_not_mutate_input(self) -> None:
        rows = [{"k": "b"}, {"k": "a"}]
        render_table([Column("k")], rows, sort_by=["k"])
        self.assertEqual(rows, [{"k": "b"}, {"k": "a"}])


class TestEdgeCases(unittest.TestCase):
    def test_no_rows_no_columns_rejected(self) -> None:
        with self.assertRaises(ValueError):
            render_table([], [])

    def test_columns_must_be_sequence(self) -> None:
        with self.assertRaises(TypeError):
            render_table(Column("a"), [])  # type: ignore[arg-type]

    def test_string_columns_rejected(self) -> None:
        with self.assertRaises(TypeError):
            render_table("ab", [])  # type: ignore[arg-type]

    def test_column_entry_must_be_column(self) -> None:
        with self.assertRaises(TypeError):
            render_table(["name"], [])  # type: ignore[list-item]

    def test_duplicate_column_names_rejected(self) -> None:
        with self.assertRaises(ValueError):
            render_table([Column("a"), Column("a")], [])

    def test_rows_must_be_sequence(self) -> None:
        with self.assertRaises(TypeError):
            render_table([Column("a")], {"a": 1})  # type: ignore[arg-type]

    def test_row_must_be_mapping(self) -> None:
        with self.assertRaises(TypeError):
            render_table([Column("a")], [["x"]])  # type: ignore[list-item]

    def test_row_missing_key_rejected(self) -> None:
        with self.assertRaises(ValueError):
            render_table([Column("a"), Column("b")], [{"a": "x"}])

    def test_row_extra_key_rejected(self) -> None:
        with self.assertRaises(ValueError):
            render_table([Column("a")], [{"a": "x", "zz": 1}])

    def test_row_non_str_key_rejected(self) -> None:
        with self.assertRaises(TypeError):
            render_table([Column("a")], [{"a": "x", 1: "y"}])  # type: ignore[dict-item]

    def test_list_cell_rejected(self) -> None:
        with self.assertRaises(TypeError):
            render_table([Column("a")], [{"a": ["x"]}])

    def test_dict_cell_rejected(self) -> None:
        with self.assertRaises(TypeError):
            render_table([Column("a")], [{"a": {"x": 1}}])

    def test_nan_rejected(self) -> None:
        with self.assertRaises(ValueError):
            render_table([Column("a")], [{"a": math.nan}])

    def test_infinity_rejected(self) -> None:
        with self.assertRaises(ValueError):
            render_table([Column("a")], [{"a": math.inf}])

    def test_huge_int_renders(self) -> None:
        out = render_table([Column("a")], [{"a": 10**40}])
        self.assertIn(str(10**40), out)

    def test_too_large_int_rejected_cleanly(self) -> None:
        with self.assertRaises(ValueError):
            render_table([Column("a")], [{"a": 10**5000}])

    def test_unknown_style_rejected(self) -> None:
        with self.assertRaises(ValueError):
            render_table([Column("a")], [], style="html")

    def test_style_must_be_str(self) -> None:
        with self.assertRaises(TypeError):
            render_table([Column("a")], [], style=1)  # type: ignore[arg-type]

    def test_sort_by_unknown_column_rejected(self) -> None:
        with self.assertRaises(ValueError):
            render_table([Column("a")], [], sort_by=["b"])

    def test_sort_by_empty_rejected(self) -> None:
        with self.assertRaises(ValueError):
            render_table([Column("a")], [], sort_by=[])

    def test_sort_by_non_str_entry_rejected(self) -> None:
        with self.assertRaises(TypeError):
            render_table([Column("a")], [], sort_by=[0])  # type: ignore[list-item]

    def test_sort_by_must_be_sequence(self) -> None:
        with self.assertRaises(TypeError):
            render_table([Column("a")], [], sort_by="a")  # type: ignore[arg-type]

    def test_empty_string_cell_is_blank(self) -> None:
        out = render_table([Column("a")], [{"a": ""}])
        self.assertEqual(out.splitlines()[3], "|   |")


if __name__ == "__main__":
    unittest.main()
