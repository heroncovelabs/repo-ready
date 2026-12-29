import math
import unittest

from repo_ready.d29a_table_align_205 import (
    Column,
    escape_cell,
    format_cell,
    render_table,
)


class TestColumn(unittest.TestCase):
    def test_defaults(self) -> None:
        col = Column("k", "Header")
        self.assertEqual(col.align, "left")
        self.assertIsNone(col.max_width)

    def test_rejects_empty_key(self) -> None:
        with self.assertRaises(ValueError):
            Column("", "H")

    def test_rejects_blank_header(self) -> None:
        with self.assertRaises(ValueError):
            Column("k", "   ")

    def test_rejects_non_str_header(self) -> None:
        with self.assertRaises(TypeError):
            Column("k", 5)  # type: ignore[arg-type]

    def test_rejects_unknown_align(self) -> None:
        with self.assertRaises(ValueError):
            Column("k", "H", "justify")  # type: ignore[arg-type]

    def test_rejects_non_str_align(self) -> None:
        with self.assertRaises(ValueError):
            Column("k", "H", ["left"])  # type: ignore[arg-type]

    def test_rejects_bool_max_width(self) -> None:
        with self.assertRaises(TypeError):
            Column("k", "H", max_width=True)  # type: ignore[arg-type]

    def test_rejects_float_max_width(self) -> None:
        with self.assertRaises(TypeError):
            Column("k", "H", max_width=5.0)  # type: ignore[arg-type]

    def test_rejects_zero_max_width(self) -> None:
        with self.assertRaises(ValueError):
            Column("k", "H", max_width=0)

    def test_accepts_min_max_width(self) -> None:
        self.assertEqual(Column("k", "H", max_width=1).max_width, 1)

    def test_is_frozen(self) -> None:
        col = Column("k", "H")
        with self.assertRaises(AttributeError):
            col.key = "other"  # type: ignore[misc]


class TestFormatCell(unittest.TestCase):
    def test_none_is_empty(self) -> None:
        self.assertEqual(format_cell(None), "")

    def test_bool_before_int(self) -> None:
        self.assertEqual(format_cell(True), "true")
        self.assertEqual(format_cell(False), "false")

    def test_int(self) -> None:
        self.assertEqual(format_cell(-42), "-42")

    def test_float_repr(self) -> None:
        self.assertEqual(format_cell(1.5), "1.5")

    def test_str_passthrough(self) -> None:
        self.assertEqual(format_cell("abc"), "abc")

    def test_rejects_nan(self) -> None:
        with self.assertRaises(ValueError):
            format_cell(math.nan)

    def test_rejects_infinity(self) -> None:
        with self.assertRaises(ValueError):
            format_cell(math.inf)

    def test_rejects_list(self) -> None:
        with self.assertRaises(TypeError):
            format_cell([1, 2])

    def test_rejects_dict(self) -> None:
        with self.assertRaises(TypeError):
            format_cell({"a": 1})

    def test_rejects_set(self) -> None:
        with self.assertRaises(TypeError):
            format_cell({1})


class TestEscapeCell(unittest.TestCase):
    def test_markdown_escapes_pipe_and_backslash(self) -> None:
        self.assertEqual(escape_cell("a|b\\c", "markdown"), "a\\|b\\\\c")

    def test_ascii_keeps_pipe(self) -> None:
        self.assertEqual(escape_cell("a|b", "ascii"), "a|b")

    def test_newlines_and_tabs_become_spaces(self) -> None:
        self.assertEqual(escape_cell("a\nb\rc\td"), "a b c d")

    def test_control_chars_become_question_mark(self) -> None:
        self.assertEqual(escape_cell("a\x01b\x7fc"), "a?b?c")

    def test_ascii_replaces_non_ascii(self) -> None:
        self.assertEqual(escape_cell("café", "ascii"), "caf?")

    def test_markdown_keeps_non_ascii(self) -> None:
        self.assertEqual(escape_cell("café", "markdown"), "café")

    def test_truncation_with_ellipsis(self) -> None:
        self.assertEqual(escape_cell("abcdefghij", "markdown", 6), "abc...")

    def test_truncation_at_three_has_no_ellipsis(self) -> None:
        self.assertEqual(escape_cell("abcdef", "markdown", 3), "abc")

    def test_truncation_below_three(self) -> None:
        self.assertEqual(escape_cell("abcdef", "markdown", 2), "ab")

    def test_no_truncation_when_fits(self) -> None:
        self.assertEqual(escape_cell("abcdef", "markdown", 6), "abcdef")

    def test_escape_sequence_not_split(self) -> None:
        # "a|b|c" escapes to "a\|b\|c"; with width 5 the target before the
        # ellipsis is 2, so "a" fits but the 2-char "\|" escape does not.
        self.assertEqual(escape_cell("a|b|c", "markdown", 5), "a...")

    def test_rejects_non_str_text(self) -> None:
        with self.assertRaises(TypeError):
            escape_cell(5)  # type: ignore[arg-type]

    def test_rejects_unknown_fmt(self) -> None:
        with self.assertRaises(ValueError):
            escape_cell("x", "html")

    def test_rejects_non_str_fmt(self) -> None:
        with self.assertRaises(TypeError):
            escape_cell("x", None)  # type: ignore[arg-type]

    def test_rejects_bool_max_width(self) -> None:
        with self.assertRaises(TypeError):
            escape_cell("x", "markdown", True)  # type: ignore[arg-type]

    def test_rejects_zero_max_width(self) -> None:
        with self.assertRaises(ValueError):
            escape_cell("x", "markdown", 0)


COLS = [
    Column("name", "Name"),
    Column("score", "Score", align="right"),
    Column("state", "State", align="center"),
]


class TestRenderMarkdown(unittest.TestCase):
    def test_happy_path_exact_output(self) -> None:
        rows = [
            {"name": "alpha", "score": 94, "state": "ok"},
            {"name": "b", "score": 7, "state": "fail"},
        ]
        expected = "\n".join(
            [
                "| Name  | Score | State |",
                "| :---- | ----: | :---: |",
                "| alpha |    94 |  ok   |",
                "| b     |     7 | fail  |",
            ]
        )
        self.assertEqual(render_table(COLS, rows), expected)

    def test_empty_rows_renders_header_only(self) -> None:
        self.assertEqual(
            render_table([Column("k", "Key")], []),
            "| Key |\n| :-- |",
        )

    def test_markdown_is_default_format(self) -> None:
        cols = [Column("k", "Key")]
        self.assertEqual(
            render_table(cols, [{"k": "v"}]),
            render_table(cols, [{"k": "v"}], fmt="markdown"),
        )

    def test_min_width_three_for_separator(self) -> None:
        out = render_table([Column("k", "x")], [{"k": ""}])
        self.assertEqual(out.splitlines()[1], "| :-- |")

    def test_pipe_in_cell_is_escaped(self) -> None:
        out = render_table([Column("k", "K")], [{"k": "a|b"}])
        self.assertIn("| a\\|b |", out)

    def test_none_cell_is_blank(self) -> None:
        out = render_table([Column("k", "K")], [{"k": None}])
        self.assertEqual(out.splitlines()[-1], "|     |")

    def test_no_trailing_newline(self) -> None:
        self.assertFalse(render_table(COLS, []).endswith("\n"))

    def test_column_width_respects_max_width(self) -> None:
        cols = [Column("k", "K", max_width=5)]
        out = render_table(cols, [{"k": "abcdefghijkl"}])
        self.assertEqual(out.splitlines()[-1], "| ab... |")

    def test_header_is_truncated_too(self) -> None:
        cols = [Column("k", "VeryLongHeader", max_width=6)]
        out = render_table(cols, [{"k": "x"}])
        self.assertEqual(out.splitlines()[0], "| Ver... |")

    def test_bool_and_float_cells(self) -> None:
        cols = [Column("b", "B"), Column("f", "F")]
        out = render_table(cols, [{"b": True, "f": 0.25}])
        self.assertEqual(out.splitlines()[-1], "| true | 0.25 |")


class TestRenderAscii(unittest.TestCase):
    def test_exact_output(self) -> None:
        cols = [Column("n", "Name"), Column("v", "Val", align="right")]
        out = render_table(cols, [{"n": "ab", "v": 3}], fmt="ascii")
        expected = "\n".join(
            [
                "+------+-----+",
                "| Name | Val |",
                "+------+-----+",
                "| ab   |   3 |",
                "+------+-----+",
            ]
        )
        self.assertEqual(out, expected)

    def test_empty_rows(self) -> None:
        out = render_table([Column("k", "K")], [], fmt="ascii")
        self.assertEqual(out, "+---+\n| K |\n+---+\n+---+")

    def test_non_ascii_replaced(self) -> None:
        out = render_table([Column("k", "K")], [{"k": "é"}], fmt="ascii")
        self.assertIn("| ? |", out)
        self.assertTrue(out.isascii())

    def test_center_alignment(self) -> None:
        cols = [Column("k", "KKKKK", align="center")]
        out = render_table(cols, [{"k": "x"}], fmt="ascii")
        self.assertEqual(out.splitlines()[3], "|   x   |")

    def test_rejects_unknown_fmt(self) -> None:
        with self.assertRaises(ValueError):
            render_table([Column("k", "K")], [], fmt="html")


class TestOrderingAndSorting(unittest.TestCase):
    def test_input_order_preserved_by_default(self) -> None:
        cols = [Column("k", "K")]
        out = render_table(cols, [{"k": "b"}, {"k": "a"}])
        self.assertEqual([l for l in out.splitlines()[2:]], ["| b   |", "| a   |"])

    def test_sort_by_column(self) -> None:
        cols = [Column("k", "K"), Column("v", "V")]
        rows = [{"k": "b", "v": 1}, {"k": "a", "v": 2}, {"k": "c", "v": 3}]
        out = render_table(cols, rows, sort_by="k")
        self.assertEqual(
            [l.split("|")[1].strip() for l in out.splitlines()[2:]],
            ["a", "b", "c"],
        )

    def test_sort_is_stable(self) -> None:
        cols = [Column("k", "K"), Column("v", "V")]
        rows = [{"k": "x", "v": 1}, {"k": "x", "v": 2}, {"k": "a", "v": 3}]
        out = render_table(cols, rows, sort_by="k")
        self.assertEqual(
            [l.split("|")[2].strip() for l in out.splitlines()[2:]],
            ["3", "1", "2"],
        )

    def test_sort_is_deterministic(self) -> None:
        cols = [Column("k", "K")]
        rows = [{"k": "b"}, {"k": "a"}]
        self.assertEqual(
            render_table(cols, rows, sort_by="k"),
            render_table(cols, rows, sort_by="k"),
        )

    def test_sort_by_unknown_column(self) -> None:
        with self.assertRaises(ValueError):
            render_table([Column("k", "K")], [], sort_by="zz")

    def test_sort_by_non_str(self) -> None:
        with self.assertRaises(TypeError):
            render_table([Column("k", "K")], [], sort_by=0)  # type: ignore[arg-type]

    def test_input_rows_not_mutated(self) -> None:
        rows = [{"k": "b"}, {"k": "a"}]
        render_table([Column("k", "K")], rows, sort_by="k")
        self.assertEqual(rows, [{"k": "b"}, {"k": "a"}])


class TestInvalidInput(unittest.TestCase):
    def test_no_columns(self) -> None:
        with self.assertRaises(ValueError):
            render_table([], [])

    def test_columns_not_sequence(self) -> None:
        with self.assertRaises(TypeError):
            render_table(None, [])  # type: ignore[arg-type]

    def test_columns_is_str(self) -> None:
        with self.assertRaises(TypeError):
            render_table("abc", [])  # type: ignore[arg-type]

    def test_column_not_column_object(self) -> None:
        with self.assertRaises(TypeError):
            render_table(["k"], [])  # type: ignore[list-item]

    def test_duplicate_column_keys(self) -> None:
        with self.assertRaises(ValueError):
            render_table([Column("k", "A"), Column("k", "B")], [])

    def test_rows_not_sequence(self) -> None:
        with self.assertRaises(TypeError):
            render_table([Column("k", "K")], None)  # type: ignore[arg-type]

    def test_rows_is_mapping(self) -> None:
        with self.assertRaises(TypeError):
            render_table([Column("k", "K")], {"k": "v"})  # type: ignore[arg-type]

    def test_rows_is_str(self) -> None:
        with self.assertRaises(TypeError):
            render_table([Column("k", "K")], "abc")  # type: ignore[arg-type]

    def test_row_not_mapping(self) -> None:
        with self.assertRaises(TypeError):
            render_table([Column("k", "K")], [["v"]])  # type: ignore[list-item]

    def test_row_missing_key(self) -> None:
        with self.assertRaises(ValueError):
            render_table([Column("k", "K"), Column("j", "J")], [{"k": "v"}])

    def test_row_extra_key(self) -> None:
        with self.assertRaises(ValueError):
            render_table([Column("k", "K")], [{"k": "v", "z": 1}])

    def test_row_non_str_key_is_extra(self) -> None:
        with self.assertRaises(ValueError):
            render_table([Column("k", "K")], [{"k": "v", 1: "x"}])

    def test_cell_unsupported_type(self) -> None:
        with self.assertRaises(TypeError):
            render_table([Column("k", "K")], [{"k": [1]}])

    def test_cell_nan(self) -> None:
        with self.assertRaises(ValueError):
            render_table([Column("k", "K")], [{"k": math.nan}])

    def test_cell_huge_int_is_ok(self) -> None:
        out = render_table([Column("k", "K")], [{"k": 10**30}])
        self.assertIn(str(10**30), out)

    def test_error_in_later_row_raises(self) -> None:
        with self.assertRaises(TypeError):
            render_table([Column("k", "K")], [{"k": "ok"}, {"k": set()}])


if __name__ == "__main__":
    unittest.main()
