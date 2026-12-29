import unittest

from repo_ready.d29a_table_align_185 import (
    ELLIPSIS,
    MIN_COLUMN_WIDTH,
    Alignment,
    Column,
    escape_cell,
    format_table,
    truncate_text,
)


class TestColumn(unittest.TestCase):
    def test_defaults(self) -> None:
        col = Column("name")
        self.assertEqual(col.align, Alignment.LEFT)
        self.assertIsNone(col.max_width)

    def test_rejects_non_str_header(self) -> None:
        with self.assertRaises(TypeError):
            Column(1)  # type: ignore[arg-type]

    def test_rejects_non_alignment(self) -> None:
        with self.assertRaises(TypeError):
            Column("a", align="left")  # type: ignore[arg-type]

    def test_rejects_bool_and_non_int_max_width(self) -> None:
        with self.assertRaises(TypeError):
            Column("a", max_width=True)  # type: ignore[arg-type]
        with self.assertRaises(TypeError):
            Column("a", max_width=2.5)  # type: ignore[arg-type]

    def test_rejects_non_positive_max_width(self) -> None:
        with self.assertRaises(ValueError):
            Column("a", max_width=0)
        with self.assertRaises(ValueError):
            Column("a", max_width=-3)

    def test_is_frozen(self) -> None:
        col = Column("a")
        with self.assertRaises(AttributeError):
            col.header = "b"  # type: ignore[misc]


class TestTruncateText(unittest.TestCase):
    def test_none_means_unlimited(self) -> None:
        self.assertEqual(truncate_text("abcdef", None), "abcdef")

    def test_short_text_unchanged(self) -> None:
        self.assertEqual(truncate_text("abc", 3), "abc")
        self.assertEqual(truncate_text("", 1), "")

    def test_adds_ellipsis(self) -> None:
        self.assertEqual(truncate_text("abcdef", 6 - 1), "ab" + ELLIPSIS)
        self.assertEqual(len(truncate_text("abcdefghij", 6)), 6)

    def test_exact_ellipsis_width(self) -> None:
        self.assertEqual(truncate_text("abcdef", 3), ELLIPSIS)

    def test_hard_cut_below_ellipsis(self) -> None:
        self.assertEqual(truncate_text("abcdef", 2), "ab")
        self.assertEqual(truncate_text("abcdef", 1), "a")


class TestEscapeCell(unittest.TestCase):
    def test_pipe_and_backslash(self) -> None:
        self.assertEqual(escape_cell("a|b"), "a\\|b")
        self.assertEqual(escape_cell("a\\b"), "a\\\\b")
        self.assertEqual(escape_cell("\\|"), "\\\\\\|")

    def test_plain_text_unchanged(self) -> None:
        self.assertEqual(escape_cell("hello *world*"), "hello *world*")


class TestFormatTableMarkdown(unittest.TestCase):
    def test_basic_markdown(self) -> None:
        out = format_table([Column("name"), Column("score", Alignment.RIGHT)], [("alpha", 9), ("b", 100)])
        self.assertEqual(
            out.split("\n"),
            [
                "| name  | score |",
                "| :---- | ----: |",
                "| alpha |     9 |",
                "| b     |   100 |",
            ],
        )

    def test_center_alignment_separator(self) -> None:
        out = format_table([Column("c", Alignment.CENTER)], [("ab",)])
        self.assertEqual(out.split("\n")[1], "| :-: |")
        self.assertEqual(out.split("\n")[2], "| ab  |")

    def test_center_padding_is_deterministic(self) -> None:
        out = format_table([Column("wide"), Column("c", Alignment.CENTER)], [("x", "ab")])
        # "ab" in a width-3 column: gap 1 puts the extra space on the right
        self.assertEqual(out.split("\n")[2], "| x    | ab  |")

    def test_header_only_when_no_rows(self) -> None:
        out = format_table([Column("a")], [])
        self.assertEqual(out.split("\n"), ["| a   |", "| :-- |"])

    def test_none_renders_empty(self) -> None:
        out = format_table([Column("a")], [(None,)])
        self.assertEqual(out.split("\n")[2], "|     |")

    def test_scalar_types(self) -> None:
        out = format_table([Column("v")], [(True,), (False,), (1.5,), (-2,)])
        cells = [line[2:].rstrip(" |") for line in out.split("\n")[2:]]
        self.assertEqual(cells, ["true", "false", "1.5", "-2"])

    def test_pipe_escaped_in_cells_and_headers(self) -> None:
        out = format_table([Column("a|b")], [("x|y",)])
        self.assertIn("a\\|b", out)
        self.assertIn("x\\|y", out)

    def test_newlines_and_tabs_flattened(self) -> None:
        out = format_table([Column("a")], [("one\ntwo\r\nthree\rfour\tfive",)])
        self.assertIn("one two three four five", out)
        self.assertEqual(len(out.split("\n")), 3)

    def test_max_width_truncates_cells(self) -> None:
        out = format_table([Column("t", max_width=6)], [("abcdefghij",)])
        self.assertIn("| abc... |", out)

    def test_max_width_truncates_header(self) -> None:
        out = format_table([Column("headerlong", max_width=4)], [])
        self.assertEqual(out.split("\n")[0], "| h... |")

    def test_min_width_applied(self) -> None:
        out = format_table([Column("a")], [("b",)])
        self.assertEqual(len(out.split("\n")[1].split("|")[1]) - 2, MIN_COLUMN_WIDTH)

    def test_no_trailing_newline(self) -> None:
        self.assertFalse(format_table([Column("a")], [("x",)]).endswith("\n"))

    def test_accepts_lists(self) -> None:
        out = format_table([Column("a")], [["x"]])
        self.assertIn("| x", out)

    def test_default_style_is_markdown(self) -> None:
        self.assertTrue(format_table([Column("a")], []).startswith("| a"))

    def test_deterministic(self) -> None:
        cols = [Column("a"), Column("b", Alignment.CENTER)]
        rows = [("x", 1), ("yy", 22)]
        self.assertEqual(format_table(cols, rows), format_table(cols, rows))


class TestFormatTableAscii(unittest.TestCase):
    def test_bordered_grid(self) -> None:
        out = format_table([Column("n"), Column("v", Alignment.RIGHT)], [("a", 1)], style="ascii")
        self.assertEqual(
            out.split("\n"),
            [
                "+-----+-----+",
                "| n   |   v |",
                "+-----+-----+",
                "| a   |   1 |",
                "+-----+-----+",
            ],
        )

    def test_ascii_header_only(self) -> None:
        out = format_table([Column("a")], [], style="ascii")
        self.assertEqual(out.split("\n"), ["+-----+", "| a   |", "+-----+", "+-----+"])


class TestFormatTableOrdering(unittest.TestCase):
    def test_input_order_kept_by_default(self) -> None:
        out = format_table([Column("a")], [("b",), ("a",)])
        self.assertEqual([l for l in out.split("\n")[2:]], ["| b   |", "| a   |"])

    def test_sort_by_is_stable(self) -> None:
        cols = [Column("k"), Column("v")]
        rows = [("b", 1), ("a", 2), ("b", 3), ("a", 4)]
        out = format_table(cols, rows, sort_by=0)
        values = [line.split("|")[2].strip() for line in out.split("\n")[2:]]
        self.assertEqual(values, ["2", "4", "1", "3"])

    def test_sort_by_none_value(self) -> None:
        out = format_table([Column("k")], [("b",), (None,), ("a",)], sort_by=0)
        self.assertEqual([l for l in out.split("\n")[2:]], ["|     |", "| a   |", "| b   |"])


class TestFormatTableEmptyAndEdgeInputs(unittest.TestCase):
    def test_empty_columns_rejected(self) -> None:
        with self.assertRaises(ValueError):
            format_table([], [])

    def test_empty_rows_with_empty_string_header(self) -> None:
        out = format_table([Column("")], [])
        self.assertEqual(out.split("\n")[0], "|     |")


class TestFormatTableErrors(unittest.TestCase):
    def test_columns_must_be_sequence(self) -> None:
        with self.assertRaises(TypeError):
            format_table("abc", [])  # type: ignore[arg-type]
        with self.assertRaises(TypeError):
            format_table(None, [])  # type: ignore[arg-type]

    def test_columns_must_be_column_instances(self) -> None:
        with self.assertRaises(TypeError):
            format_table(["name"], [])  # type: ignore[list-item]

    def test_rows_must_be_sequence(self) -> None:
        with self.assertRaises(TypeError):
            format_table([Column("a")], "xy")  # type: ignore[arg-type]

    def test_row_must_be_sequence(self) -> None:
        with self.assertRaises(TypeError):
            format_table([Column("a")], [None])  # type: ignore[list-item]
        with self.assertRaises(TypeError):
            format_table([Column("a")], ["x"])  # type: ignore[list-item]

    def test_row_length_mismatch(self) -> None:
        with self.assertRaises(ValueError):
            format_table([Column("a"), Column("b")], [("x",)])
        with self.assertRaises(ValueError):
            format_table([Column("a")], [("x", "y")])

    def test_unsupported_cell_type(self) -> None:
        with self.assertRaises(TypeError):
            format_table([Column("a")], [(object(),)])
        with self.assertRaises(TypeError):
            format_table([Column("a")], [(["nested"],)])

    def test_control_characters_rejected(self) -> None:
        with self.assertRaises(ValueError):
            format_table([Column("a")], [("bad\x00",)])
        with self.assertRaises(ValueError):
            format_table([Column("a")], [("\x1b[31m",)])

    def test_unknown_style(self) -> None:
        with self.assertRaises(ValueError):
            format_table([Column("a")], [], style="html")

    def test_sort_by_validation(self) -> None:
        cols = [Column("a")]
        with self.assertRaises(ValueError):
            format_table(cols, [], sort_by=1)
        with self.assertRaises(ValueError):
            format_table(cols, [], sort_by=-1)
        with self.assertRaises(TypeError):
            format_table(cols, [], sort_by=True)  # type: ignore[arg-type]
        with self.assertRaises(TypeError):
            format_table(cols, [], sort_by="0")  # type: ignore[arg-type]


if __name__ == "__main__":
    unittest.main()
