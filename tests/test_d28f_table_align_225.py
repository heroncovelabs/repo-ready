import unittest

from repo_ready.d28f_table_align_225 import (
    ELLIPSIS,
    MIN_COLUMN_WIDTH,
    Align,
    Column,
    format_cell,
    render_table,
)


class TestColumn(unittest.TestCase):
    def test_defaults(self) -> None:
        column = Column("Name")
        self.assertEqual(column.align, Align.LEFT)
        self.assertIsNone(column.max_width)

    def test_header_must_be_str(self) -> None:
        with self.assertRaises(TypeError):
            Column(1)  # type: ignore[arg-type]

    def test_align_must_be_enum(self) -> None:
        with self.assertRaises(TypeError):
            Column("A", align="left")  # type: ignore[arg-type]

    def test_max_width_rejects_bool_and_non_int(self) -> None:
        with self.assertRaises(TypeError):
            Column("A", max_width=True)  # type: ignore[arg-type]
        with self.assertRaises(TypeError):
            Column("A", max_width=5.0)  # type: ignore[arg-type]

    def test_max_width_below_minimum_rejected(self) -> None:
        with self.assertRaises(ValueError):
            Column("A", max_width=MIN_COLUMN_WIDTH - 1)
        with self.assertRaises(ValueError):
            Column("A", max_width=0)
        with self.assertRaises(ValueError):
            Column("A", max_width=-4)

    def test_max_width_at_minimum_accepted(self) -> None:
        self.assertEqual(Column("A", max_width=MIN_COLUMN_WIDTH).max_width, 3)


class TestFormatCell(unittest.TestCase):
    def test_plain_text_unchanged(self) -> None:
        self.assertEqual(format_cell("hello"), "hello")

    def test_empty_string(self) -> None:
        self.assertEqual(format_cell(""), "")

    def test_pipe_and_backslash_escaped(self) -> None:
        self.assertEqual(format_cell("a|b"), "a\\|b")
        self.assertEqual(format_cell("a\\b"), "a\\\\b")
        self.assertEqual(format_cell("\\|"), "\\\\\\|")

    def test_newlines_and_tabs_become_spaces(self) -> None:
        self.assertEqual(format_cell("a\nb"), "a b")
        self.assertEqual(format_cell("a\r\nb"), "a b")
        self.assertEqual(format_cell("a\rb"), "a b")
        self.assertEqual(format_cell("a\tb"), "a b")

    def test_non_printable_rejected(self) -> None:
        with self.assertRaises(ValueError):
            format_cell("a\x00b")
        with self.assertRaises(ValueError):
            format_cell("\x1b[0m")

    def test_non_ascii_printable_kept(self) -> None:
        self.assertEqual(format_cell("café"), "café")

    def test_truncation_adds_ellipsis(self) -> None:
        self.assertEqual(format_cell("abcdefgh", 6), "abc" + ELLIPSIS)

    def test_exact_fit_not_truncated(self) -> None:
        self.assertEqual(format_cell("abcdef", 6), "abcdef")

    def test_width_three_is_ellipsis_only(self) -> None:
        self.assertEqual(format_cell("abcdef", 3), ELLIPSIS)

    def test_width_below_ellipsis_hard_cuts(self) -> None:
        self.assertEqual(format_cell("abcdef", 1), "a")
        self.assertEqual(format_cell("abcdef", 2), "ab")

    def test_truncation_never_splits_escape(self) -> None:
        # "a|" escapes to "a\|" (3 chars). Budget for width 5 is 2 chars.
        self.assertEqual(format_cell("a|bcdef", 5), "a" + ELLIPSIS)
        self.assertEqual(format_cell("|||||", 4), ELLIPSIS)

    def test_truncation_counts_escaped_length(self) -> None:
        result = format_cell("|||||", 5)
        self.assertLessEqual(len(result), 5)
        self.assertTrue(result.endswith(ELLIPSIS))

    def test_none_width_means_no_truncation(self) -> None:
        text = "x" * 500
        self.assertEqual(format_cell(text), text)

    def test_value_must_be_str(self) -> None:
        with self.assertRaises(TypeError):
            format_cell(42)  # type: ignore[arg-type]

    def test_width_validation(self) -> None:
        with self.assertRaises(TypeError):
            format_cell("a", True)  # type: ignore[arg-type]
        with self.assertRaises(TypeError):
            format_cell("a", "3")  # type: ignore[arg-type]
        with self.assertRaises(ValueError):
            format_cell("a", 0)
        with self.assertRaises(ValueError):
            format_cell("a", -1)


class TestRenderTable(unittest.TestCase):
    def test_basic_table(self) -> None:
        columns = [Column("Name"), Column("Score", align=Align.RIGHT)]
        rows = [["alpha", 9], ["be", 100]]
        expected = "\n".join(
            [
                "| Name  | Score |",
                "| :---- | ----: |",
                "| alpha |     9 |",
                "| be    |   100 |",
            ]
        )
        self.assertEqual(render_table(columns, rows), expected)

    def test_center_alignment(self) -> None:
        columns = [Column("Pos", align=Align.CENTER)]
        rows = [["a"], ["abcde"]]
        expected = "\n".join(
            [
                "|  Pos  |",
                "| :---: |",
                "|   a   |",
                "| abcde |",
            ]
        )
        self.assertEqual(render_table(columns, rows), expected)

    def test_header_only_when_no_rows(self) -> None:
        expected = "| Name |\n| :--- |"
        self.assertEqual(render_table([Column("Name")], []), expected)

    def test_header_wider_than_cells(self) -> None:
        out = render_table([Column("Longer")], [["x"]])
        self.assertEqual(out.splitlines()[0], "| Longer |")
        self.assertEqual(out.splitlines()[2], "| x      |")

    def test_minimum_width_for_separator(self) -> None:
        out = render_table([Column("A")], [["b"]])
        self.assertEqual(out.splitlines()[1], "| :-- |")

    def test_none_renders_empty(self) -> None:
        out = render_table([Column("A")], [[None]])
        self.assertEqual(out.splitlines()[2], "|     |")

    def test_numbers_and_bools(self) -> None:
        out = render_table([Column("V")], [[1.5], [True], [0]])
        self.assertIn("| 1.5  |", out)
        self.assertIn("| True |", out)
        self.assertIn("| 0    |", out)

    def test_max_width_truncates_cells_and_header(self) -> None:
        columns = [Column("Description", max_width=6)]
        out = render_table(columns, [["abcdefghij"]])
        lines = out.splitlines()
        self.assertEqual(lines[0], "| Des... |")
        self.assertEqual(lines[2], "| abc... |")

    def test_escaping_in_cells_and_headers(self) -> None:
        out = render_table([Column("a|b")], [["x|y\nz"]])
        self.assertEqual(out.splitlines()[0], "| a\\|b   |")
        self.assertEqual(out.splitlines()[2], "| x\\|y z |")

    def test_sort_by_orders_rows_stably(self) -> None:
        columns = [Column("K"), Column("V")]
        rows = [["b", 1], ["a", 2], ["b", 0], ["a", 3]]
        out = render_table(columns, rows, sort_by=0).splitlines()
        self.assertEqual(
            [line.split("|")[1].strip() for line in out[2:]],
            ["a", "a", "b", "b"],
        )
        self.assertEqual(out[2].split("|")[2].strip(), "2")
        self.assertEqual(out[3].split("|")[2].strip(), "3")
        self.assertEqual(out[4].split("|")[2].strip(), "1")

    def test_default_keeps_input_order(self) -> None:
        out = render_table([Column("K")], [["b"], ["a"]]).splitlines()
        self.assertEqual(out[2], "| b   |")
        self.assertEqual(out[3], "| a   |")

    def test_deterministic_output(self) -> None:
        columns = [Column("A"), Column("B", align=Align.RIGHT, max_width=4)]
        rows = [["x", "long value"], ["yy", 3]]
        self.assertEqual(render_table(columns, rows), render_table(columns, rows))

    def test_no_trailing_newline(self) -> None:
        self.assertFalse(render_table([Column("A")], [["x"]]).endswith("\n"))

    def test_inputs_not_mutated(self) -> None:
        rows = [["b"], ["a"]]
        render_table([Column("K")], rows, sort_by=0)
        self.assertEqual(rows, [["b"], ["a"]])

    def test_tuple_inputs_accepted(self) -> None:
        out = render_table((Column("A"),), (("x",),))
        self.assertEqual(out.splitlines()[2], "| x   |")

    def test_empty_columns_rejected(self) -> None:
        with self.assertRaises(ValueError):
            render_table([], [])

    def test_columns_must_be_sequence_of_column(self) -> None:
        with self.assertRaises(TypeError):
            render_table("abc", [])  # type: ignore[arg-type]
        with self.assertRaises(TypeError):
            render_table(None, [])  # type: ignore[arg-type]
        with self.assertRaises(TypeError):
            render_table(["Name"], [])  # type: ignore[list-item]

    def test_rows_must_be_sequence(self) -> None:
        with self.assertRaises(TypeError):
            render_table([Column("A")], "xy")  # type: ignore[arg-type]
        with self.assertRaises(TypeError):
            render_table([Column("A")], None)  # type: ignore[arg-type]

    def test_row_must_be_sequence(self) -> None:
        with self.assertRaises(TypeError):
            render_table([Column("A")], ["x"])  # type: ignore[list-item]
        with self.assertRaises(TypeError):
            render_table([Column("A")], [None])  # type: ignore[list-item]

    def test_short_or_long_row_rejected(self) -> None:
        columns = [Column("A"), Column("B")]
        with self.assertRaises(ValueError):
            render_table(columns, [["only one"]])
        with self.assertRaises(ValueError):
            render_table(columns, [["a", "b", "c"]])

    def test_unsupported_cell_type_rejected(self) -> None:
        with self.assertRaises(TypeError):
            render_table([Column("A")], [[["nested"]]])
        with self.assertRaises(TypeError):
            render_table([Column("A")], [[{"k": 1}]])

    def test_non_printable_cell_rejected(self) -> None:
        with self.assertRaises(ValueError):
            render_table([Column("A")], [["bad\x07"]])

    def test_sort_by_validation(self) -> None:
        columns = [Column("A")]
        with self.assertRaises(ValueError):
            render_table(columns, [], sort_by=1)
        with self.assertRaises(ValueError):
            render_table(columns, [], sort_by=-1)
        with self.assertRaises(TypeError):
            render_table(columns, [], sort_by=True)  # type: ignore[arg-type]
        with self.assertRaises(TypeError):
            render_table(columns, [], sort_by="0")  # type: ignore[arg-type]

    def test_sort_by_none_is_default(self) -> None:
        columns = [Column("A")]
        self.assertEqual(
            render_table(columns, [["b"], ["a"]], sort_by=None),
            render_table(columns, [["b"], ["a"]]),
        )


if __name__ == "__main__":
    unittest.main()
