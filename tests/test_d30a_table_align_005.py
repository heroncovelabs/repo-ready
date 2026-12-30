import unittest

from repo_ready.d30a_table_align_005 import (
    ELLIPSIS,
    Column,
    escape_cell,
    format_cell,
    render_table,
)


class TestColumn(unittest.TestCase):
    def test_defaults(self) -> None:
        column = Column("Name")
        self.assertEqual(column.align, "left")
        self.assertIsNone(column.max_width)

    def test_header_must_be_str(self) -> None:
        with self.assertRaises(TypeError):
            Column(["Name"])  # type: ignore[arg-type]

    def test_header_must_not_be_blank(self) -> None:
        for header in ("", "   "):
            with self.subTest(header=header):
                with self.assertRaises(ValueError):
                    Column(header)

    def test_header_rejects_line_breaks(self) -> None:
        with self.assertRaises(ValueError):
            Column("a\nb")

    def test_header_rejects_control_characters(self) -> None:
        with self.assertRaises(ValueError):
            Column("a" + chr(1) + "b")

    def test_align_must_be_str(self) -> None:
        with self.assertRaises(TypeError):
            Column("A", align=["left"])  # type: ignore[arg-type]

    def test_align_must_be_known(self) -> None:
        for align in ("middle", "LEFT", ""):
            with self.subTest(align=align):
                with self.assertRaises(ValueError):
                    Column("A", align=align)  # type: ignore[arg-type]

    def test_max_width_must_be_int(self) -> None:
        for width in (5.0, "5", True):
            with self.subTest(width=width):
                with self.assertRaises(TypeError):
                    Column("A", max_width=width)  # type: ignore[arg-type]

    def test_max_width_must_be_positive(self) -> None:
        for width in (0, -1):
            with self.subTest(width=width):
                with self.assertRaises(ValueError):
                    Column("A", max_width=width)

    def test_is_frozen(self) -> None:
        column = Column("A")
        with self.assertRaises(AttributeError):
            column.header = "B"  # type: ignore[misc]


class TestFormatCell(unittest.TestCase):
    def test_none_is_empty(self) -> None:
        self.assertEqual(format_cell(None), "")

    def test_str_is_kept(self) -> None:
        self.assertEqual(format_cell("abc"), "abc")

    def test_int_is_rendered(self) -> None:
        self.assertEqual(format_cell(-42), "-42")
        self.assertEqual(format_cell(0), "0")

    def test_float_is_rendered(self) -> None:
        self.assertEqual(format_cell(1.5), "1.5")

    def test_nonfinite_float_rejected(self) -> None:
        for value in (float("nan"), float("inf"), float("-inf")):
            with self.subTest(value=value):
                with self.assertRaises(ValueError):
                    format_cell(value)

    def test_bool_rejected(self) -> None:
        for value in (True, False):
            with self.subTest(value=value):
                with self.assertRaises(TypeError):
                    format_cell(value)

    def test_unsupported_type_rejected(self) -> None:
        for value in ([1], {"a": 1}, b"x", object()):
            with self.subTest(value=value):
                with self.assertRaises(TypeError):
                    format_cell(value)

    def test_oversized_int_rejected_as_value_error(self) -> None:
        import sys

        if not hasattr(sys, "get_int_max_str_digits"):
            self.skipTest("no int digit limit on this interpreter")
        old = sys.get_int_max_str_digits()
        sys.set_int_max_str_digits(640)
        try:
            with self.assertRaises(ValueError):
                format_cell(10**700)
        finally:
            sys.set_int_max_str_digits(old)

    def test_line_breaks_and_tabs_become_spaces(self) -> None:
        self.assertEqual(format_cell("a\nb\rc\r\nd\te"), "a b c d e")

    def test_control_characters_rejected(self) -> None:
        for value in ("a" + chr(0) + "b", "a" + chr(0x1B) + "b", "a\x7fb"):
            with self.subTest(value=repr(value)):
                with self.assertRaises(ValueError):
                    format_cell(value)


class TestEscapeCell(unittest.TestCase):
    def test_pipe_is_escaped(self) -> None:
        self.assertEqual(escape_cell("a|b"), "a\\|b")

    def test_backslash_is_escaped(self) -> None:
        self.assertEqual(escape_cell("a\\b"), "a\\\\b")

    def test_backslash_before_pipe(self) -> None:
        self.assertEqual(escape_cell("\\|"), "\\\\\\|")

    def test_plain_text_unchanged(self) -> None:
        self.assertEqual(escape_cell("plain text"), "plain text")


class TestRenderBasics(unittest.TestCase):
    def test_simple_table(self) -> None:
        out = render_table([Column("Name"), Column("Score")], [["alpha", 9], ["b", 10]])
        self.assertEqual(
            out,
            "| Name  | Score |\n"
            "| ----- | ----- |\n"
            "| alpha | 9     |\n"
            "| b     | 10    |",
        )

    def test_no_trailing_newline(self) -> None:
        out = render_table([Column("A")], [["x"]])
        self.assertFalse(out.endswith("\n"))

    def test_header_only_when_no_rows(self) -> None:
        out = render_table([Column("Name"), Column("Id")])
        self.assertEqual(out, "| Name | Id  |\n| ---- | --- |")

    def test_empty_tuple_rows_accepted(self) -> None:
        self.assertEqual(render_table([Column("A")], ()), render_table([Column("A")], []))

    def test_none_cell_is_blank(self) -> None:
        out = render_table([Column("A"), Column("B")], [[None, "x"]])
        self.assertIn("|     | x   |", out)

    def test_width_minimum_is_three(self) -> None:
        out = render_table([Column("A")], [["x"]])
        self.assertEqual(out.splitlines()[1], "| --- |")

    def test_wide_cell_widens_column(self) -> None:
        out = render_table([Column("A")], [["abcdefgh"]])
        self.assertEqual(out.splitlines()[0], "| A        |")

    def test_non_ascii_measured_in_code_points(self) -> None:
        out = render_table([Column("A")], [["\u00e9t\u00e9"]])
        self.assertEqual(out.splitlines()[2], "| \u00e9t\u00e9 |")

    def test_empty_string_cell(self) -> None:
        out = render_table([Column("A")], [[""]])
        self.assertEqual(out.splitlines()[2], "|     |")

    def test_output_is_deterministic(self) -> None:
        cols = [Column("A", align="right"), Column("B", align="center")]
        rows = [[1, "x"], [22, "yy"]]
        self.assertEqual(render_table(cols, rows), render_table(cols, rows))

    def test_inputs_are_not_mutated(self) -> None:
        rows = [["b", 1], ["a", 2]]
        snapshot = [list(row) for row in rows]
        render_table([Column("A"), Column("B")], rows, sort_by=0)
        self.assertEqual(rows, snapshot)


class TestAlignment(unittest.TestCase):
    def test_right_alignment(self) -> None:
        out = render_table([Column("N", align="right")], [[1], [100]])
        self.assertEqual(out.splitlines(), ["|   N |", "| --: |", "|   1 |", "| 100 |"])

    def test_center_alignment_even_gap(self) -> None:
        out = render_table([Column("Cc", align="center")], [["x"]])
        self.assertEqual(out.splitlines()[0], "| Cc  |")
        self.assertEqual(out.splitlines()[2], "|  x  |")

    def test_center_alignment_odd_gap_puts_extra_space_right(self) -> None:
        out = render_table([Column("Wide", align="center")], [["ab"]])
        self.assertEqual(out.splitlines()[2], "|  ab  |")

    def test_center_separator(self) -> None:
        out = render_table([Column("Hdr", align="center")])
        self.assertEqual(out.splitlines()[1], "| :-: |")

    def test_left_separator(self) -> None:
        out = render_table([Column("Hdr", align="left")])
        self.assertEqual(out.splitlines()[1], "| --- |")

    def test_right_separator(self) -> None:
        out = render_table([Column("Hdr", align="right")])
        self.assertEqual(out.splitlines()[1], "| --: |")


class TestTruncation(unittest.TestCase):
    def test_long_cell_truncated_with_ellipsis(self) -> None:
        out = render_table([Column("A", max_width=6)], [["abcdefghij"]])
        self.assertEqual(out.splitlines()[2], "| abc... |")

    def test_exact_fit_not_truncated(self) -> None:
        out = render_table([Column("A", max_width=5)], [["abcde"]])
        self.assertEqual(out.splitlines()[2], "| abcde |")

    def test_header_truncated_too(self) -> None:
        out = render_table([Column("LongHeader", max_width=5)], [["x"]])
        self.assertEqual(out.splitlines()[0], "| Lo... |")

    def test_tiny_max_width_has_no_ellipsis(self) -> None:
        out = render_table([Column("A", max_width=2)], [["abcdef"]])
        self.assertEqual(out.splitlines()[2], "| ab  |")

    def test_max_width_three_is_plain_cut(self) -> None:
        out = render_table([Column("A", max_width=3)], [["abcdef"]])
        self.assertEqual(out.splitlines()[2], "| abc |")

    def test_truncation_never_splits_escape(self) -> None:
        out = render_table([Column("A", max_width=5)], [["a|bcdef"]])
        self.assertEqual(out.splitlines()[2], "| a... |")
        out = render_table([Column("A", max_width=6)], [["a|bcdef"]])
        self.assertEqual(out.splitlines()[2], "| a\\|... |")

    def test_truncation_keeps_whole_escape_when_it_fits(self) -> None:
        out = render_table([Column("A", max_width=4)], [["a|b"]])
        self.assertEqual(out.splitlines()[2], "| a\\|b |")

    def test_ellipsis_constant(self) -> None:
        self.assertEqual(ELLIPSIS, "...")


class TestEscapingInTable(unittest.TestCase):
    def test_pipe_in_cell_does_not_add_column(self) -> None:
        out = render_table([Column("A"), Column("B")], [["x|y", "z"]])
        self.assertEqual(out.splitlines()[2], "| x\\|y | z   |")

    def test_newline_in_cell_stays_on_one_line(self) -> None:
        out = render_table([Column("A")], [["one\ntwo"]])
        self.assertEqual(len(out.splitlines()), 3)
        self.assertIn("one two", out)

    def test_backslash_escaped_in_table(self) -> None:
        out = render_table([Column("A")], [["c:\\x"]])
        self.assertIn("c:\\\\x", out)

    def test_control_character_in_cell_rejected(self) -> None:
        with self.assertRaises(ValueError):
            render_table([Column("A")], [["bad" + chr(7)]])


class TestSorting(unittest.TestCase):
    def test_sort_by_column_ascending(self) -> None:
        out = render_table([Column("K"), Column("V")], [["b", 1], ["a", 2], ["c", 3]], sort_by=0)
        self.assertEqual([line.split("|")[1].strip() for line in out.splitlines()[2:]], ["a", "b", "c"])

    def test_sort_is_stable(self) -> None:
        rows = [["same", 1], ["same", 2], ["same", 3]]
        out = render_table([Column("K"), Column("V")], rows, sort_by=0)
        values = [line.split("|")[2].strip() for line in out.splitlines()[2:]]
        self.assertEqual(values, ["1", "2", "3"])

    def test_sort_uses_rendered_text(self) -> None:
        rows = [[None], ["", ], ["a"]]
        out = render_table([Column("K")], rows, sort_by=0)
        self.assertEqual(out.splitlines()[2:], ["|     |", "|     |", "| a   |"])

    def test_default_keeps_input_order(self) -> None:
        out = render_table([Column("K")], [["z"], ["a"]])
        self.assertEqual([line.split("|")[1].strip() for line in out.splitlines()[2:]], ["z", "a"])

    def test_sort_by_bool_rejected(self) -> None:
        with self.assertRaises(TypeError):
            render_table([Column("K")], [["a"]], sort_by=True)  # type: ignore[arg-type]

    def test_sort_by_out_of_range_rejected(self) -> None:
        for index in (-1, 1):
            with self.subTest(index=index):
                with self.assertRaises(ValueError):
                    render_table([Column("K")], [["a"]], sort_by=index)

    def test_sort_by_str_rejected(self) -> None:
        with self.assertRaises(TypeError):
            render_table([Column("K")], [["a"]], sort_by="0")  # type: ignore[arg-type]


class TestInvalidInput(unittest.TestCase):
    def test_columns_must_be_sequence(self) -> None:
        for columns in (None, Column("A"), 5):
            with self.subTest(columns=columns):
                with self.assertRaises(TypeError):
                    render_table(columns)  # type: ignore[arg-type]

    def test_columns_must_not_be_str(self) -> None:
        with self.assertRaises(TypeError):
            render_table("AB")  # type: ignore[arg-type]

    def test_columns_must_not_be_empty(self) -> None:
        with self.assertRaises(ValueError):
            render_table([])

    def test_each_column_must_be_column(self) -> None:
        with self.assertRaises(TypeError):
            render_table([Column("A"), "B"])  # type: ignore[list-item]

    def test_rows_must_be_sequence(self) -> None:
        for rows in (None, 5, "ab", {"a": 1}):
            with self.subTest(rows=rows):
                with self.assertRaises(TypeError):
                    render_table([Column("A")], rows)  # type: ignore[arg-type]

    def test_row_must_be_sequence(self) -> None:
        for row in (None, 5, "ab", {"A": 1}):
            with self.subTest(row=row):
                with self.assertRaises(TypeError):
                    render_table([Column("A")], [row])  # type: ignore[list-item]

    def test_row_length_must_match(self) -> None:
        with self.assertRaises(ValueError):
            render_table([Column("A"), Column("B")], [["only one"]])
        with self.assertRaises(ValueError):
            render_table([Column("A")], [["a", "b"]])

    def test_row_with_empty_list_rejected(self) -> None:
        with self.assertRaises(ValueError):
            render_table([Column("A")], [[]])

    def test_list_cell_holding_list_rejected_as_type_error(self) -> None:
        with self.assertRaises(TypeError):
            render_table([Column("A")], [[["nested"]]])

    def test_bool_cell_rejected(self) -> None:
        with self.assertRaises(TypeError):
            render_table([Column("A")], [[True]])

    def test_nan_cell_rejected(self) -> None:
        with self.assertRaises(ValueError):
            render_table([Column("A")], [[float("nan")]])

    def test_error_in_later_row_rejected(self) -> None:
        with self.assertRaises(ValueError):
            render_table([Column("A")], [["ok"], ["bad", "extra"]])

    def test_tuple_containers_accepted(self) -> None:
        out = render_table((Column("A"),), (("x",),))
        self.assertEqual(out.splitlines()[2], "| x   |")


if __name__ == "__main__":
    unittest.main()
