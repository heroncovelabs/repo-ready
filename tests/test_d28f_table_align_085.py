import unittest

from repo_ready.d28f_table_align_085 import (
    MIN_COLUMN_WIDTH,
    Align,
    Column,
    TableStyle,
    format_cell,
    render_table,
)

MD = TableStyle.MARKDOWN
ASCII = TableStyle.ASCII


class TestColumn(unittest.TestCase):
    def test_defaults(self) -> None:
        column = Column("name")
        self.assertEqual(column.align, Align.LEFT)
        self.assertIsNone(column.max_width)

    def test_rejects_non_string_header(self) -> None:
        with self.assertRaises(TypeError):
            Column(3)  # type: ignore[arg-type]

    def test_rejects_empty_header(self) -> None:
        with self.assertRaises(ValueError):
            Column("")

    def test_rejects_surrogate_header(self) -> None:
        with self.assertRaises(ValueError):
            Column("\ud800")

    def test_rejects_non_align(self) -> None:
        with self.assertRaises(TypeError):
            Column("a", "left")  # type: ignore[arg-type]

    def test_rejects_bool_max_width(self) -> None:
        with self.assertRaises(TypeError):
            Column("a", max_width=True)  # type: ignore[arg-type]

    def test_rejects_zero_max_width(self) -> None:
        with self.assertRaises(ValueError):
            Column("a", max_width=0)

    def test_accepts_max_width_one(self) -> None:
        self.assertEqual(Column("a", max_width=1).max_width, 1)


class TestFormatCell(unittest.TestCase):
    def test_none_is_empty(self) -> None:
        self.assertEqual(format_cell(None), "")

    def test_bool_and_numbers(self) -> None:
        self.assertEqual(format_cell(True), "true")
        self.assertEqual(format_cell(False), "false")
        self.assertEqual(format_cell(-12), "-12")
        self.assertEqual(format_cell(1.5), "1.5")

    def test_markdown_escapes_pipe_and_backslash(self) -> None:
        self.assertEqual(format_cell("a|b\\c"), "a\\|b\\\\c")

    def test_ascii_keeps_pipe(self) -> None:
        self.assertEqual(format_cell("a|b", style=ASCII), "a|b")

    def test_control_characters_become_escapes(self) -> None:
        self.assertEqual(format_cell("a\nb\rc\td"), "a\\nb\\rc\\td")
        self.assertEqual(format_cell("\x01\x7f"), "\\x01\\x7f")

    def test_ascii_replaces_non_ascii(self) -> None:
        self.assertEqual(format_cell("caf\u00e9", style=ASCII), "caf?")
        self.assertEqual(format_cell("caf\u00e9", style=MD), "caf\u00e9")

    def test_truncation_with_ellipsis(self) -> None:
        self.assertEqual(format_cell("abcdefgh", max_width=6), "abc...")

    def test_truncation_boundary_is_not_applied(self) -> None:
        self.assertEqual(format_cell("abcdef", max_width=6), "abcdef")

    def test_truncation_width_three_has_no_ellipsis(self) -> None:
        self.assertEqual(format_cell("abcdef", max_width=3), "abc")

    def test_truncation_width_one(self) -> None:
        self.assertEqual(format_cell("abcdef", max_width=1), "a")

    def test_truncation_never_splits_escape(self) -> None:
        self.assertEqual(format_cell("a\nbcdef", max_width=5), "a...")
        self.assertEqual(format_cell("|||||", max_width=5), "\\|...")

    def test_format_cell_rejects_wrong_style(self) -> None:
        with self.assertRaises(TypeError):
            format_cell("a", style="markdown")  # type: ignore[arg-type]

    def test_format_cell_rejects_bad_max_width(self) -> None:
        with self.assertRaises(TypeError):
            format_cell("a", max_width=2.0)  # type: ignore[arg-type]
        with self.assertRaises(ValueError):
            format_cell("a", max_width=0)

    def test_format_cell_rejects_non_finite_float(self) -> None:
        with self.assertRaises(ValueError):
            format_cell(float("nan"))
        with self.assertRaises(ValueError):
            format_cell(float("inf"))

    def test_format_cell_rejects_unsupported_type(self) -> None:
        with self.assertRaises(TypeError):
            format_cell([1])  # type: ignore[arg-type]
        with self.assertRaises(TypeError):
            format_cell(b"x")  # type: ignore[arg-type]

    def test_huge_int_is_value_error_not_overflow(self) -> None:
        with self.assertRaises(ValueError):
            format_cell(10 ** 5000)

    def test_huge_int_text_rendering_is_bounded_by_str_limit(self) -> None:
        self.assertEqual(format_cell(10 ** 100), "1" + "0" * 100)

    def test_surrogate_text_rejected(self) -> None:
        with self.assertRaises(ValueError):
            format_cell("\udc80")


class TestRenderMarkdown(unittest.TestCase):
    def test_basic_layout_and_alignment_markers(self) -> None:
        columns = [
            Column("name"),
            Column("score", Align.RIGHT),
            Column("grade", Align.CENTER),
        ]
        out = render_table(columns, [["alpha", 94, "A"], ["b", 7, "Fail"]])
        self.assertEqual(
            out.split("\n"),
            [
                "| name  | score | grade |",
                "| :---- | ----: | :---: |",
                "| alpha |    94 |   A   |",
                "| b     |     7 | Fail  |",
            ],
        )

    def test_header_only_when_no_rows(self) -> None:
        out = render_table([Column("a"), Column("b")])
        self.assertEqual(out, "| a   | b   |\n| :-- | :-- |")

    def test_min_width_is_applied(self) -> None:
        out = render_table([Column("x")], [["y"]])
        self.assertEqual(out.split("\n")[0], "| x   |")
        self.assertEqual(MIN_COLUMN_WIDTH, 3)

    def test_wider_than_header_column_grows(self) -> None:
        out = render_table([Column("a")], [["longvalue"]])
        self.assertEqual(out.split("\n")[0], "| a         |")

    def test_cell_pipe_does_not_add_column(self) -> None:
        out = render_table([Column("a"), Column("b")], [["x|y", "z"]])
        self.assertEqual(out.split("\n")[2], "| x\\|y | z   |")

    def test_none_and_bool_cells(self) -> None:
        out = render_table([Column("a"), Column("b")], [[None, False]])
        self.assertEqual(out.split("\n")[2], "|     | false |")

    def test_truncated_column_uses_max_width(self) -> None:
        out = render_table([Column("t", max_width=5)], [["abcdefghij"]])
        self.assertEqual(out.split("\n")[2], "| ab... |")

    def test_no_trailing_newline(self) -> None:
        self.assertFalse(render_table([Column("a")]).endswith("\n"))

    def test_accepts_tuples(self) -> None:
        out = render_table((Column("a"),), (("x",),))
        self.assertEqual(out.split("\n")[2], "| x   |")


class TestRenderAscii(unittest.TestCase):
    def test_boxed_layout(self) -> None:
        columns = [Column("name"), Column("n", Align.RIGHT)]
        out = render_table(columns, [["ab", 1]], style=ASCII)
        self.assertEqual(
            out.split("\n"),
            [
                "+------+-----+",
                "| name |   n |",
                "+======+=====+",
                "| ab   |   1 |",
                "+------+-----+",
            ],
        )

    def test_header_only_box(self) -> None:
        out = render_table([Column("abc")], style=ASCII)
        self.assertEqual(
            out.split("\n"),
            ["+-----+", "| abc |", "+=====+", "+-----+"],
        )

    def test_center_alignment_extra_space_on_right(self) -> None:
        out = render_table([Column("abcdef", Align.CENTER)],
                           [["x"]], style=ASCII)
        self.assertEqual(out.split("\n")[3], "|   x    |")

    def test_output_is_pure_ascii(self) -> None:
        out = render_table([Column("h")], [["caf\u00e9 \u2603"]], style=ASCII)
        out.encode("ascii")

    def test_ascii_pipe_is_not_escaped(self) -> None:
        out = render_table([Column("a")], [["x|y"]], style=ASCII)
        self.assertIn("| x|y |", out)


class TestOrdering(unittest.TestCase):
    columns = [Column("name"), Column("n", Align.RIGHT)]

    def test_input_order_by_default(self) -> None:
        rows = [["b", 2], ["a", 1]]
        out = render_table(self.columns, rows)
        self.assertLess(out.index("| b"), out.index("| a"))

    def test_sort_ascending_numbers(self) -> None:
        rows = [["b", 10], ["a", 9], ["c", 100]]
        out = render_table(self.columns, rows, sort_by=1)
        names = [line.split("|")[1].strip() for line in out.split("\n")[2:]]
        self.assertEqual(names, ["a", "b", "c"])

    def test_sort_descending(self) -> None:
        rows = [["b", 10], ["a", 9], ["c", 100]]
        out = render_table(self.columns, rows, sort_by=1, descending=True)
        names = [line.split("|")[1].strip() for line in out.split("\n")[2:]]
        self.assertEqual(names, ["c", "b", "a"])

    def test_sort_is_stable_for_ties(self) -> None:
        rows = [["first", 1], ["second", 1], ["third", 0]]
        out = render_table(self.columns, rows, sort_by=1)
        names = [line.split("|")[1].strip() for line in out.split("\n")[2:]]
        self.assertEqual(names, ["third", "first", "second"])

    def test_sort_strings_by_code_point(self) -> None:
        rows = [["b", 0], ["B", 0], ["a", 0]]
        out = render_table(self.columns, rows, sort_by=0)
        names = [line.split("|")[1].strip() for line in out.split("\n")[2:]]
        self.assertEqual(names, ["B", "a", "b"])

    def test_none_sorts_last_ascending(self) -> None:
        rows = [[None, 0], ["a", 0]]
        out = render_table(self.columns, rows, sort_by=0)
        self.assertLess(out.index("| a"), out.index("|      |"))

    def test_mixed_column_does_not_raise(self) -> None:
        rows = [["x", "text"], ["y", 5], ["z", True], ["w", None]]
        out = render_table([Column("k"), Column("v")], rows, sort_by=1)
        self.assertEqual(len(out.split("\n")), 2 + len(rows))

    def test_sort_by_out_of_range(self) -> None:
        with self.assertRaises(ValueError):
            render_table(self.columns, [], sort_by=2)
        with self.assertRaises(ValueError):
            render_table(self.columns, [], sort_by=-1)

    def test_sort_by_wrong_type(self) -> None:
        with self.assertRaises(TypeError):
            render_table(self.columns, [], sort_by=True)  # type: ignore[arg-type]
        with self.assertRaises(TypeError):
            render_table(self.columns, [], sort_by="0")  # type: ignore[arg-type]

    def test_descending_must_be_bool(self) -> None:
        with self.assertRaises(TypeError):
            render_table(self.columns, [], descending=1)  # type: ignore[arg-type]

    def test_deterministic_across_calls(self) -> None:
        rows = [["b", 2.5], ["a", None], ["c", -1]]
        first = render_table(self.columns, rows, sort_by=1)
        self.assertEqual(first, render_table(self.columns, rows, sort_by=1))


class TestRenderValidation(unittest.TestCase):
    def test_no_columns_rejected(self) -> None:
        with self.assertRaises(ValueError):
            render_table([])

    def test_columns_wrong_container(self) -> None:
        with self.assertRaises(TypeError):
            render_table("ab")  # type: ignore[arg-type]
        with self.assertRaises(TypeError):
            render_table(None)  # type: ignore[arg-type]

    def test_column_must_be_column(self) -> None:
        with self.assertRaises(TypeError):
            render_table(["a"])  # type: ignore[list-item]

    def test_rows_wrong_container(self) -> None:
        with self.assertRaises(TypeError):
            render_table([Column("a")], "x")  # type: ignore[arg-type]
        with self.assertRaises(TypeError):
            render_table([Column("a")], None)  # type: ignore[arg-type]

    def test_row_must_be_sequence_not_string(self) -> None:
        with self.assertRaises(TypeError):
            render_table([Column("a")], ["xy"])  # type: ignore[list-item]

    def test_row_must_be_sequence_not_mapping(self) -> None:
        with self.assertRaises(TypeError):
            render_table([Column("a")], [{"a": 1}])  # type: ignore[list-item]

    def test_ragged_row_rejected(self) -> None:
        with self.assertRaises(ValueError):
            render_table([Column("a"), Column("b")], [["x"]])
        with self.assertRaises(ValueError):
            render_table([Column("a")], [["x", "y"]])

    def test_unhashable_cell_rejected_with_type_error(self) -> None:
        with self.assertRaises(TypeError):
            render_table([Column("a")], [[["nested"]]])  # type: ignore[list-item]

    def test_dict_cell_rejected(self) -> None:
        with self.assertRaises(TypeError):
            render_table([Column("a")], [[{"k": 1}]])  # type: ignore[list-item]

    def test_nan_cell_rejected(self) -> None:
        with self.assertRaises(ValueError):
            render_table([Column("a")], [[float("nan")]])

    def test_infinite_cell_rejected(self) -> None:
        with self.assertRaises(ValueError):
            render_table([Column("a")], [[float("-inf")]])

    def test_huge_int_cell_rejected_with_value_error(self) -> None:
        with self.assertRaises(ValueError):
            render_table([Column("a")], [[10 ** 5000]])

    def test_huge_float_is_a_plain_float(self) -> None:
        out = render_table([Column("a")], [[1e308]])
        self.assertIn("1e+308", out)

    def test_surrogate_cell_rejected(self) -> None:
        with self.assertRaises(ValueError):
            render_table([Column("a")], [["\ud800"]])

    def test_style_must_be_enum(self) -> None:
        with self.assertRaises(TypeError):
            render_table([Column("a")], style="ascii")  # type: ignore[arg-type]

    def test_validation_happens_before_sorting(self) -> None:
        with self.assertRaises(TypeError):
            render_table([Column("a")], [[1], [object()]], sort_by=0)


if __name__ == "__main__":
    unittest.main()
