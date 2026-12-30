import unittest

from repo_ready.d30a_table_align_065 import (
    ASCII,
    MARKDOWN,
    Column,
    escape_cell,
    format_cell,
    normalize_text,
    render_table,
)

COLS = [
    Column("name", "Name"),
    Column("count", "Count", align="right"),
    Column("ok", "OK", align="center"),
]
ROWS = [
    {"name": "alpha", "count": 3, "ok": True},
    {"name": "beta", "count": 12, "ok": False},
]


class TestColumn(unittest.TestCase):
    def test_defaults(self) -> None:
        col = Column("k", "Header")
        self.assertEqual(col.align, "left")
        self.assertIsNone(col.max_width)

    def test_rejects_bad_key(self) -> None:
        for key in ("", None, 1):
            with self.subTest(key=key):
                with self.assertRaises((ValueError, TypeError)):
                    Column(key, "H")  # type: ignore[arg-type]

    def test_rejects_non_str_header(self) -> None:
        with self.assertRaises(TypeError):
            Column("k", ["H"])  # type: ignore[arg-type]

    def test_rejects_unknown_alignment(self) -> None:
        for align in ("middle", "", None, 1):
            with self.subTest(align=align):
                with self.assertRaises(ValueError):
                    Column("k", "H", align=align)  # type: ignore[arg-type]

    def test_rejects_bad_max_width(self) -> None:
        with self.assertRaises(ValueError):
            Column("k", "H", max_width=0)
        with self.assertRaises(ValueError):
            Column("k", "H", max_width=-3)
        with self.assertRaises(TypeError):
            Column("k", "H", max_width=2.5)  # type: ignore[arg-type]
        with self.assertRaises(TypeError):
            Column("k", "H", max_width=True)  # type: ignore[arg-type]


class TestEscaping(unittest.TestCase):
    def test_escape_pipe_and_backslash(self) -> None:
        self.assertEqual(escape_cell("a|b\\c"), "a\\|b\\\\c")

    def test_escape_rejects_non_str(self) -> None:
        with self.assertRaises(TypeError):
            escape_cell(["a"])  # type: ignore[arg-type]

    def test_normalize_collapses_line_breaks_and_tabs(self) -> None:
        self.assertEqual(normalize_text("a\r\nb\rc\nd\te"), "a b c d e")

    def test_normalize_rejects_control_characters(self) -> None:
        for text in ("a\x00b", "\x1b[31m", "x\x7fz"):
            with self.subTest(text=text):
                with self.assertRaises(ValueError):
                    normalize_text(text)

    def test_normalize_rejects_surrogates(self) -> None:
        with self.assertRaises(ValueError):
            normalize_text("\ud800")

    def test_normalize_rejects_non_str(self) -> None:
        with self.assertRaises(TypeError):
            normalize_text(b"bytes")  # type: ignore[arg-type]

    def test_rendered_pipe_is_escaped(self) -> None:
        out = render_table([{"name": "x|y", "count": 1, "ok": True}], COLS)
        self.assertIn("x\\|y", out)
        # three columns -> four separators, plus the escaped pipe in the cell
        self.assertEqual(out.splitlines()[2].count("|"), 5)

    def test_newline_in_value_stays_on_one_line(self) -> None:
        out = render_table([{"name": "one\ntwo", "count": 1, "ok": True}], COLS)
        self.assertEqual(len(out.splitlines()), 3)
        self.assertIn("one two", out)


class TestFormatCell(unittest.TestCase):
    def test_none_is_empty(self) -> None:
        self.assertEqual(format_cell(None), "")

    def test_bool_is_lowercase_word(self) -> None:
        self.assertEqual(format_cell(True), "true")
        self.assertEqual(format_cell(False), "false")

    def test_int_and_float(self) -> None:
        self.assertEqual(format_cell(0), "0")
        self.assertEqual(format_cell(-7), "-7")
        self.assertEqual(format_cell(1.5), "1.5")
        self.assertEqual(format_cell(1e308), "1e+308")

    def test_huge_int_renders_without_overflow(self) -> None:
        self.assertEqual(format_cell(10**40), "1" + "0" * 40)

    def test_non_finite_float_rejected(self) -> None:
        for value in (float("nan"), float("inf"), float("-inf")):
            with self.subTest(value=value):
                with self.assertRaises(ValueError):
                    format_cell(value)

    def test_unsupported_types_rejected(self) -> None:
        for value in ([1], {"a": 1}, (1,), b"x", object(), 1j):
            with self.subTest(value=value):
                with self.assertRaises(TypeError):
                    format_cell(value)

    def test_truncation_with_ellipsis(self) -> None:
        self.assertEqual(format_cell("abcdefgh", 6), "abc...")
        self.assertEqual(format_cell("abcdef", 6), "abcdef")

    def test_truncation_boundary_without_room_for_ellipsis(self) -> None:
        self.assertEqual(format_cell("abcdef", 3), "abc")
        self.assertEqual(format_cell("abcdef", 1), "a")

    def test_truncation_applies_before_escape(self) -> None:
        self.assertEqual(format_cell("a|b|c|d", 5), "a|...")

    def test_max_width_rejects_bad_values(self) -> None:
        with self.assertRaises(ValueError):
            format_cell("x", 0)
        with self.assertRaises(TypeError):
            format_cell("x", "3")  # type: ignore[arg-type]


class TestRenderMarkdown(unittest.TestCase):
    def test_exact_output(self) -> None:
        expected = "\n".join(
            [
                "| Name  | Count |  OK   |",
                "| :---- | ----: | :---: |",
                "| alpha |     3 | true  |",
                "| beta  |    12 | false |",
            ]
        )
        self.assertEqual(render_table(ROWS, COLS), expected)

    def test_default_style_is_markdown(self) -> None:
        self.assertEqual(render_table(ROWS, COLS), render_table(ROWS, COLS, style=MARKDOWN))

    def test_separator_dashes_at_least_three(self) -> None:
        out = render_table([{"k": "a"}], [Column("k", "x")])
        self.assertEqual(out.splitlines()[1], "| :-- |")

    def test_center_separator_has_colons_on_both_sides(self) -> None:
        out = render_table([{"k": "abcdef"}], [Column("k", "H", align="center")])
        self.assertEqual(out.splitlines()[1], "| :----: |")

    def test_right_separator(self) -> None:
        out = render_table([{"k": "a"}], [Column("k", "H", align="right")])
        self.assertEqual(out.splitlines()[1], "| --: |")

    def test_empty_rows_render_header_only(self) -> None:
        out = render_table([], COLS)
        self.assertEqual(
            out.splitlines(),
            ["| Name | Count | OK |", "| :--- | ----: | :-: |"],
        )

    def test_column_max_width_truncates_cells_and_header(self) -> None:
        cols = [Column("k", "LongHeader", max_width=6)]
        out = render_table([{"k": "abcdefghij"}], cols)
        self.assertEqual(out.splitlines()[0], "| Lon... |")
        self.assertIn("| abc... |", out)

    def test_no_trailing_newline(self) -> None:
        self.assertFalse(render_table(ROWS, COLS).endswith("\n"))


class TestRenderAscii(unittest.TestCase):
    def test_exact_output(self) -> None:
        expected = "\n".join(
            [
                "+-------+-------+-------+",
                "| Name  | Count |  OK   |",
                "+-------+-------+-------+",
                "| alpha |     3 | true  |",
                "| beta  |    12 | false |",
                "+-------+-------+-------+",
            ]
        )
        self.assertEqual(render_table(ROWS, COLS, style=ASCII), expected)

    def test_rejects_non_ascii_text(self) -> None:
        with self.assertRaises(ValueError):
            render_table([{"name": "caf\u00e9", "count": 1, "ok": True}], COLS, style=ASCII)

    def test_rejects_non_ascii_header(self) -> None:
        with self.assertRaises(ValueError):
            render_table([], [Column("k", "\u2713")], style=ASCII)

    def test_empty_rows_render_grid_header(self) -> None:
        out = render_table([], [Column("k", "Key")], style=ASCII)
        self.assertEqual(out.splitlines(), ["+-----+", "| Key |", "+-----+", "+-----+"])

    def test_unknown_style_rejected(self) -> None:
        with self.assertRaises(ValueError):
            render_table(ROWS, COLS, style="html")
        with self.assertRaises(ValueError):
            render_table(ROWS, COLS, style=None)  # type: ignore[arg-type]


class TestOrdering(unittest.TestCase):
    def test_input_order_kept_by_default(self) -> None:
        rows = [{"name": "b", "count": 1, "ok": True}, {"name": "a", "count": 2, "ok": True}]
        lines = render_table(rows, COLS).splitlines()
        self.assertTrue(lines[2].startswith("| b"))

    def test_sort_by_string_column(self) -> None:
        rows = [{"name": "b", "count": 1, "ok": True}, {"name": "a", "count": 2, "ok": True}]
        lines = render_table(rows, COLS, sort_by="name").splitlines()
        self.assertTrue(lines[2].startswith("| a"))
        self.assertTrue(lines[3].startswith("| b"))

    def test_sort_is_numeric_for_numbers(self) -> None:
        rows = [{"name": "x", "count": 10, "ok": True}, {"name": "y", "count": 9, "ok": True}]
        lines = render_table(rows, COLS, sort_by="count").splitlines()
        self.assertTrue(lines[2].startswith("| y"))
        self.assertTrue(lines[3].startswith("| x"))

    def test_sort_puts_none_first_then_bool_then_numbers_then_str(self) -> None:
        cols = [Column("v", "V")]
        rows = [{"v": "z"}, {"v": 5}, {"v": True}, {"v": None}]
        lines = render_table(rows, cols, sort_by="v").splitlines()[2:]
        self.assertEqual([line.strip("| ") for line in lines], ["", "true", "5", "z"])

    def test_sort_is_stable(self) -> None:
        cols = [Column("g", "G"), Column("i", "I")]
        rows = [{"g": "same", "i": 1}, {"g": "same", "i": 2}, {"g": "aa", "i": 3}]
        lines = render_table(rows, cols, sort_by="g").splitlines()[2:]
        self.assertEqual([line.split("|")[2].strip() for line in lines], ["3", "1", "2"])

    def test_sort_by_unknown_key_rejected(self) -> None:
        with self.assertRaises(ValueError):
            render_table(ROWS, COLS, sort_by="missing")
        with self.assertRaises(ValueError):
            render_table(ROWS, COLS, sort_by=0)  # type: ignore[arg-type]

    def test_output_is_deterministic(self) -> None:
        rows = [{"name": "b", "count": 2, "ok": False}, {"name": "a", "count": 1, "ok": True}]
        self.assertEqual(
            render_table(rows, COLS, sort_by="name"),
            render_table(list(rows), COLS, sort_by="name"),
        )


class TestEmptyAndBoundaryInputs(unittest.TestCase):
    def test_empty_row_values_render_blank_cells(self) -> None:
        out = render_table([{"name": "", "count": None, "ok": None}], COLS)
        self.assertEqual(out.splitlines()[2], "|      |       |    |")

    def test_single_char_column(self) -> None:
        out = render_table([{"k": "x"}], [Column("k", "k")])
        self.assertEqual(out.splitlines()[0], "| k |")

    def test_zero_and_negative_numbers(self) -> None:
        out = render_table([{"v": 0}, {"v": -1}], [Column("v", "V", align="right")])
        self.assertEqual(out.splitlines()[2:], ["|  0 |", "| -1 |"])

    def test_huge_int_cell(self) -> None:
        out = render_table([{"v": 10**30}], [Column("v", "V")])
        self.assertIn("1" + "0" * 30, out)


class TestInvalidInputs(unittest.TestCase):
    def test_columns_must_be_sequence(self) -> None:
        with self.assertRaises(TypeError):
            render_table([], "name")  # type: ignore[arg-type]
        with self.assertRaises(TypeError):
            render_table([], None)  # type: ignore[arg-type]

    def test_columns_must_not_be_empty(self) -> None:
        with self.assertRaises(ValueError):
            render_table([], [])

    def test_columns_must_be_column_instances(self) -> None:
        with self.assertRaises(TypeError):
            render_table([], [("k", "H")])  # type: ignore[list-item]

    def test_duplicate_column_keys_rejected(self) -> None:
        with self.assertRaises(ValueError):
            render_table([], [Column("k", "A"), Column("k", "B")])

    def test_rows_must_be_sequence(self) -> None:
        with self.assertRaises(TypeError):
            render_table("abc", COLS)  # type: ignore[arg-type]
        with self.assertRaises(TypeError):
            render_table(None, COLS)  # type: ignore[arg-type]

    def test_row_must_be_mapping(self) -> None:
        for row in (["alpha", 1, True], ("alpha",), "alpha", None):
            with self.subTest(row=row):
                with self.assertRaises(TypeError):
                    render_table([row], COLS)  # type: ignore[list-item]

    def test_row_with_non_str_key_rejected(self) -> None:
        row = {"name": "a", "count": 1, "ok": True, 5: "x"}
        with self.assertRaises(TypeError):
            render_table([row], COLS)

    def test_missing_key_rejected(self) -> None:
        with self.assertRaises(ValueError):
            render_table([{"name": "a", "count": 1}], COLS)

    def test_unknown_key_rejected_even_though_unused(self) -> None:
        row = {"name": "a", "count": 1, "ok": True, "extra": None}
        with self.assertRaises(ValueError):
            render_table([row], COLS)

    def test_unsupported_value_type_rejected(self) -> None:
        for value in ([1], {"a": 1}, b"x", set()):
            with self.subTest(value=value):
                with self.assertRaises(TypeError):
                    render_table([{"name": value, "count": 1, "ok": True}], COLS)

    def test_non_finite_float_rejected(self) -> None:
        with self.assertRaises(ValueError):
            render_table([{"name": float("nan"), "count": 1, "ok": True}], COLS)

    def test_non_finite_float_rejected_when_sorting(self) -> None:
        with self.assertRaises(ValueError):
            render_table(
                [{"name": "a", "count": float("inf"), "ok": True}],
                COLS,
                sort_by="count",
            )

    def test_control_character_in_value_rejected(self) -> None:
        with self.assertRaises(ValueError):
            render_table([{"name": "a\x00", "count": 1, "ok": True}], COLS)

    def test_unhashable_value_in_sort_column_rejected(self) -> None:
        with self.assertRaises(TypeError):
            render_table([{"name": [1], "count": 1, "ok": True}], COLS, sort_by="name")

    def test_invalid_row_does_not_yield_partial_output(self) -> None:
        with self.assertRaises(ValueError):
            render_table(ROWS + [{"name": "bad"}], COLS)


if __name__ == "__main__":
    unittest.main()
