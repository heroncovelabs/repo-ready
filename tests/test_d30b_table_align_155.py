import dataclasses
import math
import unittest

from repo_ready.d30b_table_align_155 import (
    ALIGNMENTS,
    FORMATS,
    Column,
    escape_markdown_cell,
    format_cell,
    render_table,
    truncate_text,
)

ROWS = [
    {"name": "python", "version": "3.12", "count": 2},
    {"name": "go", "version": "1.26", "count": 10},
]
COLS = [Column("name"), Column("version", "Ver", align="right"), Column("count", align="center")]


class TestColumn(unittest.TestCase):
    def test_defaults(self) -> None:
        col = Column("name")
        self.assertEqual(col.header, "name")
        self.assertEqual(col.align, "left")
        self.assertIsNone(col.max_width)

    def test_is_frozen(self) -> None:
        with self.assertRaises(dataclasses.FrozenInstanceError):
            Column("name").key = "other"  # type: ignore[misc]

    def test_key_must_be_str(self) -> None:
        with self.assertRaises(TypeError):
            Column(1)  # type: ignore[arg-type]

    def test_key_must_not_be_empty(self) -> None:
        with self.assertRaises(ValueError):
            Column("")

    def test_header_must_be_str_or_none(self) -> None:
        with self.assertRaises(TypeError):
            Column("a", header=["x"])  # type: ignore[arg-type]

    def test_align_must_be_str(self) -> None:
        with self.assertRaises(TypeError):
            Column("a", align=["left"])  # type: ignore[arg-type]

    def test_align_must_be_known(self) -> None:
        with self.assertRaises(ValueError):
            Column("a", align="justify")

    def test_max_width_rejects_bool(self) -> None:
        with self.assertRaises(TypeError):
            Column("a", max_width=True)  # type: ignore[arg-type]

    def test_max_width_rejects_float(self) -> None:
        with self.assertRaises(TypeError):
            Column("a", max_width=3.0)  # type: ignore[arg-type]

    def test_max_width_must_be_positive(self) -> None:
        with self.assertRaises(ValueError):
            Column("a", max_width=0)

    def test_max_width_accepts_one(self) -> None:
        self.assertEqual(Column("a", max_width=1).max_width, 1)


class TestFormatCell(unittest.TestCase):
    def test_none_is_empty(self) -> None:
        self.assertEqual(format_cell(None), "")

    def test_bool_is_lowercase_word(self) -> None:
        self.assertEqual(format_cell(True), "true")
        self.assertEqual(format_cell(False), "false")

    def test_int_and_big_int(self) -> None:
        self.assertEqual(format_cell(-7), "-7")
        self.assertEqual(format_cell(10**400), str(10**400))

    def test_float_repr(self) -> None:
        self.assertEqual(format_cell(1.5), "1.5")

    def test_str_unchanged(self) -> None:
        self.assertEqual(format_cell("a|b"), "a|b")

    def test_non_finite_float_rejected(self) -> None:
        for value in (math.nan, math.inf, -math.inf):
            with self.subTest(value=value):
                with self.assertRaises(ValueError):
                    format_cell(value)

    def test_unsupported_type_rejected(self) -> None:
        for value in ([1], {"a": 1}, object(), b"x"):
            with self.subTest(value=value):
                with self.assertRaises(TypeError):
                    format_cell(value)


class TestTruncateText(unittest.TestCase):
    def test_fits_unchanged(self) -> None:
        self.assertEqual(truncate_text("abc", 3), "abc")
        self.assertEqual(truncate_text("", 1), "")

    def test_long_gets_ellipsis(self) -> None:
        self.assertEqual(truncate_text("abcdefgh", 6), "abc...")

    def test_small_width_cut_hard(self) -> None:
        self.assertEqual(truncate_text("abcdef", 1), "a")
        self.assertEqual(truncate_text("abcdef", 3), "abc")

    def test_width_four_keeps_one_char(self) -> None:
        self.assertEqual(truncate_text("abcdef", 4), "a...")

    def test_text_must_be_str(self) -> None:
        with self.assertRaises(TypeError):
            truncate_text(b"abc", 3)  # type: ignore[arg-type]

    def test_width_must_be_int(self) -> None:
        with self.assertRaises(TypeError):
            truncate_text("abc", True)  # type: ignore[arg-type]
        with self.assertRaises(TypeError):
            truncate_text("abc", 2.0)  # type: ignore[arg-type]

    def test_width_must_be_positive(self) -> None:
        with self.assertRaises(ValueError):
            truncate_text("abc", 0)


class TestEscapeMarkdownCell(unittest.TestCase):
    def test_pipe_escaped(self) -> None:
        self.assertEqual(escape_markdown_cell("a|b"), "a\\|b")

    def test_backslash_escaped_before_pipe(self) -> None:
        self.assertEqual(escape_markdown_cell("a\\|b"), "a\\\\\\|b")

    def test_line_breaks_folded(self) -> None:
        self.assertEqual(escape_markdown_cell("a\r\nb\nc\rd"), "a b c d")

    def test_text_must_be_str(self) -> None:
        with self.assertRaises(TypeError):
            escape_markdown_cell(None)  # type: ignore[arg-type]


class TestRenderMarkdown(unittest.TestCase):
    def test_happy_path_alignment(self) -> None:
        out = render_table(COLS, ROWS)
        self.assertEqual(
            out,
            "| name   |  Ver | count |\n"
            "| :----- | ---: | :---: |\n"
            "| python | 3.12 |   2   |\n"
            "| go     | 1.26 |  10   |",
        )

    def test_default_format_is_markdown(self) -> None:
        self.assertEqual(render_table(COLS, ROWS), render_table(COLS, ROWS, fmt="markdown"))

    def test_empty_records_gives_header_only(self) -> None:
        out = render_table([Column("a")], [])
        self.assertEqual(out, "| a   |\n| :-- |")

    def test_pipe_in_cell_escaped(self) -> None:
        out = render_table([Column("a")], [{"a": "x|y"}])
        self.assertIn("| x\\|y |", out)

    def test_header_pipe_escaped(self) -> None:
        out = render_table([Column("a", header="p|q")], [])
        self.assertTrue(out.startswith("| p\\|q |"))

    def test_max_width_applied(self) -> None:
        out = render_table([Column("a", max_width=5)], [{"a": "abcdefgh"}])
        self.assertIn("| ab...", out)

    def test_none_and_bool_cells(self) -> None:
        out = render_table([Column("a"), Column("b")], [{"a": None, "b": True}])
        self.assertIn("|     | true |", out)

    def test_unicode_kept(self) -> None:
        out = render_table([Column("a")], [{"a": "é"}])
        self.assertIn("| é   |", out)


class TestRenderAscii(unittest.TestCase):
    def test_grid_output(self) -> None:
        out = render_table([Column("a"), Column("b", align="right")],
                           [{"a": "x", "b": 1}], fmt="ascii")
        self.assertEqual(
            out,
            "+-----+-----+\n"
            "| a   |   b |\n"
            "+-----+-----+\n"
            "| x   |   1 |\n"
            "+-----+-----+",
        )

    def test_non_ascii_replaced(self) -> None:
        out = render_table([Column("a")], [{"a": "é"}], fmt="ascii")
        self.assertIn("| ?   |", out)
        out.encode("ascii")

    def test_pipes_not_escaped(self) -> None:
        out = render_table([Column("a")], [{"a": "x|y"}], fmt="ascii")
        self.assertIn("| x|y |", out)

    def test_center_padding_even_gap(self) -> None:
        out = render_table([Column("a", align="center")], [{"a": "x"}], fmt="ascii")
        self.assertIn("|  x  |", out)

    def test_center_padding_odd_gap_extra_space_on_right(self) -> None:
        out = render_table([Column("a", align="center")], [{"a": "xy"}], fmt="ascii")
        self.assertIn("| xy  |", out)

    def test_empty_records(self) -> None:
        out = render_table([Column("a")], [], fmt="ascii")
        self.assertEqual(out, "+-----+\n| a   |\n+-----+\n+-----+")


class TestOrdering(unittest.TestCase):
    def test_input_order_kept_without_sort(self) -> None:
        out = render_table([Column("n")], [{"n": 2}, {"n": 1}], fmt="ascii")
        self.assertLess(out.index("| 2"), out.index("| 1"))

    def test_numeric_sort(self) -> None:
        out = render_table([Column("n")], [{"n": 10}, {"n": 9}, {"n": 2.5}],
                           fmt="ascii", sort_by="n")
        lines = [ln for ln in out.splitlines() if ln.startswith("| ")][1:]
        self.assertEqual([ln.split("|")[1].strip() for ln in lines], ["2.5", "9", "10"])

    def test_mixed_types_sorted_numbers_strings_bools_none(self) -> None:
        values = [None, True, "b", 3, "a", False]
        out = render_table([Column("v")], [{"v": v} for v in values], fmt="ascii", sort_by="v")
        cells = [ln.split("|")[1].strip() for ln in out.splitlines() if ln.startswith("| ")][1:]
        self.assertEqual(cells, ["3", "a", "b", "false", "true", ""])

    def test_stable_for_ties(self) -> None:
        recs = [{"k": 1, "t": "first"}, {"k": 1, "t": "second"}]
        out = render_table([Column("k"), Column("t")], recs, fmt="ascii", sort_by="k")
        self.assertLess(out.index("first"), out.index("second"))

    def test_deterministic_repeat(self) -> None:
        self.assertEqual(render_table(COLS, ROWS, sort_by="name"),
                         render_table(COLS, ROWS, sort_by="name"))

    def test_sort_by_unknown_key(self) -> None:
        with self.assertRaises(ValueError):
            render_table(COLS, ROWS, sort_by="missing")

    def test_sort_by_wrong_type(self) -> None:
        with self.assertRaises(TypeError):
            render_table(COLS, ROWS, sort_by=1)  # type: ignore[arg-type]


class TestLineBreaks(unittest.TestCase):
    def test_newline_in_cell_folded(self) -> None:
        out = render_table([Column("a")], [{"a": "x\ny"}], fmt="ascii")
        self.assertIn("| x y |", out)
        self.assertEqual(len(out.splitlines()), 5)

    def test_newline_in_header_folded(self) -> None:
        out = render_table([Column("a", header="x\ny")], [], fmt="markdown")
        self.assertEqual(len(out.splitlines()), 2)


class TestRenderValidation(unittest.TestCase):
    def test_columns_must_be_sequence(self) -> None:
        with self.assertRaises(TypeError):
            render_table("abc", ROWS)  # type: ignore[arg-type]
        with self.assertRaises(TypeError):
            render_table(None, ROWS)  # type: ignore[arg-type]

    def test_columns_must_not_be_empty(self) -> None:
        with self.assertRaises(ValueError):
            render_table([], ROWS)

    def test_column_must_be_column(self) -> None:
        with self.assertRaises(TypeError):
            render_table(["name"], ROWS)  # type: ignore[list-item]

    def test_duplicate_keys_rejected(self) -> None:
        with self.assertRaises(ValueError):
            render_table([Column("a"), Column("a")], [])

    def test_fmt_must_be_str(self) -> None:
        with self.assertRaises(TypeError):
            render_table(COLS, ROWS, fmt=["ascii"])  # type: ignore[arg-type]

    def test_fmt_must_be_known(self) -> None:
        with self.assertRaises(ValueError):
            render_table(COLS, ROWS, fmt="html")

    def test_records_must_be_iterable(self) -> None:
        with self.assertRaises(TypeError):
            render_table(COLS, 5)  # type: ignore[arg-type]

    def test_records_must_not_be_string_or_mapping(self) -> None:
        with self.assertRaises(TypeError):
            render_table([Column("a")], "abc")  # type: ignore[arg-type]
        with self.assertRaises(TypeError):
            render_table([Column("a")], {"a": 1})  # type: ignore[arg-type]

    def test_record_must_be_mapping(self) -> None:
        with self.assertRaises(TypeError):
            render_table([Column("a")], [["a"]])  # type: ignore[list-item]

    def test_record_key_must_be_str(self) -> None:
        with self.assertRaises(TypeError):
            render_table([Column("a")], [{"a": 1, 2: 3}])

    def test_record_value_type_checked_even_for_unused_field(self) -> None:
        with self.assertRaises(TypeError):
            render_table([Column("a")], [{"a": 1, "extra": [1, 2]}])

    def test_record_value_non_finite_rejected_even_when_unused(self) -> None:
        with self.assertRaises(ValueError):
            render_table([Column("a")], [{"a": 1, "extra": math.nan}])

    def test_missing_column_key(self) -> None:
        with self.assertRaises(ValueError):
            render_table([Column("a"), Column("b")], [{"a": 1}])

    def test_error_in_later_record_raises(self) -> None:
        with self.assertRaises(TypeError):
            render_table([Column("a")], [{"a": 1}, {"a": {}}])

    def test_list_of_list_value_does_not_crash_hashing(self) -> None:
        with self.assertRaises(TypeError):
            render_table([Column("a")], [{"a": [[1]]}])


class TestConstants(unittest.TestCase):
    def test_alignments_and_formats(self) -> None:
        self.assertEqual(ALIGNMENTS, ("left", "right", "center"))
        self.assertEqual(FORMATS, ("ascii", "markdown"))


if __name__ == "__main__":
    unittest.main()
