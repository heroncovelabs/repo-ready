import unittest
from dataclasses import FrozenInstanceError

from repo_ready.d29a_table_align_125 import (
    ELLIPSIS,
    MIN_MAX_WIDTH,
    Align,
    Column,
    escape_markdown,
    format_cell,
    pad_text,
    render_table,
    truncate_text,
)


class TestAlignAndColumn(unittest.TestCase):
    def test_align_values(self) -> None:
        self.assertEqual({a.value for a in Align}, {"left", "right", "center"})

    def test_column_defaults(self) -> None:
        col = Column("name")
        self.assertEqual(col.header, "name")
        self.assertIs(col.align, Align.LEFT)
        self.assertIsNone(col.max_width)

    def test_column_title_overrides_header(self) -> None:
        self.assertEqual(Column("name", "Name").header, "Name")

    def test_column_is_frozen(self) -> None:
        with self.assertRaises(FrozenInstanceError):
            Column("name").key = "other"  # type: ignore[misc]

    def test_column_accepts_minimum_width(self) -> None:
        self.assertEqual(Column("a", max_width=MIN_MAX_WIDTH).max_width, MIN_MAX_WIDTH)

    def test_column_rejects_non_str_key(self) -> None:
        for key in (1, None, b"a", ["a"]):
            with self.subTest(key=key):
                with self.assertRaises(TypeError):
                    Column(key)  # type: ignore[arg-type]

    def test_column_rejects_empty_key(self) -> None:
        with self.assertRaises(ValueError):
            Column("")

    def test_column_rejects_non_str_title(self) -> None:
        with self.assertRaises(TypeError):
            Column("a", title=3)  # type: ignore[arg-type]

    def test_column_rejects_wrong_align(self) -> None:
        with self.assertRaises(TypeError):
            Column("a", align="left")  # type: ignore[arg-type]

    def test_column_rejects_bool_max_width(self) -> None:
        with self.assertRaises(TypeError):
            Column("a", max_width=True)  # type: ignore[arg-type]

    def test_column_rejects_float_max_width(self) -> None:
        with self.assertRaises(TypeError):
            Column("a", max_width=10.0)  # type: ignore[arg-type]

    def test_column_rejects_too_small_max_width(self) -> None:
        with self.assertRaises(ValueError):
            Column("a", max_width=MIN_MAX_WIDTH - 1)


class TestFormatCell(unittest.TestCase):
    def test_none_is_empty(self) -> None:
        self.assertEqual(format_cell(None), "")

    def test_bool_is_lowercase_word(self) -> None:
        self.assertEqual(format_cell(True), "true")
        self.assertEqual(format_cell(False), "false")

    def test_int_and_float(self) -> None:
        self.assertEqual(format_cell(0), "0")
        self.assertEqual(format_cell(-42), "-42")
        self.assertEqual(format_cell(1.5), "1.5")

    def test_string_passes_through(self) -> None:
        self.assertEqual(format_cell("plain text"), "plain text")

    def test_tabs_and_newlines_fold_to_space(self) -> None:
        self.assertEqual(format_cell("a\tb\nc\rd"), "a b c d")

    def test_rejects_non_printable_control_character(self) -> None:
        for text in ("a\x00b", "\x1b[31m", "x\x07"):
            with self.subTest(text=text):
                with self.assertRaises(ValueError):
                    format_cell(text)

    def test_rejects_non_finite_float(self) -> None:
        for value in (float("nan"), float("inf"), float("-inf")):
            with self.subTest(value=value):
                with self.assertRaises(ValueError):
                    format_cell(value)

    def test_rejects_unsupported_types(self) -> None:
        for value in ([1], {"a": 1}, (1,), object(), b"bytes", set()):
            with self.subTest(value=value):
                with self.assertRaises(TypeError):
                    format_cell(value)  # type: ignore[arg-type]

    def test_huge_int_raises_value_error_not_overflow(self) -> None:
        huge = 10 ** 5000
        with self.assertRaises(ValueError):
            format_cell(huge)

    def test_huge_int_does_not_overflow_in_render(self) -> None:
        with self.assertRaises(ValueError):
            render_table([{"n": 10 ** 5000}], [Column("n")])


class TestTruncateText(unittest.TestCase):
    def test_short_text_unchanged(self) -> None:
        self.assertEqual(truncate_text("abc", MIN_MAX_WIDTH), "abc")
        self.assertEqual(truncate_text("abc", 10), "abc")

    def test_long_text_gets_ellipsis_within_width(self) -> None:
        out = truncate_text("abcdefghij", 6)
        self.assertEqual(out, "abc" + ELLIPSIS)
        self.assertEqual(len(out), 6)

    def test_minimum_width_keeps_one_character(self) -> None:
        self.assertEqual(truncate_text("abcdef", MIN_MAX_WIDTH), "a" + ELLIPSIS)

    def test_empty_text(self) -> None:
        self.assertEqual(truncate_text("", 4), "")

    def test_rejects_width_below_minimum(self) -> None:
        with self.assertRaises(ValueError):
            truncate_text("abc", MIN_MAX_WIDTH - 1)

    def test_rejects_bad_types(self) -> None:
        with self.assertRaises(TypeError):
            truncate_text(12, 5)  # type: ignore[arg-type]
        with self.assertRaises(TypeError):
            truncate_text("abc", "5")  # type: ignore[arg-type]
        with self.assertRaises(TypeError):
            truncate_text("abc", False)  # type: ignore[arg-type]


class TestPadText(unittest.TestCase):
    def test_left(self) -> None:
        self.assertEqual(pad_text("ab", 5, Align.LEFT), "ab   ")

    def test_right(self) -> None:
        self.assertEqual(pad_text("ab", 5, Align.RIGHT), "   ab")

    def test_center_puts_extra_space_on_right(self) -> None:
        self.assertEqual(pad_text("ab", 5, Align.CENTER), " ab  ")
        self.assertEqual(pad_text("ab", 4, Align.CENTER), " ab ")

    def test_exact_width_unchanged(self) -> None:
        for align in Align:
            with self.subTest(align=align):
                self.assertEqual(pad_text("abc", 3, align), "abc")

    def test_zero_width_empty_text(self) -> None:
        self.assertEqual(pad_text("", 0, Align.LEFT), "")

    def test_rejects_text_wider_than_width(self) -> None:
        with self.assertRaises(ValueError):
            pad_text("abcdef", 3, Align.LEFT)

    def test_rejects_negative_width(self) -> None:
        with self.assertRaises(ValueError):
            pad_text("a", -1, Align.LEFT)

    def test_rejects_wrong_align(self) -> None:
        with self.assertRaises(TypeError):
            pad_text("a", 3, "left")  # type: ignore[arg-type]

    def test_rejects_bool_width(self) -> None:
        with self.assertRaises(TypeError):
            pad_text("a", True, Align.LEFT)  # type: ignore[arg-type]


class TestEscapeMarkdown(unittest.TestCase):
    def test_escapes_pipe(self) -> None:
        self.assertEqual(escape_markdown("a|b"), "a\\|b")

    def test_escapes_backslash_first(self) -> None:
        self.assertEqual(escape_markdown("a\\|b"), "a\\\\\\|b")

    def test_plain_text_unchanged(self) -> None:
        self.assertEqual(escape_markdown("plain"), "plain")

    def test_rejects_non_str(self) -> None:
        with self.assertRaises(TypeError):
            escape_markdown(None)  # type: ignore[arg-type]


class TestRenderAscii(unittest.TestCase):
    def test_happy_path_exact_output(self) -> None:
        rows = [{"name": "alpha", "score": 94}, {"name": "beta", "score": 7}]
        cols = [Column("name", "Name"), Column("score", "Score", align=Align.RIGHT)]
        expected = (
            "+-------+-------+\n"
            "| Name  | Score |\n"
            "+-------+-------+\n"
            "| alpha |    94 |\n"
            "| beta  |     7 |\n"
            "+-------+-------+\n"
        )
        self.assertEqual(render_table(rows, cols), expected)

    def test_center_alignment(self) -> None:
        out = render_table([{"a": "x"}], [Column("a", align=Align.CENTER)])
        self.assertIn("| a |", out)
        self.assertIn("| x |", out)

    def test_center_alignment_within_wider_column(self) -> None:
        out = render_table([{"a": "ab"}], [Column("a", "abcde", align=Align.CENTER)])
        self.assertIn("|  ab   |", out)
        self.assertIn("| abcde |", out)

    def test_empty_rows_render_header_only(self) -> None:
        out = render_table([], [Column("a", "Head")])
        self.assertEqual(out, "+------+\n| Head |\n+------+\n+------+\n")

    def test_empty_cells_render_blank(self) -> None:
        out = render_table([{"a": None}], [Column("a", "A")])
        self.assertIn("|   |", out)

    def test_column_max_width_truncates_header_and_cells(self) -> None:
        out = render_table(
            [{"a": "abcdefghijk"}], [Column("a", "LongHeader", max_width=6)]
        )
        self.assertIn("| Lon... |", out)
        self.assertIn("| abc... |", out)

    def test_width_equals_longest_cell_when_uncapped(self) -> None:
        out = render_table([{"a": "xxxxxxxx"}], [Column("a", "h")])
        self.assertIn("| h        |", out)

    def test_header_defaults_to_key(self) -> None:
        out = render_table([{"k": 1}], [Column("k")])
        self.assertIn("| k |", out)

    def test_output_ends_with_single_newline(self) -> None:
        out = render_table([{"a": "1"}], [Column("a")])
        self.assertTrue(out.endswith("\n"))
        self.assertFalse(out.endswith("\n\n"))

    def test_pipe_in_ascii_is_not_escaped(self) -> None:
        out = render_table([{"a": "x|y"}], [Column("a")])
        self.assertIn("| x|y |", out)

    def test_tab_folds_to_space_in_cell(self) -> None:
        out = render_table([{"a": "x\ty"}], [Column("a")])
        self.assertIn("| x y |", out)

    def test_zero_width_column_still_renders(self) -> None:
        out = render_table([{"a": ""}], [Column("a", "")])
        self.assertEqual(out, "+---+\n|   |\n+---+\n|   |\n+---+\n")


class TestRenderMarkdown(unittest.TestCase):
    def test_happy_path_exact_output(self) -> None:
        rows = [{"name": "alpha", "score": 94}]
        cols = [Column("name", "Name"), Column("score", "Score", align=Align.RIGHT)]
        expected = (
            "| Name  | Score |\n"
            "| :---- | ----: |\n"
            "| alpha |    94 |\n"
        )
        self.assertEqual(render_table(rows, cols, style="markdown"), expected)

    def test_center_separator(self) -> None:
        out = render_table([{"a": "x"}], [Column("a", "abc", align=Align.CENTER)], style="markdown")
        self.assertIn("| :-: |", out)
        self.assertIn("| abc |", out)

    def test_pipe_and_backslash_are_escaped(self) -> None:
        out = render_table([{"a": "x|y\\z"}], [Column("a")], style="markdown")
        self.assertIn("x\\|y\\\\z", out)

    def test_header_pipe_is_escaped(self) -> None:
        out = render_table([], [Column("a", "p|q")], style="markdown")
        self.assertTrue(out.startswith("| p\\|q |"))

    def test_rows_are_aligned_with_escaped_text(self) -> None:
        out = render_table(
            [{"a": "a|b"}, {"a": "cc"}], [Column("a", "h")], style="markdown"
        )
        lines = out.splitlines()
        self.assertEqual(len({len(line) for line in lines}), 1)

    def test_empty_rows_header_and_separator_only(self) -> None:
        out = render_table([], [Column("a")], style="markdown")
        self.assertEqual(out, "| a   |\n| :-- |\n")

    def test_separator_width_matches_header(self) -> None:
        out = render_table([], [Column("abcd", align=Align.RIGHT)], style="markdown")
        self.assertEqual(out, "| abcd |\n| ---: |\n")


class TestSorting(unittest.TestCase):
    def test_sort_by_key_is_ascending_by_text(self) -> None:
        rows = [{"n": "b"}, {"n": "a"}, {"n": "c"}]
        out = render_table(rows, [Column("n")], sort_by="n")
        body = [line for line in out.splitlines() if line.startswith("| ") and "n" not in line]
        self.assertEqual([line.strip("| ") for line in body], ["a", "b", "c"])

    def test_sort_is_stable_for_equal_keys(self) -> None:
        rows = [{"k": "same", "v": 1}, {"k": "same", "v": 2}, {"k": "a", "v": 3}]
        out = render_table(rows, [Column("k"), Column("v")], sort_by="k")
        lines = out.splitlines()[3:-1]
        self.assertTrue(lines[0].endswith("3 |"))
        self.assertTrue(lines[1].endswith("1 |"))
        self.assertTrue(lines[2].endswith("2 |"))

    def test_no_sort_keeps_input_order(self) -> None:
        rows = [{"n": "b"}, {"n": "a"}]
        out = render_table(rows, [Column("n")])
        self.assertLess(out.index("| b"), out.index("| a"))

    def test_sort_by_unknown_key_rejected(self) -> None:
        with self.assertRaises(ValueError):
            render_table([], [Column("a")], sort_by="zzz")

    def test_sort_by_non_str_rejected(self) -> None:
        with self.assertRaises(TypeError):
            render_table([], [Column("a")], sort_by=0)  # type: ignore[arg-type]

    def test_sort_uses_formatted_text(self) -> None:
        rows = [{"v": 10}, {"v": 9}]
        out = render_table(rows, [Column("v")], sort_by="v")
        self.assertLess(out.index("| 10"), out.index("| 9 "))


class TestDeterminism(unittest.TestCase):
    def test_identical_input_identical_output(self) -> None:
        rows = [{"a": "x", "b": 1.25}, {"a": None, "b": False}]
        cols = [Column("a"), Column("b", align=Align.RIGHT)]
        for style in ("ascii", "markdown"):
            with self.subTest(style=style):
                first = render_table(rows, cols, style=style)
                for _ in range(3):
                    self.assertEqual(render_table(rows, cols, style=style), first)

    def test_input_records_not_mutated(self) -> None:
        row = {"a": "x"}
        render_table([row], [Column("a")], sort_by="a")
        self.assertEqual(row, {"a": "x"})


class TestRenderInvalidInput(unittest.TestCase):
    def test_empty_columns_rejected(self) -> None:
        with self.assertRaises(ValueError):
            render_table([], [])

    def test_columns_must_be_sequence(self) -> None:
        with self.assertRaises(TypeError):
            render_table([], None)  # type: ignore[arg-type]
        with self.assertRaises(TypeError):
            render_table([], "ab")  # type: ignore[arg-type]

    def test_columns_must_contain_column_objects(self) -> None:
        with self.assertRaises(TypeError):
            render_table([], ["a"])  # type: ignore[list-item]

    def test_duplicate_column_keys_rejected(self) -> None:
        with self.assertRaises(ValueError):
            render_table([], [Column("a"), Column("a", "other")])

    def test_rows_must_be_sequence(self) -> None:
        with self.assertRaises(TypeError):
            render_table(None, [Column("a")])  # type: ignore[arg-type]
        with self.assertRaises(TypeError):
            render_table("abc", [Column("a")])  # type: ignore[arg-type]

    def test_row_must_be_mapping(self) -> None:
        for row in (["a"], "a", 3, None):
            with self.subTest(row=row):
                with self.assertRaises(TypeError):
                    render_table([row], [Column("a")])  # type: ignore[list-item]

    def test_row_with_non_str_key_rejected(self) -> None:
        with self.assertRaises(TypeError):
            render_table([{1: "x", "a": "y"}], [Column("a")])  # type: ignore[dict-item]

    def test_missing_key_rejected(self) -> None:
        with self.assertRaises(ValueError):
            render_table([{"b": 1}], [Column("a")])

    def test_unknown_extra_key_rejected(self) -> None:
        with self.assertRaises(ValueError):
            render_table([{"a": 1, "zz": 2}], [Column("a")])

    def test_extra_key_rejected_even_without_cell_effect(self) -> None:
        with self.assertRaises(ValueError):
            render_table([{"a": 1, "extra": [1, 2]}], [Column("a")])

    def test_second_row_malformed_is_reported(self) -> None:
        with self.assertRaises(ValueError):
            render_table([{"a": 1}, {"b": 2}], [Column("a")])

    def test_unsupported_cell_type_rejected(self) -> None:
        with self.assertRaises(TypeError):
            render_table([{"a": [1]}], [Column("a")])

    def test_nan_cell_rejected(self) -> None:
        with self.assertRaises(ValueError):
            render_table([{"a": float("nan")}], [Column("a")])

    def test_control_character_cell_rejected(self) -> None:
        with self.assertRaises(ValueError):
            render_table([{"a": "bad\x00"}], [Column("a")])

    def test_control_character_in_header_rejected(self) -> None:
        with self.assertRaises(ValueError):
            render_table([], [Column("a", "bad\x1b")])

    def test_style_must_be_known(self) -> None:
        with self.assertRaises(ValueError):
            render_table([], [Column("a")], style="html")  # type: ignore[arg-type]

    def test_style_must_be_str(self) -> None:
        with self.assertRaises(TypeError):
            render_table([], [Column("a")], style=None)  # type: ignore[arg-type]


if __name__ == "__main__":
    unittest.main()
