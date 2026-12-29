import dataclasses
import unittest

from repo_ready.d29a_table_align_155 import (
    ALIGNMENTS,
    FORMATS,
    Column,
    escape_cell,
    render_table,
    truncate_text,
)

ROWS = [
    {"name": "alpha", "qty": 3},
    {"name": "b", "qty": 120},
]


class TestColumn(unittest.TestCase):
    def test_defaults(self) -> None:
        col = Column("name")
        self.assertEqual(col.title, "name")
        self.assertEqual(col.align, "left")
        self.assertIsNone(col.max_width)

    def test_header_overrides_title(self) -> None:
        self.assertEqual(Column("name", header="Name").title, "Name")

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

    def test_header_must_not_be_empty(self) -> None:
        with self.assertRaises(ValueError):
            Column("a", header="")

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

    def test_max_width_one_is_allowed(self) -> None:
        self.assertEqual(Column("a", max_width=1).max_width, 1)


class TestEscapeCell(unittest.TestCase):
    def test_plain_text_unchanged(self) -> None:
        self.assertEqual(escape_cell("hello world"), "hello world")

    def test_newline_tab_carriage_return(self) -> None:
        self.assertEqual(escape_cell("a\nb\tc\rd"), "a\\nb\\tc\\rd")

    def test_other_control_characters_are_hex_escaped(self) -> None:
        self.assertEqual(escape_cell("\x00\x1b\x7f"), "\\x00\\x1b\\x7f")

    def test_ascii_keeps_pipe_and_backslash(self) -> None:
        self.assertEqual(escape_cell("a|b\\c", "ascii"), "a|b\\c")

    def test_markdown_escapes_pipe_and_backslash(self) -> None:
        self.assertEqual(escape_cell("a|b\\c", "markdown"), "a\\|b\\\\c")

    def test_markdown_backslash_is_escaped_before_pipe(self) -> None:
        self.assertEqual(escape_cell("\\|", "markdown"), "\\\\\\|")

    def test_empty_string(self) -> None:
        self.assertEqual(escape_cell(""), "")

    def test_rejects_non_str_text(self) -> None:
        with self.assertRaises(TypeError):
            escape_cell(None)  # type: ignore[arg-type]

    def test_rejects_non_str_fmt(self) -> None:
        with self.assertRaises(TypeError):
            escape_cell("a", ["ascii"])  # type: ignore[arg-type]

    def test_rejects_unknown_fmt(self) -> None:
        with self.assertRaises(ValueError):
            escape_cell("a", "html")


class TestTruncateText(unittest.TestCase):
    def test_short_text_unchanged(self) -> None:
        self.assertEqual(truncate_text("abc", 3), "abc")

    def test_long_text_gets_ellipsis(self) -> None:
        self.assertEqual(truncate_text("abcdefgh", 6), "abc...")

    def test_width_four_keeps_one_char(self) -> None:
        self.assertEqual(truncate_text("abcdefgh", 4), "a...")

    def test_width_three_has_no_room_for_ellipsis(self) -> None:
        self.assertEqual(truncate_text("abcdefgh", 3), "abc")

    def test_width_one(self) -> None:
        self.assertEqual(truncate_text("abc", 1), "a")

    def test_result_never_exceeds_width(self) -> None:
        for width in range(1, 12):
            self.assertLessEqual(len(truncate_text("x" * 20, width)), width)

    def test_rejects_non_str_text(self) -> None:
        with self.assertRaises(TypeError):
            truncate_text(12345, 3)  # type: ignore[arg-type]

    def test_rejects_bool_width(self) -> None:
        with self.assertRaises(TypeError):
            truncate_text("abc", True)  # type: ignore[arg-type]

    def test_rejects_zero_width(self) -> None:
        with self.assertRaises(ValueError):
            truncate_text("abc", 0)

    def test_rejects_negative_width(self) -> None:
        with self.assertRaises(ValueError):
            truncate_text("abc", -2)


class TestRenderAscii(unittest.TestCase):
    def test_basic_grid(self) -> None:
        out = render_table(ROWS, [Column("name"), Column("qty", align="right")])
        self.assertEqual(
            out,
            "\n".join(
                [
                    "+-------+-----+",
                    "| name  | qty |",
                    "+-------+-----+",
                    "| alpha |   3 |",
                    "| b     | 120 |",
                    "+-------+-----+",
                ]
            ),
        )

    def test_default_format_is_ascii(self) -> None:
        self.assertEqual(
            render_table(ROWS, [Column("name")]),
            render_table(ROWS, [Column("name")], fmt="ascii"),
        )

    def test_header_text_is_used(self) -> None:
        out = render_table(ROWS, [Column("name", header="Name")])
        self.assertIn("| Name  |", out)

    def test_center_alignment(self) -> None:
        out = render_table([{"a": "x"}], [Column("a", header="abcde", align="center")])
        self.assertIn("|   x   |", out)

    def test_center_alignment_odd_gap_puts_extra_space_right(self) -> None:
        out = render_table([{"a": "xy"}], [Column("a", header="abcde", align="center")])
        self.assertEqual(out.split("\n")[3], "|  xy   |")

    def test_right_alignment(self) -> None:
        out = render_table([{"a": "x"}], [Column("a", header="abc", align="right")])
        self.assertIn("|   x |", out)

    def test_no_trailing_newline(self) -> None:
        self.assertFalse(render_table(ROWS, [Column("name")]).endswith("\n"))

    def test_none_renders_empty(self) -> None:
        out = render_table([{"a": None}], [Column("a")])
        self.assertEqual(out.split("\n")[3], "|   |")

    def test_bool_renders_as_word(self) -> None:
        out = render_table([{"a": True}, {"a": False}], [Column("a")])
        self.assertIn("| True  |", out)
        self.assertIn("| False |", out)

    def test_float_renders_with_repr(self) -> None:
        out = render_table([{"a": 1.5}], [Column("a")])
        self.assertIn("| 1.5 |", out)

    def test_int_renders_decimal(self) -> None:
        out = render_table([{"a": 10**30}], [Column("a")])
        self.assertIn(str(10**30), out)

    def test_newline_in_cell_is_escaped(self) -> None:
        out = render_table([{"a": "x\ny"}], [Column("a")])
        self.assertEqual(len(out.split("\n")), 5)
        self.assertIn("| x\\ny |", out)

    def test_pipe_not_escaped_in_ascii(self) -> None:
        out = render_table([{"a": "x|y"}], [Column("a")])
        self.assertIn("x|y", out)


class TestRenderMarkdown(unittest.TestCase):
    def test_basic_table(self) -> None:
        out = render_table(
            ROWS,
            [Column("name"), Column("qty", align="right")],
            fmt="markdown",
        )
        self.assertEqual(
            out,
            "\n".join(
                [
                    "| name  | qty |",
                    "| ----- | --: |",
                    "| alpha |   3 |",
                    "| b     | 120 |",
                ]
            ),
        )

    def test_separator_alignment_markers(self) -> None:
        cols = [
            Column("a", align="left"),
            Column("b", align="center"),
            Column("c", align="right"),
        ]
        out = render_table([{"a": "x", "b": "y", "c": "z"}], cols, fmt="markdown")
        sep = out.split("\n")[1]
        self.assertEqual(sep, "| --- | :-: | --: |")

    def test_center_alignment_cell(self) -> None:
        out = render_table(
            [{"a": "x"}],
            [Column("a", header="abcde", align="center")],
            fmt="markdown",
        )
        self.assertEqual(out.split("\n")[2], "|   x   |")

    def test_pipe_and_backslash_escaped(self) -> None:
        out = render_table([{"a": "x|y\\z"}], [Column("a")], fmt="markdown")
        self.assertIn("x\\|y\\\\z", out)
        self.assertEqual(len(out.split("\n")), 3)

    def test_header_pipe_escaped(self) -> None:
        out = render_table([], [Column("a", header="p|q")], fmt="markdown")
        self.assertEqual(out.split("\n")[0], "| p\\|q |")

    def test_minimum_column_width_for_separator(self) -> None:
        out = render_table([{"a": "x"}], [Column("a")], fmt="markdown")
        self.assertEqual(out.split("\n")[1], "| --- |")

    def test_rows_have_same_pipe_count(self) -> None:
        cols = [Column("a"), Column("b", align="right")]
        out = render_table(
            [{"a": "one", "b": 1}, {"a": "two words", "b": 22}],
            cols,
            fmt="markdown",
        )
        counts = {line.count("|") for line in out.split("\n")}
        self.assertEqual(counts, {3})


class TestEmptyAndBoundaryInputs(unittest.TestCase):
    def test_no_rows_renders_header_only_ascii(self) -> None:
        out = render_table([], [Column("name")])
        self.assertEqual(
            out, "\n".join(["+------+", "| name |", "+------+", "+------+"])
        )

    def test_no_rows_renders_header_only_markdown(self) -> None:
        out = render_table([], [Column("name")], fmt="markdown")
        self.assertEqual(out, "| name |\n| ---- |")

    def test_empty_string_cell_gets_column_width(self) -> None:
        out = render_table([{"a": ""}], [Column("a")])
        self.assertEqual(out.split("\n")[3], "|   |")

    def test_column_without_rows_uses_header_width(self) -> None:
        out = render_table([], [Column("a", header="header")])
        self.assertIn("| header |", out)

    def test_max_width_one_truncates_to_single_char(self) -> None:
        out = render_table([{"a": "abcdef"}], [Column("a", max_width=1)])
        self.assertEqual(out.split("\n")[3], "| a |")

    def test_max_width_truncates_cells_and_header(self) -> None:
        out = render_table(
            [{"a": "abcdefghij"}],
            [Column("a", header="headerheader", max_width=6)],
        )
        self.assertIn("| hea... |", out)
        self.assertIn("| abc... |", out)

    def test_max_width_at_cell_length_keeps_text(self) -> None:
        out = render_table([{"a": "abcd"}], [Column("a", max_width=4)])
        self.assertIn("| abcd |", out)

    def test_large_int_within_digit_limit(self) -> None:
        big = 10**1000
        out = render_table([{"a": big}], [Column("a")])
        self.assertIn(str(big), out)

    def test_zero_and_negative_numbers(self) -> None:
        out = render_table([{"a": 0}, {"a": -7}], [Column("a", align="right")])
        self.assertIn("|  0 |", out)
        self.assertIn("| -7 |", out)

    def test_unicode_text_width_counts_characters(self) -> None:
        out = render_table([{"a": "é"}], [Column("a")])
        self.assertIn("| é |", out)


class TestOrdering(unittest.TestCase):
    def test_input_order_kept_without_sort(self) -> None:
        rows = [{"a": "b"}, {"a": "a"}]
        out = render_table(rows, [Column("a")])
        self.assertEqual(out.split("\n")[3], "| b |")

    def test_sort_by_column(self) -> None:
        rows = [{"a": "b"}, {"a": "c"}, {"a": "a"}]
        out = render_table(rows, [Column("a")], sort_by="a")
        lines = out.split("\n")
        self.assertEqual([lines[3], lines[4], lines[5]], ["| a |", "| b |", "| c |"])

    def test_sort_is_stable(self) -> None:
        rows = [{"a": "x", "n": 1}, {"a": "x", "n": 2}, {"a": "a", "n": 3}]
        out = render_table(rows, [Column("a"), Column("n")], sort_by="a")
        lines = out.split("\n")
        self.assertEqual(lines[3].split("|")[2].strip(), "3")
        self.assertEqual(lines[4].split("|")[2].strip(), "1")
        self.assertEqual(lines[5].split("|")[2].strip(), "2")

    def test_sort_by_rendered_text_is_deterministic(self) -> None:
        rows = [{"a": 10}, {"a": 9}]
        first = render_table(rows, [Column("a")], sort_by="a")
        second = render_table(list(reversed(rows)), [Column("a")], sort_by="a")
        self.assertEqual(first, second)

    def test_sort_by_unknown_key_rejected(self) -> None:
        with self.assertRaises(ValueError):
            render_table(ROWS, [Column("name")], sort_by="qty")

    def test_sort_by_non_str_rejected(self) -> None:
        with self.assertRaises(TypeError):
            render_table(ROWS, [Column("name")], sort_by=0)  # type: ignore[arg-type]

    def test_identical_calls_give_identical_output(self) -> None:
        cols = [Column("name"), Column("qty", align="right")]
        self.assertEqual(render_table(ROWS, cols), render_table(ROWS, cols))


class TestInvalidInput(unittest.TestCase):
    def test_unknown_fmt_rejected(self) -> None:
        with self.assertRaises(ValueError):
            render_table(ROWS, [Column("name")], fmt="html")

    def test_non_str_fmt_rejected(self) -> None:
        with self.assertRaises(TypeError):
            render_table(ROWS, [Column("name")], fmt=["ascii"])  # type: ignore[arg-type]

    def test_no_columns_rejected(self) -> None:
        with self.assertRaises(ValueError):
            render_table(ROWS, [])

    def test_columns_must_be_iterable(self) -> None:
        with self.assertRaises(TypeError):
            render_table(ROWS, None)  # type: ignore[arg-type]

    def test_columns_must_not_be_str(self) -> None:
        with self.assertRaises(TypeError):
            render_table(ROWS, "name")  # type: ignore[arg-type]

    def test_column_must_be_column_instance(self) -> None:
        with self.assertRaises(TypeError):
            render_table(ROWS, ["name"])  # type: ignore[list-item]

    def test_duplicate_column_keys_rejected(self) -> None:
        with self.assertRaises(ValueError):
            render_table(ROWS, [Column("name"), Column("name", header="x")])

    def test_rows_must_not_be_str(self) -> None:
        with self.assertRaises(TypeError):
            render_table("abc", [Column("a")])  # type: ignore[arg-type]

    def test_rows_must_not_be_none(self) -> None:
        with self.assertRaises(TypeError):
            render_table(None, [Column("a")])  # type: ignore[arg-type]

    def test_row_must_be_mapping(self) -> None:
        with self.assertRaises(TypeError):
            render_table([["name", "x"]], [Column("name")])  # type: ignore[list-item]

    def test_row_list_inside_wrong_type_rejected(self) -> None:
        with self.assertRaises(TypeError):
            render_table([{"a": ["x"]}], [Column("a")])

    def test_row_dict_value_rejected(self) -> None:
        with self.assertRaises(TypeError):
            render_table([{"a": {"x": 1}}], [Column("a")])

    def test_bytes_value_rejected(self) -> None:
        with self.assertRaises(TypeError):
            render_table([{"a": b"x"}], [Column("a")])

    def test_non_str_record_key_rejected(self) -> None:
        with self.assertRaises(TypeError):
            render_table([{1: "x", "a": "y"}], [Column("a")])

    def test_extra_key_with_bad_value_still_rejected(self) -> None:
        with self.assertRaises(TypeError):
            render_table([{"a": "x", "extra": set()}], [Column("a")])

    def test_non_str_extra_key_rejected_even_when_not_a_column(self) -> None:
        with self.assertRaises(TypeError):
            render_table([{"a": "x", ("k",): "y"}], [Column("a")])  # type: ignore[dict-item]

    def test_missing_column_key_rejected(self) -> None:
        with self.assertRaises(ValueError):
            render_table([{"other": "x"}], [Column("a")])

    def test_nan_rejected(self) -> None:
        with self.assertRaises(ValueError):
            render_table([{"a": float("nan")}], [Column("a")])

    def test_infinity_rejected(self) -> None:
        with self.assertRaises(ValueError):
            render_table([{"a": float("inf")}], [Column("a")])

    def test_negative_infinity_rejected(self) -> None:
        with self.assertRaises(ValueError):
            render_table([{"a": float("-inf")}], [Column("a")])

    def test_int_beyond_digit_limit_rejected_as_value_error(self) -> None:
        import sys

        limit = sys.get_int_max_str_digits()
        if limit == 0:
            self.skipTest("integer string conversion limit disabled")
        with self.assertRaises(ValueError):
            render_table([{"a": 10 ** (limit + 1)}], [Column("a")])

    def test_empty_list_of_rows_is_valid(self) -> None:
        self.assertIsInstance(render_table([], [Column("a")]), str)


class TestPublicSurface(unittest.TestCase):
    def test_formats_and_alignments(self) -> None:
        self.assertEqual(FORMATS, ("ascii", "markdown"))
        self.assertEqual(ALIGNMENTS, ("left", "right", "center"))


if __name__ == "__main__":
    unittest.main()
