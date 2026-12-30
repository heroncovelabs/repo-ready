import dataclasses
import unittest

from repo_ready.d30b_table_align_145 import (
    ALIGNMENTS,
    ELLIPSIS,
    Column,
    format_cell,
    render_table,
)

ROWS = [
    {"name": "beta", "count": 2},
    {"name": "alpha", "count": 10},
]
COLS = [Column("name", "Name"), Column("count", "Count", align="right")]


class TestColumn(unittest.TestCase):
    def test_defaults(self) -> None:
        col = Column("k", "H")
        self.assertEqual(col.align, "left")
        self.assertIsNone(col.max_width)

    def test_is_frozen(self) -> None:
        col = Column("k", "H")
        with self.assertRaises(dataclasses.FrozenInstanceError):
            col.key = "other"  # type: ignore[misc]

    def test_rejects_non_str_key(self) -> None:
        with self.assertRaises(TypeError):
            Column(1, "H")  # type: ignore[arg-type]

    def test_rejects_empty_key(self) -> None:
        with self.assertRaises(ValueError):
            Column("", "H")

    def test_rejects_non_str_header(self) -> None:
        with self.assertRaises(TypeError):
            Column("k", None)  # type: ignore[arg-type]

    def test_rejects_non_str_align(self) -> None:
        with self.assertRaises(TypeError):
            Column("k", "H", align=["left"])  # type: ignore[arg-type]

    def test_rejects_unknown_align(self) -> None:
        with self.assertRaises(ValueError):
            Column("k", "H", align="justify")

    def test_alignments_constant(self) -> None:
        self.assertEqual(ALIGNMENTS, ("left", "right", "center"))

    def test_rejects_bool_max_width(self) -> None:
        with self.assertRaises(TypeError):
            Column("k", "H", max_width=True)  # type: ignore[arg-type]

    def test_rejects_float_max_width(self) -> None:
        with self.assertRaises(TypeError):
            Column("k", "H", max_width=3.0)  # type: ignore[arg-type]

    def test_rejects_zero_max_width(self) -> None:
        with self.assertRaises(ValueError):
            Column("k", "H", max_width=0)

    def test_rejects_negative_max_width(self) -> None:
        with self.assertRaises(ValueError):
            Column("k", "H", max_width=-4)


class TestFormatCell(unittest.TestCase):
    def test_none_is_empty(self) -> None:
        self.assertEqual(format_cell(None), "")

    def test_bool(self) -> None:
        self.assertEqual(format_cell(True), "True")
        self.assertEqual(format_cell(False), "False")

    def test_int(self) -> None:
        self.assertEqual(format_cell(-42), "-42")
        self.assertEqual(format_cell(0), "0")

    def test_float(self) -> None:
        self.assertEqual(format_cell(1.5), "1.5")

    def test_str_passthrough(self) -> None:
        self.assertEqual(format_cell("hi"), "hi")

    def test_rejects_list(self) -> None:
        with self.assertRaises(TypeError):
            format_cell([1])

    def test_rejects_dict(self) -> None:
        with self.assertRaises(TypeError):
            format_cell({"a": 1})

    def test_rejects_bytes(self) -> None:
        with self.assertRaises(TypeError):
            format_cell(b"x")

    def test_rejects_nan(self) -> None:
        with self.assertRaises(ValueError):
            format_cell(float("nan"))

    def test_rejects_infinity(self) -> None:
        with self.assertRaises(ValueError):
            format_cell(float("inf"))

    def test_rejects_too_large_int_as_value_error(self) -> None:
        big = 10 ** 5000
        with self.assertRaises(ValueError):
            format_cell(big)


class TestRenderAscii(unittest.TestCase):
    def test_happy_path_exact_output(self) -> None:
        expected = "\n".join([
            "+-------+-------+",
            "| Name  | Count |",
            "+-------+-------+",
            "| beta  |     2 |",
            "| alpha |    10 |",
            "+-------+-------+",
        ])
        self.assertEqual(render_table(ROWS, COLS), expected)

    def test_default_format_is_ascii(self) -> None:
        self.assertEqual(
            render_table(ROWS, COLS), render_table(ROWS, COLS, fmt="ascii")
        )

    def test_empty_records_render_header_only(self) -> None:
        expected = "\n".join([
            "+------+-------+",
            "| Name | Count |",
            "+------+-------+",
            "+------+-------+",
        ])
        self.assertEqual(render_table([], COLS), expected)

    def test_empty_header_gets_minimum_width(self) -> None:
        out = render_table([{"k": ""}], [Column("k", "")])
        self.assertEqual(out.split("\n")[1], "|   |")

    def test_center_alignment(self) -> None:
        out = render_table([{"k": "ab"}], [Column("k", "Header", align="center")])
        self.assertIn("|   ab   |", out)

    def test_none_cell_is_blank(self) -> None:
        out = render_table([{"k": None}], [Column("k", "K")])
        self.assertEqual(out.split("\n")[3], "|   |")

    def test_non_ascii_replaced(self) -> None:
        out = render_table([{"k": "café"}], [Column("k", "K")])
        self.assertIn("| caf? |", out)
        out.encode("ascii")

    def test_newline_and_tab_become_spaces(self) -> None:
        out = render_table([{"k": "a\nb\tc\r\nd"}], [Column("k", "K")])
        self.assertIn("| a b c  d |", out)

    def test_pipe_not_escaped_in_ascii(self) -> None:
        out = render_table([{"k": "a|b"}], [Column("k", "K")])
        self.assertIn("| a|b |", out)

    def test_no_trailing_newline(self) -> None:
        self.assertFalse(render_table(ROWS, COLS).endswith("\n"))


class TestRenderMarkdown(unittest.TestCase):
    def test_exact_output(self) -> None:
        expected = "\n".join([
            "| Name  | Count |",
            "| :---- | ----: |",
            "| beta  |     2 |",
            "| alpha |    10 |",
        ])
        self.assertEqual(render_table(ROWS, COLS, fmt="markdown"), expected)

    def test_center_separator(self) -> None:
        out = render_table(
            [{"k": "x"}], [Column("k", "K", align="center")], fmt="markdown"
        )
        self.assertEqual(out.split("\n")[1], "| :-: |")

    def test_separator_min_three_dashes(self) -> None:
        out = render_table([{"k": "x"}], [Column("k", "K")], fmt="markdown")
        self.assertEqual(out.split("\n")[1], "| :-- |")

    def test_pipe_escaped(self) -> None:
        out = render_table([{"k": "a|b"}], [Column("k", "K")], fmt="markdown")
        self.assertIn("| a\\|b |", out)

    def test_backslash_escaped(self) -> None:
        out = render_table([{"k": "a\\b"}], [Column("k", "K")], fmt="markdown")
        self.assertIn("| a\\\\b |", out)

    def test_header_pipe_escaped(self) -> None:
        out = render_table([], [Column("k", "a|b")], fmt="markdown")
        self.assertEqual(out.split("\n")[0], "| a\\|b |")

    def test_newline_becomes_space(self) -> None:
        out = render_table([{"k": "a\nb"}], [Column("k", "K")], fmt="markdown")
        self.assertIn("| a b |", out)

    def test_empty_records_header_only(self) -> None:
        out = render_table([], COLS, fmt="markdown")
        self.assertEqual(len(out.split("\n")), 2)


class TestTruncation(unittest.TestCase):
    def test_long_value_truncated_with_ellipsis(self) -> None:
        out = render_table(
            [{"k": "abcdefghij"}], [Column("k", "K", max_width=6)]
        )
        self.assertEqual(out.split("\n")[3], "| abc... |")

    def test_value_at_limit_not_truncated(self) -> None:
        out = render_table([{"k": "abcdef"}], [Column("k", "K", max_width=6)])
        self.assertIn("| abcdef |", out)

    def test_small_limit_cuts_without_ellipsis(self) -> None:
        out = render_table([{"k": "abcdef"}], [Column("k", "K", max_width=3)])
        self.assertIn("| abc |", out)
        self.assertNotIn(ELLIPSIS, out)

    def test_limit_one(self) -> None:
        out = render_table([{"k": "abcdef"}], [Column("k", "K", max_width=1)])
        self.assertEqual(out.split("\n")[3], "| a |")

    def test_header_truncated(self) -> None:
        out = render_table([], [Column("k", "LongHeader", max_width=5)])
        self.assertEqual(out.split("\n")[1], "| Lo... |")

    def test_truncation_never_splits_escape_pair(self) -> None:
        out = render_table(
            [{"k": "a|bcdef"}],
            [Column("k", "K", max_width=5)],
            fmt="markdown",
        )
        # "a\\|bcdef" escapes to 8 cells; budget 2 keeps "a" and drops the
        # half-escape, so no dangling backslash precedes the ellipsis.
        self.assertEqual(out.split("\n")[2], "| a... |")

    def test_wide_cell_widens_column_only_to_limit(self) -> None:
        out = render_table(
            [{"k": "x" * 50}], [Column("k", "K", max_width=8)]
        )
        self.assertEqual(len(out.split("\n")[0]), len("+----------+"))


class TestSorting(unittest.TestCase):
    def test_sort_by_column(self) -> None:
        out = render_table(ROWS, COLS, sort_by="name")
        lines = out.split("\n")
        self.assertIn("alpha", lines[3])
        self.assertIn("beta", lines[4])

    def test_sort_is_stable(self) -> None:
        rows = [
            {"k": "same", "id": 1},
            {"k": "same", "id": 2},
            {"k": "a", "id": 3},
        ]
        cols = [Column("k", "K"), Column("id", "Id")]
        lines = render_table(rows, cols, sort_by="k").split("\n")
        self.assertIn("| 3 ", lines[3])
        self.assertIn("| 1 ", lines[4])
        self.assertIn("| 2 ", lines[5])

    def test_sort_is_deterministic(self) -> None:
        a = render_table(ROWS, COLS, sort_by="count")
        b = render_table(list(reversed(ROWS)), COLS, sort_by="count")
        self.assertEqual(a, b)

    def test_default_keeps_input_order(self) -> None:
        lines = render_table(ROWS, COLS).split("\n")
        self.assertIn("beta", lines[3])

    def test_sort_by_unknown_key_rejected(self) -> None:
        with self.assertRaises(ValueError):
            render_table(ROWS, COLS, sort_by="missing")

    def test_sort_by_non_str_rejected(self) -> None:
        with self.assertRaises(TypeError):
            render_table(ROWS, COLS, sort_by=0)  # type: ignore[arg-type]


class TestRenderValidation(unittest.TestCase):
    def test_records_string_rejected(self) -> None:
        with self.assertRaises(TypeError):
            render_table("abc", COLS)  # type: ignore[arg-type]

    def test_records_bytes_rejected(self) -> None:
        with self.assertRaises(TypeError):
            render_table(b"abc", COLS)  # type: ignore[arg-type]

    def test_records_not_iterable_rejected(self) -> None:
        with self.assertRaises(TypeError):
            render_table(5, COLS)  # type: ignore[arg-type]

    def test_record_not_mapping_rejected(self) -> None:
        with self.assertRaises(TypeError):
            render_table([["name", "beta"]], COLS)  # type: ignore[list-item]

    def test_record_none_rejected(self) -> None:
        with self.assertRaises(TypeError):
            render_table([None], COLS)  # type: ignore[list-item]

    def test_record_missing_key_rejected(self) -> None:
        with self.assertRaises(ValueError):
            render_table([{"name": "x"}], COLS)

    def test_record_extra_keys_ignored(self) -> None:
        out = render_table(
            [{"name": "beta", "count": 2, "zzz": "x"}], COLS
        )
        self.assertIn("beta", out)

    def test_record_bad_value_type_rejected(self) -> None:
        with self.assertRaises(TypeError):
            render_table([{"name": [1], "count": 1}], COLS)

    def test_record_bad_value_in_unused_key_rejected(self) -> None:
        with self.assertRaises(TypeError):
            render_table(
                [{"name": "x", "count": 1, "extra": object()}],
                [Column("name", "Name")],
            )

    def test_record_non_str_key_rejected(self) -> None:
        with self.assertRaises(TypeError):
            render_table([{"name": "x", "count": 1, 3: "y"}], COLS)  # type: ignore[dict-item]

    def test_record_nan_rejected(self) -> None:
        with self.assertRaises(ValueError):
            render_table([{"name": float("nan"), "count": 1}], COLS)

    def test_columns_string_rejected(self) -> None:
        with self.assertRaises(TypeError):
            render_table(ROWS, "name")  # type: ignore[arg-type]

    def test_columns_empty_rejected(self) -> None:
        with self.assertRaises(ValueError):
            render_table(ROWS, [])

    def test_columns_non_column_rejected(self) -> None:
        with self.assertRaises(TypeError):
            render_table(ROWS, [("name", "Name")])  # type: ignore[list-item]

    def test_columns_none_rejected(self) -> None:
        with self.assertRaises(TypeError):
            render_table(ROWS, None)  # type: ignore[arg-type]

    def test_duplicate_column_keys_rejected(self) -> None:
        with self.assertRaises(ValueError):
            render_table(ROWS, [Column("name", "A"), Column("name", "B")])

    def test_fmt_unknown_rejected(self) -> None:
        with self.assertRaises(ValueError):
            render_table(ROWS, COLS, fmt="html")  # type: ignore[arg-type]

    def test_fmt_non_str_rejected(self) -> None:
        with self.assertRaises(TypeError):
            render_table(ROWS, COLS, fmt=None)  # type: ignore[arg-type]

    def test_list_of_columns_as_tuple_accepted(self) -> None:
        out = render_table(ROWS, tuple(COLS))
        self.assertEqual(out, render_table(ROWS, COLS))


if __name__ == "__main__":
    unittest.main()
