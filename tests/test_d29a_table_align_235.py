import unittest
from dataclasses import FrozenInstanceError

from repo_ready.d29a_table_align_235 import (
    ALIGNMENTS,
    STYLES,
    AlignedTable,
    Column,
    align_text,
    build_table,
    escape_cell,
    render_table,
    truncate_text,
)

ROWS = [
    {"name": "alpha", "count": 3, "ok": True},
    {"name": "be", "count": 120, "ok": False},
]
COLS = [
    Column("name", header="Name"),
    Column("count", header="Count", align="right"),
    Column("ok", header="OK", align="center"),
]


class TestColumnAndTypes(unittest.TestCase):
    def test_column_defaults(self) -> None:
        col = Column("k")
        self.assertEqual((col.header, col.align, col.max_width), (None, "left", None))

    def test_column_is_frozen(self) -> None:
        with self.assertRaises(FrozenInstanceError):
            Column("k").key = "other"  # type: ignore[misc]

    def test_public_constants(self) -> None:
        self.assertEqual(ALIGNMENTS, ("left", "right", "center"))
        self.assertEqual(STYLES, ("ascii", "markdown"))

    def test_table_is_frozen_dataclass(self) -> None:
        table = build_table(ROWS, COLS)
        self.assertIsInstance(table, AlignedTable)
        with self.assertRaises(FrozenInstanceError):
            table.style = "markdown"  # type: ignore[misc]


class TestAsciiRendering(unittest.TestCase):
    def test_exact_ascii_output(self) -> None:
        expected = "\n".join(
            [
                "+-------+-------+-------+",
                "| Name  | Count |  OK   |",
                "+-------+-------+-------+",
                "| alpha |     3 | true  |",
                "| be    |   120 | false |",
                "+-------+-------+-------+",
            ]
        )
        self.assertEqual(render_table(ROWS, COLS), expected)

    def test_widths_follow_widest_cell(self) -> None:
        table = build_table(ROWS, COLS)
        self.assertEqual(table.widths, (5, 5, 5))
        self.assertEqual(table.headers, ("Name", "Count", "OK"))

    def test_empty_records_give_header_only_table(self) -> None:
        text = render_table([], [Column("name", header="Name")])
        self.assertEqual(text, "+------+\n| Name |\n+------+\n+------+")

    def test_no_trailing_newline(self) -> None:
        self.assertFalse(render_table(ROWS, COLS).endswith("\n"))

    def test_header_defaults_to_key(self) -> None:
        table = build_table([{"size": 1}], [Column("size")])
        self.assertEqual(table.headers, ("size",))

    def test_none_renders_as_empty_cell(self) -> None:
        table = build_table([{"a": None}], [Column("a")])
        self.assertEqual(table.rows, (("",),))

    def test_float_and_big_int_render(self) -> None:
        big = 10**400
        table = build_table([{"f": 1.5, "i": big}], [Column("f"), Column("i")])
        self.assertEqual(table.rows, (("1.5", str(big)),))

    def test_ascii_replaces_non_ascii_with_question_mark(self) -> None:
        table = build_table([{"a": "caf\u00e9"}], [Column("a")])
        self.assertEqual(table.rows, (("caf?",),))


class TestMarkdownRendering(unittest.TestCase):
    def test_exact_markdown_output(self) -> None:
        expected = "\n".join(
            [
                "| Name  | Count |  OK   |",
                "| :---- | ----: | :---: |",
                "| alpha |     3 | true  |",
                "| be    |   120 | false |",
            ]
        )
        self.assertEqual(render_table(ROWS, COLS, style="markdown"), expected)

    def test_separator_minimum_width(self) -> None:
        text = render_table([{"a": ""}], [Column("a", align="right")], style="markdown")
        self.assertEqual(text.splitlines()[1], "| --: |")

    def test_pipe_and_backslash_escaped(self) -> None:
        table = build_table([{"a": "x|y\\z"}], [Column("a")], style="markdown")
        self.assertEqual(table.rows, (("x\\|y\\\\z",),))

    def test_markdown_keeps_non_ascii(self) -> None:
        table = build_table([{"a": "caf\u00e9"}], [Column("a")], style="markdown")
        self.assertEqual(table.rows, (("caf\u00e9",),))


class TestEscapingAndTruncation(unittest.TestCase):
    def test_control_characters_become_spaces(self) -> None:
        self.assertEqual(escape_cell("a\tb\nc\rd\x7f"), "a b c d ")

    def test_escape_cell_default_style_is_ascii(self) -> None:
        self.assertEqual(escape_cell("a|b"), "a|b")
        self.assertEqual(escape_cell("a|b", "markdown"), "a\\|b")

    def test_escape_cell_empty_string(self) -> None:
        self.assertEqual(escape_cell(""), "")

    def test_truncate_adds_ellipsis(self) -> None:
        self.assertEqual(truncate_text("abcdefgh", 6), "abc...")

    def test_truncate_exact_fit_unchanged(self) -> None:
        self.assertEqual(truncate_text("abcdef", 6), "abcdef")

    def test_truncate_width_four_keeps_ellipsis(self) -> None:
        self.assertEqual(truncate_text("abcdefgh", 4), "a...")

    def test_truncate_width_three_has_no_ellipsis(self) -> None:
        self.assertEqual(truncate_text("abcdefgh", 3), "abc")

    def test_truncate_width_one(self) -> None:
        self.assertEqual(truncate_text("abc", 1), "a")

    def test_truncate_empty_text(self) -> None:
        self.assertEqual(truncate_text("", 1), "")

    def test_column_max_width_applies_to_cells_and_headers(self) -> None:
        table = build_table(
            [{"name": "abcdefghij"}],
            [Column("name", header="LongHeader", max_width=5)],
        )
        self.assertEqual(table.headers, ("Lo...",))
        self.assertEqual(table.rows, (("ab...",),))
        self.assertEqual(table.widths, (5,))

    def test_truncation_never_splits_markdown_escape(self) -> None:
        table = build_table(
            [{"a": "ab|cd"}], [Column("a", max_width=4)], style="markdown"
        )
        self.assertEqual(table.rows, (("a...",),))
        table = build_table(
            [{"a": "abc|d"}], [Column("a", max_width=5)], style="markdown"
        )
        self.assertEqual(table.rows, (("ab...",),))
        table = build_table(
            [{"a": "a|bcdef"}], [Column("a", max_width=5)], style="markdown"
        )
        self.assertEqual(table.rows, (("a...",),))

    def test_max_width_bounds_rendered_cell(self) -> None:
        table = build_table(
            [{"a": "x|" * 20}], [Column("a", max_width=7)], style="markdown"
        )
        self.assertLessEqual(len(table.rows[0][0]), 7)


class TestAlignText(unittest.TestCase):
    def test_left(self) -> None:
        self.assertEqual(align_text("ab", 5), "ab   ")

    def test_right(self) -> None:
        self.assertEqual(align_text("ab", 5, "right"), "   ab")

    def test_center_extra_space_on_right(self) -> None:
        self.assertEqual(align_text("ab", 5, "center"), " ab  ")

    def test_exact_width_unchanged(self) -> None:
        self.assertEqual(align_text("abc", 3, "right"), "abc")

    def test_wider_text_not_cut(self) -> None:
        self.assertEqual(align_text("abcdef", 3), "abcdef")


class TestOrderingAndSorting(unittest.TestCase):
    def test_input_order_kept_without_sort(self) -> None:
        recs = [{"n": "b"}, {"n": "a"}]
        self.assertEqual(build_table(recs, [Column("n")]).rows, (("b",), ("a",)))

    def test_sort_by_is_stable(self) -> None:
        recs = [{"n": "b", "i": 1}, {"n": "a", "i": 2}, {"n": "b", "i": 3}]
        table = build_table(recs, [Column("n"), Column("i")], sort_by="n")
        self.assertEqual(table.rows, (("a", "2"), ("b", "1"), ("b", "3")))

    def test_sort_compares_converted_text(self) -> None:
        recs = [{"v": 10}, {"v": "9"}]
        table = build_table(recs, [Column("v")], sort_by="v")
        self.assertEqual(table.rows, (("10",), ("9",)))

    def test_same_input_same_output(self) -> None:
        self.assertEqual(render_table(ROWS, COLS), render_table(list(ROWS), COLS))

    def test_iterable_records_accepted(self) -> None:
        table = build_table((r for r in ROWS), COLS)
        self.assertEqual(len(table.rows), 2)

    def test_sort_by_none_is_allowed(self) -> None:
        table = build_table(ROWS, COLS, sort_by=None)
        self.assertEqual(table.rows[0][0], "alpha")


class TestInvalidInput(unittest.TestCase):
    def assertRaisesWith(self, exc, fn, *args, **kwargs):
        with self.assertRaises(exc):
            fn(*args, **kwargs)

    def test_style_wrong_type(self) -> None:
        self.assertRaisesWith(TypeError, build_table, ROWS, COLS, style=1)

    def test_style_unknown(self) -> None:
        self.assertRaisesWith(ValueError, build_table, ROWS, COLS, style="html")

    def test_escape_cell_rejects_non_str(self) -> None:
        self.assertRaisesWith(TypeError, escape_cell, 5)

    def test_escape_cell_unknown_style(self) -> None:
        self.assertRaisesWith(ValueError, escape_cell, "a", "rst")

    def test_truncate_rejects_non_str(self) -> None:
        self.assertRaisesWith(TypeError, truncate_text, ["a"], 3)

    def test_truncate_rejects_bool_width(self) -> None:
        self.assertRaisesWith(TypeError, truncate_text, "abc", True)

    def test_truncate_rejects_zero_width(self) -> None:
        self.assertRaisesWith(ValueError, truncate_text, "abc", 0)

    def test_align_rejects_non_str_text(self) -> None:
        self.assertRaisesWith(TypeError, align_text, None, 3)

    def test_align_rejects_float_width(self) -> None:
        self.assertRaisesWith(TypeError, align_text, "a", 3.0)

    def test_align_rejects_unknown_alignment(self) -> None:
        self.assertRaisesWith(ValueError, align_text, "a", 3, "justify")

    def test_align_rejects_non_str_alignment(self) -> None:
        self.assertRaisesWith(TypeError, align_text, "a", 3, ["left"])

    def test_records_as_string_rejected(self) -> None:
        self.assertRaisesWith(TypeError, build_table, "abc", COLS)

    def test_records_as_mapping_rejected(self) -> None:
        self.assertRaisesWith(TypeError, build_table, {"name": "a"}, COLS)

    def test_records_not_iterable_rejected(self) -> None:
        self.assertRaisesWith(TypeError, build_table, 5, COLS)

    def test_record_not_mapping(self) -> None:
        self.assertRaisesWith(TypeError, build_table, [["alpha"]], COLS)

    def test_record_missing_column(self) -> None:
        self.assertRaisesWith(ValueError, build_table, [{"name": "a"}], COLS)

    def test_record_non_str_key(self) -> None:
        self.assertRaisesWith(TypeError, build_table, [{1: "x", "name": "a", "count": 1, "ok": True}], COLS)

    def test_extra_key_with_bad_value_still_checked(self) -> None:
        recs = [{"name": "a", "count": 1, "ok": True, "extra": [1, 2]}]
        self.assertRaisesWith(TypeError, build_table, recs, COLS)

    def test_extra_key_with_nan_still_checked(self) -> None:
        recs = [{"name": "a", "count": 1, "ok": True, "extra": float("nan")}]
        self.assertRaisesWith(ValueError, build_table, recs, COLS)

    def test_value_list_rejected(self) -> None:
        self.assertRaisesWith(TypeError, build_table, [{"name": ["a"]}], [Column("name")])

    def test_value_dict_rejected(self) -> None:
        self.assertRaisesWith(TypeError, build_table, [{"name": {"a": 1}}], [Column("name")])

    def test_value_nan_rejected(self) -> None:
        self.assertRaisesWith(ValueError, build_table, [{"n": float("nan")}], [Column("n")])

    def test_value_infinity_rejected(self) -> None:
        self.assertRaisesWith(ValueError, build_table, [{"n": float("inf")}], [Column("n")])

    def test_columns_empty_rejected(self) -> None:
        self.assertRaisesWith(ValueError, build_table, ROWS, [])

    def test_columns_string_rejected(self) -> None:
        self.assertRaisesWith(TypeError, build_table, ROWS, "name")

    def test_columns_not_column_instances(self) -> None:
        self.assertRaisesWith(TypeError, build_table, ROWS, ["name"])

    def test_column_key_wrong_type(self) -> None:
        self.assertRaisesWith(TypeError, build_table, ROWS, [Column(3)])

    def test_column_key_empty(self) -> None:
        self.assertRaisesWith(ValueError, build_table, ROWS, [Column("")])

    def test_column_header_wrong_type(self) -> None:
        self.assertRaisesWith(TypeError, build_table, ROWS, [Column("name", header=5)])

    def test_column_align_wrong_type(self) -> None:
        self.assertRaisesWith(TypeError, build_table, ROWS, [Column("name", align=None)])

    def test_column_align_unknown(self) -> None:
        self.assertRaisesWith(ValueError, build_table, ROWS, [Column("name", align="top")])

    def test_column_max_width_bool(self) -> None:
        self.assertRaisesWith(TypeError, build_table, ROWS, [Column("name", max_width=True)])

    def test_column_max_width_zero(self) -> None:
        self.assertRaisesWith(ValueError, build_table, ROWS, [Column("name", max_width=0)])

    def test_column_max_width_float(self) -> None:
        self.assertRaisesWith(TypeError, build_table, ROWS, [Column("name", max_width=2.5)])

    def test_duplicate_column_keys(self) -> None:
        self.assertRaisesWith(ValueError, build_table, ROWS, [Column("name"), Column("name")])

    def test_sort_by_unknown_key(self) -> None:
        self.assertRaisesWith(ValueError, build_table, ROWS, COLS, sort_by="missing")

    def test_sort_by_wrong_type(self) -> None:
        self.assertRaisesWith(TypeError, build_table, ROWS, COLS, sort_by=0)


if __name__ == "__main__":
    unittest.main()
