import dataclasses
import unittest

from repo_ready.d28f_table_align_095 import (
    Column,
    escape_text,
    render_table,
    truncate_text,
)

ROWS = [
    {"name": "beta", "count": 2, "ok": True},
    {"name": "alpha", "count": 10, "ok": False},
]
COLUMNS = [
    Column("name"),
    Column("count", title="Count", align="right"),
    Column("ok", title="OK", align="center"),
]


class TestColumn(unittest.TestCase):
    def test_title_defaults_to_key(self) -> None:
        self.assertEqual(Column("name").title, "name")

    def test_defaults(self) -> None:
        column = Column("x")
        self.assertEqual((column.align, column.max_width), ("left", None))

    def test_is_frozen(self) -> None:
        with self.assertRaises(dataclasses.FrozenInstanceError):
            Column("x").align = "right"  # type: ignore[misc]

    def test_key_must_be_str(self) -> None:
        with self.assertRaises(TypeError):
            Column(1)  # type: ignore[arg-type]

    def test_key_must_not_be_empty(self) -> None:
        with self.assertRaises(ValueError):
            Column("")

    def test_title_must_be_str(self) -> None:
        with self.assertRaises(TypeError):
            Column("x", title=3)  # type: ignore[arg-type]

    def test_align_must_be_str(self) -> None:
        with self.assertRaises(TypeError):
            Column("x", align=["left"])  # type: ignore[arg-type]

    def test_align_must_be_known(self) -> None:
        with self.assertRaises(ValueError):
            Column("x", align="justify")

    def test_max_width_rejects_bool(self) -> None:
        with self.assertRaises(TypeError):
            Column("x", max_width=True)  # type: ignore[arg-type]

    def test_max_width_rejects_float(self) -> None:
        with self.assertRaises(TypeError):
            Column("x", max_width=3.0)  # type: ignore[arg-type]

    def test_max_width_must_be_positive(self) -> None:
        with self.assertRaises(ValueError):
            Column("x", max_width=0)


class TestEscapeAndTruncate(unittest.TestCase):
    def test_ascii_escapes_backslash_and_newline(self) -> None:
        self.assertEqual(escape_text("a\\b\nc"), "a\\\\b\\nc")

    def test_ascii_leaves_pipe_alone(self) -> None:
        self.assertEqual(escape_text("a|b"), "a|b")

    def test_markdown_escapes_pipe(self) -> None:
        self.assertEqual(escape_text("a|b", "markdown"), "a\\|b")

    def test_markdown_newline_becomes_br(self) -> None:
        self.assertEqual(escape_text("a\r\nb\rc", "markdown"), "a<br>b<br>c")

    def test_ascii_escapes_tab_control_and_non_ascii(self) -> None:
        self.assertEqual(escape_text("\t\x07\x7f"), "\\t\\x07\\x7f")
        self.assertEqual(escape_text("é"), "\\u00e9")
        self.assertEqual(escape_text("\U0001f600"), "\\U0001f600")

    def test_markdown_keeps_unicode(self) -> None:
        self.assertEqual(escape_text("é", "markdown"), "é")

    def test_escape_empty(self) -> None:
        self.assertEqual(escape_text(""), "")

    def test_escape_rejects_non_str(self) -> None:
        with self.assertRaises(TypeError):
            escape_text(b"x")  # type: ignore[arg-type]

    def test_escape_rejects_unknown_style(self) -> None:
        with self.assertRaises(ValueError):
            escape_text("x", "html")

    def test_escape_rejects_non_str_style(self) -> None:
        with self.assertRaises(TypeError):
            escape_text("x", None)  # type: ignore[arg-type]

    def test_truncate_short_text_unchanged(self) -> None:
        self.assertEqual(truncate_text("abc", 3), "abc")

    def test_truncate_adds_ellipsis(self) -> None:
        self.assertEqual(truncate_text("abcdefgh", 6), "abc...")

    def test_truncate_small_limit_cuts_without_ellipsis(self) -> None:
        self.assertEqual(truncate_text("abcdefgh", 3), "abc")
        self.assertEqual(truncate_text("abcdefgh", 1), "a")

    def test_truncate_never_splits_an_escape(self) -> None:
        self.assertEqual(truncate_text("ab\ncd", 5), "ab...")
        self.assertEqual(truncate_text("ab\ncd", 6), "ab\\ncd")

    def test_truncate_result_fits_limit(self) -> None:
        for limit in range(1, 12):
            self.assertLessEqual(len(truncate_text("x|\\\n" * 5, limit, "markdown")), limit)

    def test_truncate_rejects_bad_width(self) -> None:
        with self.assertRaises(ValueError):
            truncate_text("x", 0)
        with self.assertRaises(TypeError):
            truncate_text("x", "3")  # type: ignore[arg-type]
        with self.assertRaises(TypeError):
            truncate_text(None, 3)  # type: ignore[arg-type]


class TestRenderAscii(unittest.TestCase):
    def test_grid_layout_and_alignment(self) -> None:
        expected = "\n".join(
            [
                "+-------+-------+-------+",
                "| name  | Count |  OK   |",
                "+-------+-------+-------+",
                "| alpha |    10 | false |",
                "| beta  |     2 | true  |",
                "+-------+-------+-------+",
            ]
        )
        self.assertEqual(
            render_table(ROWS, COLUMNS, sort_by=["name"]), expected
        )

    def test_input_order_kept_without_sort(self) -> None:
        text = render_table(ROWS, COLUMNS)
        self.assertLess(text.index("beta"), text.index("alpha"))

    def test_center_alignment_puts_extra_space_right(self) -> None:
        text = render_table([{"x": "ab"}], [Column("x", align="center")])
        self.assertIn("| ab |", text)
        text = render_table([{"x": "a"}], [Column("x", align="center", title="xxxx")])
        self.assertIn("|  a   |", text)

    def test_right_alignment(self) -> None:
        text = render_table([{"x": "a"}], [Column("x", align="right", title="xxx")])
        self.assertIn("|   a |", text)

    def test_no_trailing_newline(self) -> None:
        self.assertFalse(render_table(ROWS, COLUMNS).endswith("\n"))


class TestRenderMarkdown(unittest.TestCase):
    def test_pipe_table_with_alignment_row(self) -> None:
        expected = "\n".join(
            [
                "| name  | Count |  OK   |",
                "| :---- | ----: | :---: |",
                "| beta  |     2 | true  |",
                "| alpha |    10 | false |",
            ]
        )
        self.assertEqual(
            render_table(ROWS, COLUMNS, style="markdown"), expected
        )

    def test_pipe_in_cell_is_escaped(self) -> None:
        text = render_table([{"x": "a|b"}], [Column("x")], style="markdown")
        self.assertIn("a\\|b", text)

    def test_newline_in_cell_becomes_br(self) -> None:
        text = render_table([{"x": "a\nb"}], [Column("x")], style="markdown")
        self.assertIn("a<br>b", text)

    def test_minimum_rule_width_is_three(self) -> None:
        text = render_table([{"x": ""}], [Column("x")], style="markdown")
        self.assertEqual(text.split("\n")[1], "| :-- |")

    def test_empty_records_header_and_rule_only(self) -> None:
        text = render_table([], [Column("x")], style="markdown")
        self.assertEqual(text, "| x   |\n| :-- |")


class TestRenderColumns(unittest.TestCase):
    def test_max_width_truncates_header_and_cells(self) -> None:
        text = render_table(
            [{"x": "abcdefghij"}], [Column("x", title="headerlong", max_width=6)]
        )
        self.assertEqual(text.split("\n")[1], "| hea... |")
        self.assertIn("| abc... |", text)

    def test_none_and_bool_and_numbers_render(self) -> None:
        text = render_table(
            [{"x": None}, {"x": True}, {"x": False}, {"x": 7}, {"x": 1.5}],
            [Column("x")],
        )
        cells = [line.split("|")[1].strip() for line in text.split("\n")[3:-1]]
        self.assertEqual(cells, ["", "true", "false", "7", "1.5"])

    def test_negative_zero_and_large_int(self) -> None:
        text = render_table([{"x": -0.0}, {"x": 10**20}], [Column("x")])
        self.assertIn("-0.0", text)
        self.assertIn(str(10**20), text)


class TestRenderEmptyAndBoundaries(unittest.TestCase):
    def test_empty_records_ascii(self) -> None:
        text = render_table([], [Column("name"), Column("n")])
        self.assertEqual(
            text,
            "+------+---+\n| name | n |\n+------+---+\n+------+---+",
        )

    def test_empty_string_cells_keep_column_width(self) -> None:
        text = render_table([{"x": ""}], [Column("x")])
        self.assertEqual(text.split("\n")[1], "| x |")

    def test_tuple_inputs_accepted(self) -> None:
        text = render_table(tuple(ROWS), tuple(COLUMNS))
        self.assertIn("alpha", text)

    def test_extra_record_keys_ignored(self) -> None:
        text = render_table([{"x": "a", "extra": "zzz"}], [Column("x")])
        self.assertNotIn("zzz", text)

    def test_unsupported_value_in_unused_key_still_rejected(self) -> None:
        with self.assertRaises(TypeError):
            render_table([{"x": "a", "extra": [1]}], [Column("x")])

    def test_sort_is_stable_for_ties(self) -> None:
        records = [{"k": "same", "v": "1"}, {"k": "same", "v": "2"}]
        text = render_table(records, [Column("k"), Column("v")], sort_by=["k"])
        self.assertLess(text.index("| 1"), text.index("| 2"))

    def test_sort_by_orders_by_cell_text_not_number(self) -> None:
        text = render_table(
            [{"n": 10}, {"n": 9}], [Column("n")], sort_by=["n"]
        )
        self.assertLess(text.index("10"), text.index("9"))

    def test_deterministic_output(self) -> None:
        first = render_table(ROWS, COLUMNS, sort_by=["name"])
        second = render_table(ROWS, COLUMNS, sort_by=["name"])
        self.assertEqual(first, second)


class TestRenderInvalidInput(unittest.TestCase):
    def test_records_must_be_sequence(self) -> None:
        with self.assertRaises(TypeError):
            render_table({"x": "a"}, [Column("x")])  # type: ignore[arg-type]

    def test_records_must_not_be_str(self) -> None:
        with self.assertRaises(TypeError):
            render_table("abc", [Column("x")])  # type: ignore[arg-type]

    def test_record_must_be_mapping(self) -> None:
        with self.assertRaises(TypeError):
            render_table(["x"], [Column("x")])  # type: ignore[list-item]

    def test_record_key_must_be_str(self) -> None:
        with self.assertRaises(TypeError):
            render_table([{1: "a"}], [Column("x")])  # type: ignore[dict-item]

    def test_missing_column_key_is_value_error(self) -> None:
        with self.assertRaises(ValueError):
            render_table([{"y": "a"}], [Column("x")])

    def test_unsupported_value_type(self) -> None:
        with self.assertRaises(TypeError):
            render_table([{"x": [1]}], [Column("x")])
        with self.assertRaises(TypeError):
            render_table([{"x": {"a": 1}}], [Column("x")])
        with self.assertRaises(TypeError):
            render_table([{"x": object()}], [Column("x")])

    def test_non_finite_float_rejected(self) -> None:
        with self.assertRaises(ValueError):
            render_table([{"x": float("nan")}], [Column("x")])
        with self.assertRaises(ValueError):
            render_table([{"x": float("inf")}], [Column("x")])

    def test_columns_must_not_be_empty(self) -> None:
        with self.assertRaises(ValueError):
            render_table([], [])

    def test_columns_must_be_sequence(self) -> None:
        with self.assertRaises(TypeError):
            render_table([], None)  # type: ignore[arg-type]

    def test_columns_must_hold_column(self) -> None:
        with self.assertRaises(TypeError):
            render_table([], ["x"])  # type: ignore[list-item]

    def test_duplicate_column_keys(self) -> None:
        with self.assertRaises(ValueError):
            render_table([], [Column("x"), Column("x", title="y")])

    def test_style_must_be_known(self) -> None:
        with self.assertRaises(ValueError):
            render_table([], [Column("x")], style="html")

    def test_style_must_be_str(self) -> None:
        with self.assertRaises(TypeError):
            render_table([], [Column("x")], style=1)  # type: ignore[arg-type]

    def test_sort_by_must_name_known_column(self) -> None:
        with self.assertRaises(ValueError):
            render_table([], [Column("x")], sort_by=["y"])

    def test_sort_by_must_hold_str(self) -> None:
        with self.assertRaises(TypeError):
            render_table([], [Column("x")], sort_by=[1])  # type: ignore[list-item]

    def test_sort_by_must_be_sequence(self) -> None:
        with self.assertRaises(TypeError):
            render_table([], [Column("x")], sort_by="x")  # type: ignore[arg-type]


if __name__ == "__main__":
    unittest.main()
