import unittest
from dataclasses import FrozenInstanceError

from repo_ready.d30b_table_align_005 import (
    ASCII,
    ELLIPSIS,
    MARKDOWN,
    MIN_COLUMN_WIDTH,
    Column,
    escape_cell,
    format_value,
    render_table,
    truncate_text,
)


class TestColumn(unittest.TestCase):
    def test_defaults(self) -> None:
        column = Column("name", "Name")
        self.assertEqual(column.align, "left")
        self.assertIsNone(column.max_width)

    def test_is_frozen(self) -> None:
        with self.assertRaises(FrozenInstanceError):
            Column("name", "Name").align = "right"  # type: ignore[misc]

    def test_rejects_non_str_key(self) -> None:
        with self.assertRaises(TypeError):
            Column(1, "Name")  # type: ignore[arg-type]

    def test_rejects_empty_key(self) -> None:
        with self.assertRaises(ValueError):
            Column("", "Name")

    def test_rejects_non_str_header(self) -> None:
        with self.assertRaises(TypeError):
            Column("name", None)  # type: ignore[arg-type]

    def test_rejects_surrogate_header(self) -> None:
        with self.assertRaises(ValueError):
            Column("name", "\ud800")

    def test_rejects_unhashable_align_without_crashing(self) -> None:
        with self.assertRaises(TypeError):
            Column("name", "Name", align=["left"])  # type: ignore[arg-type]

    def test_rejects_unknown_align(self) -> None:
        with self.assertRaises(ValueError):
            Column("name", "Name", align="justify")

    def test_rejects_non_str_align(self) -> None:
        for align in (None, 1):
            with self.subTest(align=align):
                with self.assertRaises(TypeError):
                    Column("name", "Name", align=align)  # type: ignore[arg-type]

    def test_rejects_bool_max_width(self) -> None:
        with self.assertRaises(TypeError):
            Column("name", "Name", max_width=True)  # type: ignore[arg-type]

    def test_rejects_float_max_width(self) -> None:
        with self.assertRaises(TypeError):
            Column("name", "Name", max_width=5.0)  # type: ignore[arg-type]

    def test_rejects_zero_max_width(self) -> None:
        with self.assertRaises(ValueError):
            Column("name", "Name", max_width=0)

    def test_accepts_huge_max_width(self) -> None:
        self.assertEqual(Column("name", "Name", max_width=10**30).max_width, 10**30)


class TestFormatValue(unittest.TestCase):
    def test_scalars(self) -> None:
        self.assertEqual(format_value(None), "")
        self.assertEqual(format_value(True), "true")
        self.assertEqual(format_value(False), "false")
        self.assertEqual(format_value(0), "0")
        self.assertEqual(format_value(-12), "-12")
        self.assertEqual(format_value(1.5), "1.5")
        self.assertEqual(format_value("text"), "text")

    def test_empty_string_is_kept(self) -> None:
        self.assertEqual(format_value(""), "")

    def test_rejects_non_finite_floats(self) -> None:
        for value in (float("nan"), float("inf"), float("-inf")):
            with self.subTest(value=value):
                with self.assertRaises(ValueError):
                    format_value(value)

    def test_rejects_unsupported_types(self) -> None:
        for value in ([1], {"a": 1}, (1,), object(), b"bytes"):
            with self.subTest(value=value):
                with self.assertRaises(TypeError):
                    format_value(value)

    def test_rejects_surrogate_text(self) -> None:
        with self.assertRaises(ValueError):
            format_value("\udc80")


class TestTruncateText(unittest.TestCase):
    def test_short_text_is_unchanged(self) -> None:
        self.assertEqual(truncate_text("abc", 3), "abc")
        self.assertEqual(truncate_text("", 1), "")

    def test_long_text_ends_with_ellipsis(self) -> None:
        self.assertEqual(truncate_text("abcdefgh", 6), "abc" + ELLIPSIS)

    def test_width_at_or_below_ellipsis_cuts_without_marker(self) -> None:
        self.assertEqual(truncate_text("abcdef", 3), "abc")
        self.assertEqual(truncate_text("abcdef", 1), "a")

    def test_width_four_keeps_one_character(self) -> None:
        self.assertEqual(truncate_text("abcdef", 4), "a" + ELLIPSIS)

    def test_rejects_bad_arguments(self) -> None:
        with self.assertRaises(TypeError):
            truncate_text(None, 3)  # type: ignore[arg-type]
        with self.assertRaises(TypeError):
            truncate_text("abc", "3")  # type: ignore[arg-type]
        with self.assertRaises(TypeError):
            truncate_text("abc", True)  # type: ignore[arg-type]
        with self.assertRaises(ValueError):
            truncate_text("abc", 0)
        with self.assertRaises(ValueError):
            truncate_text("abc", -2)


class TestEscapeCell(unittest.TestCase):
    def test_markdown_escapes_pipe_and_backslash(self) -> None:
        self.assertEqual(escape_cell("a|b\\c", MARKDOWN), "a\\|b\\\\c")

    def test_markdown_line_breaks_become_br(self) -> None:
        self.assertEqual(escape_cell("a\r\nb\nc\rd", MARKDOWN), "a<br>b<br>c<br>d")

    def test_markdown_control_characters_become_entities(self) -> None:
        self.assertEqual(escape_cell("a\x01b\x7f", MARKDOWN), "a&#x01;b&#x7F;")

    def test_markdown_keeps_printable_unicode(self) -> None:
        self.assertEqual(escape_cell("café ✓", MARKDOWN), "café ✓")

    def test_ascii_escapes_controls_and_non_ascii(self) -> None:
        self.assertEqual(escape_cell("a\tb\nc\\", ASCII), "a\\tb\\nc\\\\")
        self.assertEqual(escape_cell("\x01é✓😀", ASCII), "\\x01\\xe9\\u2713\\U0001f600")

    def test_ascii_escapes_carriage_return_and_del(self) -> None:
        self.assertEqual(escape_cell("\r\x7f", ASCII), "\\r\\x7f")

    def test_default_style_is_markdown(self) -> None:
        self.assertEqual(escape_cell("a|b"), "a\\|b")

    def test_rejects_unknown_style(self) -> None:
        with self.assertRaises(ValueError):
            escape_cell("a", "html")

    def test_rejects_non_str_style(self) -> None:
        with self.assertRaises(TypeError):
            escape_cell("a", ["markdown"])  # type: ignore[arg-type]

    def test_rejects_non_str_text(self) -> None:
        with self.assertRaises(TypeError):
            escape_cell(5, MARKDOWN)  # type: ignore[arg-type]


COLUMNS = [
    Column("name", "Name"),
    Column("count", "Count", align="right"),
    Column("note", "Note", align="center"),
]


class TestRenderMarkdown(unittest.TestCase):
    def test_happy_path_exact_output(self) -> None:
        records = [
            {"name": "alpha", "count": 3, "note": "ok"},
            {"name": "be", "count": 120, "note": "fine"},
        ]
        expected = "\n".join(
            [
                "| Name  | Count | Note |",
                "| :---- | ----: | :--: |",
                "| alpha |     3 |  ok  |",
                "| be    |   120 | fine |",
            ]
        )
        self.assertEqual(render_table(COLUMNS, records), expected)

    def test_alignment_markers(self) -> None:
        columns = [
            Column("a", "A", align="left"),
            Column("b", "B", align="right"),
            Column("c", "C", align="center"),
        ]
        output = render_table(columns, [{"a": "x", "b": "y", "c": "z"}])
        separator = output.split("\n")[1]
        self.assertEqual(separator, "| :-- | --: | :-: |")

    def test_empty_records_render_header_only(self) -> None:
        output = render_table(COLUMNS, [])
        self.assertEqual(
            output.split("\n"),
            ["| Name | Count | Note |", "| :--- | ----: | :--: |"],
        )

    def test_none_and_bool_values(self) -> None:
        output = render_table(
            [Column("a", "A"), Column("b", "B")],
            [{"a": None, "b": True}],
        )
        self.assertEqual(output.split("\n")[2], "|     | true |")

    def test_pipe_in_value_is_escaped(self) -> None:
        output = render_table([Column("a", "A")], [{"a": "x|y"}])
        self.assertIn("x\\|y", output)
        self.assertEqual(output.split("\n")[2], "| x\\|y |")

    def test_newline_in_value_is_br(self) -> None:
        output = render_table([Column("a", "A")], [{"a": "one\ntwo"}])
        self.assertIn("one<br>two", output)
        self.assertEqual(len(output.split("\n")), 3)

    def test_max_width_truncates_header_and_cells(self) -> None:
        columns = [Column("a", "Long header", max_width=6)]
        output = render_table(columns, [{"a": "abcdefghijk"}])
        self.assertEqual(
            output.split("\n"),
            ["| Lon... |", "| :----- |", "| abc... |"],
        )

    def test_empty_header_and_value_use_minimum_width(self) -> None:
        output = render_table([Column("a", "")], [{"a": ""}])
        self.assertEqual(output.split("\n")[0], "|" + " " * (MIN_COLUMN_WIDTH + 2) + "|")

    def test_no_trailing_newline(self) -> None:
        self.assertFalse(render_table(COLUMNS, []).endswith("\n"))

    def test_extra_key_in_record_is_rejected(self) -> None:
        with self.assertRaises(ValueError):
            render_table(COLUMNS, [{"name": "a", "count": 1, "note": "n", "extra": 2}])

    def test_missing_key_is_rejected(self) -> None:
        with self.assertRaises(ValueError):
            render_table(COLUMNS, [{"name": "a", "count": 1}])

    def test_non_mapping_record_is_rejected(self) -> None:
        for record in (["a", 1, "n"], "name", None):
            with self.subTest(record=record):
                with self.assertRaises(TypeError):
                    render_table(COLUMNS, [record])  # type: ignore[list-item]

    def test_non_str_record_key_is_rejected(self) -> None:
        with self.assertRaises(TypeError):
            render_table(COLUMNS, [{1: "a", "count": 1, "note": "n"}])  # type: ignore[dict-item]

    def test_unsupported_value_is_rejected(self) -> None:
        with self.assertRaises(TypeError):
            render_table(COLUMNS, [{"name": ["a"], "count": 1, "note": "n"}])

    def test_non_finite_value_is_rejected(self) -> None:
        with self.assertRaises(ValueError):
            render_table(COLUMNS, [{"name": "a", "count": float("nan"), "note": "n"}])

    def test_records_must_be_list_or_tuple(self) -> None:
        for records in ("abc", None, {"name": "a"}, 3):
            with self.subTest(records=records):
                with self.assertRaises(TypeError):
                    render_table(COLUMNS, records)  # type: ignore[arg-type]

    def test_tuple_records_are_accepted(self) -> None:
        output = render_table(COLUMNS, ({"name": "a", "count": 1, "note": "n"},))
        self.assertEqual(len(output.split("\n")), 3)


class TestRenderAscii(unittest.TestCase):
    def test_happy_path_exact_output(self) -> None:
        records = [{"name": "alpha", "count": 3, "note": "ok"}]
        expected = "\n".join(
            [
                "+-------+-------+------+",
                "| Name  | Count | Note |",
                "+-------+-------+------+",
                "| alpha |     3 |  ok  |",
                "+-------+-------+------+",
            ]
        )
        self.assertEqual(render_table(COLUMNS, records, style=ASCII), expected)

    def test_empty_records_have_borders(self) -> None:
        lines = render_table(COLUMNS, [], style=ASCII).split("\n")
        self.assertEqual(len(lines), 4)
        self.assertEqual(lines[0], lines[2])
        self.assertEqual(lines[0], lines[3])

    def test_control_characters_are_escaped(self) -> None:
        output = render_table([Column("a", "A")], [{"a": "x\ty"}], style=ASCII)
        self.assertIn("x\\ty", output)
        self.assertNotIn("\t", output)

    def test_non_ascii_is_escaped(self) -> None:
        output = render_table([Column("a", "A")], [{"a": "é"}], style=ASCII)
        self.assertIn("\\xe9", output)
        self.assertTrue(all(ord(char) < 128 for char in output))

    def test_all_lines_have_equal_width(self) -> None:
        records = [{"name": "a", "count": 1000, "note": "é\n"}, {"name": "bb", "count": 2, "note": "x"}]
        lines = render_table(COLUMNS, records, style=ASCII).split("\n")
        self.assertEqual({len(line) for line in lines}, {len(lines[0])})


class TestOrderingAndArguments(unittest.TestCase):
    def test_rows_keep_input_order_without_sort(self) -> None:
        records = [{"name": "b", "count": 1, "note": ""}, {"name": "a", "count": 2, "note": ""}]
        lines = render_table(COLUMNS, records).split("\n")
        self.assertTrue(lines[2].startswith("| b"))
        self.assertTrue(lines[3].startswith("| a"))

    def test_sort_by_is_stable_and_deterministic(self) -> None:
        records = [
            {"name": "b", "count": 1, "note": "first"},
            {"name": "a", "count": 2, "note": "second"},
            {"name": "b", "count": 3, "note": "third"},
        ]
        once = render_table(COLUMNS, records, sort_by="name")
        twice = render_table(COLUMNS, list(records), sort_by="name")
        self.assertEqual(once, twice)
        lines = once.split("\n")
        self.assertIn("second", lines[2])
        self.assertIn("first", lines[3])
        self.assertIn("third", lines[4])

    def test_input_records_are_not_reordered(self) -> None:
        records = [{"name": "b", "count": 1, "note": ""}, {"name": "a", "count": 2, "note": ""}]
        render_table(COLUMNS, records, sort_by="name")
        self.assertEqual(records[0]["name"], "b")

    def test_sort_by_unknown_column_is_rejected(self) -> None:
        with self.assertRaises(ValueError):
            render_table(COLUMNS, [], sort_by="missing")

    def test_sort_by_non_str_is_rejected(self) -> None:
        with self.assertRaises(TypeError):
            render_table(COLUMNS, [], sort_by=1)  # type: ignore[arg-type]

    def test_unknown_style_is_rejected(self) -> None:
        with self.assertRaises(ValueError):
            render_table(COLUMNS, [], style="html")

    def test_non_str_style_is_rejected(self) -> None:
        with self.assertRaises(TypeError):
            render_table(COLUMNS, [], style=None)  # type: ignore[arg-type]

    def test_columns_must_be_list_or_tuple(self) -> None:
        with self.assertRaises(TypeError):
            render_table(Column("a", "A"), [])  # type: ignore[arg-type]

    def test_empty_columns_are_rejected(self) -> None:
        with self.assertRaises(ValueError):
            render_table([], [])

    def test_columns_must_hold_column_objects(self) -> None:
        with self.assertRaises(TypeError):
            render_table([("a", "A")], [])  # type: ignore[list-item]

    def test_duplicate_column_keys_are_rejected(self) -> None:
        with self.assertRaises(ValueError):
            render_table([Column("a", "A"), Column("a", "B")], [])

    def test_unsupported_sort_value_is_rejected(self) -> None:
        with self.assertRaises(TypeError):
            render_table(COLUMNS, [{"name": [1], "count": 1, "note": ""}], sort_by="name")


if __name__ == "__main__":
    unittest.main()
