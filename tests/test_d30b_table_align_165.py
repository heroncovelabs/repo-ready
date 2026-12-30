import unittest

from repo_ready.d30b_table_align_165 import (
    ELLIPSIS,
    MIN_MAX_WIDTH,
    Column,
    TableError,
    escape_cell,
    format_value,
    render_table,
)

RECORDS = [
    {"name": "apple", "qty": 3, "price": 1.5},
    {"name": "kiwi", "qty": 12, "price": 0.25},
]


class TestColumn(unittest.TestCase):
    def test_defaults(self) -> None:
        column = Column("name")
        self.assertEqual(column.label, "name")
        self.assertEqual(column.align, "left")
        self.assertIsNone(column.max_width)

    def test_header_overrides_label(self) -> None:
        self.assertEqual(Column("qty", header="Quantity").label, "Quantity")

    def test_accepts_minimum_max_width(self) -> None:
        self.assertEqual(Column("a", max_width=MIN_MAX_WIDTH).max_width, MIN_MAX_WIDTH)

    def test_rejects_invalid_fields(self) -> None:
        cases = [
            {"key": ""},
            {"key": None},
            {"key": 1},
            {"key": "a", "header": ""},
            {"key": "a", "header": 5},
            {"key": "a", "align": "middle"},
            {"key": "a", "align": "LEFT"},
            {"key": "a", "align": ["left"]},
            {"key": "a", "max_width": MIN_MAX_WIDTH - 1},
            {"key": "a", "max_width": 0},
            {"key": "a", "max_width": -4},
            {"key": "a", "max_width": 10.0},
            {"key": "a", "max_width": True},
            {"key": "a", "max_width": "10"},
        ]
        for kwargs in cases:
            with self.subTest(kwargs=kwargs):
                with self.assertRaises(TableError):
                    Column(**kwargs)

    def test_table_error_is_value_error(self) -> None:
        with self.assertRaises(ValueError):
            Column("")


class TestFormatValue(unittest.TestCase):
    def test_supported_values(self) -> None:
        expected = [
            (None, ""),
            (True, "true"),
            (False, "false"),
            (0, "0"),
            (-42, "-42"),
            (1.5, "1.5"),
            (0.1, "0.1"),
            ("text", "text"),
            ("", ""),
        ]
        for value, text in expected:
            with self.subTest(value=value):
                self.assertEqual(format_value(value), text)

    def test_rejects_unsupported_values(self) -> None:
        for value in (float("nan"), float("inf"), float("-inf"), b"x", [1], {"a": 1}, object()):
            with self.subTest(value=value):
                with self.assertRaises(TableError):
                    format_value(value)


class TestEscapeCell(unittest.TestCase):
    def test_plain_text_unchanged(self) -> None:
        self.assertEqual(escape_cell("hello \N{CHECK MARK}"), "hello \N{CHECK MARK}")

    def test_escapes_whitespace_and_backslash(self) -> None:
        self.assertEqual(escape_cell("a\nb\tc\rd\\e"), "a\\nb\\tc\\rd\\\\e")

    def test_pipe_escaped_only_in_markdown(self) -> None:
        self.assertEqual(escape_cell("a|b", "ascii"), "a|b")
        self.assertEqual(escape_cell("a|b", "markdown"), "a\\|b")

    def test_truncation(self) -> None:
        self.assertEqual(escape_cell("abcdefgh", max_width=6), "abc" + ELLIPSIS)
        self.assertEqual(escape_cell("abcdef", max_width=6), "abcdef")
        self.assertEqual(escape_cell("abcd", max_width=3), ELLIPSIS)
        self.assertEqual(escape_cell("abc", max_width=3), "abc")

    def test_truncation_keeps_escapes_whole(self) -> None:
        result = escape_cell("a|bcdefg", "markdown", max_width=5)
        self.assertEqual(result, "a" + ELLIPSIS)
        self.assertLessEqual(len(result), 5)
        self.assertEqual(escape_cell("ab\ncdefg", max_width=7), "ab\\n" + ELLIPSIS)

    def test_rejects_control_characters(self) -> None:
        cases = (
            "a\x00b",
            "\x1b[31m",
            "x\x0bz",
            "\x7f",
            "\x85",
            "a\N{LINE SEPARATOR}b",
            "a\N{PARAGRAPH SEPARATOR}",
        )
        for text in cases:
            with self.subTest(text=text):
                with self.assertRaises(TableError):
                    escape_cell(text)

    def test_rejects_invalid_arguments(self) -> None:
        with self.assertRaises(TableError):
            escape_cell(5)
        for style in ("html", "", None, "ASCII"):
            with self.subTest(style=style):
                with self.assertRaises(TableError):
                    escape_cell("a", style)
        for max_width in (2, 0, -1, 3.0, True):
            with self.subTest(max_width=max_width):
                with self.assertRaises(TableError):
                    escape_cell("a", max_width=max_width)


class TestRenderAscii(unittest.TestCase):
    def test_happy_path(self) -> None:
        columns = [Column("name"), Column("qty", align="right"), Column("price", align="center")]
        expected = (
            "+-------+-----+-------+\n"
            "| name  | qty | price |\n"
            "+-------+-----+-------+\n"
            "| apple |   3 |  1.5  |\n"
            "| kiwi  |  12 | 0.25  |\n"
            "+-------+-----+-------+\n"
        )
        self.assertEqual(render_table(RECORDS, columns), expected)

    def test_default_columns_are_sorted_keys(self) -> None:
        expected = (
            "+-------+-------+-----+\n"
            "| name  | price | qty |\n"
            "+-------+-------+-----+\n"
            "| apple | 1.5   | 3   |\n"
            "| kiwi  | 0.25  | 12  |\n"
            "+-------+-------+-----+\n"
        )
        self.assertEqual(render_table(RECORDS), expected)

    def test_string_columns_ignore_extra_keys(self) -> None:
        self.assertEqual(
            render_table(RECORDS, ["qty"]),
            "+-----+\n| qty |\n+-----+\n| 3   |\n| 12  |\n+-----+\n",
        )

    def test_no_records_renders_header_only(self) -> None:
        self.assertEqual(render_table([], ["id", "name"]), "+----+------+\n| id | name |\n+----+------+\n")
        self.assertEqual(render_table((), ["id"]), "+----+\n| id |\n+----+\n")

    def test_center_puts_extra_space_on_the_right(self) -> None:
        output = render_table([{"k": "ab"}], [Column("k", header="wxyzv", align="center")])
        self.assertIn("|  ab   |", output)

    def test_truncation_applies_to_header_and_cells(self) -> None:
        records = [{"description": "a very long description"}]
        output = render_table(records, [Column("description", max_width=8)])
        self.assertEqual(
            output,
            "+----------+\n| descr... |\n+----------+\n| a ver... |\n+----------+\n",
        )

    def test_escaping_keeps_one_line_per_record(self) -> None:
        output = render_table([{"note": "line1\nline2"}, {"note": None}], ["note"])
        self.assertEqual(
            output,
            "+--------------+\n| note         |\n+--------------+\n"
            "| line1\\nline2 |\n|              |\n+--------------+\n",
        )

    def test_mixed_value_types(self) -> None:
        output = render_table([{"a": True, "b": None, "c": -1, "d": 2.5}])
        self.assertIn("| true |   | -1 | 2.5 |", output)

    def test_deterministic_and_input_order(self) -> None:
        records = [{"n": "b"}, {"n": "a"}, {"n": "c"}]
        first = render_table(records)
        self.assertEqual(first, render_table(list(records)))
        body = [line for line in first.splitlines() if line.startswith("| ") and "n" not in line]
        self.assertEqual(body, ["| b |", "| a |", "| c |"])

    def test_key_order_does_not_affect_default_columns(self) -> None:
        self.assertEqual(render_table([{"b": 1, "a": 2}]), render_table([{"a": 2, "b": 1}]))


class TestRenderMarkdown(unittest.TestCase):
    def test_happy_path(self) -> None:
        columns = [Column("name"), Column("qty", align="right"), Column("price", align="center")]
        expected = (
            "| name  | qty | price |\n"
            "| :---- | --: | :---: |\n"
            "| apple |   3 |  1.5  |\n"
            "| kiwi  |  12 | 0.25  |\n"
        )
        self.assertEqual(render_table(RECORDS, columns, style="markdown"), expected)

    def test_minimum_width_of_three(self) -> None:
        columns = [Column("a"), Column("b", align="right"), Column("c", align="center")]
        expected = "| a   |   b |  c  |\n| :-- | --: | :-: |\n| 1   |   2 |  3  |\n"
        self.assertEqual(render_table([{"a": 1, "b": 2, "c": 3}], columns, style="markdown"), expected)

    def test_escapes_pipes_and_backslashes(self) -> None:
        output = render_table([{"x": "a|b\\c"}], ["x"], style="markdown")
        self.assertEqual(output, "| x       |\n| :------ |\n| a\\|b\\\\c |\n")

    def test_no_records(self) -> None:
        self.assertEqual(render_table([], ["id"], style="markdown"), "| id  |\n| :-- |\n")


class TestRenderInvalidInput(unittest.TestCase):
    def assertRejected(self, *args: object, **kwargs: object) -> None:
        with self.assertRaises(TableError):
            render_table(*args, **kwargs)

    def test_rejects_non_sequence_records(self) -> None:
        for records in (None, "abc", b"abc", {"a": 1}, iter([{"a": 1}]), 5):
            with self.subTest(records=records):
                self.assertRejected(records, ["a"])

    def test_rejects_malformed_records(self) -> None:
        for records in ([None], [{"a": 1}, ["a", 1]], [("a", 1)], ["a"]):
            with self.subTest(records=records):
                self.assertRejected(records, ["a"])

    def test_rejects_missing_column_key(self) -> None:
        with self.assertRaisesRegex(TableError, "record 1 is missing column 'b'"):
            render_table([{"a": 1, "b": 2}, {"a": 3}], ["a", "b"])

    def test_rejects_inconsistent_keys_without_columns(self) -> None:
        self.assertRejected([{"a": 1}, {"a": 2, "b": 3}])
        self.assertRejected([{"a": 1, "b": 3}, {"a": 2}])

    def test_rejects_non_string_keys_without_columns(self) -> None:
        self.assertRejected([{1: "x"}])

    def test_rejects_missing_or_empty_columns(self) -> None:
        self.assertRejected([])
        self.assertRejected([{}])
        self.assertRejected(RECORDS, [])
        self.assertRejected([], ())

    def test_rejects_malformed_columns(self) -> None:
        for columns in ("name", b"name", ["name", 1], [None], [""], {"name": 1}, ["name", "name"]):
            with self.subTest(columns=columns):
                self.assertRejected(RECORDS, columns)

    def test_rejects_duplicate_column_objects(self) -> None:
        self.assertRejected(RECORDS, [Column("name"), Column("name", header="Other")])

    def test_rejects_invalid_style(self) -> None:
        for style in ("html", "", None, "Markdown", 1):
            with self.subTest(style=style):
                self.assertRejected(RECORDS, style=style)

    def test_rejects_invalid_cell_values(self) -> None:
        for value in (float("nan"), [1], b"x", "bad\x07", "a\x00"):
            with self.subTest(value=value):
                self.assertRejected([{"a": value}], ["a"])

    def test_rejects_control_characters_in_header(self) -> None:
        self.assertRejected([{"a": 1}], [Column("a", header="bad\x1b")])


if __name__ == "__main__":
    unittest.main()
