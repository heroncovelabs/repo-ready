import unittest

from repo_ready.d30b_table_align_245 import (
    ELLIPSIS,
    Align,
    Column,
    TableError,
    TableStyle,
    escape_cell,
    format_table,
    truncate,
)

RECORDS = [
    {"name": "alice", "age": 30},
    {"name": "bob", "age": 7},
]


class TestColumn(unittest.TestCase):
    def test_title_defaults_to_key(self) -> None:
        self.assertEqual(Column("name").title, "name")
        self.assertEqual(Column("name", header="Name").title, "Name")

    def test_invalid_columns_rejected(self) -> None:
        cases = [
            {"key": ""},
            {"key": 3},
            {"key": "a", "header": 1},
            {"key": "a", "align": "left"},
            {"key": "a", "max_width": 0},
            {"key": "a", "max_width": -1},
            {"key": "a", "max_width": True},
            {"key": "a", "max_width": 2.0},
        ]
        for kwargs in cases:
            with self.subTest(kwargs=kwargs):
                with self.assertRaises(TableError):
                    Column(**kwargs)

    def test_boundary_max_width_accepted(self) -> None:
        self.assertEqual(Column("a", max_width=1).max_width, 1)


class TestEscapeCell(unittest.TestCase):
    def test_control_characters_escaped(self) -> None:
        self.assertEqual(escape_cell("a\nb\tc\rd", TableStyle.ASCII), "a\\nb\\tc\\rd")
        self.assertEqual(escape_cell("x\x00y\x7f", TableStyle.ASCII), "x\\x00y\\x7f")

    def test_ascii_leaves_pipes_and_backslashes(self) -> None:
        self.assertEqual(escape_cell("a|b\\c", TableStyle.ASCII), "a|b\\c")

    def test_markdown_escapes_pipes_and_backslashes(self) -> None:
        self.assertEqual(escape_cell("a|b\\c", TableStyle.MARKDOWN), "a\\|b\\\\c")

    def test_invalid_arguments(self) -> None:
        with self.assertRaises(TableError):
            escape_cell(5, TableStyle.ASCII)  # type: ignore[arg-type]
        with self.assertRaises(TableError):
            escape_cell("a", "markdown")  # type: ignore[arg-type]


class TestTruncate(unittest.TestCase):
    def test_short_text_unchanged(self) -> None:
        self.assertEqual(truncate("abc", 3), "abc")
        self.assertEqual(truncate("", 1), "")

    def test_long_text_gets_ellipsis(self) -> None:
        self.assertEqual(truncate("abcdefgh", 6), "abc" + ELLIPSIS)
        self.assertEqual(truncate("abcde", 4), "a" + ELLIPSIS)

    def test_no_room_for_ellipsis_cuts_hard(self) -> None:
        self.assertEqual(truncate("abcdef", 3), "abc")
        self.assertEqual(truncate("abcdef", 1), "a")

    def test_invalid_width(self) -> None:
        for width in (0, -5, True, 1.5, None):
            with self.subTest(width=width):
                with self.assertRaises(TableError):
                    truncate("abc", width)  # type: ignore[arg-type]

    def test_invalid_text(self) -> None:
        with self.assertRaises(TableError):
            truncate(None, 3)  # type: ignore[arg-type]


class TestFormatTableAscii(unittest.TestCase):
    def test_basic_table(self) -> None:
        columns = [Column("name", "Name"), Column("age", "Age", Align.RIGHT)]
        expected = "\n".join(
            [
                "+-------+-----+",
                "| Name  | Age |",
                "+-------+-----+",
                "| alice |  30 |",
                "| bob   |   7 |",
                "+-------+-----+",
            ]
        )
        self.assertEqual(format_table(RECORDS, columns), expected)

    def test_center_alignment_puts_extra_space_right(self) -> None:
        table = format_table([{"k": "ab"}], [Column("k", "head", Align.CENTER)])
        self.assertIn("|  ab  |", table)
        table = format_table([{"k": "a"}], [Column("k", "head", Align.CENTER)])
        self.assertIn("|  a   |", table)

    def test_inferred_columns_sorted_by_key(self) -> None:
        table = format_table([{"b": 1, "a": 2}, {"c": 3}])
        self.assertEqual(table.splitlines()[1], "| a | b | c |")
        self.assertEqual(table.splitlines()[3], "| 2 | 1 |   |")
        self.assertEqual(table.splitlines()[4], "|   |   | 3 |")

    def test_value_rendering(self) -> None:
        records = [{"v": True}, {"v": False}, {"v": None}, {"v": 1.5}, {"v": -2}]
        lines = format_table(records).splitlines()[3:-1]
        self.assertEqual(
            lines, ["| true  |", "| false |", "|       |", "| 1.5   |", "| -2    |"]
        )

    def test_truncation_applies_to_header_and_cells(self) -> None:
        table = format_table(
            [{"k": "abcdefghij"}], [Column("k", "long header", max_width=6)]
        )
        self.assertEqual(table.splitlines()[1], "| lon... |")
        self.assertEqual(table.splitlines()[3], "| abc... |")

    def test_control_characters_do_not_break_rows(self) -> None:
        table = format_table([{"k": "a\nb"}])
        self.assertEqual(len(table.splitlines()), 5)
        self.assertIn("| a\\nb |", table)

    def test_empty_records_with_columns_renders_header_only(self) -> None:
        expected = "\n".join(["+------+", "| name |", "+------+"])
        self.assertEqual(format_table([], [Column("name")]), expected)

    def test_empty_records_without_columns_is_empty_string(self) -> None:
        self.assertEqual(format_table([]), "")
        self.assertEqual(format_table([{}]), "")

    def test_empty_header_and_values_keep_minimum_width(self) -> None:
        table = format_table([{"k": ""}], [Column("k", "")])
        self.assertEqual(table.splitlines()[0], "+---+")
        self.assertEqual(table.splitlines()[1], "|   |")

    def test_no_trailing_newline_and_deterministic(self) -> None:
        first = format_table(RECORDS)
        self.assertFalse(first.endswith("\n"))
        self.assertEqual(first, format_table(list(RECORDS)))

    def test_input_not_mutated(self) -> None:
        records = [{"n": 2}, {"n": 1}]
        format_table(records, sort_by="n")
        self.assertEqual(records, [{"n": 2}, {"n": 1}])


class TestFormatTableMarkdown(unittest.TestCase):
    def test_basic_markdown(self) -> None:
        columns = [
            Column("name", "Name"),
            Column("age", "Age", Align.RIGHT),
            Column("note", "Note", Align.CENTER),
        ]
        records = [{"name": "alice", "age": 30, "note": "a|b"}]
        expected = "\n".join(
            [
                "| Name  | Age | Note |",
                "| :---- | --: | :--: |",
                "| alice |  30 | a\\|b |",
            ]
        )
        self.assertEqual(
            format_table(records, columns, style=TableStyle.MARKDOWN), expected
        )

    def test_minimum_width_three(self) -> None:
        table = format_table(
            [{"k": "x"}], [Column("k", align=Align.CENTER)], style=TableStyle.MARKDOWN
        )
        self.assertEqual(table, "|  k  |\n| :-: |\n|  x  |")

    def test_empty_records_markdown(self) -> None:
        table = format_table([], [Column("id")], style=TableStyle.MARKDOWN)
        self.assertEqual(table, "| id  |\n| :-- |")

    def test_truncation_never_splits_markdown_escape(self) -> None:
        table = format_table(
            [{"k": "ab|cdefg"}], [Column("k", max_width=6)], style=TableStyle.MARKDOWN
        )
        self.assertEqual(table.splitlines()[2], "| ab\\|... |")

    def test_backslash_escaped(self) -> None:
        table = format_table([{"k": "C:\\"}], style=TableStyle.MARKDOWN)
        self.assertEqual(table.splitlines()[2], "| C:\\\\ |")


class TestSorting(unittest.TestCase):
    def test_sort_by_numbers(self) -> None:
        table = format_table(RECORDS, sort_by="age")
        self.assertEqual(table.splitlines()[3], "| 7   | bob   |")
        self.assertEqual(table.splitlines()[4], "| 30  | alice |")

    def test_sort_is_stable_with_mixed_types(self) -> None:
        records = [
            {"id": 1, "v": "b"},
            {"id": 2, "v": 3},
            {"id": 3, "v": None},
            {"id": 4, "v": "a"},
            {"id": 5, "v": 3},
            {"id": 6},
        ]
        table = format_table(records, [Column("id"), Column("v")], sort_by="v")
        ids = [line.split("|")[1].strip() for line in table.splitlines()[3:-1]]
        self.assertEqual(ids, ["3", "6", "2", "5", "4", "1"])

    def test_unknown_sort_key(self) -> None:
        with self.assertRaises(TableError):
            format_table(RECORDS, sort_by="missing")


class TestFormatTableErrors(unittest.TestCase):
    def test_invalid_records_container(self) -> None:
        for records in ("abc", b"abc", None, 5, {"a": 1}):
            with self.subTest(records=records):
                with self.assertRaises(TableError):
                    format_table(records)  # type: ignore[arg-type]

    def test_malformed_records(self) -> None:
        cases = [
            [["a", 1]],
            [{"a": 1}, "row"],
            [{1: "x"}],
            [{"": "x"}],
            [{"a": [1, 2]}],
            [{"a": {"b": 1}}],
            [{"a": b"bytes"}],
            [{"a": float("nan")}],
            [{"a": float("inf")}],
            [{"a": float("-inf")}],
        ]
        for records in cases:
            with self.subTest(records=records):
                with self.assertRaises(TableError):
                    format_table(records)  # type: ignore[arg-type]

    def test_unknown_record_keys_rejected(self) -> None:
        with self.assertRaisesRegex(TableError, "record 1 has unknown keys: x, y"):
            format_table([{"a": 1}, {"a": 2, "y": 0, "x": 0}], [Column("a")])

    def test_invalid_columns_argument(self) -> None:
        cases = [[], "a", [Column("a"), "b"], [Column("a"), Column("a", "A")], 3]
        for columns in cases:
            with self.subTest(columns=columns):
                with self.assertRaises(TableError):
                    format_table(RECORDS, columns)  # type: ignore[arg-type]

    def test_invalid_style(self) -> None:
        with self.assertRaises(TableError):
            format_table(RECORDS, style="markdown")  # type: ignore[arg-type]

    def test_table_error_is_value_error(self) -> None:
        self.assertTrue(issubclass(TableError, ValueError))


if __name__ == "__main__":
    unittest.main()
