import unittest
from collections import OrderedDict

from repo_ready.d30a_table_align_145 import (
    MIN_COLUMN_WIDTH,
    TRUNCATION_MARKER,
    Column,
    escape_cell,
    format_cell,
    format_table,
)


class TestColumn(unittest.TestCase):
    def test_defaults(self) -> None:
        column = Column("name")
        self.assertEqual(column.title, "name")
        self.assertEqual(column.align, "left")
        self.assertIsNone(column.max_width)

    def test_header_overrides_title(self) -> None:
        self.assertEqual(Column("n", header="Name").title, "Name")
        self.assertEqual(Column("n", header="").title, "")

    def test_min_max_width_accepted(self) -> None:
        self.assertEqual(Column("a", max_width=MIN_COLUMN_WIDTH).max_width, MIN_COLUMN_WIDTH)

    def test_invalid_values(self) -> None:
        cases = [
            ({"key": ""}, ValueError),
            ({"key": 1}, TypeError),
            ({"key": None}, TypeError),
            ({"key": "a", "header": 5}, TypeError),
            ({"key": "a", "align": "middle"}, ValueError),
            ({"key": "a", "align": "LEFT"}, ValueError),
            ({"key": "a", "align": ""}, ValueError),
            ({"key": "a", "max_width": MIN_COLUMN_WIDTH - 1}, ValueError),
            ({"key": "a", "max_width": 0}, ValueError),
            ({"key": "a", "max_width": -5}, ValueError),
            ({"key": "a", "max_width": True}, TypeError),
            ({"key": "a", "max_width": 5.0}, TypeError),
            ({"key": "a", "max_width": "5"}, TypeError),
        ]
        for kwargs, error in cases:
            with self.subTest(kwargs=kwargs):
                with self.assertRaises(error):
                    Column(**kwargs)


class TestFormatCell(unittest.TestCase):
    def test_supported_values(self) -> None:
        cases = [
            (None, ""),
            ("text", "text"),
            ("", ""),
            (True, "true"),
            (False, "false"),
            (0, "0"),
            (-42, "-42"),
            (10**20, "100000000000000000000"),
            (1.5, "1.5"),
            (0.1, "0.1"),
            (-0.0, "-0.0"),
        ]
        for value, expected in cases:
            with self.subTest(value=value):
                self.assertEqual(format_cell(value), expected)

    def test_non_finite_floats_rejected(self) -> None:
        for value in (float("nan"), float("inf"), float("-inf")):
            with self.subTest(value=value):
                with self.assertRaises(ValueError):
                    format_cell(value)

    def test_unsupported_types_rejected(self) -> None:
        for value in (b"bytes", [1], {"a": 1}, (1,), object(), 1j):
            with self.subTest(value=value):
                with self.assertRaises(TypeError):
                    format_cell(value)


class TestEscapeCell(unittest.TestCase):
    def test_escapes(self) -> None:
        cases = [
            ("plain", "plain"),
            ("a|b", "a\\|b"),
            ("back\\slash", "back\\\\slash"),
            ("two\nlines", "two\\nlines"),
            ("cr\r", "cr\\r"),
            ("tab\there", "tab\\there"),
            ("nul\x00", "nul\\u0000"),
            ("del\x7f", "del\\u007f"),
            ("café", "café"),
        ]
        for text, expected in cases:
            with self.subTest(text=text):
                self.assertEqual(escape_cell(text), expected)

    def test_escaping_is_unambiguous(self) -> None:
        self.assertNotEqual(escape_cell("\\|"), escape_cell("|"))
        self.assertNotEqual(escape_cell("\\n"), escape_cell("\n"))

    def test_rejects_non_string(self) -> None:
        with self.assertRaises(TypeError):
            escape_cell(5)  # type: ignore[arg-type]


class TestFormatTableAscii(unittest.TestCase):
    def test_happy_path(self) -> None:
        records = [{"name": "alpha", "count": 3}, {"name": "be", "count": 12345}]
        columns = [Column("name", header="Name"), Column("count", align="right")]
        expected = "\n".join(
            [
                "+-------+-------+",
                "| Name  | count |",
                "+-------+-------+",
                "| alpha |     3 |",
                "| be    | 12345 |",
                "+-------+-------+",
            ]
        )
        self.assertEqual(format_table(records, columns), expected)

    def test_center_alignment_puts_extra_space_on_right(self) -> None:
        table = format_table([{"k": "ab"}], [Column("k", header="head", align="center")])
        self.assertIn("| head |", table)
        self.assertIn("|  ab  |", table)
        table = format_table([{"k": "a"}], [Column("k", header="head", align="center")])
        self.assertIn("|  a   |", table)

    def test_derived_columns_are_sorted(self) -> None:
        records = [OrderedDict([("b", 1), ("a", 2)])]
        self.assertEqual(
            format_table(records),
            "\n".join(
                [
                    "+-----+-----+",
                    "| a   | b   |",
                    "+-----+-----+",
                    "| 2   | 1   |",
                    "+-----+-----+",
                ]
            ),
        )

    def test_output_is_deterministic(self) -> None:
        first = [{"x": 1, "y": "a"}, {"y": "b", "x": 2}]
        second = [{"y": "a", "x": 1}, {"x": 2, "y": "b"}]
        self.assertEqual(format_table(first), format_table(second))

    def test_empty_records_with_columns_renders_header_only(self) -> None:
        self.assertEqual(
            format_table([], [Column("id")]),
            "+-----+\n| id  |\n+-----+",
        )

    def test_minimum_width_applies_to_short_content(self) -> None:
        table = format_table([{"a": None}], [Column("a", header="")])
        self.assertEqual(table.splitlines()[1], "|     |")

    def test_extra_keys_are_ignored(self) -> None:
        table = format_table([{"a": 1, "secret": "hunter2"}], [Column("a")])
        self.assertNotIn("hunter2", table)

    def test_escaping_keeps_layout(self) -> None:
        table = format_table([{"v": "x|y\nz"}])
        lines = table.splitlines()
        self.assertEqual(len(lines), 5)
        self.assertEqual(lines[3], "| x\\|y\\nz |")
        self.assertEqual(len({len(line) for line in lines}), 1)

    def test_no_trailing_newline(self) -> None:
        self.assertFalse(format_table([{"a": 1}]).endswith("\n"))


class TestFormatTableMarkdown(unittest.TestCase):
    def test_alignment_rules(self) -> None:
        records = [{"l": "x", "c": "y", "r": 1.25}]
        columns = [Column("l"), Column("c", align="center"), Column("r", align="right")]
        expected = "\n".join(
            [
                "| l   |  c  |    r |",
                "| :-- | :-: | ---: |",
                "| x   |  y  | 1.25 |",
            ]
        )
        self.assertEqual(format_table(records, columns, style="markdown"), expected)

    def test_empty_records(self) -> None:
        self.assertEqual(
            format_table([], [Column("name", align="right")], style="markdown"),
            "| name |\n| ---: |",
        )

    def test_pipe_is_escaped(self) -> None:
        table = format_table([{"a": "1|2"}], style="markdown")
        self.assertEqual(table.splitlines()[2], "| 1\\|2 |")


class TestTruncation(unittest.TestCase):
    def test_boundary_lengths(self) -> None:
        column = Column("v", max_width=5)
        cases = [
            ("abcd", "abcd"),
            ("abcde", "abcde"),
            ("abcdef", "ab" + TRUNCATION_MARKER),
        ]
        for value, expected in cases:
            with self.subTest(value=value):
                table = format_table([{"v": value}], [column], style="markdown")
                self.assertEqual(table.splitlines()[2], f"| {expected} |")

    def test_minimum_width_keeps_only_marker(self) -> None:
        table = format_table([{"v": "abcd"}], [Column("v", max_width=3)], style="markdown")
        self.assertEqual(table.splitlines()[2], "| ... |")

    def test_header_is_truncated(self) -> None:
        table = format_table([], [Column("v", header="long header", max_width=6)])
        self.assertEqual(table.splitlines()[1], "| lon... |")

    def test_escape_sequences_are_not_split(self) -> None:
        table = format_table([{"v": "a|bcdef"}], [Column("v", max_width=5)], style="markdown")
        self.assertEqual(table.splitlines()[2], "| a... |")


class TestFormatTableErrors(unittest.TestCase):
    def test_invalid_records_container(self) -> None:
        for records in ("ab", b"ab", None, 5, {"a": 1}, {1, 2}):
            with self.subTest(records=records):
                with self.assertRaises(TypeError):
                    format_table(records, [Column("a")])  # type: ignore[arg-type]

    def test_malformed_records(self) -> None:
        cases = [
            ([{"a": 1}, ["a", 1]], TypeError),
            ([None], TypeError),
            ([{1: "x"}], TypeError),
            ([{"a": 1}, {"b": 2}], ValueError),
            ([{"a": float("nan")}], ValueError),
            ([{"a": object()}], TypeError),
            ([{"a": [1, 2]}], TypeError),
        ]
        for records, error in cases:
            with self.subTest(records=records):
                with self.assertRaises(error):
                    format_table(records)  # type: ignore[arg-type]

    def test_missing_key_reports_record_index(self) -> None:
        with self.assertRaisesRegex(ValueError, r"record 1 is missing key 'a'"):
            format_table([{"a": 1}, {}], [Column("a")])

    def test_bad_value_reports_location(self) -> None:
        with self.assertRaisesRegex(TypeError, r"record 0, key 'a'"):
            format_table([{"a": b"x"}])

    def test_columns_required_without_records(self) -> None:
        with self.assertRaises(ValueError):
            format_table([])
        with self.assertRaises(ValueError):
            format_table([{}, {}])

    def test_invalid_columns(self) -> None:
        cases = [
            ([], ValueError),
            ([Column("a"), Column("a", header="A")], ValueError),
            (["a"], TypeError),
            ("a", TypeError),
            (Column("a"), TypeError),
        ]
        for columns, error in cases:
            with self.subTest(columns=columns):
                with self.assertRaises(error):
                    format_table([{"a": 1}], columns)  # type: ignore[arg-type]

    def test_invalid_style(self) -> None:
        for style in ("html", "", "ASCII", None):
            with self.subTest(style=style):
                with self.assertRaises(ValueError):
                    format_table([{"a": 1}], style=style)  # type: ignore[arg-type]


if __name__ == "__main__":
    unittest.main()
