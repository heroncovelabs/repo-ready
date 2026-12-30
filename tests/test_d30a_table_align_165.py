import math
import unittest
from collections import OrderedDict

from repo_ready.d30a_table_align_165 import (
    ELLIPSIS,
    MAX_COLUMNS,
    MAX_WIDTH,
    MIN_WIDTH,
    Alignment,
    Column,
    TableFormatError,
    TableStyle,
    format_table,
)

RECORDS = [
    {"name": "alpha", "score": 7},
    {"name": "be", "score": 1234},
]


class TestMarkdown(unittest.TestCase):
    def test_happy_path_with_alignment(self) -> None:
        columns = [Column("name", header="Name"), Column("score", align=Alignment.RIGHT)]
        self.assertEqual(
            format_table(RECORDS, columns),
            "| Name  | score |\n"
            "| :---- | ----: |\n"
            "| alpha |     7 |\n"
            "| be    |  1234 |\n",
        )

    def test_center_alignment(self) -> None:
        table = format_table([{"k": "a"}, {"k": "abcde"}], [Column("k", align=Alignment.CENTER)])
        self.assertEqual(table, "|   k   |\n| :---: |\n|   a   |\n| abcde |\n")

    def test_minimum_separator_width(self) -> None:
        table = format_table([{"k": "x"}], [Column("k", align=Alignment.CENTER)])
        self.assertEqual(table, "|  k  |\n| :-: |\n|  x  |\n")

    def test_escapes_pipes_and_backslashes(self) -> None:
        table = format_table([{"k": "a|b\\c"}])
        self.assertIn("| a\\|b\\\\c |", table)
        self.assertEqual(table.splitlines()[2].count(" | "), 0)

    def test_escapes_line_breaks_and_tabs(self) -> None:
        table = format_table([{"k": "a\nb\tc\rd"}])
        self.assertEqual(len(table.splitlines()), 3)
        self.assertIn("a\\\\nb\\\\tc\\\\rd", table)

    def test_empty_records_render_header_only(self) -> None:
        self.assertEqual(format_table([], [Column("k")]), "| k   |\n| :-- |\n")


class TestAscii(unittest.TestCase):
    def test_happy_path(self) -> None:
        columns = [Column("name"), Column("score", align=Alignment.RIGHT)]
        self.assertEqual(
            format_table(RECORDS, columns, style=TableStyle.ASCII),
            "+-------+-------+\n"
            "| name  | score |\n"
            "+-------+-------+\n"
            "| alpha |     7 |\n"
            "| be    |  1234 |\n"
            "+-------+-------+\n",
        )

    def test_empty_records(self) -> None:
        self.assertEqual(
            format_table([], [Column("k")], style=TableStyle.ASCII),
            "+---+\n| k |\n+---+\n",
        )

    def test_pipes_are_not_escaped(self) -> None:
        table = format_table([{"k": "a|b\\c"}], style=TableStyle.ASCII)
        self.assertIn("| a|b\\c |", table)

    def test_line_breaks_are_escaped(self) -> None:
        table = format_table([{"k": "a\nb"}], style=TableStyle.ASCII)
        self.assertIn("| a\\nb |", table)


class TestValues(unittest.TestCase):
    def test_value_conversion(self) -> None:
        record = {"a": None, "b": True, "c": False, "d": -3, "e": 0.5, "f": "x"}
        table = format_table([record], style=TableStyle.ASCII)
        self.assertEqual(
            table.splitlines()[3], "|   | true | false | -3 | 0.5 | x |"
        )

    def test_unicode_is_preserved(self) -> None:
        self.assertIn("| \N{LATIN SMALL LETTER E WITH ACUTE}\N{CHECK MARK}  |",
                      format_table([{"k": "\N{LATIN SMALL LETTER E WITH ACUTE}\N{CHECK MARK}"}]))

    def test_rejects_unsupported_values(self) -> None:
        for value in (math.nan, math.inf, -math.inf, b"x", [1], {"a": 1}, object()):
            with self.subTest(value=value):
                with self.assertRaises(TableFormatError):
                    format_table([{"k": value}])

    def test_rejects_control_characters_in_values(self) -> None:
        for value in (
            "a\x00b",
            "\x1b[31m",
            "x\x0bz",
            "\x7f",
            "\x85",
            "a\N{LINE SEPARATOR}b",
            "a\N{PARAGRAPH SEPARATOR}b",
            "\ud800",
        ):
            with self.subTest(value=value):
                with self.assertRaises(TableFormatError):
                    format_table([{"k": value}])


class TestTruncation(unittest.TestCase):
    def test_truncates_long_values(self) -> None:
        table = format_table([{"k": "abcdefgh"}], [Column("k", max_width=6)])
        self.assertIn("| abc... |", table)

    def test_value_at_max_width_is_kept(self) -> None:
        table = format_table([{"k": "abcdef"}], [Column("k", max_width=6)])
        self.assertIn("| abcdef |", table)

    def test_header_is_truncated(self) -> None:
        column = Column("k", header="a long header", max_width=MIN_WIDTH)
        table = format_table([{"k": "v"}], [column], style=TableStyle.ASCII)
        self.assertEqual(table.splitlines()[1], "| a... |")

    def test_truncation_happens_before_markdown_escaping(self) -> None:
        table = format_table([{"k": "|||||||"}], [Column("k", max_width=5)])
        self.assertIn("| \\|\\|... |", table)
        self.assertTrue(table.endswith(ELLIPSIS + " |\n"))

    def test_width_bounds(self) -> None:
        self.assertEqual(Column("k", max_width=MIN_WIDTH).max_width, MIN_WIDTH)
        self.assertEqual(Column("k", max_width=MAX_WIDTH).max_width, MAX_WIDTH)
        for width in (MIN_WIDTH - 1, 0, -1, MAX_WIDTH + 1, True, 5.0, "5"):
            with self.subTest(width=width):
                with self.assertRaises(TableFormatError):
                    Column("k", max_width=width)


class TestOrdering(unittest.TestCase):
    def test_inferred_columns_are_sorted(self) -> None:
        first = format_table([OrderedDict([("b", 1), ("a", 2)]), {"c": 3}], allow_missing=True)
        second = format_table([{"c": 3}, {"a": 2, "b": 1}][::-1], allow_missing=True)
        self.assertEqual(first.splitlines()[0], "| a   | b   | c   |")
        self.assertEqual(first, second)

    def test_rows_keep_input_order(self) -> None:
        table = format_table([{"k": "z"}, {"k": "a"}])
        self.assertEqual(table.splitlines()[2:], ["| z   |", "| a   |"])

    def test_explicit_columns_select_and_order(self) -> None:
        table = format_table([{"a": 1, "b": 2, "extra": 3}], [Column("b"), Column("a")])
        self.assertEqual(table.splitlines()[0], "| b   | a   |")
        self.assertNotIn("extra", table)

    def test_deterministic_output(self) -> None:
        self.assertEqual(format_table(RECORDS), format_table(list(RECORDS)))
        self.assertEqual(format_table(tuple(RECORDS)), format_table(RECORDS))


class TestMalformedRecords(unittest.TestCase):
    def test_missing_key_raises(self) -> None:
        with self.assertRaises(TableFormatError):
            format_table([{"a": 1}, {"b": 2}])

    def test_missing_key_allowed(self) -> None:
        table = format_table([{"a": 1}], [Column("a"), Column("b")], allow_missing=True)
        self.assertEqual(table.splitlines()[2], "| 1   |     |")

    def test_rejects_invalid_records(self) -> None:
        for records in (None, "abc", {"a": 1}, [{"a": 1}, "row"], [[("a", 1)]], [{1: "x"}]):
            with self.subTest(records=records):
                with self.assertRaises(TableFormatError):
                    format_table(records)

    def test_cannot_infer_columns_from_empty_input(self) -> None:
        for records in ([], [{}], ({}, {})):
            with self.subTest(records=records):
                with self.assertRaises(TableFormatError):
                    format_table(records)


class TestColumnValidation(unittest.TestCase):
    def test_rejects_invalid_keys_and_headers(self) -> None:
        for label in ("", "   ", None, 3, "a\nb", "a\tb", "a\x00b", "a\N{LINE SEPARATOR}b"):
            with self.subTest(label=label):
                with self.assertRaises(TableFormatError):
                    Column(label)
                if label is not None:
                    with self.assertRaises(TableFormatError):
                        Column("k", header=label)

    def test_header_defaults_to_key(self) -> None:
        self.assertEqual(Column("k").title, "k")
        self.assertEqual(Column("k", header="Key").title, "Key")

    def test_rejects_invalid_alignment(self) -> None:
        for align in ("left", None, 1):
            with self.subTest(align=align):
                with self.assertRaises(TableFormatError):
                    Column("k", align=align)

    def test_rejects_invalid_columns(self) -> None:
        too_many = [Column(f"c{i}") for i in range(MAX_COLUMNS + 1)]
        for columns in ([], (), "k", ["k"], [Column("k"), Column("k")], too_many):
            with self.subTest(columns=columns):
                with self.assertRaises(TableFormatError):
                    format_table([{"k": 1}], columns)

    def test_accepts_max_columns(self) -> None:
        columns = [Column(f"c{i}") for i in range(MAX_COLUMNS)]
        table = format_table([], columns)
        self.assertEqual(table.splitlines()[0].count("c"), MAX_COLUMNS)

    def test_rejects_invalid_options(self) -> None:
        with self.assertRaises(TableFormatError):
            format_table(RECORDS, style="markdown")
        with self.assertRaises(TableFormatError):
            format_table(RECORDS, allow_missing=1)

    def test_error_is_value_error(self) -> None:
        self.assertTrue(issubclass(TableFormatError, ValueError))


if __name__ == "__main__":
    unittest.main()
