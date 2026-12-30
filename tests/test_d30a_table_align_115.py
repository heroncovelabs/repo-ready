import unittest
from collections import OrderedDict

from repo_ready.d30a_table_align_115 import (
    ELLIPSIS,
    Column,
    escape_cell,
    format_table,
)

RECORDS = [
    {"name": "ann", "age": 3},
    {"name": "bartholomew", "age": 41},
]


class ColumnTests(unittest.TestCase):
    def test_title_defaults_to_key(self):
        self.assertEqual(Column("name").title, "name")
        self.assertEqual(Column("name", header="Name").title, "Name")
        self.assertEqual(Column("name", header="").title, "")

    def test_rejects_bad_key(self):
        with self.assertRaises(ValueError):
            Column("")
        with self.assertRaises(TypeError):
            Column(1)  # type: ignore[arg-type]

    def test_rejects_bad_header(self):
        with self.assertRaises(TypeError):
            Column("a", header=5)  # type: ignore[arg-type]

    def test_rejects_bad_align(self):
        for align in ("LEFT", "", "justify", None):
            with self.subTest(align=align), self.assertRaises(ValueError):
                Column("a", align=align)  # type: ignore[arg-type]

    def test_rejects_bad_max_width(self):
        for width in (0, -1):
            with self.subTest(width=width), self.assertRaises(ValueError):
                Column("a", max_width=width)
        for width in (True, 2.0, "3"):
            with self.subTest(width=width), self.assertRaises(TypeError):
                Column("a", max_width=width)  # type: ignore[arg-type]

    def test_accepts_minimum_max_width(self):
        self.assertEqual(Column("a", max_width=1).max_width, 1)


class AsciiTableTests(unittest.TestCase):
    def test_derived_columns_are_sorted(self):
        expected = "\n".join(
            [
                "+-----+-------------+",
                "| age | name        |",
                "+-----+-------------+",
                "| 3   | ann         |",
                "| 41  | bartholomew |",
                "+-----+-------------+",
            ]
        )
        self.assertEqual(format_table(RECORDS), expected)

    def test_key_order_does_not_change_output(self):
        reordered = [OrderedDict(reversed(list(r.items()))) for r in RECORDS]
        self.assertEqual(format_table(reordered), format_table(RECORDS))

    def test_alignment(self):
        columns = [
            Column("name", header="Name", align="center"),
            Column("age", header="Age", align="right"),
        ]
        expected = "\n".join(
            [
                "+-------------+-----+",
                "|    Name     | Age |",
                "+-------------+-----+",
                "|     ann     |   3 |",
                "| bartholomew |  41 |",
                "+-------------+-----+",
            ]
        )
        self.assertEqual(format_table(RECORDS, columns), expected)

    def test_center_puts_extra_space_on_right(self):
        table = format_table([{"k": "ab"}], [Column("k", header="wxyzv", align="center")])
        self.assertIn("|  ab   |", table)

    def test_missing_and_none_values(self):
        records = [{"a": None}, {}]
        table = format_table(records, [Column("a")], missing="-")
        self.assertEqual(table.splitlines()[3:5], ["| - |", "| - |"])

    def test_extra_keys_ignored_with_explicit_columns(self):
        table = format_table([{"a": 1, "secret": "x"}], [Column("a")])
        self.assertNotIn("secret", table)
        self.assertNotIn("x", table)

    def test_scalar_types(self):
        table = format_table([{"v": True}, {"v": 1.5}, {"v": -7}], [Column("v")])
        self.assertEqual(
            table.splitlines()[3:6], ["| True |", "| 1.5  |", "| -7   |"]
        )

    def test_empty_records_with_columns_renders_header_only(self):
        self.assertEqual(
            format_table([], [Column("id")]),
            "+----+\n| id |\n+----+",
        )

    def test_no_columns_returns_empty_string(self):
        self.assertEqual(format_table([]), "")
        self.assertEqual(format_table([{}, {}]), "")
        self.assertEqual(format_table(RECORDS, []), "")

    def test_empty_cells_have_minimum_width(self):
        self.assertEqual(
            format_table([{"x": ""}], [Column("x", header="")]),
            "+---+\n|   |\n+---+\n|   |\n+---+",
        )

    def test_no_trailing_newline(self):
        self.assertFalse(format_table(RECORDS).endswith("\n"))

    def test_control_characters_escaped(self):
        table = format_table([{"t": "a\nb\tc\r\x00\x7f"}], [Column("t")])
        self.assertEqual(len(table.splitlines()), 5)
        self.assertIn("| a\\nb\\tc\\r\\x00\\x7f |", table)

    def test_ascii_keeps_pipes_and_backslashes(self):
        table = format_table([{"p": "C:\\x|y"}], [Column("p")])
        self.assertIn("| C:\\x|y |", table)


class TruncationTests(unittest.TestCase):
    def test_truncates_with_ellipsis(self):
        table = format_table([{"s": "abcdefghij"}], [Column("s", max_width=6)])
        self.assertIn("| abc... |", table)

    def test_exact_width_not_truncated(self):
        table = format_table([{"s": "abcdef"}], [Column("s", max_width=6)])
        self.assertIn("| abcdef |", table)

    def test_width_below_ellipsis_hard_cuts(self):
        for width, cell in ((1, "a"), (2, "ab")):
            with self.subTest(width=width):
                table = format_table([{"s": "abcdef"}], [Column("s", header="s", max_width=width)])
                self.assertEqual(table.splitlines()[3], f"| {cell} |")

    def test_width_equal_to_ellipsis(self):
        table = format_table([{"s": "abcdef"}], [Column("s", max_width=len(ELLIPSIS))])
        self.assertIn("| ... |", table)

    def test_header_is_truncated(self):
        table = format_table([{"k": 1}], [Column("k", header="Long header", max_width=5)])
        self.assertIn("| Lo... |", table)

    def test_never_splits_escape_sequence(self):
        table = format_table([{"s": "ab\ncdef"}], [Column("s", max_width=6)])
        self.assertIn("| ab... |", table)

    def test_all_rows_fit_max_width(self):
        records = [{"s": "x" * n} for n in range(20)]
        table = format_table(records, [Column("s", max_width=8)])
        for line in table.splitlines():
            self.assertLessEqual(len(line), 8 + 4)


class MarkdownTableTests(unittest.TestCase):
    def test_alignment_rules(self):
        columns = [
            Column("name", align="left"),
            Column("age", align="right"),
            Column("city", align="center"),
        ]
        records = [{"name": "ann", "age": 3, "city": "Oslo"}]
        expected = "\n".join(
            [
                "| name | age | city |",
                "| :--- | --: | :--: |",
                "| ann  |   3 | Oslo |",
            ]
        )
        self.assertEqual(format_table(records, columns, style="markdown"), expected)

    def test_minimum_width_fits_rule(self):
        table = format_table([{"a": "x"}], [Column("a", align="center")], style="markdown")
        self.assertEqual(table, "|  a  |\n| :-: |\n|  x  |")

    def test_escapes_pipes_and_backslashes(self):
        table = format_table([{"v": "a|b\\c"}], [Column("v")], style="markdown")
        self.assertEqual(table.splitlines()[2], "| a\\|b\\\\c |")

    def test_escapes_header(self):
        table = format_table([], [Column("v", header="x|y")], style="markdown")
        self.assertEqual(table.splitlines()[0], "| x\\|y |")

    def test_empty_records(self):
        self.assertEqual(
            format_table([], [Column("id")], style="markdown"),
            "| id  |\n| :-- |",
        )


class EscapeCellTests(unittest.TestCase):
    def test_styles(self):
        self.assertEqual(escape_cell("a|b\n"), "a|b\\n")
        self.assertEqual(escape_cell("a|b\n", "markdown"), "a\\|b\\n")
        self.assertEqual(escape_cell(""), "")

    def test_rejects_bad_input(self):
        with self.assertRaises(TypeError):
            escape_cell(5)  # type: ignore[arg-type]
        with self.assertRaises(ValueError):
            escape_cell("a", "html")  # type: ignore[arg-type]


class InvalidInputTests(unittest.TestCase):
    def test_rejects_non_sequence_records(self):
        for records in ("abc", b"abc", {"a": 1}, None, 5, iter([{}])):
            with self.subTest(records=records), self.assertRaises(TypeError):
                format_table(records)  # type: ignore[arg-type]

    def test_rejects_non_mapping_record(self):
        for record in (["a", 1], "a", None, ("a",)):
            with self.subTest(record=record), self.assertRaises(TypeError):
                format_table([{"a": 1}, record])  # type: ignore[list-item]

    def test_rejects_non_str_key(self):
        with self.assertRaises(TypeError):
            format_table([{1: "a"}])  # type: ignore[dict-item]

    def test_rejects_unsupported_values(self):
        for value in ([1], {"a": 1}, (1,), b"x", object()):
            with self.subTest(value=value), self.assertRaises(TypeError):
                format_table([{"a": value}])

    def test_values_in_unselected_keys_are_not_checked(self):
        self.assertIn("1", format_table([{"a": 1, "b": [1]}], [Column("a")]))

    def test_rejects_bad_columns(self):
        for columns in ("a", Column("a"), 5, ["a"], [Column("a"), None]):
            with self.subTest(columns=columns), self.assertRaises(TypeError):
                format_table(RECORDS, columns)  # type: ignore[arg-type]

    def test_rejects_duplicate_columns(self):
        with self.assertRaises(ValueError):
            format_table(RECORDS, [Column("a"), Column("a", header="b")])

    def test_rejects_bad_style(self):
        for style in ("ASCII", "html", "", None):
            with self.subTest(style=style), self.assertRaises(ValueError):
                format_table(RECORDS, style=style)  # type: ignore[arg-type]

    def test_rejects_bad_missing(self):
        with self.assertRaises(TypeError):
            format_table(RECORDS, missing=None)  # type: ignore[arg-type]


if __name__ == "__main__":
    unittest.main()
