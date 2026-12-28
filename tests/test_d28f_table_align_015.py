import unittest
from dataclasses import FrozenInstanceError

from repo_ready.d28f_table_align_015 import (
    Column,
    escape_cell,
    format_table,
    truncate,
)

RECORDS = [
    {"name": "alpha", "count": 3, "ratio": 0.5},
    {"name": "beta", "count": 12, "ratio": None},
]


class TestColumn(unittest.TestCase):
    def test_defaults_and_title(self) -> None:
        column = Column("name")
        self.assertEqual((column.align, column.max_width, column.title), ("left", None, "name"))
        self.assertEqual(Column("name", header="Name").title, "Name")

    def test_is_frozen(self) -> None:
        with self.assertRaises(FrozenInstanceError):
            Column("name").key = "other"  # type: ignore[misc]

    def test_rejects_invalid_fields(self) -> None:
        with self.assertRaises(ValueError):
            Column("")
        with self.assertRaises(ValueError):
            Column(5)  # type: ignore[arg-type]
        with self.assertRaises(TypeError):
            Column("a", header=1)  # type: ignore[arg-type]
        with self.assertRaises(ValueError):
            Column("a", align="justify")  # type: ignore[arg-type]
        with self.assertRaises(ValueError):
            Column("a", max_width=0)
        with self.assertRaises(TypeError):
            Column("a", max_width=True)
        with self.assertRaises(TypeError):
            Column("a", max_width=2.5)  # type: ignore[arg-type]


class TestTruncate(unittest.TestCase):
    def test_boundaries(self) -> None:
        self.assertEqual(truncate("abcdef", None), "abcdef")
        self.assertEqual(truncate("abcdef", 6), "abcdef")
        self.assertEqual(truncate("abcdefg", 6), "abc...")
        self.assertEqual(truncate("abcdef", 4), "a...")
        self.assertEqual(truncate("abcdef", 3), "abc")
        self.assertEqual(truncate("abcdef", 1), "a")
        self.assertEqual(truncate("", 1), "")


class TestEscapeCell(unittest.TestCase):
    def test_flattens_control_whitespace(self) -> None:
        self.assertEqual(escape_cell("a\r\nb\nc\rd\te", "ascii"), "a b c d e")

    def test_markdown_escapes_pipes_and_backslashes(self) -> None:
        self.assertEqual(escape_cell("a|b\\c", "markdown"), "a\\|b\\\\c")
        self.assertEqual(escape_cell("a|b\\c", "ascii"), "a|b\\c")


class TestFormatTableAscii(unittest.TestCase):
    def test_happy_path_with_alignment(self) -> None:
        columns = [
            Column("name", header="Name"),
            Column("count", align="right"),
            Column("ratio", align="center"),
        ]
        expected = "\n".join(
            [
                "+-------+-------+-------+",
                "| Name  | count | ratio |",
                "+-------+-------+-------+",
                "| alpha |     3 |  0.5  |",
                "| beta  |    12 |       |",
                "+-------+-------+-------+",
            ]
        )
        self.assertEqual(format_table(RECORDS, columns), expected)

    def test_inferred_columns_are_sorted(self) -> None:
        output = format_table([{"b": 1, "a": 2}, {"c": 3, "a": 4, "b": 5}], allow_missing=True)
        self.assertEqual(output.splitlines()[1], "| a | b | c |")
        self.assertEqual(output.splitlines()[3], "| 2 | 1 |   |")

    def test_output_is_deterministic(self) -> None:
        self.assertEqual(format_table(RECORDS), format_table(list(RECORDS)))

    def test_rows_keep_input_order(self) -> None:
        output = format_table([{"k": "z"}, {"k": "a"}])
        self.assertEqual(output.splitlines()[3:5], ["| z |", "| a |"])

    def test_truncation_applies_to_headers_and_cells(self) -> None:
        output = format_table(
            [{"desc": "a very long description"}],
            [Column("desc", header="Description", max_width=8)],
        )
        self.assertEqual(output.splitlines()[1], "| Descr... |")
        self.assertEqual(output.splitlines()[3], "| a ver... |")

    def test_newlines_do_not_break_rows(self) -> None:
        output = format_table([{"k": "one\ntwo"}])
        self.assertEqual(len(output.splitlines()), 5)
        self.assertIn("| one two |", output)

    def test_bool_and_float_values(self) -> None:
        output = format_table([{"flag": True, "value": 1.25}], ["flag", "value"])
        self.assertIn("| True | 1.25  |", output)

    def test_empty_records_with_columns_renders_header_only(self) -> None:
        expected = "\n".join(["+------+", "| name |", "+------+"])
        self.assertEqual(format_table([], ["name"]), expected)

    def test_no_columns_renders_empty_string(self) -> None:
        self.assertEqual(format_table([]), "")
        self.assertEqual(format_table([{}]), "")
        self.assertEqual(format_table(RECORDS, []), "")


class TestFormatTableMarkdown(unittest.TestCase):
    def test_happy_path_with_alignment(self) -> None:
        columns = [
            Column("name"),
            Column("count", align="right"),
            Column("ratio", align="center"),
        ]
        expected = "\n".join(
            [
                "| name  | count | ratio |",
                "| :---- | ----: | :---: |",
                "| alpha |     3 |  0.5  |",
                "| beta  |    12 |       |",
            ]
        )
        self.assertEqual(format_table(RECORDS, columns, style="markdown"), expected)

    def test_minimum_rule_width(self) -> None:
        output = format_table([{"a": 1}], [Column("a", align="center")], style="markdown")
        self.assertEqual(output, "\n".join(["|  a  |", "| :-: |", "|  1  |"]))

    def test_escapes_pipes(self) -> None:
        output = format_table([{"expr": "a|b"}], style="markdown")
        self.assertEqual(output.splitlines()[2], "| a\\|b |")

    def test_empty_records(self) -> None:
        self.assertEqual(format_table([], ["x"], style="markdown"), "| x   |\n| :-- |")


class TestFormatTableValidation(unittest.TestCase):
    def test_rejects_unknown_style(self) -> None:
        with self.assertRaises(ValueError):
            format_table(RECORDS, style="html")  # type: ignore[arg-type]

    def test_rejects_non_sequence_records(self) -> None:
        for bad in ("abc", {"a": 1}, None, 42):
            with self.subTest(bad=bad), self.assertRaises(TypeError):
                format_table(bad)  # type: ignore[arg-type]

    def test_rejects_malformed_records(self) -> None:
        with self.assertRaises(TypeError):
            format_table([{"a": 1}, ["a", 1]])  # type: ignore[list-item]
        with self.assertRaises(TypeError):
            format_table([{1: "a"}])  # type: ignore[dict-item]

    def test_rejects_non_scalar_values(self) -> None:
        with self.assertRaisesRegex(TypeError, "record 0"):
            format_table([{"a": [1, 2]}])  # type: ignore[dict-item]

    def test_missing_key_is_an_error_by_default(self) -> None:
        with self.assertRaisesRegex(ValueError, "record 1: missing key 'b'"):
            format_table([{"a": 1, "b": 2}, {"a": 3}], ["a", "b"])

    def test_rejects_bad_columns(self) -> None:
        with self.assertRaises(TypeError):
            format_table(RECORDS, "name")  # type: ignore[arg-type]
        with self.assertRaises(TypeError):
            format_table(RECORDS, [1])  # type: ignore[list-item]
        with self.assertRaisesRegex(ValueError, "duplicate"):
            format_table(RECORDS, ["name", Column("name")])


if __name__ == "__main__":
    unittest.main()
