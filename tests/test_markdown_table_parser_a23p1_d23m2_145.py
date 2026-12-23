import dataclasses
import unittest

from repo_ready.markdown_table_parser_a23p1_d23m2_145 import (
    Alignment,
    MarkdownTable,
    parse_markdown_table,
)

BOM = "\N{ZERO WIDTH NO-BREAK SPACE}"

TABLE = """\
| Name | Qty | Price | Note |
|:-----|:---:|------:|------|
| apple | 3 | 1.50 | fresh |
| pear | 10 | 0.75 | |
"""


class TestHappyPaths(unittest.TestCase):
    def test_headers_alignments_and_rows(self) -> None:
        table = parse_markdown_table(TABLE)
        self.assertEqual(table.headers, ("Name", "Qty", "Price", "Note"))
        self.assertEqual(
            table.alignments,
            (Alignment.LEFT, Alignment.CENTER, Alignment.RIGHT, Alignment.NONE),
        )
        self.assertEqual(
            table.rows,
            (
                {"Name": "apple", "Qty": "3", "Price": "1.50", "Note": "fresh"},
                {"Name": "pear", "Qty": "10", "Price": "0.75", "Note": ""},
            ),
        )
        self.assertEqual(list(table.rows[0]), list(table.headers))

    def test_outer_pipes_are_optional(self) -> None:
        table = parse_markdown_table("a | b\n-|-\n1 | 2")
        self.assertEqual(table.headers, ("a", "b"))
        self.assertEqual(table.rows, ({"a": "1", "b": "2"},))

    def test_single_column_and_no_body(self) -> None:
        table = parse_markdown_table("| a |\n| :- |")
        self.assertEqual(table, MarkdownTable(("a",), (Alignment.LEFT,), ()))

    def test_alignment_values(self) -> None:
        self.assertEqual(
            [item.value for item in Alignment], ["none", "left", "center", "right"]
        )

    def test_result_is_frozen_and_deterministic(self) -> None:
        table = parse_markdown_table(TABLE)
        self.assertEqual(table, parse_markdown_table(TABLE))
        with self.assertRaises(dataclasses.FrozenInstanceError):
            table.headers = ()  # type: ignore[misc]


class TestEdgeCases(unittest.TestCase):
    def test_escaped_pipes(self) -> None:
        table = parse_markdown_table(
            "| a\\|b | c |\n|---|---|\n| `x\\|y` | z\\|\n\\| | \\*"
        )
        self.assertEqual(table.headers, ("a|b", "c"))
        self.assertEqual(
            table.rows,
            ({"a|b": "`x|y`", "c": "z|"}, {"a|b": "|", "c": "\\*"}),
        )

    def test_short_long_and_pipeless_rows(self) -> None:
        table = parse_markdown_table("|a|b|\n|-|-|\n|1|\n|1|2|3|\nplain\n|")
        self.assertEqual(
            table.rows,
            (
                {"a": "1", "b": ""},
                {"a": "1", "b": "2"},
                {"a": "plain", "b": ""},
                {"a": "", "b": ""},
            ),
        )

    def test_blank_lines_bom_line_endings_and_indentation(self) -> None:
        text = BOM + "\r\n \t\r\n  |a|b|  \r\n\t|-|-|\r|1|2|\r\n\r\n \n"
        table = parse_markdown_table(text)
        self.assertEqual(table.headers, ("a", "b"))
        self.assertEqual(table.rows, ({"a": "1", "b": "2"},))

    def test_one_empty_header_is_allowed(self) -> None:
        table = parse_markdown_table("| | b |\n|-|-|\n|1|2|")
        self.assertEqual(table.rows, ({"": "1", "b": "2"},))


class TestErrors(unittest.TestCase):
    def assert_invalid(self, text: str, pattern: str) -> None:
        with self.assertRaisesRegex(ValueError, pattern):
            parse_markdown_table(text)

    def test_non_string(self) -> None:
        for value in (None, b"|a|\n|-|"):
            with self.assertRaises(TypeError):
                parse_markdown_table(value)  # type: ignore[arg-type]

    def test_missing_rows(self) -> None:
        for text in ("", " \n\t\n", "|a|"):
            self.assert_invalid(text, "header row and an alignment row")

    def test_rows_without_pipes(self) -> None:
        self.assert_invalid("a\n|-|", "line 1")
        self.assert_invalid("|a|\n---", "line 2")
        self.assert_invalid("a\\|b\n|-|", "line 1")

    def test_invalid_alignment_cells(self) -> None:
        for cell in ("", ":", "::-", "- -", "abc"):
            self.assert_invalid(f"|a|b|\n|-|{cell}|", "column 2")

    def test_cell_count_mismatch(self) -> None:
        self.assert_invalid("|a|b|\n|-|", "2 cells but alignment row has 1")
        self.assert_invalid("|a|\n|-|-|", "1 cells but alignment row has 2")

    def test_duplicate_headers(self) -> None:
        self.assert_invalid("|a|a|\n|-|-|", "duplicate header")

    def test_content_after_table(self) -> None:
        self.assert_invalid("|a|\n|-|\n\nmore", "line 4")

    def test_message_omits_document_content(self) -> None:
        with self.assertRaises(ValueError) as ctx:
            parse_markdown_table("|hunter2|hunter2|\n|-|-|")
        self.assertNotIn("hunter2", str(ctx.exception))


if __name__ == "__main__":
    unittest.main()
