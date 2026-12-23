import unittest

from repo_ready.markdown_table_parser_a23p1_d23m2_025 import (
    Alignment,
    MarkdownTable,
    parse_alignment,
    parse_markdown_table,
    split_row,
)

BASIC_TABLE = """\
| Name  | Qty | Price |
|:------|:---:|------:|
| apple |  3  |  1.50 |
| pear  |  10 |  0.75 |
"""


class TestSplitRow(unittest.TestCase):
    def test_leading_and_trailing_pipes_are_optional(self) -> None:
        for line in ("| a | b |", "a | b", "| a | b", "a | b |"):
            with self.subTest(line=line):
                self.assertEqual(split_row(line), ["a", "b"])

    def test_cells_are_trimmed_and_surrounding_whitespace_ignored(self) -> None:
        self.assertEqual(split_row("   |  a  |\tb\t|  "), ["a", "b"])

    def test_empty_cells_are_kept(self) -> None:
        self.assertEqual(split_row("| a |  | c |"), ["a", "", "c"])
        self.assertEqual(split_row("|||"), ["", ""])

    def test_escaped_pipe_is_literal(self) -> None:
        self.assertEqual(split_row(r"| a \| b | c |"), ["a | b", "c"])

    def test_escaped_trailing_pipe_is_not_a_delimiter(self) -> None:
        self.assertEqual(split_row(r"| a | b \|"), ["a", "b |"])

    def test_other_backslashes_are_preserved(self) -> None:
        self.assertEqual(split_row(r"| C:\temp | \n |"), [r"C:\temp", r"\n"])

    def test_single_cell_row(self) -> None:
        self.assertEqual(split_row("| only |"), ["only"])
        self.assertEqual(split_row("||"), [""])

    def test_line_without_pipe_raises(self) -> None:
        for line in ("no pipes here", r"escaped \| only", ""):
            with self.subTest(line=line):
                with self.assertRaisesRegex(ValueError, "no unescaped pipe"):
                    split_row(line)

    def test_lone_pipe_raises(self) -> None:
        with self.assertRaisesRegex(ValueError, "no cells"):
            split_row("  |  ")


class TestParseAlignment(unittest.TestCase):
    def test_alignments(self) -> None:
        expected = {
            "---": Alignment.NONE,
            "-": Alignment.NONE,
            ":--": Alignment.LEFT,
            "--:": Alignment.RIGHT,
            ":-:": Alignment.CENTER,
            "  :----:  ": Alignment.CENTER,
        }
        for cell, alignment in expected.items():
            with self.subTest(cell=cell):
                self.assertIs(parse_alignment(cell), alignment)

    def test_alignment_values_are_strings(self) -> None:
        self.assertEqual(Alignment.CENTER, "center")
        self.assertEqual([a.value for a in Alignment], ["none", "left", "center", "right"])

    def test_invalid_cells_raise(self) -> None:
        for cell in ("", ":", "::", "- -", "-:-", "abc", "==", ":--::", "--x"):
            with self.subTest(cell=cell):
                with self.assertRaisesRegex(ValueError, "invalid delimiter cell"):
                    parse_alignment(cell)


class TestParseMarkdownTable(unittest.TestCase):
    def test_basic_table(self) -> None:
        table = parse_markdown_table(BASIC_TABLE)
        self.assertIsInstance(table, MarkdownTable)
        self.assertEqual(table.headers, ("Name", "Qty", "Price"))
        self.assertEqual(
            table.alignments, (Alignment.LEFT, Alignment.CENTER, Alignment.RIGHT)
        )
        self.assertEqual(
            table.rows,
            (
                {"Name": "apple", "Qty": "3", "Price": "1.50"},
                {"Name": "pear", "Qty": "10", "Price": "0.75"},
            ),
        )

    def test_row_dict_preserves_header_order(self) -> None:
        table = parse_markdown_table(BASIC_TABLE)
        self.assertEqual(list(table.rows[0]), ["Name", "Qty", "Price"])

    def test_output_is_deterministic(self) -> None:
        self.assertEqual(parse_markdown_table(BASIC_TABLE), parse_markdown_table(BASIC_TABLE))

    def test_result_is_frozen(self) -> None:
        table = parse_markdown_table(BASIC_TABLE)
        with self.assertRaises(AttributeError):
            table.headers = ()  # type: ignore[misc]

    def test_header_and_delimiter_only(self) -> None:
        table = parse_markdown_table("a | b\n--- | ---")
        self.assertEqual(table.headers, ("a", "b"))
        self.assertEqual(table.alignments, (Alignment.NONE, Alignment.NONE))
        self.assertEqual(table.rows, ())

    def test_without_edge_pipes(self) -> None:
        table = parse_markdown_table("x | y\n:- | -:\n1 | 2\n")
        self.assertEqual(table.alignments, (Alignment.LEFT, Alignment.RIGHT))
        self.assertEqual(table.rows, ({"x": "1", "y": "2"},))

    def test_single_column(self) -> None:
        table = parse_markdown_table("| item |\n| :--: |\n| one |\n| two |")
        self.assertEqual(table.headers, ("item",))
        self.assertEqual(table.alignments, (Alignment.CENTER,))
        self.assertEqual(table.rows, ({"item": "one"}, {"item": "two"}))

    def test_escaped_pipe_in_cell(self) -> None:
        table = parse_markdown_table("| expr | note |\n|---|---|\n| `a \\| b` | or |")
        self.assertEqual(table.rows, ({"expr": "`a | b`", "note": "or"},))

    def test_crlf_and_surrounding_blank_lines(self) -> None:
        text = "\r\n  \r\n| a | b |\r\n|---|---|\r\n| 1 | 2 |\r\n\r\n"
        table = parse_markdown_table(text)
        self.assertEqual(table.rows, ({"a": "1", "b": "2"},))

    def test_short_rows_are_padded(self) -> None:
        table = parse_markdown_table("| a | b | c |\n|---|---|---|\n| 1 |")
        self.assertEqual(table.rows, ({"a": "1", "b": "", "c": ""},))

    def test_long_rows_are_truncated(self) -> None:
        table = parse_markdown_table("| a | b |\n|---|---|\n| 1 | 2 | 3 | 4 |")
        self.assertEqual(table.rows, ({"a": "1", "b": "2"},))

    def test_empty_cells_in_body(self) -> None:
        table = parse_markdown_table("| a | b |\n|---|---|\n|  |  |")
        self.assertEqual(table.rows, ({"a": "", "b": ""},))

    def test_strict_accepts_exact_rows(self) -> None:
        table = parse_markdown_table(BASIC_TABLE, strict=True)
        self.assertEqual(len(table.rows), 2)

    def test_strict_rejects_cell_count_mismatch(self) -> None:
        for row in ("| 1 |", "| 1 | 2 | 3 |"):
            with self.subTest(row=row):
                with self.assertRaisesRegex(ValueError, r"line 3 has \d cells, expected 2"):
                    parse_markdown_table(f"| a | b |\n|---|---|\n{row}", strict=True)

    def test_non_string_input_raises_type_error(self) -> None:
        for value in (None, b"| a |\n|---|", ["| a |", "|---|"], 42):
            with self.subTest(value=value):
                with self.assertRaisesRegex(TypeError, "text must be a str"):
                    parse_markdown_table(value)  # type: ignore[arg-type]

    def test_missing_rows_raise(self) -> None:
        for text in ("", "   \n\n", "| a | b |", "| a | b |\n\n"):
            with self.subTest(text=text):
                with self.assertRaisesRegex(ValueError, "header row and a delimiter row"):
                    parse_markdown_table(text)

    def test_invalid_delimiter_row_raises(self) -> None:
        for delimiter in ("| a | b |", "|---|=-=|", "| : | --- |", "|---| |"):
            with self.subTest(delimiter=delimiter):
                with self.assertRaisesRegex(ValueError, "invalid delimiter cell"):
                    parse_markdown_table(f"| a | b |\n{delimiter}")

    def test_delimiter_without_pipe_raises(self) -> None:
        with self.assertRaisesRegex(ValueError, "no unescaped pipe"):
            parse_markdown_table("| a |\n---")

    def test_header_delimiter_count_mismatch_raises(self) -> None:
        with self.assertRaisesRegex(ValueError, "header row has 2 cells but delimiter row has 3"):
            parse_markdown_table("| a | b |\n|---|---|---|")

    def test_duplicate_headers_raise(self) -> None:
        with self.assertRaisesRegex(ValueError, r"duplicate header names: \['a', 'b'\]"):
            parse_markdown_table("| b | a | b | a | c |\n|-|-|-|-|-|")

    def test_blank_line_inside_table_raises(self) -> None:
        with self.assertRaisesRegex(ValueError, "blank line inside table at line 3"):
            parse_markdown_table("| a |\n|---|\n\n| 1 |")

    def test_body_row_without_pipe_raises(self) -> None:
        with self.assertRaisesRegex(ValueError, "no unescaped pipe"):
            parse_markdown_table("| a |\n|---|\nplain text")


if __name__ == "__main__":
    unittest.main()
