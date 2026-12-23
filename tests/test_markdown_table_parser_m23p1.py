import dataclasses
import unittest

from repo_ready.markdown_table_parser_m23p1 import (
    MarkdownTable,
    MarkdownTableError,
    parse_alignment,
    parse_markdown_table,
    split_row,
)

BASIC = """\
| Name | Qty | Note |
| :--- | --: | :--: |
| pear |   3 | ripe |
| fig  |  12 | dry  |
"""


class SplitRowTest(unittest.TestCase):
    def test_leading_and_trailing_pipes(self) -> None:
        self.assertEqual(split_row("| a | b |"), ["a", "b"])

    def test_pipes_optional(self) -> None:
        self.assertEqual(split_row("a | b"), ["a", "b"])
        self.assertEqual(split_row("| a | b"), ["a", "b"])
        self.assertEqual(split_row("a | b |"), ["a", "b"])

    def test_surrounding_whitespace_stripped(self) -> None:
        self.assertEqual(split_row("   |  a  |\tb\t|  "), ["a", "b"])

    def test_empty_cells_kept(self) -> None:
        self.assertEqual(split_row("| a |  | c |"), ["a", "", "c"])
        self.assertEqual(split_row("||"), [""])

    def test_escaped_pipe_is_literal(self) -> None:
        self.assertEqual(split_row(r"| a \| b | c |"), ["a | b", "c"])
        self.assertEqual(split_row(r"| a \|"), [r"a |"])

    def test_other_backslashes_untouched(self) -> None:
        self.assertEqual(split_row(r"| C:\dir | \* |"), [r"C:\dir", r"\*"])
        self.assertEqual(split_row("| end\\"), ["end\\"])

    def test_no_cells(self) -> None:
        self.assertEqual(split_row("|"), [])

    def test_line_without_pipe_is_single_cell(self) -> None:
        self.assertEqual(split_row("  text  "), ["text"])

    def test_rejects_non_string(self) -> None:
        with self.assertRaises(TypeError):
            split_row(None)  # type: ignore[arg-type]


class ParseAlignmentTest(unittest.TestCase):
    def test_all_alignments(self) -> None:
        self.assertEqual(parse_alignment("---"), "none")
        self.assertEqual(parse_alignment(":--"), "left")
        self.assertEqual(parse_alignment("--:"), "right")
        self.assertEqual(parse_alignment(":-:"), "center")

    def test_single_dash_and_whitespace(self) -> None:
        self.assertEqual(parse_alignment("-"), "none")
        self.assertEqual(parse_alignment("  :-  "), "left")

    def test_invalid_cells(self) -> None:
        for cell in ["", ":", "::", "-:-", "- -", "abc", "==", ": --"]:
            with self.subTest(cell=cell), self.assertRaises(MarkdownTableError):
                parse_alignment(cell)

    def test_rejects_non_string(self) -> None:
        with self.assertRaises(TypeError):
            parse_alignment(3)  # type: ignore[arg-type]


class ParseMarkdownTableTest(unittest.TestCase):
    def assertTableError(self, text: str, fragment: str, line: int | None) -> None:
        with self.assertRaises(MarkdownTableError) as ctx:
            parse_markdown_table(text)
        self.assertIn(fragment, str(ctx.exception))
        self.assertEqual(ctx.exception.line, line)

    def test_basic_table(self) -> None:
        table = parse_markdown_table(BASIC)
        self.assertEqual(
            table,
            MarkdownTable(
                headers=("Name", "Qty", "Note"),
                alignments=("left", "right", "center"),
                rows=(
                    {"Name": "pear", "Qty": "3", "Note": "ripe"},
                    {"Name": "fig", "Qty": "12", "Note": "dry"},
                ),
            ),
        )

    def test_row_dict_preserves_header_order(self) -> None:
        table = parse_markdown_table("z | a\n--|--\n1 | 2")
        self.assertEqual(list(table.rows[0]), ["z", "a"])
        self.assertEqual(table.alignments, ("none", "none"))

    def test_header_only_table(self) -> None:
        table = parse_markdown_table("| a | b |\n|---|:-:|")
        self.assertEqual(table.headers, ("a", "b"))
        self.assertEqual(table.alignments, ("none", "center"))
        self.assertEqual(table.rows, ())

    def test_single_column_table(self) -> None:
        table = parse_markdown_table("| only |\n| ---: |\n| x |\ny")
        self.assertEqual(table.headers, ("only",))
        self.assertEqual(table.alignments, ("right",))
        self.assertEqual(table.rows, ({"only": "x"}, {"only": "y"}))

    def test_short_rows_padded_and_long_rows_truncated(self) -> None:
        text = "| a | b | c |\n|---|---|---|\n| 1 |\n| 1 | 2 | 3 | 4 |\n|"
        table = parse_markdown_table(text)
        self.assertEqual(
            table.rows,
            (
                {"a": "1", "b": "", "c": ""},
                {"a": "1", "b": "2", "c": "3"},
                {"a": "", "b": "", "c": ""},
            ),
        )

    def test_escaped_pipes_in_cells_and_headers(self) -> None:
        text = "| a \\| b | c |\n|---|---|\n| `x \\| y` | z |"
        table = parse_markdown_table(text)
        self.assertEqual(table.headers, ("a | b", "c"))
        self.assertEqual(table.rows, ({"a | b": "`x | y`", "c": "z"},))

    def test_empty_header_name_allowed(self) -> None:
        table = parse_markdown_table("|  | b |\n|---|---|\n| 1 | 2 |")
        self.assertEqual(table.headers, ("", "b"))
        self.assertEqual(table.rows, ({"": "1", "b": "2"},))

    def test_surrounding_blank_lines_and_crlf(self) -> None:
        text = "\r\n  \r\n| a |\r\n|---|\r\n| 1 |\r\n\r\n"
        table = parse_markdown_table(text)
        self.assertEqual(table.rows, ({"a": "1"},))

    def test_indented_table(self) -> None:
        table = parse_markdown_table("  | a | b |\n  |:--|--:|\n  | 1 | 2 |")
        self.assertEqual(table.alignments, ("left", "right"))
        self.assertEqual(table.rows, ({"a": "1", "b": "2"},))

    def test_strict_accepts_exact_rows(self) -> None:
        table = parse_markdown_table(BASIC, strict=True)
        self.assertEqual(len(table.rows), 2)

    def test_strict_rejects_ragged_rows(self) -> None:
        for row in ["| 1 | 2 |", "| 1 | 2 | 3 | 4 |"]:
            text = f"| a | b | c |\n|---|---|---|\n{row}"
            with self.subTest(row=row):
                with self.assertRaises(MarkdownTableError) as ctx:
                    parse_markdown_table(text, strict=True)
                self.assertEqual(ctx.exception.line, 3)
                self.assertIn("header has 3", str(ctx.exception))

    def test_deterministic(self) -> None:
        self.assertEqual(parse_markdown_table(BASIC), parse_markdown_table(BASIC))

    def test_result_is_frozen(self) -> None:
        table = parse_markdown_table(BASIC)
        with self.assertRaises(dataclasses.FrozenInstanceError):
            table.headers = ()  # type: ignore[misc]

    def test_rejects_non_string(self) -> None:
        for value in [None, b"| a |\n|---|", ["| a |", "|---|"]]:
            with self.subTest(value=value), self.assertRaises(TypeError):
                parse_markdown_table(value)  # type: ignore[arg-type]

    def test_empty_input(self) -> None:
        self.assertTableError("", "no table", None)
        self.assertTableError(" \n\t\n", "no table", None)

    def test_missing_delimiter_row(self) -> None:
        self.assertTableError("\n| a | b |\n", "needs a delimiter row", 2)

    def test_header_without_pipe(self) -> None:
        self.assertTableError("a\n---\n", "header row must contain a pipe", 1)
        self.assertTableError("a \\| b\n---|---\n", "header row must contain", 1)

    def test_delimiter_without_pipe(self) -> None:
        self.assertTableError("| a |\n---\n", "delimiter row must contain", 2)

    def test_header_with_no_cells(self) -> None:
        self.assertTableError("|\n|\n", "header row has no cells", 1)

    def test_duplicate_headers(self) -> None:
        self.assertTableError("| a | a |\n|---|---|\n", "duplicate header 'a'", 1)

    def test_delimiter_cell_count_mismatch(self) -> None:
        self.assertTableError(
            "| a | b |\n|---|\n", "delimiter row has 1 cells, header has 2", 2
        )

    def test_invalid_delimiter_cell(self) -> None:
        self.assertTableError("| a | b |\n|---| x |\n", "invalid delimiter cell", 2)
        self.assertTableError("| a | b |\n|---|   |\n", "invalid delimiter cell", 2)

    def test_blank_line_inside_table(self) -> None:
        self.assertTableError(
            "| a |\n|---|\n| 1 |\n\n| 2 |\n", "blank line inside table", 4
        )

    def test_error_message_includes_line(self) -> None:
        with self.assertRaises(MarkdownTableError) as ctx:
            parse_markdown_table("| a |\n|-x-|")
        self.assertTrue(str(ctx.exception).startswith("line 2: "))
        self.assertIsInstance(ctx.exception, ValueError)


if __name__ == "__main__":
    unittest.main()
