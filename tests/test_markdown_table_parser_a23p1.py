import dataclasses
import textwrap
import unittest

from repo_ready.markdown_table_parser_a23p1 import (
    Alignment,
    MarkdownTable,
    MarkdownTableError,
    parse_alignment,
    parse_table,
    split_row,
)

TABLE = textwrap.dedent(
    """\
    | Name  | Qty | Note   | Code |
    | :---- | --: | :----: | ---- |
    | apple |   3 | fresh  | A1   |
    | pear  |  10 | ripe   | P2   |
    """
)


class TestSplitRow(unittest.TestCase):
    def test_leading_and_trailing_pipes(self) -> None:
        self.assertEqual(split_row("| a | b |"), ["a", "b"])

    def test_pipes_are_optional_at_edges(self) -> None:
        self.assertEqual(split_row("a | b"), ["a", "b"])
        self.assertEqual(split_row("| a | b"), ["a", "b"])
        self.assertEqual(split_row("a | b |"), ["a", "b"])

    def test_surrounding_whitespace_is_stripped(self) -> None:
        self.assertEqual(split_row("   |  a  |\tb\t|  "), ["a", "b"])

    def test_empty_cells_are_kept(self) -> None:
        self.assertEqual(split_row("| a |  | c |"), ["a", "", "c"])

    def test_escaped_pipe_is_literal(self) -> None:
        self.assertEqual(split_row(r"| a \| b | c |"), ["a | b", "c"])

    def test_trailing_escaped_pipe_is_not_a_separator(self) -> None:
        self.assertEqual(split_row(r"| a | b \|"), ["a", "b |"])

    def test_other_backslashes_are_preserved(self) -> None:
        self.assertEqual(split_row(r"| C:\path | x\y |"), [r"C:\path", r"x\y"])

    def test_single_column(self) -> None:
        self.assertEqual(split_row("| only |"), ["only"])

    def test_line_without_pipe_raises(self) -> None:
        with self.assertRaisesRegex(MarkdownTableError, "no '\\|' separator"):
            split_row("just text")

    def test_only_escaped_pipe_raises(self) -> None:
        with self.assertRaises(MarkdownTableError):
            split_row(r"a \| b")


class TestParseAlignment(unittest.TestCase):
    def test_alignments(self) -> None:
        cases = {
            "---": Alignment.NONE,
            ":--": Alignment.LEFT,
            "--:": Alignment.RIGHT,
            ":-:": Alignment.CENTER,
            "-": Alignment.NONE,
            " :------: ": Alignment.CENTER,
        }
        for cell, expected in cases.items():
            with self.subTest(cell=cell):
                self.assertIs(parse_alignment(cell), expected)

    def test_invalid_cells_raise(self) -> None:
        for cell in ["", ":", "::", "abc", "-:-", "- -", "--::", "=="]:
            with self.subTest(cell=cell):
                with self.assertRaises(MarkdownTableError):
                    parse_alignment(cell)

    def test_alignment_values_are_strings(self) -> None:
        self.assertEqual(Alignment.LEFT.value, "left")
        self.assertEqual(Alignment.CENTER, "center")


class TestParseTable(unittest.TestCase):
    def test_happy_path(self) -> None:
        table = parse_table(TABLE)
        self.assertIsInstance(table, MarkdownTable)
        self.assertEqual(table.headers, ("Name", "Qty", "Note", "Code"))
        self.assertEqual(
            table.alignments,
            (Alignment.LEFT, Alignment.RIGHT, Alignment.CENTER, Alignment.NONE),
        )
        self.assertEqual(
            table.rows,
            (
                {"Name": "apple", "Qty": "3", "Note": "fresh", "Code": "A1"},
                {"Name": "pear", "Qty": "10", "Note": "ripe", "Code": "P2"},
            ),
        )

    def test_row_keys_follow_header_order(self) -> None:
        table = parse_table(TABLE)
        for row in table.rows:
            self.assertEqual(tuple(row), table.headers)

    def test_deterministic_output(self) -> None:
        self.assertEqual(parse_table(TABLE), parse_table(TABLE))

    def test_result_is_frozen(self) -> None:
        table = parse_table(TABLE)
        with self.assertRaises(dataclasses.FrozenInstanceError):
            table.headers = ()  # type: ignore[misc]

    def test_header_and_delimiter_only(self) -> None:
        table = parse_table("| a | b |\n| --- | --- |")
        self.assertEqual(table.headers, ("a", "b"))
        self.assertEqual(table.rows, ())

    def test_without_edge_pipes(self) -> None:
        table = parse_table("a | b\n:-- | --:\n1 | 2\n")
        self.assertEqual(table.alignments, (Alignment.LEFT, Alignment.RIGHT))
        self.assertEqual(table.rows, ({"a": "1", "b": "2"},))

    def test_single_column_table(self) -> None:
        table = parse_table("| x |\n| :-: |\n| 1 |\n| 2 |")
        self.assertEqual(table.headers, ("x",))
        self.assertEqual(table.alignments, (Alignment.CENTER,))
        self.assertEqual(table.rows, ({"x": "1"}, {"x": "2"}))

    def test_surrounding_blank_lines_are_ignored(self) -> None:
        table = parse_table("\n\n  \n| a |\n| - |\n| 1 |\n\n   \n")
        self.assertEqual(table.rows, ({"a": "1"},))

    def test_crlf_line_endings(self) -> None:
        table = parse_table("| a | b |\r\n| - | - |\r\n| 1 | 2 |\r\n")
        self.assertEqual(table.rows, ({"a": "1", "b": "2"},))

    def test_escaped_pipe_in_cell(self) -> None:
        table = parse_table("| expr |\n| --- |\n| `a \\| b` |")
        self.assertEqual(table.rows, ({"expr": "`a | b`"},))

    def test_short_rows_are_padded(self) -> None:
        table = parse_table("| a | b | c |\n|---|---|---|\n| 1 |")
        self.assertEqual(table.rows, ({"a": "1", "b": "", "c": ""},))

    def test_long_rows_are_truncated(self) -> None:
        table = parse_table("| a | b |\n|---|---|\n| 1 | 2 | 3 | 4 |")
        self.assertEqual(table.rows, ({"a": "1", "b": "2"},))

    def test_empty_cells_in_rows(self) -> None:
        table = parse_table("| a | b |\n|---|---|\n|   | 2 |")
        self.assertEqual(table.rows, ({"a": "", "b": "2"},))

    def test_strict_accepts_matching_rows(self) -> None:
        self.assertEqual(parse_table(TABLE, strict=True), parse_table(TABLE))

    def test_strict_rejects_short_row(self) -> None:
        with self.assertRaisesRegex(
            MarkdownTableError, r"line 3: row has 1 cells, expected 2"
        ):
            parse_table("| a | b |\n|---|---|\n| 1 |", strict=True)

    def test_strict_rejects_long_row(self) -> None:
        with self.assertRaisesRegex(
            MarkdownTableError, r"line 4: row has 3 cells, expected 2"
        ):
            parse_table("| a | b |\n|---|---|\n| 1 | 2 |\n| 1 | 2 | 3 |", strict=True)

    def test_non_string_input_raises_type_error(self) -> None:
        for value in [None, b"| a |\n| - |", 42, ["| a |", "| - |"]]:
            with self.subTest(value=value):
                with self.assertRaises(TypeError):
                    parse_table(value)  # type: ignore[arg-type]

    def test_empty_input_raises(self) -> None:
        for text in ["", "\n\n", "   \n  "]:
            with self.subTest(text=text):
                with self.assertRaisesRegex(MarkdownTableError, "header row"):
                    parse_table(text)

    def test_header_only_raises(self) -> None:
        with self.assertRaisesRegex(MarkdownTableError, "delimiter row"):
            parse_table("| a | b |")

    def test_invalid_delimiter_row_raises(self) -> None:
        with self.assertRaisesRegex(MarkdownTableError, "invalid delimiter cell"):
            parse_table("| a | b |\n| 1 | 2 |")

    def test_delimiter_column_mismatch_raises(self) -> None:
        with self.assertRaisesRegex(
            MarkdownTableError, "delimiter row has 1 cells, header has 2"
        ):
            parse_table("| a | b |\n| --- |")

    def test_duplicate_header_raises(self) -> None:
        with self.assertRaisesRegex(MarkdownTableError, "duplicate header: 'a'"):
            parse_table("| a | a |\n|---|---|")

    def test_blank_line_inside_table_raises(self) -> None:
        with self.assertRaisesRegex(MarkdownTableError, "line 4: blank line"):
            parse_table("| a |\n| - |\n| 1 |\n\n| 2 |")

    def test_row_without_pipe_raises(self) -> None:
        with self.assertRaisesRegex(MarkdownTableError, "no '\\|' separator"):
            parse_table("| a |\n| - |\nplain text")

    def test_errors_are_value_errors(self) -> None:
        self.assertTrue(issubclass(MarkdownTableError, ValueError))


if __name__ == "__main__":
    unittest.main()
