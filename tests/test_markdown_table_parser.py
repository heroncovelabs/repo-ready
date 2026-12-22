import dataclasses
import unittest

from repo_ready.markdown_table_parser import (
    Alignment,
    MarkdownTable,
    parse_markdown_table,
    parse_markdown_tables,
)

BOM = "\N{ZERO WIDTH NO-BREAK SPACE}"


def doc(*lines: str) -> str:
    return "\n".join(lines) + "\n"


TABLE = doc("| a | b |", "|---|---|", "| 1 | 2 |")


class TestParsing(unittest.TestCase):
    def test_headers_alignments_and_rows(self) -> None:
        table = parse_markdown_table(
            doc(
                "| Name | Left | Mid | Right |",
                "| ---- | :--- | :-: | ----: |",
                "| x    | 1    | 2   | 3     |",
                "| y    | 4    | 5   | 6     |",
            )
        )
        self.assertEqual(table.headers, ("Name", "Left", "Mid", "Right"))
        self.assertEqual(
            table.alignments,
            (Alignment.NONE, Alignment.LEFT, Alignment.CENTER, Alignment.RIGHT),
        )
        self.assertEqual(table.keys, table.headers)
        self.assertEqual(
            table.rows,
            (
                {"Name": "x", "Left": "1", "Mid": "2", "Right": "3"},
                {"Name": "y", "Left": "4", "Mid": "5", "Right": "6"},
            ),
        )
        self.assertEqual(table.line, 1)
        self.assertEqual(table.alignments[1], "left")

    def test_outer_pipes_are_optional(self) -> None:
        table = parse_markdown_table(doc("a | b", ":- | -:", "1 | 2"))
        self.assertEqual(table.rows, ({"a": "1", "b": "2"},))

    def test_single_column(self) -> None:
        for text in (doc("| a |", "| - |", "| 1 |"), doc("a", ":-", "1")):
            self.assertEqual(parse_markdown_table(text).rows, ({"a": "1"},))

    def test_header_only_table(self) -> None:
        table = parse_markdown_table("| a |\n|---|")
        self.assertEqual((table.headers, table.rows), (("a",), ()))

    def test_short_and_long_rows(self) -> None:
        table = parse_markdown_table(
            doc("| a | b |", "|---|---|", "| 1 |", "| 2 | 3 | 4 |", "bare", "||")
        )
        self.assertEqual(
            table.rows,
            (
                {"a": "1", "b": ""},
                {"a": "2", "b": "3"},
                {"a": "bare", "b": ""},
                {"a": "", "b": ""},
            ),
        )

    def test_escaped_pipes_and_inline_markdown(self) -> None:
        table = parse_markdown_table(
            doc(r"| a\|b | c |", "|---|---|", r"| `x\|y` | **d** \* e\|")
        )
        self.assertEqual(table.headers, ("a|b", "c"))
        self.assertEqual(table.rows, ({"a|b": "`x|y`", "c": r"**d** \* e|"},))

    def test_duplicate_and_empty_headers_keep_every_column(self) -> None:
        table = parse_markdown_table(
            doc("| a | a | a_2 | | |", "|-|-|-|-|-|", "|1|2|3|4|5|")
        )
        self.assertEqual(table.headers, ("a", "a", "a_2", "", ""))
        self.assertEqual(table.keys, ("a", "a_3", "a_2", "", "_2"))
        self.assertEqual(list(table.rows[0].values()), ["1", "2", "3", "4", "5"])


class TestNotTables(unittest.TestCase):
    def test_rejected_inputs(self) -> None:
        cases = (
            "",
            "just | text",
            doc("| a | b |", "| 1 | 2 |"),
            doc("| a | b |", "|---|"),
            doc("| a |", "|---|---|"),
            doc("| a | b |", "|---|=--|"),
            doc("| a | b |", "|---| |"),
            doc("Title", "---"),
            doc("| a |", "---"),
            doc("a | b", "- | -"),
            doc("# a | b", "--|--"),
            doc("> a | b", "> --|--"),
            doc("- a | b", "--|--"),
        )
        for text in cases:
            with self.subTest(text=text):
                self.assertEqual(parse_markdown_tables(text), ())

    def test_code_and_html_blocks_are_ignored(self) -> None:
        cases = (
            "```\n" + TABLE + "```\n",
            "~~~~ md\n~~~\n" + TABLE + "~~~~\n",
            "```\n" + TABLE,
            "    | a |\n    |---|\n",
            "\t| a |\n\t|---|\n",
            "<!--\n\n" + TABLE + "-->\n",
            "<pre>\n\n" + TABLE + "</pre>\n",
            "<div>\n" + TABLE + "</div>\n",
        )
        for text in cases:
            with self.subTest(text=text):
                self.assertEqual(parse_markdown_tables(text), ())

    def test_parsing_resumes_after_skipped_blocks(self) -> None:
        for prefix in ("```\nx\n```\n", "<!-- note -->\n", "<div>\n</div>\n\n"):
            with self.subTest(prefix=prefix):
                self.assertEqual(len(parse_markdown_tables(prefix + TABLE)), 1)


class TestDocuments(unittest.TestCase):
    def test_multiple_tables_with_line_numbers(self) -> None:
        tables = parse_markdown_tables(
            "intro\n" + TABLE + "\ntext\n\n  x | y\n  :-|-:\n"
        )
        self.assertEqual([table.line for table in tables], [2, 8])
        self.assertEqual([table.headers for table in tables], [("a", "b"), ("x", "y")])
        self.assertEqual(parse_markdown_table("intro\n" + TABLE), tables[0])

    def test_table_ends_at_blank_line_or_new_block(self) -> None:
        for ending in (
            "",
            "# h | h",
            "> q",
            "- item",
            "1. item",
            "***",
            "```",
            "<!-- c -->",
            "    code",
        ):
            with self.subTest(ending=ending):
                table = parse_markdown_table(TABLE + ending + "\n| 3 | 4 |\n")
                self.assertEqual(table.rows, ({"a": "1", "b": "2"},))

    def test_line_endings_and_byte_order_mark(self) -> None:
        expected = parse_markdown_tables(TABLE)
        for text in (BOM + TABLE, TABLE.replace("\n", "\r\n"), TABLE.replace("\n", "\r")):
            self.assertEqual(parse_markdown_tables(text), expected)

    def test_unicode_line_separator_stays_in_cell(self) -> None:
        table = parse_markdown_table("| a |\n|---|\n| x\u2028y |\n")
        self.assertEqual(table.rows, ({"a": "x\u2028y"},))


class TestContract(unittest.TestCase):
    def test_table_is_frozen(self) -> None:
        table = parse_markdown_table(TABLE)
        self.assertIsInstance(table, MarkdownTable)
        with self.assertRaises(dataclasses.FrozenInstanceError):
            table.line = 2  # type: ignore[misc]

    def test_missing_table_raises_without_content(self) -> None:
        with self.assertRaises(ValueError) as ctx:
            parse_markdown_table("secret=hunter2")
        self.assertNotIn("hunter2", str(ctx.exception))

    def test_non_string_input_raises_type_error(self) -> None:
        for parse in (parse_markdown_table, parse_markdown_tables):
            with self.assertRaises(TypeError):
                parse(b"| a |")  # type: ignore[arg-type]


if __name__ == "__main__":
    unittest.main()
