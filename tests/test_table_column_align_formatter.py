import unittest

from repo_ready.table_column_align_formatter import (
    TableFormatError,
    format_table,
    is_numeric,
)


class TestIsNumeric(unittest.TestCase):
    def test_accepts_plain_numbers(self) -> None:
        for text in ("0", "42", "-7", "+3", "1.5", "-0.25", ".5", "2.", "1e3", "-1.5E-2", "12%"):
            with self.subTest(text=text):
                self.assertTrue(is_numeric(text))

    def test_rejects_non_numbers(self) -> None:
        for text in ("", " ", "1 ", " 1", "1,000", "abc", "1.2.3", "--1", "e5", "%", "NaN", "1_000"):
            with self.subTest(text=text):
                self.assertFalse(is_numeric(text))


class TestAsciiTable(unittest.TestCase):
    def test_basic_table_with_auto_alignment(self) -> None:
        output = format_table(
            ["name", "count", "ratio"],
            [["alpha", 3, "1.5"], ["be", -120, "0.25"]],
        )
        self.assertEqual(
            output,
            "\n".join(
                [
                    "+-------+-------+-------+",
                    "| name  | count | ratio |",
                    "+-------+-------+-------+",
                    "| alpha |     3 |   1.5 |",
                    "| be    |  -120 |  0.25 |",
                    "+-------+-------+-------+",
                ]
            ),
        )

    def test_text_column_is_left_aligned(self) -> None:
        output = format_table(["n"], [["7"], ["x"], ["100"]])
        self.assertEqual(
            output.splitlines(),
            [
                "+-----+",
                "| n   |",
                "+-----+",
                "| 7   |",
                "| x   |",
                "| 100 |",
                "+-----+",
            ],
        )

    def test_explicit_alignment_overrides_auto(self) -> None:
        output = format_table(
            ["a", "b"],
            [["1", "2"]],
            align=["left", "right"],
        )
        self.assertEqual(output.splitlines()[1], "| a | b |")
        self.assertEqual(output.splitlines()[3], "| 1 | 2 |")
        numeric = format_table(["a", "b"], [["1", "2"]])
        self.assertEqual(numeric.splitlines()[3], "| 1 | 2 |")
        forced = format_table(["a", "b"], [["1", "22"]], align=["left", "left"])
        self.assertEqual(forced.splitlines()[3], "| 1 | 22 |")
        forced = format_table(["a"], [["x"], ["yy"]], align=["right"])
        self.assertEqual(forced.splitlines()[3], "|  x |")

    def test_explicit_left_and_right_pad_correctly(self) -> None:
        output = format_table(["x", "yy"], [["ab", "c"]], align=["right", "left"])
        self.assertEqual(
            output.splitlines(),
            [
                "+----+----+",
                "|  x | yy |",
                "+----+----+",
                "| ab | c  |",
                "+----+----+",
            ],
        )

    def test_headers_follow_column_alignment(self) -> None:
        output = format_table(["amount"], [["5"], ["1000"]])
        self.assertEqual(output.splitlines()[1], "| amount |")
        self.assertEqual(output.splitlines()[3], "|      5 |")
        output = format_table(["amount"], [["5"]], align=["left"])
        self.assertEqual(output.splitlines()[3], "| 5      |")

    def test_auto_treats_empty_cells_as_neutral(self) -> None:
        output = format_table(["v"], [["10"], [""], ["2"]])
        self.assertEqual(output.splitlines()[3], "| 10 |")
        self.assertEqual(output.splitlines()[4], "|    |")
        self.assertEqual(output.splitlines()[5], "|  2 |")

    def test_all_empty_column_is_left_aligned(self) -> None:
        output = format_table(["h"], [[""], [""]])
        self.assertEqual(output.splitlines()[3], "|   |")

    def test_mixed_column_is_left_aligned(self) -> None:
        output = format_table(["v"], [["1"], ["one"]])
        self.assertEqual(output.splitlines()[3], "| 1   |")

    def test_no_rows_renders_header_only(self) -> None:
        self.assertEqual(
            format_table(["only"]),
            "\n".join(["+------+", "| only |", "+------+"]),
        )

    def test_accepts_generator_rows(self) -> None:
        rows = ([i, i * i] for i in range(3))
        output = format_table(["i", "sq"], rows)
        self.assertEqual(len(output.splitlines()), 7)

    def test_numeric_formatting_of_int_and_float(self) -> None:
        output = format_table(["x"], [[1], [2.5], [-3]])
        self.assertEqual(output.splitlines()[3], "|   1 |")
        self.assertEqual(output.splitlines()[4], "| 2.5 |")
        self.assertEqual(output.splitlines()[5], "|  -3 |")

    def test_output_has_no_trailing_newline_and_is_deterministic(self) -> None:
        args = (["a", "b"], [["x", 1], ["yy", 22]])
        first = format_table(*args)
        self.assertFalse(first.endswith("\n"))
        self.assertEqual(first, format_table(*args))

    def test_unicode_cells_use_code_point_width(self) -> None:
        output = format_table(["k"], [["é"], ["ab"]])
        self.assertEqual(output.splitlines()[3], "| é  |")

    def test_rows_are_padded_to_equal_width(self) -> None:
        output = format_table(["a", "b"], [["long text", "x"], ["s", "yy"]])
        lengths = {len(line) for line in output.splitlines()}
        self.assertEqual(len(lengths), 1)


class TestMarkdownTable(unittest.TestCase):
    def test_basic_markdown_with_alignment_colons(self) -> None:
        output = format_table(
            ["item", "qty"],
            [["apple", "3"], ["kiwi", "120"]],
            style="markdown",
        )
        self.assertEqual(
            output.splitlines(),
            [
                "| item  | qty |",
                "| :---- | --: |",
                "| apple |   3 |",
                "| kiwi  | 120 |",
            ],
        )

    def test_explicit_alignment_in_separator(self) -> None:
        output = format_table(
            ["a", "b"],
            [["x", "y"]],
            align=["right", "left"],
            style="markdown",
        )
        self.assertEqual(
            output.splitlines(),
            [
                "|   a | b   |",
                "| --: | :-- |",
                "|   x | y   |",
            ],
        )

    def test_pipes_in_cells_are_escaped(self) -> None:
        output = format_table(["code"], [["a|b"]], style="markdown")
        self.assertEqual(output.splitlines()[2], "| a\\|b |")

    def test_header_only_markdown(self) -> None:
        self.assertEqual(
            format_table(["h"], style="markdown"),
            "| h   |\n| :-- |",
        )

    def test_markdown_rows_have_same_width(self) -> None:
        output = format_table(["n"], [["1"], ["10000"]], style="markdown")
        lengths = {len(line) for line in output.splitlines()}
        self.assertEqual(len(lengths), 1)


class TestInvalidInput(unittest.TestCase):
    def test_unknown_style_raises(self) -> None:
        with self.assertRaises(TableFormatError):
            format_table(["a"], style="html")

    def test_empty_headers_raise(self) -> None:
        with self.assertRaises(TableFormatError):
            format_table([])

    def test_string_headers_or_rows_raise(self) -> None:
        with self.assertRaises(TableFormatError):
            format_table("abc")  # type: ignore[arg-type]
        with self.assertRaises(TableFormatError):
            format_table(["a"], ["xy"])  # type: ignore[list-item]

    def test_ragged_rows_raise(self) -> None:
        with self.assertRaises(TableFormatError):
            format_table(["a", "b"], [["1"]])
        with self.assertRaises(TableFormatError):
            format_table(["a"], [["1", "2"]])

    def test_bad_alignment_values_raise(self) -> None:
        with self.assertRaises(TableFormatError):
            format_table(["a"], [["1"]], align=["center"])
        with self.assertRaises(TableFormatError):
            format_table(["a", "b"], [["1", "2"]], align=["left"])
        with self.assertRaises(TableFormatError):
            format_table(["a"], [["1"]], align="left")  # type: ignore[arg-type]

    def test_unsupported_cell_types_raise(self) -> None:
        for bad in (None, True, False, b"x", ["nested"], {"k": 1}):
            with self.subTest(bad=repr(bad)), self.assertRaises(TableFormatError):
                format_table(["a"], [[bad]])

    def test_bad_header_cell_raises(self) -> None:
        with self.assertRaises(TableFormatError):
            format_table([None])  # type: ignore[list-item]

    def test_line_breaks_in_cells_raise(self) -> None:
        for bad in ("a\nb", "a\rb"):
            with self.subTest(bad=bad), self.assertRaises(TableFormatError):
                format_table(["a"], [[bad]])
            with self.subTest(bad=bad, header=True), self.assertRaises(TableFormatError):
                format_table([bad])

    def test_non_sequence_row_raises(self) -> None:
        with self.assertRaises(TableFormatError):
            format_table(["a"], [5])  # type: ignore[list-item]


if __name__ == "__main__":
    unittest.main()
