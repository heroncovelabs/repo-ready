import unittest

from repo_ready.table_column_align_formatter_a23p1 import format_table, is_numeric


class TestIsNumeric(unittest.TestCase):
    def test_accepts_plain_numbers(self) -> None:
        for value in ("0", "42", "-3", "+7", "1.5", "-2.25", ".5", "1.", "2e3", "1.5E-4", " 3 "):
            with self.subTest(value=value):
                self.assertTrue(is_numeric(value))

    def test_rejects_non_numbers(self) -> None:
        for value in ("", "   ", ".", "1,000", "abc", "--1", "1.2.3", "12a", "e5", "1 000"):
            with self.subTest(value=value):
                self.assertFalse(is_numeric(value))


class TestAsciiTable(unittest.TestCase):
    def test_default_alignment_right_aligns_numbers(self) -> None:
        table = format_table(["name", "qty"], [["apple", "3"], ["kiwi", "12"]])
        self.assertEqual(
            table,
            "+-------+-----+\n"
            "| name  | qty |\n"
            "+-------+-----+\n"
            "| apple |   3 |\n"
            "| kiwi  |  12 |\n"
            "+-------+-----+\n",
        )

    def test_numeric_cells_may_be_int_or_float(self) -> None:
        table = format_table(["v"], [[1.5], [-2], [10]])
        self.assertEqual(
            table,
            "+-----+\n"
            "|   v |\n"
            "+-----+\n"
            "| 1.5 |\n"
            "|  -2 |\n"
            "|  10 |\n"
            "+-----+\n",
        )

    def test_mixed_column_is_left_aligned(self) -> None:
        table = format_table(["c"], [["1"], ["abc"]])
        self.assertEqual(
            table,
            "+-----+\n| c   |\n+-----+\n| 1   |\n| abc |\n+-----+\n",
        )

    def test_empty_cells_do_not_block_numeric_alignment(self) -> None:
        table = format_table(["n"], [["1"], [""], ["22"]])
        self.assertIn("|  1 |", table)
        self.assertIn("|    |", table)
        self.assertIn("| 22 |", table)

    def test_all_empty_column_is_left_aligned(self) -> None:
        table = format_table(["x"], [[""], [""]])
        self.assertEqual(table, "+---+\n| x |\n+---+\n|   |\n|   |\n+---+\n")

    def test_explicit_alignments_override_detection(self) -> None:
        table = format_table(
            ["item", "n"], [["7", "2"]], alignments=["left", "left"]
        )
        self.assertEqual(
            table,
            "+------+---+\n"
            "| item | n |\n"
            "+------+---+\n"
            "| 7    | 2 |\n"
            "+------+---+\n",
        )

    def test_explicit_right_alignment_of_text(self) -> None:
        table = format_table(["t"], [["ab"], ["c"]], alignments=["right"])
        self.assertEqual(table, "+----+\n|  t |\n+----+\n| ab |\n|  c |\n+----+\n")

    def test_header_only_when_no_rows(self) -> None:
        table = format_table(["a", "bb"], [])
        self.assertEqual(table, "+---+----+\n| a | bb |\n+---+----+\n+---+----+\n")

    def test_deterministic(self) -> None:
        rows = [["x", "1"], ["yy", "22"]]
        self.assertEqual(format_table(["k", "v"], rows), format_table(["k", "v"], rows))

    def test_input_rows_not_mutated(self) -> None:
        rows = [["x", 1]]
        format_table(["k", "v"], rows)
        self.assertEqual(rows, [["x", 1]])

    def test_ends_with_single_newline_and_no_trailing_spaces(self) -> None:
        table = format_table(["a", "b"], [["x", "1"], ["longer", "22"]])
        self.assertTrue(table.endswith("\n"))
        self.assertFalse(table.endswith("\n\n"))
        for line in table.splitlines():
            self.assertEqual(line, line.rstrip())


class TestMarkdownTable(unittest.TestCase):
    def test_pipe_table_with_alignment_markers(self) -> None:
        table = format_table(
            ["name", "qty"], [["apple", "3"], ["kiwi", "12"]], style="markdown"
        )
        self.assertEqual(
            table,
            "| name  | qty |\n"
            "| :---- | --: |\n"
            "| apple |   3 |\n"
            "| kiwi  |  12 |\n",
        )

    def test_minimum_marker_width(self) -> None:
        table = format_table(["a"], [["x"]], style="markdown")
        self.assertEqual(table, "| a   |\n| :-- |\n| x   |\n")

    def test_escapes_pipes(self) -> None:
        table = format_table(["a|b"], [["x|y"]], style="markdown")
        self.assertEqual(table, "| a\\|b |\n| :--- |\n| x\\|y |\n")

    def test_header_only_markdown(self) -> None:
        table = format_table(["id"], [], style="markdown")
        self.assertEqual(table, "| id  |\n| :-- |\n")

    def test_explicit_alignment_markers(self) -> None:
        table = format_table(
            ["a", "b"], [["1", "2"]], alignments=["right", "left"], style="markdown"
        )
        self.assertEqual(table, "|   a | b   |\n| --: | :-- |\n|   1 | 2   |\n")


class TestFormatTableErrors(unittest.TestCase):
    def test_unknown_style(self) -> None:
        with self.assertRaises(ValueError):
            format_table(["a"], [], style="html")

    def test_headers_must_be_non_empty_sequence(self) -> None:
        for bad in ([], "ab", None, 3):
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                format_table(bad, [])  # type: ignore[arg-type]

    def test_blank_or_non_string_header(self) -> None:
        for bad in ("", "  ", 1, None):
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                format_table([bad], [])  # type: ignore[list-item]

    def test_rows_must_be_sequence_of_sequences(self) -> None:
        with self.assertRaises(ValueError):
            format_table(["a"], "xy")  # type: ignore[arg-type]
        with self.assertRaises(ValueError):
            format_table(["a"], ["x"])  # type: ignore[list-item]

    def test_row_length_must_match_headers(self) -> None:
        with self.assertRaises(ValueError):
            format_table(["a", "b"], [["1"]])
        with self.assertRaises(ValueError):
            format_table(["a"], [["1", "2"]])

    def test_cell_types(self) -> None:
        for bad in (None, True, ["x"], {"k": 1}):
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                format_table(["a"], [[bad]])  # type: ignore[list-item]

    def test_cell_line_breaks_rejected(self) -> None:
        with self.assertRaises(ValueError):
            format_table(["a"], [["x\ny"]])
        with self.assertRaises(ValueError):
            format_table(["a\r"], [])

    def test_alignment_count_must_match(self) -> None:
        with self.assertRaises(ValueError):
            format_table(["a", "b"], [], alignments=["left"])

    def test_unknown_alignment_value(self) -> None:
        with self.assertRaises(ValueError):
            format_table(["a"], [], alignments=["center"])

    def test_alignments_must_be_sequence(self) -> None:
        with self.assertRaises(ValueError):
            format_table(["a"], [], alignments="left")  # type: ignore[arg-type]


if __name__ == "__main__":
    unittest.main()
