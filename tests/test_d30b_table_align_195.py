import unittest

from repo_ready.d30b_table_align_195 import (
    ALIGNMENTS,
    MIN_MAX_WIDTH,
    escape_cell,
    format_table,
    truncate_cell,
)


class TestEscapeCell(unittest.TestCase):
    def test_escapes_pipes_and_line_breaks(self) -> None:
        self.assertEqual(escape_cell("a|b"), "a\\|b")
        self.assertEqual(escape_cell("x\r\ny\nz\rw\tv"), "x y z w v")

    def test_plain_text_unchanged(self) -> None:
        self.assertEqual(escape_cell("hello world"), "hello world")
        self.assertEqual(escape_cell(""), "")

    def test_rejects_non_string(self) -> None:
        with self.assertRaises(ValueError):
            escape_cell(3)  # type: ignore[arg-type]


class TestTruncateCell(unittest.TestCase):
    def test_short_text_unchanged(self) -> None:
        self.assertEqual(truncate_cell("abc", 5), "abc")

    def test_exact_width_unchanged(self) -> None:
        self.assertEqual(truncate_cell("abcd", 4), "abcd")

    def test_long_text_truncated_with_ellipsis(self) -> None:
        self.assertEqual(truncate_cell("abcdefgh", 6), "abc...")
        self.assertEqual(truncate_cell("abcdefgh", MIN_MAX_WIDTH), "a...")

    def test_rejects_bad_width(self) -> None:
        for width in (3, 0, -1, True, 4.0, None):
            with self.subTest(width=width):
                with self.assertRaises(ValueError):
                    truncate_cell("abcdefgh", width)  # type: ignore[arg-type]


class TestFormatTableMarkdown(unittest.TestCase):
    def test_basic_markdown_table(self) -> None:
        out = format_table(["Name", "Score"], [["alpha", 94], ["b", 7]])
        self.assertEqual(
            out,
            "| Name  | Score |\n"
            "| ----- | ----- |\n"
            "| alpha | 94    |\n"
            "| b     | 7     |\n",
        )

    def test_alignment_markers(self) -> None:
        out = format_table(
            ["L", "R", "C"],
            [["x", "y", "z"]],
            align=["left", "right", "center"],
        )
        separator = out.splitlines()[1]
        self.assertEqual(separator, "| --- | --: | :-: |")

    def test_single_alignment_applies_to_all(self) -> None:
        out = format_table(["A", "B"], [["1", "2"]], align="right")
        self.assertEqual(out.splitlines()[1], "| --: | --: |")

    def test_pipe_escaped_in_cells(self) -> None:
        out = format_table(["a"], [["x|y"]])
        self.assertIn("| x\\|y |", out)

    def test_none_cell_is_empty(self) -> None:
        out = format_table(["a", "b"], [[None, "v"]])
        self.assertEqual(out.splitlines()[2], "|   | v |")

    def test_no_rows_renders_header_only(self) -> None:
        out = format_table(["only"], [])
        self.assertEqual(out, "| only |\n| ---- |\n")

    def test_truncation_applied(self) -> None:
        out = format_table(["t"], [["abcdefghij"]], max_width=6)
        self.assertEqual(out, "| t      |\n| ------ |\n| abc... |\n")

    def test_newlines_flattened(self) -> None:
        out = format_table(["t"], [["one\ntwo"]])
        self.assertEqual(len(out.splitlines()), 3)
        self.assertIn("one two", out)

    def test_deterministic(self) -> None:
        args = (["a", "b"], [["1", "2"], ["3", "4"]])
        self.assertEqual(format_table(*args), format_table(*args))

    def test_non_numeric_cell_in_numeric_column(self) -> None:
        out = format_table(["n"], [["12"], ["n/a"], ["3"]], align="right")
        self.assertEqual(out.splitlines()[1], "| --: |")
        self.assertEqual(out.splitlines()[2], "| 12  |")
        self.assertEqual(out.splitlines()[3], "| n/a |")
        self.assertEqual(out.splitlines()[4], "| 3   |")

    def test_truncation_boundary_keeps_exact_width(self) -> None:
        out = format_table(["t"], [["abcde"], ["abcdef"]], max_width=5)
        self.assertIn("| abcde |", out)
        self.assertIn("| ab... |", out)


class TestFormatTableAscii(unittest.TestCase):
    def test_basic_ascii_grid(self) -> None:
        out = format_table(["Name", "N"], [["ab", 1]], markdown=False)
        self.assertEqual(
            out,
            "+------+---+\n"
            "| Name | N |\n"
            "+------+---+\n"
            "| ab   | 1 |\n"
            "+------+---+\n",
        )

    def test_right_and_center_alignment(self) -> None:
        out = format_table(
            ["R", "C"],
            [["7", "ab"]],
            align=["right", "center"],
            markdown=False,
        )
        self.assertEqual(out.splitlines()[3], "| 7 | ab |")

    def test_pipes_not_escaped_in_ascii(self) -> None:
        out = format_table(["a"], [["x|y"]], markdown=False)
        self.assertIn("| x|y |", out.replace("\\|", "|"))
        self.assertNotIn("\\|", out)

    def test_empty_cell_is_spaces(self) -> None:
        out = format_table(["a"], [[""]], markdown=False)
        self.assertEqual(out.splitlines()[3], "|   |")


class TestFormatTableValidation(unittest.TestCase):
    def test_rejects_empty_headers(self) -> None:
        with self.assertRaises(ValueError):
            format_table([], [])

    def test_rejects_blank_or_non_string_header(self) -> None:
        for headers in (["  "], [3], "abc"):
            with self.subTest(headers=headers):
                with self.assertRaises(ValueError):
                    format_table(headers, [])  # type: ignore[arg-type]

    def test_rejects_ragged_rows(self) -> None:
        with self.assertRaises(ValueError):
            format_table(["a", "b"], [["only"]])
        with self.assertRaises(ValueError):
            format_table(["a"], [["x", "y"]])

    def test_rejects_string_row(self) -> None:
        with self.assertRaises(ValueError):
            format_table(["a"], ["xy"])  # type: ignore[list-item]

    def test_rejects_unknown_alignment(self) -> None:
        with self.assertRaises(ValueError):
            format_table(["a"], [], align="justify")
        with self.assertRaises(ValueError):
            format_table(["a", "b"], [], align=["left", "up"])

    def test_rejects_alignment_length_mismatch(self) -> None:
        with self.assertRaises(ValueError):
            format_table(["a", "b"], [], align=["left"])

    def test_rejects_bad_max_width(self) -> None:
        for width in (0, 3, -2, True, "10"):
            with self.subTest(width=width):
                with self.assertRaises(ValueError):
                    format_table(["a"], [], max_width=width)  # type: ignore[arg-type]

    def test_max_width_none_means_no_truncation(self) -> None:
        out = format_table(["a"], [["x" * 50]], max_width=None)
        self.assertIn("x" * 50, out)

    def test_rejects_non_bool_markdown(self) -> None:
        with self.assertRaises(ValueError):
            format_table(["a"], [], markdown="yes")  # type: ignore[arg-type]

    def test_alignments_constant(self) -> None:
        self.assertEqual(ALIGNMENTS, ("left", "right", "center"))


if __name__ == "__main__":
    unittest.main()
