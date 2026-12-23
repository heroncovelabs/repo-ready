import unittest
from decimal import Decimal

from repo_ready.table_column_align_formatter_m23p1 import (
    format_cell,
    format_table,
    infer_alignments,
)

HEADERS = ["name", "qty", "price"]
ROWS = [["apple", 3, 1.5], ["kiwi", 12, 0.25]]


class TestFormatCell(unittest.TestCase):
    def test_strings_pass_through(self) -> None:
        self.assertEqual(format_cell("abc"), "abc")
        self.assertEqual(format_cell(""), "")

    def test_none_is_empty(self) -> None:
        self.assertEqual(format_cell(None), "")

    def test_numbers(self) -> None:
        self.assertEqual(format_cell(-42), "-42")
        self.assertEqual(format_cell(0.1), "0.1")
        self.assertEqual(format_cell(Decimal("1.50")), "1.50")

    def test_float_precision(self) -> None:
        self.assertEqual(format_cell(2.0, float_precision=2), "2.00")
        self.assertEqual(format_cell(2.345, float_precision=0), "2")
        self.assertEqual(format_cell(Decimal("1.5"), float_precision=3), "1.500")
        self.assertEqual(format_cell(7, float_precision=2), "7")

    def test_rejects_bool_and_other_types(self) -> None:
        for value in (True, False, [1], object(), b"x"):
            with self.subTest(value=value):
                with self.assertRaises(TypeError):
                    format_cell(value)  # type: ignore[arg-type]

    def test_rejects_non_finite(self) -> None:
        for value in (float("nan"), float("inf"), -float("inf"), Decimal("NaN"), Decimal("Infinity")):
            with self.subTest(value=value):
                with self.assertRaises(ValueError):
                    format_cell(value)

    def test_rejects_non_printable_text(self) -> None:
        for value in ("a\nb", "a\tb", "a\rb", "\x00"):
            with self.subTest(value=value):
                with self.assertRaises(ValueError):
                    format_cell(value)

    def test_rejects_bad_precision(self) -> None:
        with self.assertRaises(ValueError):
            format_cell(1.0, float_precision=-1)
        with self.assertRaises(TypeError):
            format_cell(1.0, float_precision=True)
        with self.assertRaises(TypeError):
            format_cell(1.0, float_precision=1.5)  # type: ignore[arg-type]


class TestInferAlignments(unittest.TestCase):
    def test_numeric_columns_right(self) -> None:
        self.assertEqual(infer_alignments(HEADERS, ROWS), ["left", "right", "right"])

    def test_none_cells_ignored(self) -> None:
        rows = [["a", None], ["b", Decimal("2")]]
        self.assertEqual(infer_alignments(["x", "y"], rows), ["left", "right"])

    def test_all_none_or_no_rows_is_left(self) -> None:
        self.assertEqual(infer_alignments(["x"], [[None]]), ["left"])
        self.assertEqual(infer_alignments(["x", "y"], []), ["left", "left"])

    def test_mixed_and_bool_columns_left(self) -> None:
        rows = [[1, True], ["2", False]]
        self.assertEqual(infer_alignments(["x", "y"], rows), ["left", "left"])


class TestFormatTableAscii(unittest.TestCase):
    def test_happy_path(self) -> None:
        expected = "\n".join(
            [
                "+-------+-----+-------+",
                "| name  | qty | price |",
                "+-------+-----+-------+",
                "| apple |   3 |   1.5 |",
                "| kiwi  |  12 |  0.25 |",
                "+-------+-----+-------+",
            ]
        )
        self.assertEqual(format_table(HEADERS, ROWS), expected)

    def test_header_only(self) -> None:
        expected = "\n".join(["+---+----+", "| a | bb |", "+---+----+"])
        self.assertEqual(format_table(["a", "bb"], []), expected)

    def test_explicit_alignment_overrides_inference(self) -> None:
        out = format_table(["n", "v"], [["x", 1], ["yy", 100]], align=["right", "left"])
        self.assertEqual(
            out.splitlines()[3:5],
            ["|  x | 1   |", "| yy | 100 |"],
        )

    def test_none_and_precision(self) -> None:
        out = format_table(["v"], [[1.0], [None], [10.125]], float_precision=2)
        self.assertEqual(out.splitlines()[3:6], ["|  1.00 |", "|       |", "| 10.12 |"])

    def test_alignment_accepts_tuple(self) -> None:
        out = format_table(("a",), ((1,),), align=("left",))
        self.assertIn("| 1 |", out.splitlines())

    def test_lines_are_fixed_width_and_deterministic(self) -> None:
        first = format_table(HEADERS, ROWS)
        self.assertEqual(first, format_table(HEADERS, ROWS))
        self.assertEqual(len({len(line) for line in first.splitlines()}), 1)
        self.assertFalse(first.endswith("\n"))

    def test_pipe_is_kept_in_ascii(self) -> None:
        self.assertIn("| a|b |", format_table(["h"], [["a|b"]]).splitlines())

    def test_inputs_not_mutated(self) -> None:
        rows = [["a", 1]]
        align = ["left", "right"]
        format_table(["x", "y"], rows, align=align)
        self.assertEqual(rows, [["a", 1]])
        self.assertEqual(align, ["left", "right"])


class TestFormatTableMarkdown(unittest.TestCase):
    def test_happy_path(self) -> None:
        expected = "\n".join(
            [
                "| name  | qty | price |",
                "| :---- | --: | ----: |",
                "| apple |   3 |   1.5 |",
                "| kiwi  |  12 |  0.25 |",
            ]
        )
        self.assertEqual(format_table(HEADERS, ROWS, style="markdown"), expected)

    def test_minimum_delimiter_width(self) -> None:
        expected = "\n".join(["| a   |   b |", "| :-- | --: |", "| x   |   1 |"])
        self.assertEqual(format_table(["a", "b"], [["x", 1]], style="markdown"), expected)

    def test_pipes_escaped(self) -> None:
        out = format_table(["a|b"], [["c|d"]], style="markdown")
        self.assertEqual(out.splitlines(), ["| a\\|b |", "| :--- |", "| c\\|d |"])

    def test_header_only(self) -> None:
        self.assertEqual(format_table(["a"], [], style="markdown"), "| a   |\n| :-- |")


class TestFormatTableErrors(unittest.TestCase):
    def test_unknown_style(self) -> None:
        with self.assertRaises(ValueError):
            format_table(HEADERS, ROWS, style="html")

    def test_bad_headers(self) -> None:
        with self.assertRaises(ValueError):
            format_table([], [])
        with self.assertRaises(TypeError):
            format_table("abc", [])  # type: ignore[arg-type]
        with self.assertRaises(TypeError):
            format_table(["a", 1], [])  # type: ignore[list-item]
        with self.assertRaises(ValueError):
            format_table(["a\nb"], [])

    def test_bad_rows(self) -> None:
        with self.assertRaises(TypeError):
            format_table(["a"], "x")  # type: ignore[arg-type]
        with self.assertRaises(TypeError):
            format_table(["a"], ["x"])  # type: ignore[list-item]
        with self.assertRaises(TypeError):
            format_table(["a"], [{1}])  # type: ignore[list-item]

    def test_ragged_rows(self) -> None:
        with self.assertRaisesRegex(ValueError, "row 1 has 1 cells, expected 2"):
            format_table(["a", "b"], [["x", 1], ["y"]])

    def test_bad_alignment(self) -> None:
        with self.assertRaises(ValueError):
            format_table(["a"], [["x"]], align=["center"])
        with self.assertRaises(ValueError):
            format_table(["a", "b"], [["x", 1]], align=["left"])
        with self.assertRaises(TypeError):
            format_table(["a"], [["x"]], align="left")

    def test_bad_cells(self) -> None:
        with self.assertRaises(TypeError):
            format_table(["a"], [[True]])  # type: ignore[list-item]
        with self.assertRaises(ValueError):
            format_table(["a"], [[float("nan")]])
        with self.assertRaises(ValueError):
            format_table(["a"], [["tab\there"]])


if __name__ == "__main__":
    unittest.main()
