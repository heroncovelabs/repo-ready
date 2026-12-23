import unittest

from repo_ready.table_column_align_formatter_c23p1 import (
    format_cell,
    format_table,
    infer_alignments,
)

HEADERS = ["name", "count", "ratio"]
ROWS = [["alpha", 3, 0.5], ["beta", 120, 12.25]]


class TestFormatCell(unittest.TestCase):
    def test_supported_values(self) -> None:
        expected = {
            "text": "text",
            "": "",
            7: "7",
            -12: "-12",
            1.5: "1.5",
            True: "true",
            False: "false",
        }
        for value, text in expected.items():
            with self.subTest(value=value):
                self.assertEqual(format_cell(value), text)

    def test_none_is_empty(self) -> None:
        self.assertEqual(format_cell(None), "")

    def test_rejects_unsupported_types(self) -> None:
        for value in ([1], {"a": 1}, b"bytes", object()):
            with self.subTest(value=value):
                with self.assertRaises(TypeError):
                    format_cell(value)  # type: ignore[arg-type]

    def test_rejects_non_finite_floats(self) -> None:
        for value in (float("nan"), float("inf"), float("-inf")):
            with self.subTest(value=value):
                with self.assertRaises(ValueError):
                    format_cell(value)

    def test_rejects_non_printable_text(self) -> None:
        for value in ("a\nb", "tab\there", "bell\x07"):
            with self.subTest(value=value):
                with self.assertRaises(ValueError):
                    format_cell(value)


class TestInferAlignments(unittest.TestCase):
    def test_numeric_columns_are_right_aligned(self) -> None:
        self.assertEqual(
            infer_alignments(HEADERS, ROWS), ["left", "right", "right"]
        )

    def test_none_cells_are_ignored(self) -> None:
        rows = [[None, 1], [None, None], ["x", 2]]
        self.assertEqual(infer_alignments(["a", "b"], rows), ["left", "right"])

    def test_all_none_or_no_rows_is_left(self) -> None:
        self.assertEqual(infer_alignments(["a"], [[None]]), ["left"])
        self.assertEqual(infer_alignments(["a", "b"], []), ["left", "left"])

    def test_bools_and_mixed_columns_are_left(self) -> None:
        rows = [[True, 1], [False, "two"]]
        self.assertEqual(infer_alignments(["a", "b"], rows), ["left", "left"])

    def test_numeric_strings_are_text(self) -> None:
        self.assertEqual(infer_alignments(["a"], [["42"]]), ["left"])


class TestFormatTableAscii(unittest.TestCase):
    def test_default_ascii_table(self) -> None:
        expected = "\n".join(
            [
                "+-------+-------+-------+",
                "| name  | count | ratio |",
                "+-------+-------+-------+",
                "| alpha |     3 |   0.5 |",
                "| beta  |   120 | 12.25 |",
                "+-------+-------+-------+",
            ]
        )
        self.assertEqual(format_table(HEADERS, ROWS), expected)

    def test_header_only_table(self) -> None:
        expected = "\n".join(["+---+----+", "| a | bb |", "+---+----+"])
        self.assertEqual(format_table(["a", "bb"], []), expected)

    def test_explicit_alignment_overrides_inference(self) -> None:
        expected = "\n".join(
            [
                "+------+-----+",
                "| name | n   |",
                "+------+-----+",
                "|    x | 1   |",
                "|  yyy | 100 |",
                "+------+-----+",
            ]
        )
        result = format_table(
            ["name", "n"], [["x", 1], ["yyy", 100]], align=["right", "left"]
        )
        self.assertEqual(result, expected)

    def test_none_and_bool_cells(self) -> None:
        expected = "\n".join(
            [
                "+-------+---+",
                "| ok    | n |",
                "+-------+---+",
                "| true  |   |",
                "| false | 2 |",
                "+-------+---+",
            ]
        )
        self.assertEqual(
            format_table(["ok", "n"], [[True, None], [False, 2]]), expected
        )

    def test_pipes_are_not_escaped_in_ascii(self) -> None:
        self.assertIn("| a|b |", format_table(["h"], [["a|b"]]))

    def test_output_is_deterministic_and_inputs_untouched(self) -> None:
        headers = list(HEADERS)
        rows = [list(row) for row in ROWS]
        first = format_table(headers, rows)
        self.assertEqual(first, format_table(headers, rows))
        self.assertEqual(headers, HEADERS)
        self.assertEqual(rows, ROWS)
        self.assertFalse(first.endswith("\n"))

    def test_accepts_tuples(self) -> None:
        self.assertEqual(
            format_table(tuple(HEADERS), tuple(tuple(r) for r in ROWS)),
            format_table(HEADERS, ROWS),
        )

    def test_all_lines_have_equal_width(self) -> None:
        lines = format_table(HEADERS, ROWS).split("\n")
        self.assertEqual(len({len(line) for line in lines}), 1)


class TestFormatTableMarkdown(unittest.TestCase):
    def test_markdown_table(self) -> None:
        expected = "\n".join(
            [
                "| name  | count | ratio |",
                "| :---- | ----: | ----: |",
                "| alpha |     3 |   0.5 |",
                "| beta  |   120 | 12.25 |",
            ]
        )
        self.assertEqual(format_table(HEADERS, ROWS, style="markdown"), expected)

    def test_markdown_minimum_column_width(self) -> None:
        expected = "\n".join(["| a   |   n |", "| :-- | --: |", "| x   |   1 |"])
        self.assertEqual(
            format_table(["a", "n"], [["x", 1]], style="markdown"), expected
        )

    def test_markdown_escapes_pipes(self) -> None:
        expected = "\n".join(
            ["| a\\|b |", "| :--- |", "| x\\|y |"]
        )
        self.assertEqual(format_table(["a|b"], [["x|y"]], style="markdown"), expected)

    def test_markdown_header_only(self) -> None:
        self.assertEqual(
            format_table(["h"], [], style="markdown"), "| h   |\n| :-- |"
        )


class TestFormatTableErrors(unittest.TestCase):
    def test_unknown_style(self) -> None:
        with self.assertRaises(ValueError):
            format_table(HEADERS, ROWS, style="html")

    def test_empty_headers(self) -> None:
        with self.assertRaises(ValueError):
            format_table([], [])

    def test_headers_must_be_sequence_of_strings(self) -> None:
        for headers in ("abc", 5, ["a", 1]):
            with self.subTest(headers=headers):
                with self.assertRaises(TypeError):
                    format_table(headers, [])  # type: ignore[arg-type]

    def test_header_with_newline(self) -> None:
        with self.assertRaises(ValueError):
            format_table(["a\nb"], [])

    def test_rows_must_be_sequences(self) -> None:
        for rows in ("ab", None, ["ab"], [5]):
            with self.subTest(rows=rows):
                with self.assertRaises(TypeError):
                    format_table(["a"], rows)  # type: ignore[arg-type]

    def test_ragged_rows(self) -> None:
        for rows in ([[1]], [[1, 2, 3]]):
            with self.subTest(rows=rows):
                with self.assertRaises(ValueError):
                    format_table(["a", "b"], rows)

    def test_invalid_cells(self) -> None:
        with self.assertRaises(TypeError):
            format_table(["a"], [[[1]]])  # type: ignore[list-item]
        with self.assertRaises(ValueError):
            format_table(["a"], [[float("nan")]])

    def test_invalid_align(self) -> None:
        with self.assertRaises(ValueError):
            format_table(["a", "b"], [], align=["left"])
        with self.assertRaises(ValueError):
            format_table(["a"], [], align=["center"])
        with self.assertRaises(TypeError):
            format_table(["a"], [], align="left")

    def test_infer_alignments_validates_input(self) -> None:
        with self.assertRaises(ValueError):
            infer_alignments(["a"], [[1, 2]])


if __name__ == "__main__":
    unittest.main()
