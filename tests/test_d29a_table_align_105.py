import dataclasses
import unittest

from repo_ready.d29a_table_align_105 import (
    ALIGNMENTS,
    ELLIPSIS,
    STYLES,
    Column,
    escape_cell,
    render_table,
)


class TestColumn(unittest.TestCase):
    def test_defaults(self) -> None:
        column = Column()
        self.assertEqual(column.align, "left")
        self.assertIsNone(column.max_width)

    def test_is_frozen(self) -> None:
        with self.assertRaises(dataclasses.FrozenInstanceError):
            Column().align = "right"  # type: ignore[misc]

    def test_accepts_every_alignment(self) -> None:
        for align in ALIGNMENTS:
            with self.subTest(align=align):
                self.assertEqual(Column(align=align).align, align)

    def test_rejects_non_str_align(self) -> None:
        with self.assertRaises(TypeError):
            Column(align=1)  # type: ignore[arg-type]

    def test_rejects_unknown_align(self) -> None:
        with self.assertRaises(ValueError):
            Column(align="justify")

    def test_rejects_bad_max_width_type(self) -> None:
        for width in (True, 3.0, "3"):
            with self.subTest(width=width):
                with self.assertRaises(TypeError):
                    Column(max_width=width)  # type: ignore[arg-type]

    def test_rejects_max_width_below_one(self) -> None:
        for width in (0, -1):
            with self.subTest(width=width):
                with self.assertRaises(ValueError):
                    Column(max_width=width)

    def test_accepts_max_width_one(self) -> None:
        self.assertEqual(Column(max_width=1).max_width, 1)


class TestEscapeCell(unittest.TestCase):
    def test_plain_text_unchanged(self) -> None:
        self.assertEqual(escape_cell("hello world", "ascii"), "hello world")
        self.assertEqual(escape_cell("hello world", "markdown"), "hello world")

    def test_backslash_is_escaped_in_both_styles(self) -> None:
        for style in STYLES:
            with self.subTest(style=style):
                self.assertEqual(escape_cell("a\\b", style), "a\\\\b")

    def test_control_characters(self) -> None:
        self.assertEqual(escape_cell("\t", "ascii"), "\\t")
        self.assertEqual(escape_cell("\n", "ascii"), "\\n")
        self.assertEqual(escape_cell("\r", "ascii"), "\\r")
        self.assertEqual(escape_cell("\x01", "ascii"), "\\x01")
        self.assertEqual(escape_cell("\x7f", "ascii"), "\\x7f")

    def test_non_ascii_is_escaped(self) -> None:
        self.assertEqual(escape_cell("é", "ascii"), "\\u00e9")
        self.assertEqual(escape_cell("\U0001F600", "markdown"), "\\U0001f600")

    def test_pipe_escaped_only_in_markdown(self) -> None:
        self.assertEqual(escape_cell("a|b", "markdown"), "a\\|b")
        self.assertEqual(escape_cell("a|b", "ascii"), "a|b")

    def test_markdown_specials_escaped(self) -> None:
        self.assertEqual(escape_cell("`*_[]<>", "markdown"), "\\`\\*\\_\\[\\]\\<\\>")

    def test_rejects_non_str(self) -> None:
        with self.assertRaises(TypeError):
            escape_cell(5)  # type: ignore[arg-type]

    def test_rejects_unknown_style(self) -> None:
        with self.assertRaises(ValueError):
            escape_cell("x", "html")

    def test_rejects_non_str_style(self) -> None:
        with self.assertRaises(TypeError):
            escape_cell("x", None)  # type: ignore[arg-type]


class TestRenderAscii(unittest.TestCase):
    def test_basic_layout(self) -> None:
        out = render_table(["name", "score"], [["alpha", 9], ["b", 10]])
        self.assertEqual(
            out,
            "+-------+-------+\n"
            "| name  | score |\n"
            "+-------+-------+\n"
            "| alpha | 9     |\n"
            "| b     | 10    |\n"
            "+-------+-------+",
        )

    def test_no_trailing_newline(self) -> None:
        self.assertFalse(render_table(["a"], [["x"]]).endswith("\n"))

    def test_empty_rows_render_header_only(self) -> None:
        out = render_table(["a", "bb"], [])
        self.assertEqual(out, "+---+----+\n| a | bb |\n+---+----+\n+---+----+")

    def test_right_alignment(self) -> None:
        out = render_table(["n"], [["1"], ["100"]], columns=[Column(align="right")])
        self.assertIn("|   1 |", out)
        self.assertIn("| 100 |", out)

    def test_center_alignment(self) -> None:
        out = render_table(["h"], [["ab"]], columns=[Column(align="center")])
        self.assertIn("| ab |", out)
        out = render_table(["hhhhh"], [["a"]], columns=[Column(align="center")])
        self.assertIn("|   a   |", out)

    def test_none_cell_is_empty(self) -> None:
        out = render_table(["a", "b"], [[None, "x"]])
        self.assertIn("|   | x |", out)

    def test_float_and_int_cells(self) -> None:
        out = render_table(["v"], [[1.5], [-2], [0]])
        self.assertIn("| 1.5 |", out)
        self.assertIn("| -2  |", out)
        self.assertIn("| 0   |", out)

    def test_header_wider_than_cells(self) -> None:
        out = render_table(["header"], [["x"]])
        self.assertIn("| header |", out)
        self.assertIn("| x      |", out)

    def test_escaping_applied_to_cells(self) -> None:
        out = render_table(["a"], [["x\ny"]])
        self.assertIn("| x\\ny |", out)
        self.assertEqual(len(out.splitlines()), 5)

    def test_output_is_deterministic(self) -> None:
        args = (["a", "b"], [["x", 1], ["y", 2]])
        self.assertEqual(render_table(*args), render_table(*args))


class TestRenderMarkdown(unittest.TestCase):
    def test_basic_layout(self) -> None:
        out = render_table(["name", "n"], [["a", 1]], style="markdown")
        self.assertEqual(
            out,
            "| name | n   |\n"
            "| :--- | :-- |\n"
            "| a    | 1   |",
        )

    def test_alignment_delimiters(self) -> None:
        out = render_table(
            ["l", "r", "c"],
            [["x", "y", "z"]],
            columns=[Column(), Column(align="right"), Column(align="center")],
            style="markdown",
        )
        delimiter = out.splitlines()[1]
        self.assertEqual(delimiter, "| :-- | --: | :-: |")

    def test_pipe_in_cell_is_escaped(self) -> None:
        out = render_table(["a"], [["x|y"]], style="markdown")
        self.assertIn("| x\\|y |", out)
        self.assertEqual(len(out.splitlines()), 3)

    def test_empty_rows(self) -> None:
        out = render_table(["ab"], [], style="markdown")
        self.assertEqual(out, "| ab  |\n| :-- |")

    def test_minimum_delimiter_width(self) -> None:
        out = render_table(["a"], [], style="markdown")
        self.assertEqual(out.splitlines()[1], "| :-- |")


class TestTruncation(unittest.TestCase):
    def test_truncates_with_ellipsis(self) -> None:
        out = render_table(["t"], [["abcdefgh"]], columns=[Column(max_width=6)])
        self.assertIn("| abc... |", out)

    def test_no_truncation_when_fits(self) -> None:
        out = render_table(["t"], [["abcdef"]], columns=[Column(max_width=6)])
        self.assertIn("| abcdef |", out)

    def test_width_below_ellipsis_cuts_without_ellipsis(self) -> None:
        out = render_table(["t"], [["abcdef"]], columns=[Column(max_width=2)])
        self.assertIn("| ab |", out)
        self.assertNotIn(ELLIPSIS, out)

    def test_max_width_one(self) -> None:
        out = render_table(["t"], [["abc"]], columns=[Column(max_width=1)])
        self.assertIn("| a |", out)

    def test_escape_sequence_not_split(self) -> None:
        out = render_table(
            ["t"], [["ab|cd"]], columns=[Column(max_width=4)], style="markdown"
        )
        self.assertIn("| a... |", out)
        out = render_table(
            ["t"], [["a|||"]], columns=[Column(max_width=5)], style="markdown"
        )
        self.assertIn("| a... |", out)
        self.assertNotIn("\\...", out)

    def test_truncates_header(self) -> None:
        out = render_table(["longheader"], [], columns=[Column(max_width=5)])
        self.assertIn("| lo... |", out)

    def test_truncation_applies_after_escaping(self) -> None:
        out = render_table(["t"], [["\t\t\t"]], columns=[Column(max_width=5)])
        self.assertIn("| \\t... |", out)


class TestSorting(unittest.TestCase):
    ROWS = [["b", "2"], ["a", "3"], ["c", "1"], ["a", "1"]]

    def test_sort_ascending_is_stable(self) -> None:
        out = render_table(["k", "v"], self.ROWS, sort_by=0)
        body = [line for line in out.splitlines()[3:-1]]
        keys = [line.split("|")[1].strip() for line in body]
        self.assertEqual(keys, ["a", "a", "b", "c"])
        self.assertEqual(body[0].split("|")[2].strip(), "3")

    def test_sort_descending(self) -> None:
        out = render_table(["k", "v"], self.ROWS, sort_by=0, descending=True)
        keys = [line.split("|")[1].strip() for line in out.splitlines()[3:-1]]
        self.assertEqual(keys, ["c", "b", "a", "a"])

    def test_no_sort_keeps_input_order(self) -> None:
        out = render_table(["k", "v"], self.ROWS)
        keys = [line.split("|")[1].strip() for line in out.splitlines()[3:-1]]
        self.assertEqual(keys, ["b", "a", "c", "a"])

    def test_sort_out_of_range(self) -> None:
        with self.assertRaises(ValueError):
            render_table(["k"], [], sort_by=1)

    def test_sort_negative_index_rejected(self) -> None:
        with self.assertRaises(ValueError):
            render_table(["k"], [], sort_by=-1)

    def test_sort_bool_rejected(self) -> None:
        with self.assertRaises(TypeError):
            render_table(["k"], [], sort_by=True)  # type: ignore[arg-type]

    def test_descending_must_be_bool(self) -> None:
        with self.assertRaises(TypeError):
            render_table(["k"], [], descending=1)  # type: ignore[arg-type]


class TestMappingRows(unittest.TestCase):
    def test_mapping_rows_follow_header_order(self) -> None:
        out = render_table(["a", "b"], [{"b": 2, "a": 1}])
        self.assertIn("| 1 | 2 |", out)

    def test_missing_key_rejected(self) -> None:
        with self.assertRaises(ValueError):
            render_table(["a", "b"], [{"a": 1}])

    def test_unknown_key_rejected(self) -> None:
        with self.assertRaises(ValueError):
            render_table(["a"], [{"a": 1, "z": 2}])


class TestEmptyAndBoundaryInputs(unittest.TestCase):
    def test_single_column_single_empty_cell(self) -> None:
        out = render_table(["h"], [[""]])
        self.assertIn("| h |", out)

    def test_empty_string_header_allowed(self) -> None:
        out = render_table([""], [["x"]])
        self.assertIn("|   |", out)

    def test_large_int_renders(self) -> None:
        out = render_table(["n"], [[10 ** 40]])
        self.assertIn(str(10 ** 40), out)

    def test_huge_int_raises_value_error(self) -> None:
        with self.assertRaises(ValueError):
            render_table(["n"], [[10 ** 5000]])

    def test_huge_float_is_finite(self) -> None:
        out = render_table(["n"], [[1e308]])
        self.assertIn("1e+308", out)


class TestInvalidInputs(unittest.TestCase):
    def test_headers_must_be_sequence(self) -> None:
        with self.assertRaises(TypeError):
            render_table({"a": 1}, [])  # type: ignore[arg-type]

    def test_headers_str_rejected(self) -> None:
        with self.assertRaises(TypeError):
            render_table("ab", [])  # type: ignore[arg-type]

    def test_header_must_be_str(self) -> None:
        with self.assertRaises(TypeError):
            render_table(["a", 1], [])  # type: ignore[list-item]

    def test_header_list_element_rejected(self) -> None:
        with self.assertRaises(TypeError):
            render_table([["a"]], [])  # type: ignore[list-item]

    def test_empty_headers_rejected(self) -> None:
        with self.assertRaises(ValueError):
            render_table([], [])

    def test_duplicate_headers_rejected(self) -> None:
        with self.assertRaises(ValueError):
            render_table(["a", "a"], [])

    def test_rows_must_be_sequence(self) -> None:
        with self.assertRaises(TypeError):
            render_table(["a"], "xy")  # type: ignore[arg-type]
        with self.assertRaises(TypeError):
            render_table(["a"], None)  # type: ignore[arg-type]

    def test_row_string_rejected(self) -> None:
        with self.assertRaises(TypeError):
            render_table(["a"], ["xy"])

    def test_row_none_rejected(self) -> None:
        with self.assertRaises(TypeError):
            render_table(["a"], [None])

    def test_ragged_row_rejected(self) -> None:
        with self.assertRaises(ValueError):
            render_table(["a", "b"], [["x"]])
        with self.assertRaises(ValueError):
            render_table(["a"], [["x", "y"]])

    def test_list_cell_rejected(self) -> None:
        with self.assertRaises(TypeError):
            render_table(["a"], [[["nested"]]])

    def test_dict_cell_rejected(self) -> None:
        with self.assertRaises(TypeError):
            render_table(["a"], [[{"k": 1}]])

    def test_bool_cell_rejected(self) -> None:
        with self.assertRaises(TypeError):
            render_table(["a"], [[True]])

    def test_nan_and_inf_rejected(self) -> None:
        for value in (float("nan"), float("inf"), float("-inf")):
            with self.subTest(value=value):
                with self.assertRaises(ValueError):
                    render_table(["a"], [[value]])

    def test_bytes_cell_rejected(self) -> None:
        with self.assertRaises(TypeError):
            render_table(["a"], [[b"x"]])

    def test_unknown_style_rejected(self) -> None:
        with self.assertRaises(ValueError):
            render_table(["a"], [], style="html")

    def test_non_str_style_rejected(self) -> None:
        with self.assertRaises(TypeError):
            render_table(["a"], [], style=None)  # type: ignore[arg-type]

    def test_columns_length_mismatch(self) -> None:
        with self.assertRaises(ValueError):
            render_table(["a", "b"], [], columns=[Column()])

    def test_columns_wrong_type(self) -> None:
        with self.assertRaises(TypeError):
            render_table(["a"], [], columns=["left"])  # type: ignore[list-item]

    def test_columns_not_sequence(self) -> None:
        with self.assertRaises(TypeError):
            render_table(["a"], [], columns=Column())  # type: ignore[arg-type]

    def test_all_styles_and_alignments_exported(self) -> None:
        self.assertEqual(STYLES, ("ascii", "markdown"))
        self.assertEqual(ALIGNMENTS, ("left", "right", "center"))


if __name__ == "__main__":
    unittest.main()
