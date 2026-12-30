import dataclasses
import unittest

from repo_ready.d30b_table_align_125 import (
    ALIGNMENTS,
    ELLIPSIS,
    STYLES,
    ColumnSpec,
    escape_markdown_cell,
    render_table,
)


def _cols(*specs: ColumnSpec) -> list[ColumnSpec]:
    return list(specs)


class TestColumnSpec(unittest.TestCase):
    def test_defaults(self) -> None:
        column = ColumnSpec("name", "Name")
        self.assertEqual(column.align, "left")
        self.assertIsNone(column.max_width)

    def test_is_frozen(self) -> None:
        column = ColumnSpec("name", "Name")
        with self.assertRaises(dataclasses.FrozenInstanceError):
            column.header = "Other"  # type: ignore[misc]

    def test_rejects_non_str_key(self) -> None:
        with self.assertRaises(TypeError):
            ColumnSpec(1, "Name")  # type: ignore[arg-type]

    def test_rejects_empty_key(self) -> None:
        with self.assertRaises(ValueError):
            ColumnSpec("", "Name")

    def test_rejects_non_str_header(self) -> None:
        with self.assertRaises(TypeError):
            ColumnSpec("name", None)  # type: ignore[arg-type]

    def test_header_may_be_empty(self) -> None:
        self.assertEqual(ColumnSpec("name", "").header, "")

    def test_rejects_header_with_surrogate(self) -> None:
        with self.assertRaises(ValueError):
            ColumnSpec("name", "\ud800")

    def test_rejects_non_str_align(self) -> None:
        with self.assertRaises(TypeError):
            ColumnSpec("name", "Name", align=["left"])  # type: ignore[arg-type]

    def test_rejects_unknown_align(self) -> None:
        with self.assertRaises(ValueError):
            ColumnSpec("name", "Name", align="justify")

    def test_accepts_every_alignment(self) -> None:
        for align in ALIGNMENTS:
            with self.subTest(align=align):
                self.assertEqual(ColumnSpec("n", "N", align=align).align, align)

    def test_rejects_bool_max_width(self) -> None:
        with self.assertRaises(TypeError):
            ColumnSpec("n", "N", max_width=True)  # type: ignore[arg-type]

    def test_rejects_float_max_width(self) -> None:
        with self.assertRaises(TypeError):
            ColumnSpec("n", "N", max_width=3.0)  # type: ignore[arg-type]

    def test_rejects_zero_max_width(self) -> None:
        with self.assertRaises(ValueError):
            ColumnSpec("n", "N", max_width=0)

    def test_rejects_negative_max_width(self) -> None:
        with self.assertRaises(ValueError):
            ColumnSpec("n", "N", max_width=-4)

    def test_accepts_max_width_one(self) -> None:
        self.assertEqual(ColumnSpec("n", "N", max_width=1).max_width, 1)


class TestEscapeMarkdownCell(unittest.TestCase):
    def test_escapes_pipe(self) -> None:
        self.assertEqual(escape_markdown_cell("a|b"), "a\\|b")

    def test_escapes_backslash_before_pipe(self) -> None:
        self.assertEqual(escape_markdown_cell("a\\|b"), "a\\\\\\|b")

    def test_plain_text_unchanged(self) -> None:
        self.assertEqual(escape_markdown_cell("plain text"), "plain text")

    def test_rejects_non_str(self) -> None:
        with self.assertRaises(TypeError):
            escape_markdown_cell(["a|b"])  # type: ignore[arg-type]

    def test_rejects_surrogate(self) -> None:
        with self.assertRaises(ValueError):
            escape_markdown_cell("\udc80")


class TestRenderAsciiHappyPath(unittest.TestCase):
    def test_basic_table(self) -> None:
        cols = _cols(ColumnSpec("name", "Name"), ColumnSpec("score", "Score", "right"))
        rows = [{"name": "alpha", "score": 94}, {"name": "b", "score": 7}]
        expected = "\n".join(
            [
                "+-------+-------+",
                "| Name  | Score |",
                "+-------+-------+",
                "| alpha |    94 |",
                "| b     |     7 |",
                "+-------+-------+",
            ]
        )
        self.assertEqual(render_table(rows, cols), expected)

    def test_header_wider_than_cells(self) -> None:
        cols = _cols(ColumnSpec("n", "Repository"))
        out = render_table([{"n": "x"}], cols)
        self.assertEqual(out.splitlines()[1], "| Repository |")

    def test_center_alignment(self) -> None:
        cols = _cols(ColumnSpec("n", "Header", align="center"))
        out = render_table([{"n": "ab"}], cols)
        self.assertEqual(out.splitlines()[3], "|   ab   |")

    def test_center_alignment_odd_gap_puts_extra_space_on_right(self) -> None:
        cols = _cols(ColumnSpec("n", "Hdr", align="center"))
        out = render_table([{"n": "abc"}, {"n": "abcdef"}], cols)
        self.assertEqual(out.splitlines()[3], "|  abc   |")

    def test_right_alignment(self) -> None:
        cols = _cols(ColumnSpec("n", "Hdr", align="right"))
        out = render_table([{"n": "1"}], cols)
        self.assertEqual(out.splitlines()[3], "|   1 |")

    def test_bool_none_int_and_float_cells(self) -> None:
        cols = _cols(
            ColumnSpec("a", "A"),
            ColumnSpec("b", "B"),
            ColumnSpec("c", "C"),
            ColumnSpec("d", "D"),
            ColumnSpec("e", "E"),
        )
        rows = [{"a": True, "b": False, "c": None, "d": -12, "e": 2.5}]
        out = render_table(rows, cols)
        self.assertIn("| true | false |", out)
        self.assertIn("| -12 | 2.5 |", out)

    def test_no_trailing_newline(self) -> None:
        out = render_table([{"n": "x"}], _cols(ColumnSpec("n", "N")))
        self.assertFalse(out.endswith("\n"))

    def test_ascii_output_is_pure_ascii(self) -> None:
        cols = _cols(ColumnSpec("n", "Nombre"))
        out = render_table([{"n": "Zoë ✓"}], cols)
        self.assertTrue(out.isascii())
        self.assertIn("Zo? ?", out)

    def test_ascii_escapes_pipe(self) -> None:
        cols = _cols(ColumnSpec("n", "N"))
        out = render_table([{"n": "a|b"}], cols)
        self.assertEqual(out.splitlines()[3], "| a\\|b |")

    def test_ascii_does_not_escape_backslash(self) -> None:
        cols = _cols(ColumnSpec("n", "N"))
        out = render_table([{"n": "a\\b"}], cols)
        self.assertEqual(out.splitlines()[3], "| a\\b |")


class TestRenderMarkdown(unittest.TestCase):
    def test_basic_table_with_alignment_row(self) -> None:
        cols = _cols(
            ColumnSpec("name", "Name"),
            ColumnSpec("score", "Score", "right"),
            ColumnSpec("state", "State", "center"),
        )
        rows = [{"name": "alpha", "score": 94, "state": "ok"}]
        expected = "\n".join(
            [
                "| Name  | Score | State |",
                "|:------|------:|:-----:|",
                "| alpha |    94 |  ok   |",
            ]
        )
        self.assertEqual(render_table(rows, cols, style="markdown"), expected)

    def test_minimum_width_three(self) -> None:
        cols = _cols(ColumnSpec("n", "N"))
        out = render_table([{"n": "a"}], cols, style="markdown")
        self.assertEqual(out.splitlines()[1], "|:----|")

    def test_pipe_and_backslash_escaped(self) -> None:
        cols = _cols(ColumnSpec("n", "N"))
        out = render_table([{"n": "a|b\\c"}], cols, style="markdown")
        self.assertIn("| a\\|b\\\\c |", out)

    def test_header_pipe_escaped(self) -> None:
        cols = _cols(ColumnSpec("n", "x|y"))
        out = render_table([], cols, style="markdown")
        self.assertEqual(out.splitlines()[0], "| x\\|y |")

    def test_keeps_non_ascii_text(self) -> None:
        cols = _cols(ColumnSpec("n", "N"))
        out = render_table([{"n": "Zoë"}], cols, style="markdown")
        self.assertIn("Zoë", out)


class TestEmptyAndBoundaryInputs(unittest.TestCase):
    def test_no_records_gives_header_only_ascii(self) -> None:
        cols = _cols(ColumnSpec("n", "Name"))
        self.assertEqual(
            render_table([], cols),
            "+------+\n| Name |\n+------+\n+------+",
        )

    def test_no_records_gives_header_only_markdown(self) -> None:
        cols = _cols(ColumnSpec("n", "Name"))
        self.assertEqual(
            render_table([], cols, style="markdown"),
            "| Name |\n|:-----|",
        )

    def test_tuple_inputs_accepted(self) -> None:
        cols = (ColumnSpec("n", "N"),)
        rows = ({"n": "x"},)
        self.assertEqual(render_table(rows, cols), render_table([{"n": "x"}], [ColumnSpec("n", "N")]))

    def test_empty_cell_text_gives_minimum_width_one(self) -> None:
        cols = _cols(ColumnSpec("n", ""))
        out = render_table([{"n": ""}], cols)
        self.assertEqual(out.splitlines()[1], "|   |")

    def test_empty_string_cell_and_none_render_identically(self) -> None:
        cols = _cols(ColumnSpec("n", "N"))
        self.assertEqual(
            render_table([{"n": ""}], cols),
            render_table([{"n": None}], cols),
        )

    def test_zero_is_a_value_not_empty(self) -> None:
        cols = _cols(ColumnSpec("n", "N"))
        self.assertIn("| 0 |", render_table([{"n": 0}], cols))

    def test_false_is_a_value_not_empty(self) -> None:
        cols = _cols(ColumnSpec("n", "N"))
        self.assertIn("| false |", render_table([{"n": False}], cols))

    def test_huge_int_renders_within_int_limit(self) -> None:
        cols = _cols(ColumnSpec("n", "N"))
        out = render_table([{"n": 10**50}], cols)
        self.assertIn("1" + "0" * 50, out)

    def test_huge_int_beyond_digit_limit_raises_value_error(self) -> None:
        cols = _cols(ColumnSpec("n", "N"))
        with self.assertRaises(ValueError):
            render_table([{"n": 10**5000}], cols)

    def test_huge_int_does_not_overflow_as_float(self) -> None:
        cols = _cols(ColumnSpec("n", "N"))
        out = render_table([{"n": 10**300}], cols)
        self.assertIn("1" + "0" * 300, out)

    def test_control_characters_become_spaces(self) -> None:
        cols = _cols(ColumnSpec("n", "N"))
        out = render_table([{"n": "a\nb\tc\x7fd"}], cols)
        self.assertEqual(out.splitlines()[3], "| a b c d |")
        self.assertEqual(len(out.splitlines()), 5)

    def test_column_max_width_one_truncates_to_one_char(self) -> None:
        cols = _cols(ColumnSpec("n", "N", max_width=1))
        out = render_table([{"n": "abcdef"}], cols)
        self.assertEqual(out.splitlines()[3], "| a |")

    def test_max_width_equal_to_length_is_not_truncated(self) -> None:
        cols = _cols(ColumnSpec("n", "N", max_width=3))
        out = render_table([{"n": "abc"}], cols)
        self.assertIn("| abc |", out)

    def test_max_width_one_over_length_is_not_truncated(self) -> None:
        cols = _cols(ColumnSpec("n", "N", max_width=4))
        out = render_table([{"n": "abc"}], cols)
        self.assertIn("| abc |", out)


class TestTruncation(unittest.TestCase):
    def test_truncates_with_ellipsis(self) -> None:
        cols = _cols(ColumnSpec("n", "N", max_width=8))
        out = render_table([{"n": "abcdefghijk"}], cols)
        self.assertEqual(out.splitlines()[3], "| abcde" + ELLIPSIS + " |")

    def test_result_never_exceeds_max_width(self) -> None:
        for width in range(1, 12):
            with self.subTest(width=width):
                cols = _cols(ColumnSpec("n", "N", max_width=width))
                out = render_table([{"n": "abcdefghijklmnop"}], cols)
                cell = out.splitlines()[3][2:-2]
                self.assertLessEqual(len(cell), width)

    def test_max_width_below_ellipsis_hard_cuts(self) -> None:
        cols = _cols(ColumnSpec("n", "N", max_width=2))
        out = render_table([{"n": "abcdef"}], cols)
        self.assertEqual(out.splitlines()[3], "| ab |")

    def test_max_width_equal_to_ellipsis_hard_cuts_without_ellipsis(self) -> None:
        cols = _cols(ColumnSpec("n", "N", max_width=3))
        out = render_table([{"n": "abcdef"}], cols)
        self.assertEqual(out.splitlines()[3], "| abc |")

    def test_truncation_counts_source_characters_in_markdown(self) -> None:
        cols = _cols(ColumnSpec("n", "N", max_width=5))
        out = render_table([{"n": "a|bcdef"}], cols, style="markdown")
        self.assertIn("| a\\|... |", out)

    def test_header_is_not_truncated(self) -> None:
        cols = _cols(ColumnSpec("n", "Long header", max_width=3))
        out = render_table([{"n": "x"}], cols)
        self.assertEqual(out.splitlines()[1], "| Long header |")


class TestOrdering(unittest.TestCase):
    def test_input_order_kept_without_sort(self) -> None:
        cols = _cols(ColumnSpec("n", "N"))
        out = render_table([{"n": "b"}, {"n": "a"}], cols)
        self.assertLess(out.index("| b"), out.index("| a"))

    def test_sort_by_column_text(self) -> None:
        cols = _cols(ColumnSpec("n", "N"), ColumnSpec("m", "M"))
        rows = [{"n": "b", "m": "1"}, {"n": "a", "m": "2"}]
        out = render_table(rows, cols, sort_by="n")
        self.assertLess(out.index("| a"), out.index("| b"))

    def test_sort_is_stable_for_equal_keys(self) -> None:
        cols = _cols(ColumnSpec("n", "N"), ColumnSpec("m", "M"))
        rows = [{"n": "x", "m": "first"}, {"n": "x", "m": "second"}]
        out = render_table(rows, cols, sort_by="n")
        self.assertLess(out.index("first"), out.index("second"))

    def test_sort_uses_rendered_text(self) -> None:
        cols = _cols(ColumnSpec("n", "N"))
        rows = [{"n": None}, {"n": "z"}, {"n": ""}]
        out = render_table(rows, cols, sort_by="n").splitlines()
        self.assertEqual([line.strip("| ") for line in out[3:-1]], ["", "", "z"])

    def test_identical_input_gives_identical_output(self) -> None:
        cols = _cols(ColumnSpec("n", "N"), ColumnSpec("v", "V", "right"))
        rows = [{"n": "b", "v": 2}, {"n": "a", "v": 1}, {"n": "c", "v": 3}]
        first = render_table(rows, cols, sort_by="v")
        second = render_table(list(rows), list(cols), sort_by="v")
        self.assertEqual(first, second)

    def test_input_records_not_mutated(self) -> None:
        cols = _cols(ColumnSpec("n", "N"))
        rows = [{"n": "b"}, {"n": "a"}]
        render_table(rows, cols, sort_by="n")
        self.assertEqual(rows, [{"n": "b"}, {"n": "a"}])


class TestInvalidArguments(unittest.TestCase):
    def setUp(self) -> None:
        self.cols = _cols(ColumnSpec("n", "N"))

    def test_records_must_be_list_or_tuple(self) -> None:
        for bad in ({"n": "x"}, "abc", None, 3):
            with self.subTest(bad=bad):
                with self.assertRaises(TypeError):
                    render_table(bad, self.cols)  # type: ignore[arg-type]

    def test_columns_must_be_list_or_tuple(self) -> None:
        for bad in (ColumnSpec("n", "N"), "n", None):
            with self.subTest(bad=bad):
                with self.assertRaises(TypeError):
                    render_table([], bad)  # type: ignore[arg-type]

    def test_columns_must_contain_column_specs(self) -> None:
        with self.assertRaises(TypeError):
            render_table([], [("n", "N")])  # type: ignore[list-item]

    def test_no_columns_is_value_error(self) -> None:
        with self.assertRaises(ValueError):
            render_table([], [])

    def test_duplicate_column_keys_rejected(self) -> None:
        cols = _cols(ColumnSpec("n", "A"), ColumnSpec("n", "B"))
        with self.assertRaises(ValueError):
            render_table([], cols)

    def test_style_must_be_str(self) -> None:
        with self.assertRaises(TypeError):
            render_table([], self.cols, style=["ascii"])  # type: ignore[arg-type]

    def test_unknown_style_rejected(self) -> None:
        with self.assertRaises(ValueError):
            render_table([], self.cols, style="html")

    def test_all_styles_accepted(self) -> None:
        for style in STYLES:
            with self.subTest(style=style):
                render_table([], self.cols, style=style)

    def test_sort_by_must_be_str(self) -> None:
        with self.assertRaises(TypeError):
            render_table([], self.cols, sort_by=0)  # type: ignore[arg-type]

    def test_sort_by_must_name_a_column(self) -> None:
        with self.assertRaises(ValueError):
            render_table([], self.cols, sort_by="missing")

    def test_record_must_be_mapping(self) -> None:
        for bad in (["x"], "x", None, 1):
            with self.subTest(bad=bad):
                with self.assertRaises(TypeError):
                    render_table([bad], self.cols)  # type: ignore[list-item]

    def test_record_key_must_be_str(self) -> None:
        with self.assertRaises(TypeError):
            render_table([{"n": "x", 1: "y"}], self.cols)  # type: ignore[dict-item]

    def test_record_missing_key_rejected(self) -> None:
        with self.assertRaises(ValueError):
            render_table([{"other": "x"}], self.cols)

    def test_record_extra_key_rejected(self) -> None:
        with self.assertRaises(ValueError):
            render_table([{"n": "x", "extra": "y"}], self.cols)

    def test_extra_key_rejected_even_when_value_is_unused(self) -> None:
        with self.assertRaises(ValueError):
            render_table([{"n": "x", "extra": [1, 2]}], self.cols)

    def test_unsupported_cell_type_rejected(self) -> None:
        for bad in ([1], {"a": 1}, (1,), object(), b"x", 1 + 2j):
            with self.subTest(bad=bad):
                with self.assertRaises(TypeError):
                    render_table([{"n": bad}], self.cols)  # type: ignore[dict-item]

    def test_nan_cell_rejected(self) -> None:
        with self.assertRaises(ValueError):
            render_table([{"n": float("nan")}], self.cols)

    def test_infinite_cell_rejected(self) -> None:
        for bad in (float("inf"), float("-inf")):
            with self.subTest(bad=bad):
                with self.assertRaises(ValueError):
                    render_table([{"n": bad}], self.cols)

    def test_surrogate_cell_rejected(self) -> None:
        with self.assertRaises(ValueError):
            render_table([{"n": "\ud800"}], self.cols)

    def test_list_value_in_unlisted_key_still_rejected_for_extra_key(self) -> None:
        # A value the table never shows still counts as a malformed record.
        with self.assertRaises(ValueError):
            render_table([{"n": "x", "other": object()}], self.cols)


if __name__ == "__main__":
    unittest.main()
