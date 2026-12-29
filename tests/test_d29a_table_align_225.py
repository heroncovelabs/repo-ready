import math
import unittest

from repo_ready.d29a_table_align_225 import (
    ASCII,
    MARKDOWN,
    Align,
    Column,
    render_table,
)

ROWS = [
    {"name": "alpha", "score": 94},
    {"name": "beta", "score": 7},
]


def _cols():
    return [
        Column("name", "Name"),
        Column("score", "Score", Align.RIGHT),
    ]


class TestHappyPaths(unittest.TestCase):
    def test_ascii_grid_layout(self) -> None:
        expected = "\n".join(
            [
                "+-------+-------+",
                "| Name  | Score |",
                "+-------+-------+",
                "| alpha |    94 |",
                "| beta  |     7 |",
                "+-------+-------+",
            ]
        )
        self.assertEqual(render_table(ROWS, _cols()), expected)

    def test_markdown_layout_with_alignment_markers(self) -> None:
        columns = [
            Column("name", "Name", Align.LEFT),
            Column("score", "Score", Align.RIGHT),
            Column("grade", "Grade", Align.CENTER),
        ]
        rows = [{"name": "alpha", "score": 94, "grade": "A"}]
        expected = "\n".join(
            [
                "| Name  | Score | Grade |",
                "| :---- | ----: | :---: |",
                "| alpha |    94 |   A   |",
            ]
        )
        self.assertEqual(render_table(rows, columns, style=MARKDOWN), expected)

    def test_center_alignment_puts_extra_space_on_the_right(self) -> None:
        columns = [Column("v", "Value", Align.CENTER)]
        lines = render_table([{"v": "ab"}], columns).splitlines()
        self.assertEqual(lines[1], "| Value |")
        self.assertEqual(lines[3], "|  ab   |")

    def test_rows_keep_input_order_by_default(self) -> None:
        rows = [{"name": "zeta", "score": 1}, {"name": "alpha", "score": 2}]
        lines = render_table(rows, _cols()).splitlines()
        self.assertTrue(lines[3].startswith("| zeta"))
        self.assertTrue(lines[4].startswith("| alpha"))

    def test_sort_by_is_stable_and_deterministic(self) -> None:
        rows = [
            {"name": "b", "score": 2},
            {"name": "a", "score": 2},
            {"name": "c", "score": 1},
        ]
        out = render_table(rows, _cols(), sort_by="score")
        self.assertEqual(out, render_table(rows, _cols(), sort_by="score"))
        lines = out.splitlines()
        self.assertTrue(lines[3].startswith("| c"))
        self.assertTrue(lines[4].startswith("| b"))
        self.assertTrue(lines[5].startswith("| a"))

    def test_none_renders_as_empty_cell(self) -> None:
        out = render_table([{"name": None, "score": 3}], _cols())
        self.assertIn("|      |     3 |", out)

    def test_bool_int_float_and_str_values(self) -> None:
        columns = [Column("v", "V")]
        for value, text in ((True, "True"), (-12, "-12"), (2.5, "2.5"), ("x", "x")):
            with self.subTest(value=value):
                out = render_table([{"v": value}], columns)
                self.assertIn(f"| {text}", out)

    def test_huge_int_is_rendered_without_float_conversion(self) -> None:
        big = 10 ** 40
        out = render_table([{"v": big}], [Column("v", "V")])
        self.assertIn(str(big), out)


class TestEmptyAndBoundaryInputs(unittest.TestCase):
    def test_no_rows_renders_header_only(self) -> None:
        expected = "\n".join(
            ["+------+-------+", "| Name | Score |", "+------+-------+", "+------+-------+"]
        )
        self.assertEqual(render_table([], _cols()), expected)

    def test_no_rows_markdown(self) -> None:
        out = render_table((), [Column("v", "Value")], style=MARKDOWN)
        self.assertEqual(out, "| Value |\n| :---- |")

    def test_empty_string_cell_gets_minimum_width(self) -> None:
        out = render_table([{"v": ""}], [Column("v", "V")])
        self.assertEqual(out.splitlines()[1], "| V |")

    def test_max_width_truncates_with_ellipsis(self) -> None:
        columns = [Column("v", "V", max_width=6)]
        out = render_table([{"v": "abcdefghij"}, {"v": "abc"}], columns)
        lines = out.splitlines()
        self.assertEqual(lines[3], "| abc... |")
        self.assertEqual(lines[4], "| abc    |")

    def test_max_width_equal_to_minimum_keeps_only_ellipsis(self) -> None:
        columns = [Column("v", "V", max_width=3)]
        self.assertEqual(render_table([{"v": "abcdef"}], columns).splitlines()[3], "| ... |")

    def test_text_exactly_at_max_width_is_not_truncated(self) -> None:
        columns = [Column("v", "V", max_width=5)]
        self.assertEqual(render_table([{"v": "abcde"}], columns).splitlines()[3], "| abcde |")

    def test_truncated_header_respects_max_width(self) -> None:
        columns = [Column("v", "Long header", max_width=4)]
        self.assertEqual(render_table([], columns).splitlines()[1], "| L... |")

    def test_single_column_single_row(self) -> None:
        out = render_table([{"v": "x"}], [Column("v", "V")])
        self.assertEqual(len(out.splitlines()), 5)

    def test_tabs_and_newlines_become_spaces(self) -> None:
        out = render_table([{"v": "a\tb\nc"}], [Column("v", "V")])
        self.assertEqual(out.splitlines()[3], "| a b c |")


class TestEscaping(unittest.TestCase):
    def test_markdown_escapes_pipe_and_backslash(self) -> None:
        out = render_table([{"v": "a|b\\c"}], [Column("v", "V")], style=MARKDOWN)
        self.assertEqual(out.splitlines()[2], "| a\\|b\\\\c |")

    def test_markdown_truncation_never_splits_an_escape(self) -> None:
        out = render_table([{"v": "ab|cdef"}], [Column("v", "V", max_width=5)], style=MARKDOWN)
        self.assertEqual(out.splitlines()[2], "| ab... |")
        # "\\|" is a two-character token; it is dropped whole rather than cut in half.
        out = render_table([{"v": "a|bcdef"}], [Column("v", "V", max_width=5)], style=MARKDOWN)
        self.assertEqual(out.splitlines()[2], "| a...  |")

    def test_ascii_does_not_escape_pipes(self) -> None:
        out = render_table([{"v": "a|b"}], [Column("v", "V")])
        self.assertEqual(out.splitlines()[3], "| a|b |")

    def test_unicode_text_is_kept(self) -> None:
        out = render_table([{"v": "ok ✓"}], [Column("v", "V")])
        self.assertEqual(out.splitlines()[3], "| ok ✓ |")

    def test_rejects_control_characters(self) -> None:
        for text in ("a\x00b", "\x1b[31m", "x\x7fz", "\x85"):
            with self.subTest(text=repr(text)):
                with self.assertRaises(ValueError):
                    render_table([{"v": text}], [Column("v", "V")])

    def test_rejects_lone_surrogate(self) -> None:
        with self.assertRaises(ValueError):
            render_table([{"v": "\ud800"}], [Column("v", "V")])


class TestColumnValidation(unittest.TestCase):
    def test_rejects_empty_key_or_header(self) -> None:
        with self.assertRaises(ValueError):
            Column("", "H")
        with self.assertRaises(ValueError):
            Column("k", "")

    def test_rejects_non_string_key_or_header(self) -> None:
        with self.assertRaises(ValueError):
            Column(1, "H")  # type: ignore[arg-type]
        with self.assertRaises(ValueError):
            Column("k", None)  # type: ignore[arg-type]

    def test_rejects_bad_align(self) -> None:
        with self.assertRaises(TypeError):
            Column("k", "H", "left")  # type: ignore[arg-type]

    def test_rejects_bool_and_small_max_width(self) -> None:
        with self.assertRaises(TypeError):
            Column("k", "H", max_width=True)  # type: ignore[arg-type]
        with self.assertRaises(TypeError):
            Column("k", "H", max_width=5.0)  # type: ignore[arg-type]
        for width in (0, 2, -1):
            with self.subTest(width=width):
                with self.assertRaises(ValueError):
                    Column("k", "H", max_width=width)

    def test_rejects_huge_max_width_without_overflow(self) -> None:
        self.assertEqual(Column("k", "H", max_width=10 ** 30).max_width, 10 ** 30)

    def test_column_is_frozen(self) -> None:
        column = Column("k", "H")
        with self.assertRaises(Exception):
            column.key = "other"  # type: ignore[misc]


class TestRenderValidation(unittest.TestCase):
    def test_rejects_empty_columns(self) -> None:
        with self.assertRaises(ValueError):
            render_table([], [])

    def test_rejects_non_sequence_columns(self) -> None:
        with self.assertRaises(TypeError):
            render_table([], None)  # type: ignore[arg-type]
        with self.assertRaises(TypeError):
            render_table([], "name")  # type: ignore[arg-type]

    def test_rejects_non_column_entries(self) -> None:
        with self.assertRaises(TypeError):
            render_table([], [("name", "Name")])  # type: ignore[list-item]

    def test_rejects_duplicate_column_keys(self) -> None:
        with self.assertRaises(ValueError):
            render_table([], [Column("k", "A"), Column("k", "B")])

    def test_rejects_non_sequence_rows(self) -> None:
        with self.assertRaises(TypeError):
            render_table(None, _cols())  # type: ignore[arg-type]
        with self.assertRaises(TypeError):
            render_table({"name": "x", "score": 1}, _cols())  # type: ignore[arg-type]
        with self.assertRaises(TypeError):
            render_table("abc", _cols())  # type: ignore[arg-type]

    def test_rejects_non_mapping_record(self) -> None:
        with self.assertRaises(TypeError):
            render_table([["alpha", 1]], _cols())  # type: ignore[list-item]

    def test_rejects_missing_key(self) -> None:
        with self.assertRaises(ValueError):
            render_table([{"name": "a"}], _cols())

    def test_rejects_unexpected_key_even_if_unused(self) -> None:
        with self.assertRaises(ValueError):
            render_table([{"name": "a", "score": 1, "extra": 2}], _cols())

    def test_rejects_non_string_record_key(self) -> None:
        with self.assertRaises(ValueError):
            render_table([{"name": "a", "score": 1, 3: "x"}], _cols())

    def test_rejects_unsupported_value_types(self) -> None:
        for value in ([1], ["a"], {"a": 1}, (1,), object(), {1}):
            with self.subTest(value=value):
                with self.assertRaises(TypeError):
                    render_table([{"v": value}], [Column("v", "V")])

    def test_rejects_non_finite_floats(self) -> None:
        for value in (math.nan, math.inf, -math.inf):
            with self.subTest(value=value):
                with self.assertRaises(ValueError):
                    render_table([{"v": value}], [Column("v", "V")])

    def test_rejects_unknown_style(self) -> None:
        with self.assertRaises(ValueError):
            render_table([], _cols(), style="html")
        with self.assertRaises(TypeError):
            render_table([], _cols(), style=None)  # type: ignore[arg-type]

    def test_rejects_bad_sort_by(self) -> None:
        with self.assertRaises(ValueError):
            render_table(ROWS, _cols(), sort_by="missing")
        with self.assertRaises(TypeError):
            render_table(ROWS, _cols(), sort_by=0)  # type: ignore[arg-type]

    def test_style_constants(self) -> None:
        self.assertEqual(ASCII, "ascii")
        self.assertEqual(MARKDOWN, "markdown")


if __name__ == "__main__":
    unittest.main()
