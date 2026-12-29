import math
import unittest
from dataclasses import FrozenInstanceError

from repo_ready.d29a_table_align_075 import (
    ALIGNMENTS,
    STYLES,
    Column,
    escape_cell,
    render_table,
)


class TestHappyPath(unittest.TestCase):
    def test_ascii_table_layout(self) -> None:
        rows = [{"name": "alpha", "n": 1}, {"name": "b", "n": 22}]
        self.assertEqual(
            render_table(rows),
            "\n".join(
                [
                    "+-------+----+",
                    "| name  | n  |",
                    "+-------+----+",
                    "| alpha | 1  |",
                    "| b     | 22 |",
                    "+-------+----+",
                ]
            ),
        )

    def test_markdown_table_layout(self) -> None:
        rows = [{"name": "alpha", "n": 1}]
        self.assertEqual(
            render_table(rows, style="markdown"),
            "| name  | n |\n| :---- | :-- |\n| alpha | 1 |",
        )

    def test_explicit_columns_control_order_and_headers(self) -> None:
        rows = [{"a": "x", "b": "y", "extra": "ignored"}]
        out = render_table(rows, [Column("b", header="Second"), Column("a")], style="markdown")
        self.assertEqual(out.splitlines()[0], "| Second | a |")
        self.assertNotIn("extra", out)

    def test_header_defaults_to_key(self) -> None:
        self.assertEqual(Column("k").header, None)
        self.assertIn("| k |", render_table([{"k": 1}], style="markdown"))

    def test_value_formatting(self) -> None:
        rows = [{"s": "t", "i": 7, "f": 2.5, "b": True, "n": None, "f2": False}]
        out = render_table(rows, style="markdown")
        self.assertIn("| t | 7 | 2.5 | true |", out)
        self.assertIn("false", out)

    def test_missing_key_renders_empty_cell(self) -> None:
        out = render_table([{"a": 1, "b": 2}, {"a": 3}], [Column("a"), Column("b")], style="markdown")
        self.assertEqual(out.splitlines()[-1], "| 3 |   |")

    def test_empty_string_cell_is_allowed(self) -> None:
        self.assertEqual(render_table([{"a": ""}], style="markdown").splitlines()[2], "|   |")


class TestAlignment(unittest.TestCase):
    def test_right_alignment(self) -> None:
        out = render_table([{"n": 5}, {"n": 100}], [Column("n", align="right")])
        self.assertEqual(out.splitlines()[3], "|   5 |")
        self.assertEqual(out.splitlines()[4], "| 100 |")

    def test_center_alignment_puts_extra_space_on_right(self) -> None:
        out = render_table([{"c": "ab"}], [Column("c", header="xxxxx", align="center")])
        self.assertEqual(out.splitlines()[3], "|  ab   |")

    def test_markdown_separator_per_alignment(self) -> None:
        cols = [Column("a", align="left"), Column("b", align="right"), Column("c", align="center")]
        out = render_table([{"a": "1", "b": "2", "c": "3"}], cols, style="markdown")
        self.assertEqual(out.splitlines()[1], "| :-- | --: | :-: |")

    def test_every_alignment_is_accepted(self) -> None:
        for align in ALIGNMENTS:
            Column("k", align=align)

    def test_column_is_frozen(self) -> None:
        col = Column("k")
        with self.assertRaises(FrozenInstanceError):
            col.key = "other"  # type: ignore[misc]


class TestTruncation(unittest.TestCase):
    def test_truncates_with_ellipsis(self) -> None:
        out = render_table([{"t": "abcdefghij"}], [Column("t", max_width=6)], style="markdown")
        self.assertEqual(out.splitlines()[2], "| abc... |")

    def test_no_truncation_at_exact_width(self) -> None:
        out = render_table([{"t": "abcdef"}], [Column("t", max_width=6)], style="markdown")
        self.assertEqual(out.splitlines()[2], "| abcdef |")

    def test_width_one_to_three_has_no_ellipsis(self) -> None:
        for width in (1, 2, 3):
            out = render_table([{"t": "abcdef"}], [Column("t", max_width=width)], style="markdown")
            cell = out.splitlines()[2][2:-2]
            self.assertEqual(cell, "abcdef"[:width])

    def test_width_four_keeps_one_char_and_ellipsis(self) -> None:
        out = render_table([{"t": "abcdef"}], [Column("t", max_width=4)], style="markdown")
        self.assertEqual(out.splitlines()[2], "| a... |")

    def test_header_is_truncated_too(self) -> None:
        out = render_table([{"t": 1}], [Column("t", header="longheader", max_width=5)], style="markdown")
        self.assertEqual(out.splitlines()[0], "| lo... |")

    def test_truncation_never_splits_escape_sequence(self) -> None:
        # "a|bcdef" escapes to a\|bcdef; budget 3 keeps "a\|" whole.
        out = render_table([{"t": "a|bcdef"}], [Column("t", max_width=6)], style="markdown")
        self.assertEqual(out.splitlines()[2], "| a\\|... |")

    def test_widths_are_measured_after_truncation(self) -> None:
        out = render_table([{"t": "abcdefgh"}, {"t": "x"}], [Column("t", max_width=4)])
        self.assertEqual(len(set(len(line) for line in out.splitlines())), 1)


class TestEscaping(unittest.TestCase):
    def test_markdown_pipe_and_backslash_escaped(self) -> None:
        self.assertEqual(escape_cell("a|b\\c"), "a\\|b\\\\c")

    def test_ascii_keeps_pipe_and_backslash(self) -> None:
        self.assertEqual(escape_cell("a|b\\c", style="ascii"), "a|b\\c")

    def test_control_characters_become_spaces(self) -> None:
        self.assertEqual(escape_cell("a\nb\tc\rd\x7fe\x01f", style="ascii"), "a b c d e f")

    def test_newline_does_not_break_table_rows(self) -> None:
        out = render_table([{"t": "line1\nline2"}], style="markdown")
        self.assertEqual(len(out.splitlines()), 3)

    def test_pipe_in_cell_does_not_add_column(self) -> None:
        out = render_table([{"t": "x | y"}], style="markdown")
        self.assertEqual(out.splitlines()[2], "| x \\| y |")

    def test_escape_cell_of_none_and_bool(self) -> None:
        self.assertEqual(escape_cell(None), "")
        self.assertEqual(escape_cell(False), "false")

    def test_escape_cell_rejects_bad_style(self) -> None:
        with self.assertRaises(ValueError):
            escape_cell("x", style="html")


class TestOrdering(unittest.TestCase):
    def test_rows_keep_input_order(self) -> None:
        rows = [{"k": "z"}, {"k": "a"}]
        lines = render_table(rows, style="markdown").splitlines()
        self.assertEqual([lines[2], lines[3]], ["| z |", "| a |"])

    def test_inferred_columns_use_first_seen_order(self) -> None:
        out = render_table([{"b": 1}, {"a": 2, "b": 3}], style="markdown")
        self.assertEqual(out.splitlines()[0], "| b | a |")

    def test_repeated_calls_are_identical(self) -> None:
        rows = [{"a": 1, "b": "x"}, {"a": 2, "b": "y"}]
        self.assertEqual(render_table(rows), render_table(rows))

    def test_generator_rows_are_accepted(self) -> None:
        out = render_table(({"a": i} for i in range(2)), style="markdown")
        self.assertEqual(out.splitlines()[-1], "| 1 |")


class TestEdgeCases(unittest.TestCase):
    def test_no_rows_no_columns_returns_empty_string(self) -> None:
        self.assertEqual(render_table([]), "")
        self.assertEqual(render_table([], style="markdown"), "")

    def test_empty_columns_sequence_returns_empty_string(self) -> None:
        self.assertEqual(render_table([{"a": 1}], []), "")

    def test_columns_without_rows_render_header_only(self) -> None:
        out = render_table([], [Column("a", header="A")], style="markdown")
        self.assertEqual(out, "| A |\n| :-- |")

    def test_empty_record_with_columns(self) -> None:
        out = render_table([{}], [Column("a", header="A")], style="markdown")
        self.assertEqual(out.splitlines()[-1], "|   |")

    def test_empty_header_string(self) -> None:
        self.assertEqual(render_table([{"a": 1}], [Column("a", header="")], style="markdown").splitlines()[0], "|   |")

    def test_huge_integer_renders_without_float_conversion(self) -> None:
        big = 10 ** 400
        self.assertIn(str(big), render_table([{"n": big}], style="markdown"))

    def test_negative_zero_and_small_floats(self) -> None:
        out = render_table([{"f": -0.0}, {"f": 1e-300}], style="markdown")
        self.assertIn("| -0.0   |", out)
        self.assertIn("1e-300", out)

    def test_styles_constant(self) -> None:
        self.assertEqual(STYLES, ("ascii", "markdown"))

    def test_every_style_renders_same_row_count(self) -> None:
        rows = [{"a": 1}, {"a": 2}]
        self.assertEqual(len(render_table(rows).splitlines()), 6)
        self.assertEqual(len(render_table(rows, style="markdown").splitlines()), 4)


class TestInvalidInput(unittest.TestCase):
    def test_rows_must_be_iterable_not_str(self) -> None:
        with self.assertRaises(TypeError):
            render_table("abc")

    def test_rows_must_not_be_mapping(self) -> None:
        with self.assertRaises(TypeError):
            render_table({"a": 1})

    def test_rows_none_rejected(self) -> None:
        with self.assertRaises(TypeError):
            render_table(None)

    def test_record_must_be_mapping(self) -> None:
        with self.assertRaises(TypeError):
            render_table([["a", 1]])

    def test_record_key_must_be_str(self) -> None:
        with self.assertRaises(TypeError):
            render_table([{1: "x"}])

    def test_invalid_record_key_rejected_even_when_not_rendered(self) -> None:
        with self.assertRaises(TypeError):
            render_table([{"a": 1, 2: "x"}], [Column("a")])

    def test_list_cell_value_rejected(self) -> None:
        with self.assertRaises(TypeError):
            render_table([{"a": [1, 2]}])

    def test_unrendered_column_value_still_validated(self) -> None:
        with self.assertRaises(TypeError):
            render_table([{"a": 1, "b": {"x": 1}}], [Column("a")])

    def test_set_cell_value_rejected(self) -> None:
        with self.assertRaises(TypeError):
            render_table([{"a": {1}}])

    def test_bytes_cell_value_rejected(self) -> None:
        with self.assertRaises(TypeError):
            render_table([{"a": b"x"}])

    def test_nan_and_inf_rejected(self) -> None:
        for bad in (math.nan, math.inf, -math.inf):
            with self.assertRaises(ValueError):
                render_table([{"a": bad}])

    def test_bad_style_type_and_value(self) -> None:
        with self.assertRaises(TypeError):
            render_table([{"a": 1}], style=None)  # type: ignore[arg-type]
        with self.assertRaises(ValueError):
            render_table([{"a": 1}], style="html")

    def test_columns_must_be_sequence_of_column(self) -> None:
        with self.assertRaises(TypeError):
            render_table([{"a": 1}], "a")  # type: ignore[arg-type]
        with self.assertRaises(TypeError):
            render_table([{"a": 1}], ["a"])  # type: ignore[list-item]

    def test_duplicate_column_keys_rejected(self) -> None:
        with self.assertRaises(ValueError):
            render_table([{"a": 1}], [Column("a"), Column("a", header="again")])

    def test_column_key_must_be_nonempty_str(self) -> None:
        with self.assertRaises(ValueError):
            Column("")
        with self.assertRaises(TypeError):
            Column(1)  # type: ignore[arg-type]

    def test_column_header_type_checked(self) -> None:
        with self.assertRaises(TypeError):
            Column("a", header=3)  # type: ignore[arg-type]

    def test_column_align_checked(self) -> None:
        with self.assertRaises(ValueError):
            Column("a", align="justify")
        with self.assertRaises(TypeError):
            Column("a", align=None)  # type: ignore[arg-type]

    def test_column_max_width_must_be_positive_int(self) -> None:
        with self.assertRaises(ValueError):
            Column("a", max_width=0)
        with self.assertRaises(ValueError):
            Column("a", max_width=-3)
        with self.assertRaises(TypeError):
            Column("a", max_width=True)  # type: ignore[arg-type]
        with self.assertRaises(TypeError):
            Column("a", max_width=2.0)  # type: ignore[arg-type]

    def test_max_width_one_is_allowed(self) -> None:
        self.assertEqual(Column("a", max_width=1).max_width, 1)


if __name__ == "__main__":
    unittest.main()
