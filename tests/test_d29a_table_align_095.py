import dataclasses
import unittest

from repo_ready.d29a_table_align_095 import (
    ALIGNMENTS,
    STYLES,
    ColumnSpec,
    TableAlignError,
    escape_cell,
    render_table,
    truncate_cell,
)


class TestRenderAscii(unittest.TestCase):
    def test_basic_ascii_table(self) -> None:
        rows = [{"name": "alpha", "n": 1}, {"name": "be", "n": 22}]
        self.assertEqual(
            render_table(rows, ["name", "n"]),
            "+-------+----+\n"
            "| name  | n  |\n"
            "+-------+----+\n"
            "| alpha | 1  |\n"
            "| be    | 22 |\n"
            "+-------+----+",
        )

    def test_no_trailing_newline(self) -> None:
        self.assertFalse(render_table([{"a": "x"}], ["a"]).endswith("\n"))

    def test_identical_input_gives_identical_output(self) -> None:
        rows = [{"a": "x", "b": 2}, {"a": "y", "b": None}]
        self.assertEqual(render_table(rows), render_table(rows))

    def test_header_defaults_to_key_and_header_override(self) -> None:
        out = render_table([{"k": "v"}], [ColumnSpec("k", header="Key")])
        self.assertEqual(out.splitlines()[1], "| Key |")
        self.assertEqual(render_table([{"k": "v"}], ["k"]).splitlines()[1], "| k |")


class TestRenderMarkdown(unittest.TestCase):
    def test_basic_markdown_table(self) -> None:
        rows = [{"name": "alpha", "n": 1}, {"name": "be", "n": 22}]
        self.assertEqual(
            render_table(rows, ["name", "n"], style="markdown"),
            "| name  | n   |\n"
            "| :---- | :-- |\n"
            "| alpha | 1   |\n"
            "| be    | 22  |",
        )

    def test_short_cells_padded_to_minimum_rule_width(self) -> None:
        out = render_table([{"a": "x"}], ["a"], style="markdown").splitlines()
        self.assertEqual(out[1], "| :-- |")

    def test_pipe_and_backslash_are_escaped(self) -> None:
        out = render_table([{"a": "x|y\\z"}], ["a"], style="markdown")
        self.assertIn("| x\\|y\\\\z |", out)

    def test_ascii_style_does_not_escape_pipes(self) -> None:
        self.assertIn("| x|y |", render_table([{"a": "x|y"}], ["a"]))


class TestAlignment(unittest.TestCase):
    def setUp(self) -> None:
        self.rows = [{"v": "ab"}]

    def test_left_align(self) -> None:
        out = render_table(self.rows, [ColumnSpec("v", "value", "left")])
        self.assertIn("| ab    |", out)

    def test_right_align(self) -> None:
        out = render_table(self.rows, [ColumnSpec("v", "value", "right")])
        self.assertIn("|    ab |", out)

    def test_center_align_puts_extra_space_on_right(self) -> None:
        out = render_table(self.rows, [ColumnSpec("v", "value", "center")])
        self.assertIn("|  ab   |", out)

    def test_markdown_alignment_markers(self) -> None:
        out = render_table(
            [{"a": "1", "b": "2", "c": "3"}],
            [
                ColumnSpec("a", align="left"),
                ColumnSpec("b", align="right"),
                ColumnSpec("c", align="center"),
            ],
            style="markdown",
        ).splitlines()
        self.assertEqual(out[1], "| :-- | --: | :-: |")

    def test_alignment_constants(self) -> None:
        self.assertEqual(ALIGNMENTS, ("left", "right", "center"))
        self.assertEqual(STYLES, ("ascii", "markdown"))


class TestCellValues(unittest.TestCase):
    def test_none_renders_empty(self) -> None:
        self.assertEqual(escape_cell(None), "")

    def test_bool_renders_lowercase(self) -> None:
        self.assertEqual(escape_cell(True), "true")
        self.assertEqual(escape_cell(False), "false")

    def test_int_and_float(self) -> None:
        self.assertEqual(escape_cell(-7), "-7")
        self.assertEqual(escape_cell(2.5), "2.5")

    def test_huge_int_is_allowed(self) -> None:
        self.assertEqual(escape_cell(10**400), "1" + "0" * 400)

    def test_int_subclass_uses_int_value(self) -> None:
        class Odd(int):
            def __str__(self) -> str:
                return "custom"

        self.assertEqual(escape_cell(Odd(5)), "5")

    def test_missing_key_renders_empty_cell(self) -> None:
        out = render_table([{"a": "x"}, {"a": "y", "b": "z"}], ["a", "b"])
        self.assertIn("| x |   |", out)

    def test_control_characters_become_spaces(self) -> None:
        self.assertEqual(escape_cell("a\nb\tc\rd\x7fe"), "a b c d e")

    def test_non_ascii_becomes_question_mark(self) -> None:
        self.assertEqual(escape_cell("caf\u00e9 \u4e2d"), "caf? ?")

    def test_invalid_escape_style_raises(self) -> None:
        with self.assertRaises(TableAlignError):
            escape_cell("x", "html")


class TestTruncation(unittest.TestCase):
    def test_no_change_when_fits_exactly(self) -> None:
        self.assertEqual(truncate_cell("abcd", 4), "abcd")

    def test_ellipsis_when_too_long(self) -> None:
        self.assertEqual(truncate_cell("abcdefgh", 6), "abc...")

    def test_width_four_keeps_one_char_and_ellipsis(self) -> None:
        self.assertEqual(truncate_cell("abcdef", 4), "a...")

    def test_small_widths_cut_without_ellipsis(self) -> None:
        self.assertEqual(truncate_cell("abcdef", 3), "abc")
        self.assertEqual(truncate_cell("abcdef", 1), "a")

    def test_dangling_escape_backslash_dropped(self) -> None:
        self.assertEqual(truncate_cell("ab\\|cdef", 3), "ab")

    def test_paired_escape_backslashes_kept(self) -> None:
        text = "ab" + "\\" * 4 + "cdef"
        self.assertEqual(truncate_cell(text, 9), "ab" + "\\" * 4 + "...")

    def test_column_max_width_truncates(self) -> None:
        out = render_table(
            [{"a": "abcdefgh"}], [ColumnSpec("a", max_width=6)], style="markdown"
        )
        self.assertIn("| abc... |", out)

    def test_global_max_width_applies_to_all_columns(self) -> None:
        out = render_table([{"a": "abcdefgh", "b": "x"}], ["a", "b"], max_width=5)
        self.assertIn("| ab... | x |", out)

    def test_column_max_width_overrides_global(self) -> None:
        out = render_table(
            [{"a": "abcdefgh"}], [ColumnSpec("a", max_width=7)], max_width=4
        )
        self.assertIn("| abcd... |", out)

    def test_truncate_rejects_bad_types(self) -> None:
        with self.assertRaises(TypeError):
            truncate_cell(5, 3)  # type: ignore[arg-type]
        with self.assertRaises(TableAlignError):
            truncate_cell("abc", 0)
        with self.assertRaises(TableAlignError):
            truncate_cell("abc", True)  # type: ignore[arg-type]

    def test_truncated_header(self) -> None:
        out = render_table([{"a": "x"}], [ColumnSpec("a", header="Longheader", max_width=4)])
        self.assertIn("| L... |", out)


class TestColumns(unittest.TestCase):
    def test_columns_default_to_sorted_union_of_keys(self) -> None:
        out = render_table([{"b": 1}, {"a": 2, "c": 3}])
        self.assertEqual(out.splitlines()[1], "| a | b | c |")

    def test_column_order_follows_argument(self) -> None:
        out = render_table([{"a": 1, "b": 2}], ["b", "a"])
        self.assertEqual(out.splitlines()[1], "| b | a |")

    def test_header_only_table_when_no_records(self) -> None:
        self.assertEqual(
            render_table([], ["a"]), "+---+\n| a |\n+---+\n+---+"
        )
        self.assertEqual(
            render_table([], ["a"], style="markdown"), "| a   |\n| :-- |"
        )

    def test_no_records_and_no_columns_raises(self) -> None:
        with self.assertRaises(TableAlignError):
            render_table([])

    def test_empty_columns_list_raises(self) -> None:
        with self.assertRaises(TableAlignError):
            render_table([{"a": 1}], [])

    def test_duplicate_column_key_raises(self) -> None:
        with self.assertRaises(TableAlignError):
            render_table([{"a": 1}], ["a", ColumnSpec("a")])

    def test_columns_must_be_sequence_of_str_or_spec(self) -> None:
        with self.assertRaises(TypeError):
            render_table([{"a": 1}], "a")
        with self.assertRaises(TypeError):
            render_table([{"a": 1}], [1])
        with self.assertRaises(TypeError):
            render_table([{"a": 1}], {"a": 1})

    def test_column_spec_validation(self) -> None:
        with self.assertRaises(TableAlignError):
            ColumnSpec("")
        with self.assertRaises(TableAlignError):
            ColumnSpec(3)  # type: ignore[arg-type]
        with self.assertRaises(TableAlignError):
            ColumnSpec("a", align="justify")
        with self.assertRaises(TableAlignError):
            ColumnSpec("a", header=5)  # type: ignore[arg-type]
        with self.assertRaises(TableAlignError):
            ColumnSpec("a", max_width=0)
        with self.assertRaises(TableAlignError):
            ColumnSpec("a", max_width=2.5)  # type: ignore[arg-type]

    def test_column_spec_is_frozen(self) -> None:
        spec = ColumnSpec("a")
        with self.assertRaises(dataclasses.FrozenInstanceError):
            spec.key = "b"  # type: ignore[misc]


class TestOrdering(unittest.TestCase):
    def test_input_order_kept_without_sort(self) -> None:
        out = render_table([{"a": "b"}, {"a": "a"}], ["a"]).splitlines()
        self.assertEqual([out[3], out[4]], ["| b |", "| a |"])

    def test_sort_by_orders_rows(self) -> None:
        rows = [{"a": "b"}, {"a": "a"}, {"a": "c"}]
        out = render_table(rows, ["a"], sort_by="a").splitlines()
        self.assertEqual([out[3], out[4], out[5]], ["| a |", "| b |", "| c |"])

    def test_sort_is_stable_for_ties(self) -> None:
        rows = [{"k": "same", "i": 1}, {"k": "same", "i": 2}, {"k": "a", "i": 3}]
        out = render_table(rows, ["k", "i"], style="markdown", sort_by="k")
        self.assertEqual(
            out.splitlines()[2:],
            ["| a    | 3   |", "| same | 1   |", "| same | 2   |"],
        )

    def test_sort_by_unknown_column_raises(self) -> None:
        with self.assertRaises(TableAlignError):
            render_table([{"a": 1}], ["a"], sort_by="zz")

    def test_sort_by_must_be_str(self) -> None:
        with self.assertRaises(TypeError):
            render_table([{"a": 1}], ["a"], sort_by=0)  # type: ignore[arg-type]


class TestArgumentValidation(unittest.TestCase):
    def test_style_must_be_known(self) -> None:
        with self.assertRaises(TableAlignError):
            render_table([{"a": 1}], ["a"], style="html")
        with self.assertRaises(TableAlignError):
            render_table([{"a": 1}], ["a"], style=None)  # type: ignore[arg-type]

    def test_max_width_must_be_positive_int(self) -> None:
        for bad in (0, -1, True, 2.0, "5"):
            with self.subTest(bad=bad):
                with self.assertRaises(TableAlignError):
                    render_table([{"a": 1}], ["a"], max_width=bad)  # type: ignore[arg-type]

    def test_records_must_be_iterable_of_mappings(self) -> None:
        with self.assertRaises(TypeError):
            render_table("abc", ["a"])
        with self.assertRaises(TypeError):
            render_table({"a": 1}, ["a"])
        with self.assertRaises(TypeError):
            render_table(5, ["a"])  # type: ignore[arg-type]
        with self.assertRaises(TypeError):
            render_table([["a", 1]], ["a"])  # type: ignore[list-item]

    def test_record_field_names_must_be_str(self) -> None:
        with self.assertRaises(TableAlignError):
            render_table([{1: "x"}], ["a"])  # type: ignore[dict-item]

    def test_unsupported_value_types_raise_type_error(self) -> None:
        for bad in ([1], {"x": 1}, {1}, (1,), b"raw", object()):
            with self.subTest(bad=type(bad).__name__):
                with self.assertRaises(TypeError):
                    render_table([{"a": bad}], ["a"])

    def test_non_finite_floats_raise(self) -> None:
        for bad in (float("nan"), float("inf"), float("-inf")):
            with self.subTest(bad=bad):
                with self.assertRaises(TableAlignError):
                    render_table([{"a": bad}], ["a"])

    def test_unrendered_field_is_still_validated(self) -> None:
        with self.assertRaises(TypeError):
            render_table([{"a": "ok", "hidden": [1]}], ["a"])
        with self.assertRaises(TableAlignError):
            render_table([{"a": "ok", "hidden": float("nan")}], ["a"])

    def test_generator_records_are_accepted(self) -> None:
        out = render_table((r for r in [{"a": 1}]), ["a"])
        self.assertEqual(out.splitlines()[1], "| a |")

    def test_empty_record_list_with_columns_is_valid(self) -> None:
        self.assertIn("| a |", render_table([], ["a"]))


if __name__ == "__main__":
    unittest.main()
