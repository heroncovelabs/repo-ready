import unittest

from repo_ready.d29a_table_align_005 import (
    ELLIPSIS,
    Column,
    format_table,
)


class TestColumn(unittest.TestCase):
    def test_defaults(self) -> None:
        col = Column("name", "Name")
        self.assertEqual(col.align, "left")
        self.assertIsNone(col.max_width)

    def test_rejects_non_str_key(self) -> None:
        with self.assertRaises(TypeError):
            Column(1, "Name")  # type: ignore[arg-type]

    def test_rejects_empty_key(self) -> None:
        with self.assertRaises(ValueError):
            Column("", "Name")

    def test_rejects_non_str_header(self) -> None:
        with self.assertRaises(TypeError):
            Column("name", None)  # type: ignore[arg-type]

    def test_rejects_empty_header(self) -> None:
        with self.assertRaises(ValueError):
            Column("name", "")

    def test_rejects_non_str_align(self) -> None:
        with self.assertRaises(TypeError):
            Column("name", "Name", align=["left"])  # type: ignore[arg-type]

    def test_rejects_unknown_align(self) -> None:
        with self.assertRaises(ValueError):
            Column("name", "Name", align="justify")

    def test_rejects_bool_max_width(self) -> None:
        with self.assertRaises(TypeError):
            Column("name", "Name", max_width=True)

    def test_rejects_float_max_width(self) -> None:
        with self.assertRaises(TypeError):
            Column("name", "Name", max_width=5.0)  # type: ignore[arg-type]

    def test_rejects_too_small_max_width(self) -> None:
        with self.assertRaises(ValueError):
            Column("name", "Name", max_width=3)

    def test_accepts_minimum_max_width(self) -> None:
        self.assertEqual(Column("name", "Name", max_width=4).max_width, 4)


class TestAsciiHappyPath(unittest.TestCase):
    def test_basic_table(self) -> None:
        cols = [Column("name", "Name"), Column("score", "Score", align="right")]
        recs = [{"name": "alpha", "score": 94}, {"name": "b", "score": 7}]
        expected = "\n".join(
            [
                "+-------+-------+",
                "| Name  | Score |",
                "+=======+=======+",
                "| alpha |    94 |",
                "| b     |     7 |",
                "+-------+-------+",
            ]
        )
        self.assertEqual(format_table(recs, cols), expected)

    def test_center_alignment(self) -> None:
        cols = [Column("v", "Value", align="center")]
        out = format_table([{"v": "ab"}], cols)
        self.assertEqual(out.splitlines()[3], "|  ab   |")

    def test_center_odd_gap_puts_extra_space_on_right(self) -> None:
        cols = [Column("v", "Value", align="center")]
        out = format_table([{"v": "a"}], cols)
        # width 5, text 1 char: gap 4 -> 2 left, 2 right
        self.assertEqual(out.splitlines()[3], "|   a   |")

    def test_bool_none_and_numbers(self) -> None:
        cols = [Column("a", "A"), Column("b", "B"), Column("c", "C"), Column("d", "D")]
        recs = [{"a": True, "b": False, "c": None, "d": 1.5}]
        out = format_table(recs, cols)
        self.assertIn("true", out)
        self.assertIn("false", out)
        self.assertIn("1.5", out)

    def test_negative_int_and_float_repr(self) -> None:
        cols = [Column("v", "V")]
        out = format_table([{"v": -3}, {"v": 0.1}], cols)
        self.assertIn("-3", out)
        self.assertIn("0.1", out)

    def test_header_wider_than_cells(self) -> None:
        cols = [Column("v", "Long header")]
        out = format_table([{"v": "x"}], cols).splitlines()
        self.assertEqual(out[0], "+-------------+")
        self.assertEqual(out[1], "| Long header |")

    def test_output_has_no_trailing_newline(self) -> None:
        out = format_table([{"v": "x"}], [Column("v", "V")])
        self.assertFalse(out.endswith("\n"))

    def test_output_is_ascii_only(self) -> None:
        out = format_table([{"v": "x"}], [Column("v", "V")])
        self.assertTrue(out.isascii())


class TestMarkdownHappyPath(unittest.TestCase):
    def test_alignment_separators(self) -> None:
        cols = [
            Column("l", "L"),
            Column("r", "R", align="right"),
            Column("c", "C", align="center"),
        ]
        out = format_table([{"l": "x", "r": "y", "c": "z"}], cols, style="markdown")
        lines = out.splitlines()
        self.assertEqual(lines[1], "| :-- | --: | :-: |")
        self.assertEqual(lines[0], "| L   | R   | C   |")
        self.assertEqual(lines[2], "| x   |   y |  z  |")

    def test_empty_records_header_only(self) -> None:
        out = format_table([], [Column("v", "Value")], style="markdown")
        self.assertEqual(out.splitlines(), ["| Value |", "| :---- |"])

    def test_empty_records_markdown_header_has_no_rows(self) -> None:
        out = format_table([], [Column("v", "V"), Column("w", "W")], style="markdown")
        self.assertEqual(len(out.splitlines()), 2)

    def test_pipe_and_backslash_are_escaped(self) -> None:
        out = format_table([{"v": "a|b\\c"}], [Column("v", "V")], style="markdown")
        self.assertIn("a\\|b\\\\c", out)

    def test_header_pipe_is_escaped(self) -> None:
        out = format_table([], [Column("v", "a|b")], style="markdown")
        self.assertEqual(out.splitlines()[0], "| a\\|b |")


class TestEscapingAndNormalisation(unittest.TestCase):
    def test_newline_and_tab_become_spaces(self) -> None:
        out = format_table([{"v": "a\nb\tc\rd"}], [Column("v", "V")])
        self.assertIn("a b c d", out)

    def test_non_ascii_rejected_in_ascii_style(self) -> None:
        with self.assertRaises(ValueError):
            format_table([{"v": "café"}], [Column("v", "V")])

    def test_non_ascii_allowed_in_markdown(self) -> None:
        out = format_table([{"v": "café"}], [Column("v", "V")], style="markdown")
        self.assertIn("café", out)

    def test_control_character_rejected(self) -> None:
        with self.assertRaises(ValueError):
            format_table([{"v": "a\x00b"}], [Column("v", "V")])

    def test_escape_char_rejected(self) -> None:
        with self.assertRaises(ValueError):
            format_table([{"v": "a\x1bb"}], [Column("v", "V")], style="markdown")

    def test_surrogate_rejected(self) -> None:
        with self.assertRaises(ValueError):
            format_table([{"v": "a\ud800"}], [Column("v", "V")], style="markdown")

    def test_control_character_in_header_rejected(self) -> None:
        with self.assertRaises(ValueError):
            format_table([], [Column("v", "a\x07")])


class TestTruncation(unittest.TestCase):
    def test_truncates_with_ellipsis(self) -> None:
        cols = [Column("v", "V", max_width=8)]
        out = format_table([{"v": "abcdefghijkl"}], cols).splitlines()
        self.assertEqual(out[3], "| abcde... |")

    def test_no_truncation_at_exact_width(self) -> None:
        cols = [Column("v", "V", max_width=5)]
        out = format_table([{"v": "abcde"}], cols).splitlines()
        self.assertIn("abcde", out[3])
        self.assertNotIn(ELLIPSIS, out[3])

    def test_minimum_width_keeps_one_char(self) -> None:
        cols = [Column("v", "V", max_width=4)]
        out = format_table([{"v": "abcdef"}], cols).splitlines()
        self.assertIn("| a... |", out[3])

    def test_truncation_never_splits_escape(self) -> None:
        cols = [Column("v", "V", max_width=6)]
        out = format_table([{"v": "ab|cdefgh"}], cols, style="markdown")
        self.assertEqual(out.splitlines()[2], "| ab... |")

    def test_whole_escape_kept_when_it_fits(self) -> None:
        cols = [Column("v", "V", max_width=7)]
        out = format_table([{"v": "a|bcdefgh"}], cols, style="markdown")
        self.assertEqual(out.splitlines()[2], "| a\\|b... |")

    def test_truncation_applies_to_header(self) -> None:
        cols = [Column("v", "A very long header", max_width=6)]
        out = format_table([], cols).splitlines()
        self.assertEqual(out[1], "| A v... |")

    def test_width_is_computed_after_truncation(self) -> None:
        cols = [Column("v", "V", max_width=5)]
        out = format_table([{"v": "abcdefgh"}, {"v": "x"}], cols).splitlines()
        self.assertEqual(out[0], "+-------+")


class TestOrdering(unittest.TestCase):
    def test_input_order_kept_by_default(self) -> None:
        cols = [Column("v", "V")]
        out = format_table([{"v": "b"}, {"v": "a"}], cols).splitlines()
        self.assertEqual(out[3], "| b |")
        self.assertEqual(out[4], "| a |")

    def test_sort_by_single_key(self) -> None:
        cols = [Column("v", "V")]
        out = format_table([{"v": "b"}, {"v": "a"}], cols, sort_by=["v"]).splitlines()
        self.assertEqual(out[3], "| a |")
        self.assertEqual(out[4], "| b |")

    def test_sort_by_priority_and_stable_ties(self) -> None:
        cols = [Column("g", "G"), Column("n", "N")]
        recs = [
            {"g": "y", "n": "1"},
            {"g": "x", "n": "2"},
            {"g": "x", "n": "1"},
        ]
        out = format_table(recs, cols, sort_by=["g"]).splitlines()
        self.assertEqual(out[3], "| x | 2 |")
        self.assertEqual(out[4], "| x | 1 |")
        self.assertEqual(out[5], "| y | 1 |")

    def test_sort_is_deterministic(self) -> None:
        cols = [Column("v", "V")]
        recs = [{"v": str(i)} for i in (3, 1, 2)]
        self.assertEqual(
            format_table(recs, cols, sort_by=["v"]),
            format_table(list(reversed(recs)), cols, sort_by=["v"]),
        )

    def test_sort_by_unknown_key_rejected(self) -> None:
        with self.assertRaises(ValueError):
            format_table([], [Column("v", "V")], sort_by=["zz"])

    def test_sort_by_repeated_key_rejected(self) -> None:
        with self.assertRaises(ValueError):
            format_table([], [Column("v", "V")], sort_by=["v", "v"])

    def test_sort_by_non_str_rejected(self) -> None:
        with self.assertRaises(TypeError):
            format_table([], [Column("v", "V")], sort_by=[0])  # type: ignore[list-item]

    def test_sort_by_str_rejected(self) -> None:
        with self.assertRaises(TypeError):
            format_table([], [Column("v", "V")], sort_by="v")  # type: ignore[arg-type]


class TestEmptyAndBoundaryInputs(unittest.TestCase):
    def test_empty_records_ascii(self) -> None:
        out = format_table([], [Column("v", "V")])
        self.assertEqual(out, "+---+\n| V |\n+===+\n+---+")

    def test_empty_string_cell_is_empty(self) -> None:
        out = format_table([{"v": ""}], [Column("v", "V")]).splitlines()
        self.assertEqual(out[3], "|   |")

    def test_large_int_renders(self) -> None:
        out = format_table([{"v": 10**30}], [Column("v", "V")])
        self.assertIn(str(10**30), out)

    def test_very_large_int_rejected_cleanly(self) -> None:
        with self.assertRaises(ValueError):
            format_table([{"v": 10**5000}], [Column("v", "V")])

    def test_large_float_renders(self) -> None:
        out = format_table([{"v": 1e308}], [Column("v", "V")])
        self.assertIn("1e+308", out)

    def test_zero_is_not_treated_as_missing(self) -> None:
        out = format_table([{"v": 0}], [Column("v", "V")]).splitlines()
        self.assertEqual(out[3], "| 0 |")

    def test_false_is_not_treated_as_missing(self) -> None:
        out = format_table([{"v": False}], [Column("v", "V")]).splitlines()
        self.assertEqual(out[3], "| false |")

    def test_repeated_calls_identical(self) -> None:
        cols = [Column("v", "V")]
        recs = [{"v": "x"}]
        self.assertEqual(format_table(recs, cols), format_table(recs, cols))


class TestInvalidInputs(unittest.TestCase):
    cols = [Column("v", "V")]

    def test_columns_must_be_sequence(self) -> None:
        with self.assertRaises(TypeError):
            format_table([], "v")  # type: ignore[arg-type]
        with self.assertRaises(TypeError):
            format_table([], None)  # type: ignore[arg-type]

    def test_columns_must_not_be_empty(self) -> None:
        with self.assertRaises(ValueError):
            format_table([], [])

    def test_columns_must_be_column_instances(self) -> None:
        with self.assertRaises(TypeError):
            format_table([], [("v", "V")])  # type: ignore[list-item]

    def test_duplicate_column_keys_rejected(self) -> None:
        with self.assertRaises(ValueError):
            format_table([], [Column("v", "A"), Column("v", "B")])

    def test_style_must_be_str(self) -> None:
        with self.assertRaises(TypeError):
            format_table([], self.cols, style=None)  # type: ignore[arg-type]

    def test_unknown_style_rejected(self) -> None:
        with self.assertRaises(ValueError):
            format_table([], self.cols, style="html")

    def test_records_must_be_sequence(self) -> None:
        with self.assertRaises(TypeError):
            format_table({"v": "x"}, self.cols)  # type: ignore[arg-type]
        with self.assertRaises(TypeError):
            format_table("abc", self.cols)  # type: ignore[arg-type]

    def test_record_must_be_mapping(self) -> None:
        with self.assertRaises(TypeError):
            format_table(["x"], self.cols)  # type: ignore[list-item]

    def test_record_with_non_str_key_rejected(self) -> None:
        with self.assertRaises(TypeError):
            format_table([{1: "x", "v": "y"}], self.cols)  # type: ignore[dict-item]

    def test_missing_key_rejected(self) -> None:
        with self.assertRaises(ValueError):
            format_table([{"other": "x"}], self.cols)

    def test_unknown_extra_key_rejected_even_if_harmless(self) -> None:
        with self.assertRaises(ValueError):
            format_table([{"v": "x", "extra": 1}], self.cols)

    def test_list_value_rejected(self) -> None:
        with self.assertRaises(TypeError):
            format_table([{"v": ["a"]}], self.cols)

    def test_set_value_rejected(self) -> None:
        with self.assertRaises(TypeError):
            format_table([{"v": {"a"}}], self.cols)

    def test_dict_value_rejected(self) -> None:
        with self.assertRaises(TypeError):
            format_table([{"v": {"a": 1}}], self.cols)

    def test_nan_rejected(self) -> None:
        with self.assertRaises(ValueError):
            format_table([{"v": float("nan")}], self.cols)

    def test_infinity_rejected(self) -> None:
        with self.assertRaises(ValueError):
            format_table([{"v": float("inf")}], self.cols)

    def test_bad_record_after_good_one_rejected(self) -> None:
        with self.assertRaises(TypeError):
            format_table([{"v": "ok"}, {"v": object()}], self.cols)

    def test_unused_column_value_still_validated(self) -> None:
        cols = [Column("v", "V")]
        with self.assertRaises(TypeError):
            format_table([{"v": [1]}], cols)


if __name__ == "__main__":
    unittest.main()
