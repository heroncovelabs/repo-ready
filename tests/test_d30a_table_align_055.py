import dataclasses
import unittest

from repo_ready.d30a_table_align_055 import (
    Align,
    Column,
    TableStyle,
    render_table,
)

MD = TableStyle.MARKDOWN
ASCII = TableStyle.ASCII


class TestHappyPaths(unittest.TestCase):
    def test_markdown_basic_table(self) -> None:
        out = render_table([{"a": "x", "b": 1}], [Column("a"), Column("b")])
        self.assertEqual(
            out,
            "| a   | b   |\n| :-- | :-- |\n| x   | 1   |",
        )

    def test_ascii_basic_table(self) -> None:
        out = render_table([{"a": "x", "b": 1}], [Column("a"), Column("b")], style=ASCII)
        self.assertEqual(
            out,
            "+-----+-----+\n| a   | b   |\n+-----+-----+\n| x   | 1   |\n+-----+-----+",
        )

    def test_header_defaults_to_key_and_can_be_overridden(self) -> None:
        out = render_table([{"k": "v"}], [Column("k", header="Key")])
        self.assertIn("| Key |", out)

    def test_markdown_alignment_markers(self) -> None:
        out = render_table(
            [{"l": "x", "r": "x", "c": "x", "d": "x"}],
            [
                Column("l", align=Align.LEFT),
                Column("r", align=Align.RIGHT),
                Column("c", align=Align.CENTER),
                Column("d"),
            ],
        )
        self.assertEqual(out.splitlines()[1], "| :-- | --: | :-: | :-- |")

    def test_right_alignment_pads_on_left(self) -> None:
        out = render_table([{"n": 7}, {"n": 100}], [Column("n", align=Align.RIGHT)], style=ASCII)
        self.assertIn("|   7 |", out)
        self.assertIn("| 100 |", out)

    def test_center_alignment_splits_gap_with_extra_on_right(self) -> None:
        out = render_table([{"c": "ab"}, {"c": "abcde"}], [Column("c", align=Align.CENTER)], style=ASCII)
        self.assertIn("|  ab   |", out)

    def test_bool_none_float_and_int_formatting(self) -> None:
        out = render_table(
            [{"b": True, "n": None, "f": 1.5, "i": -3}],
            [Column("b"), Column("n"), Column("f"), Column("i")],
            style=ASCII,
        )
        self.assertIn("| true | ", out)
        self.assertIn("| 1.5 |", out)
        self.assertIn("| -3  |", out)
        self.assertEqual(out.splitlines()[3], "| true |     | 1.5 | -3  |")

    def test_bool_false_renders_false(self) -> None:
        out = render_table([{"b": False}], [Column("b")], style=ASCII)
        self.assertIn("| false |", out)

    def test_no_trailing_newline_and_no_records(self) -> None:
        out = render_table([], [Column("a"), Column("b")])
        self.assertEqual(out, "| a   | b   |\n| :-- | :-- |")
        self.assertFalse(out.endswith("\n"))

    def test_ascii_no_records_has_borders_only(self) -> None:
        out = render_table([], [Column("a")], style=ASCII)
        self.assertEqual(out, "+-----+\n| a   |\n+-----+\n+-----+")

    def test_accepts_generator_of_records(self) -> None:
        gen = ({"a": i} for i in range(2))
        out = render_table(gen, [Column("a")], style=ASCII)
        self.assertEqual(out.count("| "), 3)  # header plus two rows
        self.assertIn("| 1   |", out)

    def test_mapping_record_is_accepted(self) -> None:
        from types import MappingProxyType

        out = render_table([MappingProxyType({"a": "x"})], [Column("a")])
        self.assertIn("| x   |", out)

    def test_minimum_column_width_is_three(self) -> None:
        out = render_table([{"a": "x"}], [Column("a")], style=MD)
        self.assertEqual(out.splitlines()[1], "| :-- |")

    def test_column_dataclass_is_frozen(self) -> None:
        col = Column("a")
        with self.assertRaises(dataclasses.FrozenInstanceError):
            col.key = "b"  # type: ignore[misc]


class TestEscaping(unittest.TestCase):
    def test_markdown_escapes_pipe(self) -> None:
        out = render_table([{"a": "x|y"}], [Column("a")])
        self.assertIn("x\\|y", out)

    def test_ascii_leaves_pipe_alone(self) -> None:
        out = render_table([{"a": "x|y"}], [Column("a")], style=ASCII)
        self.assertIn("x|y", out)

    def test_backslash_escaped_in_both_styles(self) -> None:
        self.assertIn("a\\\\b", render_table([{"a": "a\\b"}], [Column("a")]))
        self.assertIn("a\\\\b", render_table([{"a": "a\\b"}], [Column("a")], style=ASCII))

    def test_newline_is_escaped_so_row_stays_one_line(self) -> None:
        out = render_table([{"a": "x\ny"}], [Column("a")])
        self.assertEqual(len(out.splitlines()), 3)
        self.assertIn("x\\ny", out)

    def test_carriage_return_and_tab_escaped(self) -> None:
        out = render_table([{"a": "p\rq\tr"}], [Column("a")], style=ASCII)
        self.assertIn("p\\rq\\tr", out)

    def test_other_control_characters_become_hex(self) -> None:
        out = render_table([{"a": "\x01\x7f"}], [Column("a")], style=ASCII)
        self.assertIn("\\x01\\x7f", out)

    def test_header_is_escaped_too(self) -> None:
        out = render_table([], [Column("a", header="x|y")])
        self.assertIn("x\\|y", out)

    def test_non_ascii_text_is_kept(self) -> None:
        out = render_table([{"a": "héllo"}], [Column("a")], style=ASCII)
        self.assertIn("| héllo |", out)


class TestTruncation(unittest.TestCase):
    def test_long_cell_is_cut_with_ellipsis(self) -> None:
        out = render_table([{"a": "abcdefghij"}], [Column("a", max_width=6)], style=ASCII)
        self.assertIn("| abc... |", out)

    def test_cell_at_exact_limit_is_not_cut(self) -> None:
        out = render_table([{"a": "abcdef"}], [Column("a", max_width=6)], style=ASCII)
        self.assertIn("| abcdef |", out)

    def test_cell_one_over_limit_is_cut(self) -> None:
        out = render_table([{"a": "abcdefg"}], [Column("a", max_width=6)], style=ASCII)
        self.assertIn("| abc... |", out)

    def test_max_width_three_is_only_ellipsis(self) -> None:
        out = render_table([{"a": "abcdef"}], [Column("a", max_width=3)], style=ASCII)
        self.assertIn("| ... |", out)

    def test_max_width_below_ellipsis_hard_cuts(self) -> None:
        out = render_table([{"a": "abcdef"}], [Column("a", max_width=2)], style=ASCII)
        self.assertIn("| ab  |", out)  # cut to 2, padded to the 3-wide minimum
        self.assertNotIn("...", out)

    def test_max_width_one_hard_cuts(self) -> None:
        out = render_table([{"a": "abcdef"}], [Column("a", max_width=1)], style=ASCII)
        self.assertIn("| a   |", out)
        self.assertNotIn("...", out)

    def test_truncation_never_splits_an_escape(self) -> None:
        # "\n" is two rendered characters; it must be kept whole or dropped whole.
        out = render_table([{"a": "ab\ncd"}], [Column("a", max_width=5)], style=ASCII)
        self.assertIn("| ab... |", out)
        out = render_table([{"a": "a\nbcdefg"}], [Column("a", max_width=5)], style=ASCII)
        self.assertIn("| a... |", out)

    def test_truncation_applies_to_header(self) -> None:
        out = render_table([], [Column("a", header="LongHeading", max_width=5)], style=ASCII)
        self.assertIn("| Lo... |", out)

    def test_truncated_cell_width_respects_cap(self) -> None:
        out = render_table([{"a": "x" * 50}], [Column("a", max_width=8)], style=MD)
        for line in out.splitlines():
            self.assertLessEqual(len(line), len("| ") + 8 + len(" |"))

    def test_width_follows_longest_cell(self) -> None:
        out = render_table([{"a": "x"}, {"a": "wxyz"}], [Column("a")], style=ASCII)
        self.assertIn("| wxyz |", out)


class TestOrdering(unittest.TestCase):
    RECORDS = [
        {"name": "b", "n": 2},
        {"name": "a", "n": 9},
        {"name": "a", "n": 1},
    ]

    def test_default_keeps_input_order(self) -> None:
        out = render_table(self.RECORDS, [Column("name"), Column("n")], style=ASCII)
        rows = [line for line in out.splitlines() if line.startswith("| ")][1:]
        self.assertEqual([r.split("|")[1].strip() for r in rows], ["b", "a", "a"])

    def test_sort_by_multiple_keys(self) -> None:
        out = render_table(self.RECORDS, [Column("name"), Column("n")], style=ASCII, sort_by=["name", "n"])
        rows = [line for line in out.splitlines() if line.startswith("| ")][1:]
        self.assertEqual([r.split("|")[2].strip() for r in rows], ["1", "9", "2"])

    def test_sort_is_stable(self) -> None:
        recs = [{"k": "same", "i": 0}, {"k": "same", "i": 1}]
        out = render_table(recs, [Column("k"), Column("i")], style=ASCII, sort_by=["k"])
        rows = [line for line in out.splitlines() if line.startswith("| ")][1:]
        self.assertEqual([r.split("|")[2].strip() for r in rows], ["0", "1"])

    def test_sort_is_deterministic_across_input_permutations(self) -> None:
        cols = [Column("name"), Column("n")]
        a = render_table(self.RECORDS, cols, sort_by=["name", "n"], style=MD)
        b = render_table(list(reversed(self.RECORDS)), cols, sort_by=["name", "n"], style=MD)
        self.assertEqual(a, b)
        self.assertEqual(a.splitlines()[2], "| a    | 1   |")

    def test_sort_on_none_and_numbers_uses_formatted_text(self) -> None:
        recs = [{"v": 10}, {"v": 9}, {"v": None}]
        out = render_table(recs, [Column("v")], style=ASCII, sort_by=["v"])
        rows = [line for line in out.splitlines() if line.startswith("| ")][1:]
        self.assertEqual([r.split("|")[1].strip() for r in rows], ["", "10", "9"])


class TestInvalidInput(unittest.TestCase):
    def col(self) -> list[Column]:
        return [Column("a")]

    def test_style_must_be_enum(self) -> None:
        with self.assertRaises(TypeError):
            render_table([], self.col(), style="markdown")  # type: ignore[arg-type]

    def test_records_must_not_be_string(self) -> None:
        with self.assertRaises(TypeError):
            render_table("abc", self.col())  # type: ignore[arg-type]

    def test_records_must_not_be_mapping(self) -> None:
        with self.assertRaises(TypeError):
            render_table({"a": 1}, self.col())  # type: ignore[arg-type]

    def test_records_must_be_iterable(self) -> None:
        with self.assertRaises(TypeError):
            render_table(5, self.col())  # type: ignore[arg-type]

    def test_record_must_be_mapping(self) -> None:
        with self.assertRaises(TypeError):
            render_table([["a", 1]], self.col())  # type: ignore[list-item]

    def test_record_field_names_must_be_str(self) -> None:
        with self.assertRaises(TypeError):
            render_table([{1: "x", "a": "y"}], self.col())  # type: ignore[dict-item]

    def test_unused_field_with_bad_value_is_rejected(self) -> None:
        with self.assertRaises(TypeError):
            render_table([{"a": "x", "extra": [1]}], self.col())

    def test_unused_field_with_bad_name_is_rejected(self) -> None:
        with self.assertRaises(TypeError):
            render_table([{"a": "x", 2: "y"}], self.col())  # type: ignore[dict-item]

    def test_missing_column_key_is_value_error(self) -> None:
        with self.assertRaises(ValueError):
            render_table([{"b": "x"}], self.col())

    def test_unsupported_cell_type_is_type_error(self) -> None:
        for bad in ([1], {"x": 1}, b"raw", object(), (1, 2)):
            with self.subTest(bad=bad):
                with self.assertRaises(TypeError):
                    render_table([{"a": bad}], self.col())

    def test_nested_list_cell_is_type_error_not_hash_error(self) -> None:
        with self.assertRaises(TypeError):
            render_table([{"a": [["nested"]]}], self.col())

    def test_nan_and_infinity_rejected(self) -> None:
        for bad in (float("nan"), float("inf"), float("-inf")):
            with self.subTest(bad=bad):
                with self.assertRaises(ValueError):
                    render_table([{"a": bad}], self.col())

    def test_huge_integer_is_value_error_not_overflow(self) -> None:
        with self.assertRaises(ValueError):
            render_table([{"a": 10 ** 5000}], self.col())

    def test_large_but_formattable_integer_is_kept(self) -> None:
        big = 10 ** 100
        out = render_table([{"a": big}], self.col(), style=ASCII)
        self.assertIn(str(big), out)

    def test_columns_must_not_be_string_or_mapping(self) -> None:
        with self.assertRaises(TypeError):
            render_table([], "ab")  # type: ignore[arg-type]
        with self.assertRaises(TypeError):
            render_table([], {"a": 1})  # type: ignore[arg-type]

    def test_columns_must_not_be_none(self) -> None:
        with self.assertRaises(TypeError):
            render_table([], None)  # type: ignore[arg-type]

    def test_columns_must_be_non_empty(self) -> None:
        with self.assertRaises(ValueError):
            render_table([], [])

    def test_columns_must_hold_column(self) -> None:
        with self.assertRaises(TypeError):
            render_table([], ["a"])  # type: ignore[list-item]

    def test_duplicate_column_keys_rejected(self) -> None:
        with self.assertRaises(ValueError):
            render_table([], [Column("a"), Column("a", header="b")])

    def test_sort_by_empty_list_rejected(self) -> None:
        with self.assertRaises(ValueError):
            render_table([], self.col(), sort_by=[])

    def test_sort_by_unknown_column_rejected(self) -> None:
        with self.assertRaises(ValueError):
            render_table([], self.col(), sort_by=["zzz"])

    def test_sort_by_non_str_entry_rejected(self) -> None:
        with self.assertRaises(TypeError):
            render_table([], self.col(), sort_by=[1])  # type: ignore[list-item]

    def test_sort_by_string_rejected(self) -> None:
        with self.assertRaises(TypeError):
            render_table([], self.col(), sort_by="a")  # type: ignore[arg-type]

    def test_bad_record_fails_even_if_earlier_record_ok(self) -> None:
        with self.assertRaises(TypeError):
            render_table([{"a": "ok"}, {"a": object()}], self.col())


class TestColumnValidation(unittest.TestCase):
    def test_key_must_be_str(self) -> None:
        with self.assertRaises(TypeError):
            Column(1)  # type: ignore[arg-type]

    def test_key_must_be_non_empty(self) -> None:
        with self.assertRaises(ValueError):
            Column("")

    def test_header_must_be_str_or_none(self) -> None:
        with self.assertRaises(TypeError):
            Column("a", header=3)  # type: ignore[arg-type]

    def test_align_must_be_enum(self) -> None:
        with self.assertRaises(TypeError):
            Column("a", align="left")  # type: ignore[arg-type]

    def test_max_width_must_be_int(self) -> None:
        with self.assertRaises(TypeError):
            Column("a", max_width="5")  # type: ignore[arg-type]

    def test_max_width_bool_rejected(self) -> None:
        with self.assertRaises(TypeError):
            Column("a", max_width=True)  # type: ignore[arg-type]

    def test_max_width_must_be_positive(self) -> None:
        with self.assertRaises(ValueError):
            Column("a", max_width=0)
        with self.assertRaises(ValueError):
            Column("a", max_width=-4)

    def test_max_width_none_is_unbounded(self) -> None:
        self.assertIsNone(Column("a").max_width)


if __name__ == "__main__":
    unittest.main()
