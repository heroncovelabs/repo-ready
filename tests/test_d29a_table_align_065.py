import dataclasses
import unittest

from repo_ready.d29a_table_align_065 import (
    ALIGNMENTS,
    ELLIPSIS,
    STYLES,
    Column,
    render_table,
)


def _cols(*specs):
    return [Column(*spec) if isinstance(spec, tuple) else spec for spec in specs]


class TestColumn(unittest.TestCase):
    def test_defaults(self) -> None:
        col = Column("k", "Header")
        self.assertEqual(col.align, "left")
        self.assertIsNone(col.max_width)

    def test_is_frozen(self) -> None:
        col = Column("k", "Header")
        with self.assertRaises(dataclasses.FrozenInstanceError):
            col.key = "other"  # type: ignore[misc]

    def test_rejects_non_str_key(self) -> None:
        with self.assertRaises(TypeError):
            Column(1, "H")  # type: ignore[arg-type]

    def test_rejects_empty_key(self) -> None:
        with self.assertRaises(ValueError):
            Column("", "H")

    def test_rejects_non_str_header(self) -> None:
        with self.assertRaises(TypeError):
            Column("k", None)  # type: ignore[arg-type]

    def test_rejects_empty_header(self) -> None:
        with self.assertRaises(ValueError):
            Column("k", "")

    def test_rejects_non_str_align(self) -> None:
        with self.assertRaises(TypeError):
            Column("k", "H", align=["left"])  # type: ignore[arg-type]

    def test_rejects_unknown_align(self) -> None:
        with self.assertRaises(ValueError):
            Column("k", "H", align="justify")  # type: ignore[arg-type]

    def test_rejects_bool_max_width(self) -> None:
        with self.assertRaises(TypeError):
            Column("k", "H", max_width=True)  # type: ignore[arg-type]

    def test_rejects_float_max_width(self) -> None:
        with self.assertRaises(TypeError):
            Column("k", "H", max_width=3.0)  # type: ignore[arg-type]

    def test_rejects_zero_max_width(self) -> None:
        with self.assertRaises(ValueError):
            Column("k", "H", max_width=0)

    def test_accepts_all_alignments(self) -> None:
        for align in ALIGNMENTS:
            with self.subTest(align=align):
                Column("k", "H", align=align)  # type: ignore[arg-type]


class TestMarkdownRendering(unittest.TestCase):
    def test_basic_table(self) -> None:
        out = render_table([{"a": "x", "b": 1}], _cols(("a", "Alpha"), ("b", "Beta")))
        self.assertEqual(
            out,
            "| Alpha | Beta |\n"
            "| :---- | :--- |\n"
            "| x     | 1    |",
        )

    def test_alignment_markers(self) -> None:
        cols = _cols(
            ("a", "L", "left"), ("b", "R", "right"), ("c", "C", "center")
        )
        out = render_table([{"a": "1", "b": "2", "c": "3"}], cols)
        self.assertEqual(out.split("\n")[1], "| :-- | --: | :-: |")

    def test_right_and_center_padding(self) -> None:
        cols = _cols(("n", "Num", "right"), ("c", "Mid", "center"))
        out = render_table([{"n": "7", "c": "ab"}, {"n": "100", "c": "x"}], cols)
        lines = out.split("\n")
        self.assertEqual(lines[2], "|   7 | ab  |")
        self.assertEqual(lines[3], "| 100 |  x  |")

    def test_pipe_and_backslash_are_escaped(self) -> None:
        out = render_table([{"a": "a|b\\c"}], _cols(("a", "A")))
        self.assertIn("a\\|b\\\\c", out)

    def test_escaped_cells_keep_pipe_count(self) -> None:
        out = render_table([{"a": "|||"}], _cols(("a", "A")))
        self.assertEqual(out.split("\n")[2], "| \\|\\|\\| |")

    def test_min_separator_width(self) -> None:
        out = render_table([{"a": "x"}], _cols(("a", "A")))
        self.assertEqual(out.split("\n")[1], "| :-- |")


class TestAsciiRendering(unittest.TestCase):
    def test_grid_layout(self) -> None:
        out = render_table(
            [{"a": "x", "b": "yy"}], _cols(("a", "A"), ("b", "B")), style="ascii"
        )
        self.assertEqual(
            out,
            "+---+----+\n"
            "| A | B  |\n"
            "+---+----+\n"
            "| x | yy |\n"
            "+---+----+",
        )

    def test_pipes_not_escaped_in_ascii(self) -> None:
        out = render_table([{"a": "a|b"}], _cols(("a", "A")), style="ascii")
        self.assertIn("| a|b |", out)

    def test_ascii_right_alignment(self) -> None:
        out = render_table(
            [{"a": "5"}, {"a": "123"}], _cols(("a", "Num", "right")), style="ascii"
        )
        self.assertIn("|   5 |", out)
        self.assertIn("| 123 |", out)


class TestEmptyAndBoundaryInputs(unittest.TestCase):
    def test_no_records_renders_header_only(self) -> None:
        out = render_table([], _cols(("a", "Alpha")))
        self.assertEqual(out, "| Alpha |\n| :---- |")

    def test_no_records_ascii(self) -> None:
        out = render_table([], _cols(("a", "A")), style="ascii")
        self.assertEqual(out, "+---+\n| A |\n+---+\n+---+")

    def test_none_renders_as_empty_cell(self) -> None:
        out = render_table([{"a": None}], _cols(("a", "A")), style="ascii")
        self.assertEqual(out.split("\n")[3], "|   |")

    def test_empty_string_cell(self) -> None:
        out = render_table([{"a": ""}], _cols(("a", "A")), style="ascii")
        self.assertEqual(out.split("\n")[3], "|   |")

    def test_bool_renders_as_word(self) -> None:
        out = render_table([{"a": True}, {"a": False}], _cols(("a", "A")))
        self.assertIn("| True  |", out)
        self.assertIn("| False |", out)

    def test_int_including_large_value(self) -> None:
        big = 10 ** 400
        out = render_table([{"a": big}], _cols(("a", "A")))
        self.assertIn(str(big), out)

    def test_negative_and_zero_ints(self) -> None:
        out = render_table([{"a": -3}, {"a": 0}], _cols(("a", "A")))
        self.assertIn("| -3  |", out)
        self.assertIn("| 0   |", out)

    def test_float_rendering(self) -> None:
        out = render_table([{"a": 1.5}, {"a": 1e300}], _cols(("a", "A")))
        self.assertIn("1.5", out)
        self.assertIn("1e+300", out)

    def test_max_width_exactly_fits(self) -> None:
        out = render_table(
            [{"a": "abcde"}], _cols(Column("a", "A", max_width=5)), style="ascii"
        )
        self.assertIn("| abcde |", out)

    def test_max_width_truncates_with_ellipsis(self) -> None:
        out = render_table(
            [{"a": "abcdefghij"}], _cols(Column("a", "A", max_width=6)), style="ascii"
        )
        self.assertIn("| abc... |", out)

    def test_max_width_at_most_ellipsis_length_cuts_plainly(self) -> None:
        out = render_table(
            [{"a": "abcdef"}], _cols(Column("a", "A", max_width=2)), style="ascii"
        )
        self.assertIn("| ab |", out)
        self.assertNotIn(ELLIPSIS, out)

    def test_max_width_applies_to_header(self) -> None:
        out = render_table(
            [{"a": "x"}], _cols(Column("a", "LongHeader", max_width=4)), style="ascii"
        )
        self.assertIn("| L... |", out)

    def test_truncation_never_splits_escape(self) -> None:
        out = render_table(
            [{"a": "ab|cd"}], _cols(Column("a", "A", max_width=4)), style="markdown"
        )
        row = out.split("\n")[2]
        self.assertEqual(row, "| a... |")
        self.assertNotIn("\\", row)

    def test_truncation_keeps_escape_when_it_fits(self) -> None:
        out = render_table(
            [{"a": "a|b"}], _cols(Column("a", "A", max_width=10)), style="markdown"
        )
        self.assertIn("a\\|b", out)

    def test_control_characters_become_spaces(self) -> None:
        out = render_table([{"a": "x\ny\tz\r"}], _cols(("a", "A")), style="ascii")
        self.assertIn("| x y z  |", out)
        self.assertEqual(len(out.split("\n")), 5)

    def test_non_ascii_text_passes_through(self) -> None:
        out = render_table([{"a": "héllo"}], _cols(("a", "A")), style="ascii")
        self.assertIn("| héllo |", out)

    def test_single_row_has_no_trailing_newline(self) -> None:
        out = render_table([{"a": "x"}], _cols(("a", "A")))
        self.assertFalse(out.endswith("\n"))

    def test_multiple_columns_sharing_key_name_are_rejected(self) -> None:
        with self.assertRaises(ValueError):
            render_table([{"a": "x"}], _cols(("a", "A"), ("a", "B")))

    def test_styles_constant(self) -> None:
        self.assertEqual(STYLES, ("markdown", "ascii"))


class TestOrdering(unittest.TestCase):
    RECORDS = [
        {"name": "b", "n": "10"},
        {"name": "a", "n": "2"},
        {"name": "b", "n": "01"},
    ]

    def test_input_order_is_default(self) -> None:
        out = render_table(self.RECORDS, _cols(("name", "N"), ("n", "V")), style="ascii")
        rows = [line for line in out.split("\n")[3:-1]]
        self.assertTrue(rows[0].startswith("| b"))
        self.assertTrue(rows[1].startswith("| a"))

    def test_sort_by_single_key_is_stable(self) -> None:
        out = render_table(
            self.RECORDS, _cols(("name", "N"), ("n", "V")), style="ascii", sort_by=["name"]
        )
        rows = out.split("\n")[3:-1]
        self.assertTrue(rows[0].startswith("| a"))
        self.assertEqual(rows[1], "| b | 10 |")
        self.assertEqual(rows[2], "| b | 01 |")

    def test_sort_by_multiple_keys(self) -> None:
        out = render_table(
            self.RECORDS,
            _cols(("name", "N"), ("n", "V")),
            style="ascii",
            sort_by=["name", "n"],
        )
        rows = out.split("\n")[3:-1]
        self.assertEqual(rows[1], "| b | 01 |")
        self.assertEqual(rows[2], "| b | 10 |")

    def test_sort_is_deterministic(self) -> None:
        cols = _cols(("name", "N"), ("n", "V"))
        first = render_table(self.RECORDS, cols, sort_by=["n"])
        second = render_table(list(self.RECORDS), cols, sort_by=["n"])
        self.assertEqual(first, second)

    def test_sort_does_not_mutate_input(self) -> None:
        records = list(self.RECORDS)
        render_table(records, _cols(("name", "N"), ("n", "V")), sort_by=["name"])
        self.assertEqual(records, self.RECORDS)

    def test_sort_by_none_keeps_order(self) -> None:
        a = render_table(self.RECORDS, _cols(("name", "N"), ("n", "V")), sort_by=None)
        b = render_table(self.RECORDS, _cols(("name", "N"), ("n", "V")))
        self.assertEqual(a, b)


class TestInvalidInputs(unittest.TestCase):
    def setUp(self) -> None:
        self.cols = _cols(("a", "A"))

    def test_records_must_be_sequence(self) -> None:
        with self.assertRaises(TypeError):
            render_table({"a": "x"}, self.cols)  # type: ignore[arg-type]

    def test_records_must_not_be_str(self) -> None:
        with self.assertRaises(TypeError):
            render_table("abc", self.cols)  # type: ignore[arg-type]

    def test_record_must_be_mapping(self) -> None:
        with self.assertRaises(TypeError):
            render_table(["x"], self.cols)  # type: ignore[list-item]

    def test_record_with_list_value_rejected(self) -> None:
        with self.assertRaises(TypeError):
            render_table([{"a": ["x"]}], self.cols)  # type: ignore[dict-item]

    def test_record_with_dict_value_rejected(self) -> None:
        with self.assertRaises(TypeError):
            render_table([{"a": {"x": 1}}], self.cols)  # type: ignore[dict-item]

    def test_record_with_bytes_value_rejected(self) -> None:
        with self.assertRaises(TypeError):
            render_table([{"a": b"x"}], self.cols)  # type: ignore[dict-item]

    def test_record_with_nan_rejected(self) -> None:
        with self.assertRaises(ValueError):
            render_table([{"a": float("nan")}], self.cols)

    def test_record_with_infinity_rejected(self) -> None:
        with self.assertRaises(ValueError):
            render_table([{"a": float("inf")}], self.cols)

    def test_record_with_non_str_key_rejected(self) -> None:
        with self.assertRaises(TypeError):
            render_table([{"a": "x", 1: "y"}], self.cols)  # type: ignore[dict-item]

    def test_record_missing_key_rejected(self) -> None:
        with self.assertRaises(ValueError):
            render_table([{"b": "x"}], self.cols)

    def test_record_unknown_key_rejected(self) -> None:
        with self.assertRaises(ValueError):
            render_table([{"a": "x", "extra": ["bad"]}], self.cols)

    def test_bad_record_after_good_one_rejected(self) -> None:
        with self.assertRaises(TypeError):
            render_table([{"a": "ok"}, {"a": object()}], self.cols)

    def test_columns_must_be_sequence(self) -> None:
        with self.assertRaises(TypeError):
            render_table([], Column("a", "A"))  # type: ignore[arg-type]

    def test_columns_must_not_be_empty(self) -> None:
        with self.assertRaises(ValueError):
            render_table([], [])

    def test_columns_must_be_column_instances(self) -> None:
        with self.assertRaises(TypeError):
            render_table([], [("a", "A")])  # type: ignore[list-item]

    def test_duplicate_column_keys_rejected(self) -> None:
        with self.assertRaises(ValueError):
            render_table([], _cols(("a", "A"), ("a", "A2")))

    def test_style_must_be_str(self) -> None:
        with self.assertRaises(TypeError):
            render_table([], self.cols, style=["markdown"])  # type: ignore[arg-type]

    def test_unknown_style_rejected(self) -> None:
        with self.assertRaises(ValueError):
            render_table([], self.cols, style="html")  # type: ignore[arg-type]

    def test_sort_by_must_not_be_str(self) -> None:
        with self.assertRaises(TypeError):
            render_table([], self.cols, sort_by="a")  # type: ignore[arg-type]

    def test_sort_by_empty_rejected(self) -> None:
        with self.assertRaises(ValueError):
            render_table([], self.cols, sort_by=[])

    def test_sort_by_non_str_entry_rejected(self) -> None:
        with self.assertRaises(TypeError):
            render_table([], self.cols, sort_by=[["a"]])  # type: ignore[list-item]

    def test_sort_by_unknown_column_rejected(self) -> None:
        with self.assertRaises(ValueError):
            render_table([], self.cols, sort_by=["zzz"])

    def test_sort_by_non_sequence_rejected(self) -> None:
        with self.assertRaises(TypeError):
            render_table([], self.cols, sort_by=1)  # type: ignore[arg-type]


if __name__ == "__main__":
    unittest.main()
