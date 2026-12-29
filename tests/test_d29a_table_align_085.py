import unittest
from dataclasses import FrozenInstanceError

from repo_ready.d29a_table_align_085 import (
    ASCII,
    MARKDOWN,
    Align,
    Column,
    escape_markdown,
    format_table,
    truncate_text,
)

COLS = [
    Column("name", "Name"),
    Column("count", "Count", Align.RIGHT),
    Column("ok", "OK", Align.CENTER),
]


class TestColumn(unittest.TestCase):
    def test_defaults(self) -> None:
        col = Column("k", "Title")
        self.assertIs(col.align, Align.LEFT)
        self.assertIsNone(col.max_width)

    def test_is_frozen(self) -> None:
        with self.assertRaises(FrozenInstanceError):
            Column("k", "T").key = "other"  # type: ignore[misc]

    def test_rejects_empty_key(self) -> None:
        with self.assertRaises(ValueError):
            Column("", "T")

    def test_rejects_non_str_key(self) -> None:
        with self.assertRaises(TypeError):
            Column(1, "T")  # type: ignore[arg-type]

    def test_rejects_non_str_title(self) -> None:
        with self.assertRaises(TypeError):
            Column("k", 3)  # type: ignore[arg-type]

    def test_rejects_control_char_in_title(self) -> None:
        with self.assertRaises(ValueError):
            Column("k", "a" + chr(7))

    def test_rejects_wrong_align(self) -> None:
        with self.assertRaises(TypeError):
            Column("k", "T", align="left")  # type: ignore[arg-type]

    def test_rejects_zero_max_width(self) -> None:
        with self.assertRaises(ValueError):
            Column("k", "T", max_width=0)

    def test_rejects_bool_max_width(self) -> None:
        with self.assertRaises(TypeError):
            Column("k", "T", max_width=True)  # type: ignore[arg-type]

    def test_rejects_float_max_width(self) -> None:
        with self.assertRaises(TypeError):
            Column("k", "T", max_width=4.0)  # type: ignore[arg-type]


class TestTruncateText(unittest.TestCase):
    def test_fits_unchanged(self) -> None:
        self.assertEqual(truncate_text("abc", 3), "abc")

    def test_long_text_gets_ellipsis(self) -> None:
        self.assertEqual(truncate_text("abcdef", 5), "ab...")

    def test_width_four_keeps_one_char(self) -> None:
        self.assertEqual(truncate_text("abcdef", 4), "a...")

    def test_width_three_cuts_without_ellipsis(self) -> None:
        self.assertEqual(truncate_text("abcdef", 3), "abc")

    def test_width_one(self) -> None:
        self.assertEqual(truncate_text("abcdef", 1), "a")

    def test_rejects_zero_width(self) -> None:
        with self.assertRaises(ValueError):
            truncate_text("abc", 0)

    def test_rejects_negative_width(self) -> None:
        with self.assertRaises(ValueError):
            truncate_text("abc", -2)

    def test_rejects_bool_width(self) -> None:
        with self.assertRaises(TypeError):
            truncate_text("abc", True)  # type: ignore[arg-type]

    def test_rejects_non_str_text(self) -> None:
        with self.assertRaises(TypeError):
            truncate_text(["a"], 3)  # type: ignore[arg-type]

    def test_rejects_control_char(self) -> None:
        with self.assertRaises(ValueError):
            truncate_text("a" + chr(0) + "b", 5)


class TestEscapeMarkdown(unittest.TestCase):
    def test_escapes_pipe(self) -> None:
        self.assertEqual(escape_markdown("a|b"), "a\\|b")

    def test_escapes_backslash(self) -> None:
        self.assertEqual(escape_markdown("a\\b"), "a\\\\b")

    def test_newline_becomes_space(self) -> None:
        self.assertEqual(escape_markdown("a\nb\tc"), "a b c")

    def test_plain_text_unchanged(self) -> None:
        self.assertEqual(escape_markdown("hello world"), "hello world")

    def test_rejects_non_str(self) -> None:
        with self.assertRaises(TypeError):
            escape_markdown(None)  # type: ignore[arg-type]

    def test_rejects_control_char(self) -> None:
        with self.assertRaises(ValueError):
            escape_markdown("a" + chr(27))


class TestFormatTableMarkdown(unittest.TestCase):
    def test_happy_path_exact_output(self) -> None:
        records = [
            {"name": "alpha", "count": 3, "ok": True},
            {"name": "be", "count": 12, "ok": False},
        ]
        expected = "\n".join(
            [
                "| Name  | Count |  OK   |",
                "| :---- | ----: | :---: |",
                "| alpha |     3 | true  |",
                "| be    |    12 | false |",
            ]
        )
        self.assertEqual(format_table(records, COLS), expected)

    def test_default_style_is_markdown(self) -> None:
        self.assertEqual(
            format_table([], COLS), format_table([], COLS, style=MARKDOWN)
        )

    def test_empty_records_gives_header_only(self) -> None:
        out = format_table([], COLS)
        self.assertEqual(
            out.splitlines(),
            ["| Name | Count | OK  |", "| :--- | ----: | :-: |"],
        )

    def test_empty_tuple_records_accepted(self) -> None:
        self.assertEqual(format_table((), COLS), format_table([], COLS))

    def test_pipe_and_backslash_escaped(self) -> None:
        out = format_table([{"name": "a|b\\c", "count": 1, "ok": None}], COLS)
        self.assertIn("a\\|b\\\\c", out)

    def test_none_renders_empty_and_float_repr(self) -> None:
        cols = [Column("v", "V", Align.RIGHT)]
        out = format_table([{"v": None}, {"v": 2.5}, {"v": -0.0}], cols)
        self.assertEqual(out.splitlines()[2:], ["|      |", "|  2.5 |", "| -0.0 |"])

    def test_huge_int_renders_without_overflow(self) -> None:
        cols = [Column("v", "V")]
        big = 10 ** 400
        out = format_table([{"v": big}], cols)
        self.assertIn(str(big), out)

    def test_max_width_truncates_cells_and_title(self) -> None:
        cols = [Column("v", "Longtitle", max_width=6)]
        out = format_table([{"v": "abcdefghij"}], cols)
        lines = out.splitlines()
        self.assertEqual(lines[0], "| Lon... |")
        self.assertEqual(lines[2], "| abc... |")

    def test_truncation_does_not_split_escape(self) -> None:
        cols = [Column("v", "V", max_width=5)]
        out = format_table([{"v": "ab|cd"}], cols)
        # Escaped text "ab\|cd" is 6 wide; "ab" fits but "\|" would need 4 of the
        # 2 characters left before "...", so the escape is dropped whole.
        self.assertEqual(out.splitlines()[2], "| ab... |")
        self.assertNotIn("\\...", out)

    def test_widths_follow_longest_cell(self) -> None:
        cols = [Column("v", "V")]
        out = format_table([{"v": "x"}, {"v": "longer"}], cols)
        self.assertEqual(out.splitlines()[0], "| V      |")

    def test_min_width_three(self) -> None:
        cols = [Column("v", "")]
        out = format_table([{"v": ""}], cols)
        self.assertEqual(out.splitlines()[1], "| :-- |")

    def test_no_trailing_newline(self) -> None:
        self.assertFalse(format_table([], COLS).endswith("\n"))


class TestFormatTableAscii(unittest.TestCase):
    def test_exact_output(self) -> None:
        records = [{"name": "alpha", "count": 3, "ok": True}]
        expected = "\n".join(
            [
                "+-------+-------+------+",
                "| Name  | Count |  OK  |",
                "+-------+-------+------+",
                "| alpha |     3 | true |",
                "+-------+-------+------+",
            ]
        )
        self.assertEqual(format_table(records, COLS, style=ASCII), expected)

    def test_empty_records_has_borders(self) -> None:
        out = format_table([], COLS, style=ASCII).splitlines()
        self.assertEqual(len(out), 4)
        self.assertEqual(out[0], out[2])
        self.assertEqual(out[0], out[3])

    def test_pipes_not_escaped_in_ascii(self) -> None:
        out = format_table([{"name": "a|b", "count": 0, "ok": None}], COLS, style=ASCII)
        self.assertIn("a|b", out)

    def test_rejects_unknown_style(self) -> None:
        with self.assertRaises(ValueError):
            format_table([], COLS, style="html")

    def test_rejects_non_str_style(self) -> None:
        with self.assertRaises(TypeError):
            format_table([], COLS, style=None)  # type: ignore[arg-type]


class TestOrdering(unittest.TestCase):
    def test_input_order_kept_without_sort(self) -> None:
        cols = [Column("v", "V")]
        out = format_table([{"v": "b"}, {"v": "a"}], cols).splitlines()
        self.assertEqual(out[2], "| b   |")
        self.assertEqual(out[3], "| a   |")

    def test_sort_is_numeric_for_numbers(self) -> None:
        cols = [Column("v", "V", Align.RIGHT)]
        out = format_table([{"v": 10}, {"v": 9}], cols, sort_by=["v"]).splitlines()
        self.assertEqual(out[2], "|   9 |")
        self.assertEqual(out[3], "|  10 |")

    def test_sort_is_stable(self) -> None:
        cols = [Column("g", "G"), Column("i", "I")]
        recs = [{"g": "x", "i": "1"}, {"g": "a", "i": "2"}, {"g": "x", "i": "3"}]
        out = format_table(recs, cols, sort_by=("g",)).splitlines()
        self.assertEqual([line.split("|")[2].strip() for line in out[2:]], ["2", "1", "3"])

    def test_none_sorts_before_values(self) -> None:
        cols = [Column("v", "V")]
        out = format_table([{"v": "a"}, {"v": None}], cols, sort_by=["v"]).splitlines()
        self.assertEqual(out[2], "|     |")

    def test_mixed_types_do_not_raise(self) -> None:
        cols = [Column("v", "V")]
        recs = [{"v": "s"}, {"v": 1}, {"v": True}, {"v": None}, {"v": 0.5}]
        out = format_table(recs, cols, sort_by=["v"])
        self.assertEqual(len(out.splitlines()), 7)

    def test_multi_key_sort(self) -> None:
        cols = [Column("a", "A"), Column("b", "B")]
        recs = [{"a": "y", "b": 2}, {"a": "x", "b": 9}, {"a": "x", "b": 1}]
        out = format_table(recs, cols, sort_by=("a", "b")).splitlines()
        self.assertEqual(out[2].split("|")[2].strip(), "1")
        self.assertEqual(out[3].split("|")[2].strip(), "9")

    def test_rejects_unknown_sort_column(self) -> None:
        with self.assertRaises(ValueError):
            format_table([], COLS, sort_by=["nope"])

    def test_rejects_duplicate_sort_column(self) -> None:
        with self.assertRaises(ValueError):
            format_table([], COLS, sort_by=["name", "name"])

    def test_rejects_non_str_sort_entry(self) -> None:
        with self.assertRaises(TypeError):
            format_table([], COLS, sort_by=[1])  # type: ignore[list-item]

    def test_rejects_string_sort_by(self) -> None:
        with self.assertRaises(TypeError):
            format_table([], COLS, sort_by="name")  # type: ignore[arg-type]

    def test_rejects_none_sort_by(self) -> None:
        with self.assertRaises(TypeError):
            format_table([], COLS, sort_by=None)  # type: ignore[arg-type]


class TestColumnValidation(unittest.TestCase):
    def test_rejects_empty_columns(self) -> None:
        with self.assertRaises(ValueError):
            format_table([], [])

    def test_rejects_string_columns(self) -> None:
        with self.assertRaises(TypeError):
            format_table([], "abc")  # type: ignore[arg-type]

    def test_rejects_none_columns(self) -> None:
        with self.assertRaises(TypeError):
            format_table([], None)  # type: ignore[arg-type]

    def test_rejects_non_column_entry(self) -> None:
        with self.assertRaises(TypeError):
            format_table([], [("k", "T")])  # type: ignore[list-item]

    def test_rejects_duplicate_keys(self) -> None:
        with self.assertRaises(ValueError):
            format_table([], [Column("k", "A"), Column("k", "B")])


class TestRecordValidation(unittest.TestCase):
    COLS = [Column("a", "A")]

    def test_rejects_string_records(self) -> None:
        with self.assertRaises(TypeError):
            format_table("abc", self.COLS)  # type: ignore[arg-type]

    def test_rejects_mapping_as_records(self) -> None:
        with self.assertRaises(TypeError):
            format_table({"a": 1}, self.COLS)  # type: ignore[arg-type]

    def test_rejects_none_records(self) -> None:
        with self.assertRaises(TypeError):
            format_table(None, self.COLS)  # type: ignore[arg-type]

    def test_rejects_non_mapping_record(self) -> None:
        with self.assertRaises(TypeError):
            format_table([["a", 1]], self.COLS)  # type: ignore[list-item]

    def test_rejects_missing_key(self) -> None:
        with self.assertRaises(ValueError):
            format_table([{}], self.COLS)

    def test_rejects_unknown_key(self) -> None:
        with self.assertRaises(ValueError):
            format_table([{"a": 1, "zzz": 2}], self.COLS)

    def test_rejects_unknown_key_in_otherwise_harmless_record(self) -> None:
        # The extra field does not appear in the table, but it still must be rejected.
        with self.assertRaises(ValueError):
            format_table([{"a": 1}, {"a": 2, "extra": None}], self.COLS)

    def test_rejects_non_str_key(self) -> None:
        with self.assertRaises(TypeError):
            format_table([{1: "x", "a": "y"}], self.COLS)  # type: ignore[dict-item]

    def test_rejects_list_value(self) -> None:
        with self.assertRaises(TypeError):
            format_table([{"a": [1]}], self.COLS)

    def test_rejects_dict_value(self) -> None:
        with self.assertRaises(TypeError):
            format_table([{"a": {"x": 1}}], self.COLS)

    def test_rejects_set_value_without_hashing(self) -> None:
        with self.assertRaises(TypeError):
            format_table([{"a": {1}}], self.COLS)

    def test_rejects_nan(self) -> None:
        with self.assertRaises(ValueError):
            format_table([{"a": float("nan")}], self.COLS)

    def test_rejects_infinity(self) -> None:
        with self.assertRaises(ValueError):
            format_table([{"a": float("inf")}], self.COLS)

    def test_rejects_control_char_in_value(self) -> None:
        with self.assertRaises(ValueError):
            format_table([{"a": "x" + chr(1)}], self.COLS)

    def test_rejects_bytes_value(self) -> None:
        with self.assertRaises(TypeError):
            format_table([{"a": b"x"}], self.COLS)

    def test_bad_record_after_good_ones_still_rejected(self) -> None:
        with self.assertRaises(TypeError):
            format_table([{"a": 1}, {"a": 2}, {"a": object()}], self.COLS)

    def test_rejects_bad_style_even_with_valid_records(self) -> None:
        with self.assertRaises(ValueError):
            format_table([{"a": 1}], self.COLS, style="rst")


if __name__ == "__main__":
    unittest.main()
