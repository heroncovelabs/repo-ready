import unittest

from repo_ready.d28f_table_align_005 import (
    ALIGNMENTS,
    Column,
    render_ascii_table,
    render_markdown_table,
)


class TestColumn(unittest.TestCase):
    def test_defaults(self) -> None:
        column = Column("name")
        self.assertEqual(column.align, "left")
        self.assertIsNone(column.max_width)

    def test_alignments_constant(self) -> None:
        self.assertEqual(ALIGNMENTS, ("left", "right", "center"))

    def test_rejects_non_str_name(self) -> None:
        with self.assertRaises(TypeError):
            Column(1)  # type: ignore[arg-type]

    def test_rejects_empty_name(self) -> None:
        with self.assertRaises(ValueError):
            Column("")

    def test_rejects_non_str_align(self) -> None:
        with self.assertRaises(TypeError):
            Column("a", align=None)  # type: ignore[arg-type]

    def test_rejects_unknown_align(self) -> None:
        with self.assertRaises(ValueError):
            Column("a", align="justify")

    def test_rejects_bool_max_width(self) -> None:
        with self.assertRaises(TypeError):
            Column("a", max_width=True)

    def test_rejects_float_max_width(self) -> None:
        with self.assertRaises(TypeError):
            Column("a", max_width=3.0)  # type: ignore[arg-type]

    def test_rejects_zero_max_width(self) -> None:
        with self.assertRaises(ValueError):
            Column("a", max_width=0)

    def test_accepts_minimum_max_width(self) -> None:
        self.assertEqual(Column("a", max_width=1).max_width, 1)


class TestAsciiHappyPath(unittest.TestCase):
    def test_basic_table(self) -> None:
        cols = [Column("name"), Column("score", align="right")]
        records = [{"name": "alpha", "score": 9}, {"name": "b", "score": 100}]
        expected = "\n".join(
            [
                "+-------+-------+",
                "| name  | score |",
                "+-------+-------+",
                "| alpha |     9 |",
                "| b     |   100 |",
                "+-------+-------+",
            ]
        )
        self.assertEqual(render_ascii_table(cols, records), expected)

    def test_center_alignment(self) -> None:
        cols = [Column("x", align="center")]
        out = render_ascii_table(cols, [{"x": "ab"}, {"x": "abcdef"}])
        self.assertIn("|   ab   |", out)
        self.assertIn("| abcdef |", out)

    def test_center_odd_gap_puts_extra_space_on_right(self) -> None:
        cols = [Column("x", align="center")]
        out = render_ascii_table(cols, [{"x": "abc"}, {"x": "ab"}])
        self.assertIn("| ab  |", out)

    def test_empty_records_render_header_only(self) -> None:
        out = render_ascii_table([Column("id")], [])
        self.assertEqual(out, "+----+\n| id |\n+----+")

    def test_none_and_bool_and_float_cells(self) -> None:
        cols = [Column("v")]
        records = [{"v": None}, {"v": True}, {"v": False}, {"v": 1.5}]
        out = render_ascii_table(cols, records)
        self.assertIn("|       |", out)
        self.assertIn("| True  |", out)
        self.assertIn("| False |", out)
        self.assertIn("| 1.5   |", out)

    def test_large_int_is_rendered_exactly(self) -> None:
        big = 10**400
        out = render_ascii_table([Column("n", align="right")], [{"n": big}])
        self.assertIn(str(big), out)

    def test_negative_zero_float_is_rendered(self) -> None:
        out = render_ascii_table([Column("n")], [{"n": -0.0}])
        self.assertIn("-0.0", out)

    def test_output_is_deterministic(self) -> None:
        cols = [Column("a"), Column("b")]
        records = [{"a": "x", "b": 1}, {"a": "y", "b": 2}]
        self.assertEqual(
            render_ascii_table(cols, records), render_ascii_table(cols, records)
        )

    def test_output_has_no_trailing_newline(self) -> None:
        self.assertFalse(render_ascii_table([Column("a")], []).endswith("\n"))


class TestOrdering(unittest.TestCase):
    def test_default_keeps_input_order(self) -> None:
        cols = [Column("k")]
        out = render_ascii_table(cols, [{"k": "b"}, {"k": "a"}])
        self.assertLess(out.index("| b"), out.index("| a"))

    def test_sort_by_orders_rows(self) -> None:
        cols = [Column("k"), Column("v")]
        records = [{"k": "b", "v": 1}, {"k": "a", "v": 2}, {"k": "c", "v": 3}]
        out = render_ascii_table(cols, records, sort_by="k")
        rows = [line for line in out.splitlines() if line.startswith("| ")][1:]
        self.assertEqual([row.split("|")[1].strip() for row in rows], ["a", "b", "c"])

    def test_sort_is_stable_for_equal_keys(self) -> None:
        cols = [Column("k"), Column("v")]
        records = [{"k": "a", "v": "first"}, {"k": "a", "v": "second"}]
        out = render_ascii_table(cols, records, sort_by="k")
        self.assertLess(out.index("first"), out.index("second"))

    def test_sort_by_uses_rendered_text_of_none_as_empty(self) -> None:
        cols = [Column("k")]
        out = render_ascii_table(cols, [{"k": "z"}, {"k": None}], sort_by="k")
        rows = [line for line in out.splitlines() if line.startswith("| ")][1:]
        self.assertEqual(rows[0].strip("| "), "")

    def test_sort_by_is_string_ordered_for_numbers(self) -> None:
        cols = [Column("n")]
        out = render_ascii_table(cols, [{"n": 10}, {"n": 9}], sort_by="n")
        self.assertLess(out.index("10"), out.index("9"))

    def test_rejects_unknown_sort_column(self) -> None:
        with self.assertRaises(ValueError):
            render_ascii_table([Column("a")], [], sort_by="zzz")

    def test_rejects_non_str_sort_by(self) -> None:
        with self.assertRaises(TypeError):
            render_ascii_table([Column("a")], [], sort_by=0)  # type: ignore[arg-type]

    def test_rejects_list_sort_by_without_hashing(self) -> None:
        with self.assertRaises(TypeError):
            render_ascii_table([Column("a")], [], sort_by=["a"])  # type: ignore[arg-type]


class TestTruncation(unittest.TestCase):
    def test_truncates_with_ellipsis(self) -> None:
        cols = [Column("t", max_width=8)]
        out = render_ascii_table(cols, [{"t": "abcdefghijk"}])
        self.assertIn("| abcde... |", out)

    def test_cell_exactly_at_limit_is_not_truncated(self) -> None:
        cols = [Column("t", max_width=5)]
        out = render_ascii_table(cols, [{"t": "abcde"}])
        self.assertIn("| abcde |", out)

    def test_limit_of_three_or_less_cuts_without_ellipsis(self) -> None:
        cols = [Column("t", max_width=3)]
        out = render_ascii_table(cols, [{"t": "abcdef"}])
        self.assertIn("| abc |", out)
        self.assertNotIn("...", out)

    def test_limit_of_four_keeps_one_char_and_ellipsis(self) -> None:
        cols = [Column("t", max_width=4)]
        out = render_ascii_table(cols, [{"t": "abcdef"}])
        self.assertIn("| a... |", out)

    def test_header_is_truncated_too(self) -> None:
        cols = [Column("very_long_header", max_width=6)]
        out = render_ascii_table(cols, [{"very_long_header": "x"}])
        self.assertIn("| ver... |", out)

    def test_truncation_never_splits_escape_sequence(self) -> None:
        cols = [Column("t", max_width=5)]
        out = render_ascii_table(cols, [{"t": "ab\ncdef"}])
        # "ab" (2) + "\n" escape (2) = 4 chars fit in the 2-char budget only as "ab"
        self.assertIn("| ab... |", out)
        self.assertNotIn("\\", out.split("\n")[3])

    def test_truncated_cell_widens_nothing(self) -> None:
        cols = [Column("t", max_width=4)]
        out = render_ascii_table(cols, [{"t": "abcdefgh"}, {"t": "x"}])
        lines = out.splitlines()
        self.assertEqual(len(set(len(line) for line in lines)), 1)


class TestAsciiEscaping(unittest.TestCase):
    def test_control_and_backslash_escapes(self) -> None:
        out = render_ascii_table([Column("t")], [{"t": "a\\b\tc\nd\re\x07"}])
        self.assertIn(r"a\\b\tc\nd\re\x07", out)

    def test_non_ascii_is_escaped(self) -> None:
        out = render_ascii_table([Column("t")], [{"t": "é✓😀"}])
        self.assertIn(r"\xe9\u2713\U0001f600", out)
        out.encode("ascii")

    def test_output_is_pure_ascii(self) -> None:
        out = render_ascii_table([Column("\u00e9")], [{"\u00e9": "\x7f\x00"}])
        out.encode("ascii")

    def test_escaped_text_counts_toward_width(self) -> None:
        out = render_ascii_table([Column("t")], [{"t": "\n"}])
        self.assertIn("| \\n |", out)


class TestMarkdown(unittest.TestCase):
    def test_basic_table_with_alignments(self) -> None:
        cols = [Column("name"), Column("n", align="right"), Column("c", align="center")]
        out = render_markdown_table(cols, [{"name": "a", "n": 1, "c": "x"}])
        self.assertEqual(
            out.splitlines(),
            [
                "| name |   n |  c  |",
                "| :--- | --: | :-: |",
                "| a    |   1 |  x  |",
            ],
        )

    def test_header_only_when_no_records(self) -> None:
        out = render_markdown_table([Column("id")], [])
        self.assertEqual(out.splitlines(), ["| id  |", "| :-- |"])

    def test_escapes_pipe_and_backslash(self) -> None:
        out = render_markdown_table([Column("t")], [{"t": "a|b\\c"}])
        self.assertIn(r"a\|b\\c", out)

    def test_escapes_html_angle_brackets(self) -> None:
        out = render_markdown_table([Column("t")], [{"t": "<b>"}])
        self.assertIn("&lt;b&gt;", out)

    def test_newlines_become_br(self) -> None:
        out = render_markdown_table([Column("t")], [{"t": "one\r\ntwo"}])
        self.assertIn("one<br>two", out)
        self.assertNotIn("\r", out)

    def test_control_chars_are_escaped(self) -> None:
        out = render_markdown_table([Column("t")], [{"t": "a\x07b"}])
        self.assertIn(r"a\x07b", out)

    def test_truncation_applies(self) -> None:
        out = render_markdown_table([Column("t", max_width=5)], [{"t": "abcdefgh"}])
        self.assertIn("| ab... |", out)

    def test_sort_by(self) -> None:
        cols = [Column("k")]
        out = render_markdown_table(cols, [{"k": "b"}, {"k": "a"}], sort_by="k")
        self.assertLess(out.index("| a"), out.index("| b"))

    def test_rejects_unknown_sort_column(self) -> None:
        with self.assertRaises(ValueError):
            render_markdown_table([Column("a")], [], sort_by="x")

    def test_non_ascii_passes_through(self) -> None:
        out = render_markdown_table([Column("t")], [{"t": "é"}])
        self.assertIn("é", out)


class TestColumnValidation(unittest.TestCase):
    def test_rejects_non_sequence_columns(self) -> None:
        with self.assertRaises(TypeError):
            render_ascii_table("abc", [])  # type: ignore[arg-type]

    def test_rejects_empty_columns(self) -> None:
        with self.assertRaises(ValueError):
            render_ascii_table([], [])

    def test_rejects_non_column_entries(self) -> None:
        with self.assertRaises(TypeError):
            render_ascii_table(["name"], [])  # type: ignore[list-item]

    def test_rejects_duplicate_names(self) -> None:
        with self.assertRaises(ValueError):
            render_markdown_table([Column("a"), Column("a")], [])

    def test_rejects_unhashable_column_entry_with_type_error(self) -> None:
        with self.assertRaises(TypeError):
            render_ascii_table([["a"]], [])  # type: ignore[list-item]


class TestRecordValidation(unittest.TestCase):
    def setUp(self) -> None:
        self.cols = [Column("a"), Column("b")]

    def test_rejects_non_sequence_records(self) -> None:
        with self.assertRaises(TypeError):
            render_ascii_table(self.cols, {"a": 1, "b": 2})  # type: ignore[arg-type]

    def test_rejects_string_records(self) -> None:
        with self.assertRaises(TypeError):
            render_ascii_table(self.cols, "ab")  # type: ignore[arg-type]

    def test_rejects_non_mapping_record(self) -> None:
        with self.assertRaises(TypeError):
            render_ascii_table(self.cols, [[1, 2]])  # type: ignore[list-item]

    def test_rejects_missing_key(self) -> None:
        with self.assertRaises(ValueError):
            render_ascii_table(self.cols, [{"a": 1}])

    def test_rejects_unknown_key(self) -> None:
        with self.assertRaises(ValueError):
            render_ascii_table(self.cols, [{"a": 1, "b": 2, "c": 3}])

    def test_rejects_non_str_key(self) -> None:
        with self.assertRaises(TypeError):
            render_ascii_table(self.cols, [{"a": 1, "b": 2, 3: 4}])

    def test_rejects_unsupported_cell_type(self) -> None:
        for value in ([1], {"x": 1}, object(), b"raw", (1,)):
            with self.subTest(value=value):
                with self.assertRaises(TypeError):
                    render_ascii_table(self.cols, [{"a": value, "b": 1}])

    def test_rejects_nan_cell(self) -> None:
        with self.assertRaises(ValueError):
            render_ascii_table(self.cols, [{"a": float("nan"), "b": 1}])

    def test_rejects_infinite_cell(self) -> None:
        for value in (float("inf"), float("-inf")):
            with self.subTest(value=value):
                with self.assertRaises(ValueError):
                    render_markdown_table(self.cols, [{"a": value, "b": 1}])

    def test_validates_unused_record_too(self) -> None:
        # A malformed record must fail even when it would not change the result.
        with self.assertRaises(ValueError):
            render_ascii_table(self.cols, [{"a": 1, "b": 2}, {"a": 1}], sort_by="a")

    def test_validates_record_when_sorted_away(self) -> None:
        with self.assertRaises(TypeError):
            render_markdown_table(self.cols, [{"a": 2, "b": 1}, {"a": 1, "b": []}])

    def test_records_must_not_be_mutated(self) -> None:
        record = {"a": "x", "b": "y"}
        render_ascii_table(self.cols, [record])
        self.assertEqual(record, {"a": "x", "b": "y"})


if __name__ == "__main__":
    unittest.main()
