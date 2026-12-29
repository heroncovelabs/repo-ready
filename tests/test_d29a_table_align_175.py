import dataclasses
import unittest

from repo_ready.d29a_table_align_175 import (
    ALIGNMENTS,
    FORMATS,
    Column,
    escape_markdown,
    render_table,
    truncate_text,
)


class TestColumn(unittest.TestCase):
    def test_defaults(self) -> None:
        col = Column("name", "Name")
        self.assertEqual(col.align, "left")
        self.assertIsNone(col.max_width)

    def test_is_frozen(self) -> None:
        col = Column("name", "Name")
        with self.assertRaises(dataclasses.FrozenInstanceError):
            col.key = "other"  # type: ignore[misc]

    def test_rejects_non_str_key(self) -> None:
        with self.assertRaises(TypeError):
            Column(1, "Name")  # type: ignore[arg-type]

    def test_rejects_empty_key(self) -> None:
        with self.assertRaises(ValueError):
            Column("", "Name")

    def test_rejects_non_str_header(self) -> None:
        with self.assertRaises(TypeError):
            Column("name", None)  # type: ignore[arg-type]

    def test_rejects_non_str_align(self) -> None:
        with self.assertRaises(TypeError):
            Column("name", "Name", align=["left"])  # type: ignore[arg-type]

    def test_rejects_unknown_align(self) -> None:
        with self.assertRaises(ValueError):
            Column("name", "Name", align="justify")

    def test_rejects_bool_max_width(self) -> None:
        with self.assertRaises(TypeError):
            Column("name", "Name", max_width=True)  # type: ignore[arg-type]

    def test_rejects_float_max_width(self) -> None:
        with self.assertRaises(TypeError):
            Column("name", "Name", max_width=3.0)  # type: ignore[arg-type]

    def test_rejects_zero_max_width(self) -> None:
        with self.assertRaises(ValueError):
            Column("name", "Name", max_width=0)

    def test_accepts_all_alignments_and_formats(self) -> None:
        self.assertEqual(ALIGNMENTS, ("left", "right", "center"))
        self.assertEqual(FORMATS, ("ascii", "markdown"))
        for align in ALIGNMENTS:
            self.assertEqual(Column("k", "K", align=align).align, align)


class TestTruncateText(unittest.TestCase):
    def test_short_text_unchanged(self) -> None:
        self.assertEqual(truncate_text("abc", 3), "abc")
        self.assertEqual(truncate_text("abc", 10), "abc")

    def test_long_text_gets_ellipsis(self) -> None:
        self.assertEqual(truncate_text("abcdefgh", 6), "abc...")

    def test_width_equal_to_ellipsis(self) -> None:
        self.assertEqual(truncate_text("abcdefgh", 3), "abc")

    def test_width_below_ellipsis_cuts_hard(self) -> None:
        self.assertEqual(truncate_text("abcdefgh", 2), "ab")
        self.assertEqual(truncate_text("abcdefgh", 1), "a")

    def test_empty_text(self) -> None:
        self.assertEqual(truncate_text("", 1), "")

    def test_rejects_non_str(self) -> None:
        with self.assertRaises(TypeError):
            truncate_text(None, 3)  # type: ignore[arg-type]

    def test_rejects_bad_width(self) -> None:
        with self.assertRaises(TypeError):
            truncate_text("abc", "3")  # type: ignore[arg-type]
        with self.assertRaises(TypeError):
            truncate_text("abc", False)  # type: ignore[arg-type]
        with self.assertRaises(ValueError):
            truncate_text("abc", 0)
        with self.assertRaises(ValueError):
            truncate_text("abc", -1)


class TestEscapeMarkdown(unittest.TestCase):
    def test_escapes_pipe_and_backslash(self) -> None:
        self.assertEqual(escape_markdown("a|b\\c"), "a\\|b\\\\c")

    def test_control_characters_become_spaces(self) -> None:
        self.assertEqual(escape_markdown("a\nb\tc\rd"), "a b c d")

    def test_plain_text_unchanged(self) -> None:
        self.assertEqual(escape_markdown("hello world"), "hello world")

    def test_rejects_non_str(self) -> None:
        with self.assertRaises(TypeError):
            escape_markdown(b"x")  # type: ignore[arg-type]


class TestRenderAscii(unittest.TestCase):
    def test_happy_path_exact_output(self) -> None:
        cols = [Column("name", "Name"), Column("count", "Count", align="right")]
        records = [{"name": "alpha", "count": 3}, {"name": "b", "count": 1200}]
        expected = (
            "+-------+-------+\n"
            "| Name  | Count |\n"
            "+-------+-------+\n"
            "| alpha |     3 |\n"
            "| b     |  1200 |\n"
            "+-------+-------+\n"
        )
        self.assertEqual(render_table(cols, records), expected)

    def test_center_alignment_extra_space_on_right(self) -> None:
        cols = [Column("v", "V", align="center")]
        out = render_table(cols, [{"v": "ab"}, {"v": "abcde"}])
        self.assertEqual(out.splitlines()[3], "|  ab   |")
        self.assertEqual(out.splitlines()[4], "| abcde |")

    def test_empty_records_render_header_only(self) -> None:
        out = render_table([Column("a", "Alpha")], [])
        self.assertEqual(out, "+-------+\n| Alpha |\n+-------+\n+-------+\n")

    def test_empty_strings_and_none_render_blank(self) -> None:
        out = render_table([Column("a", "A")], [{"a": None}, {"a": ""}])
        lines = out.splitlines()
        self.assertEqual(lines[3], "|   |")
        self.assertEqual(lines[4], "|   |")

    def test_bool_and_numbers(self) -> None:
        cols = [Column("v", "V")]
        out = render_table(cols, [{"v": True}, {"v": False}, {"v": 0}, {"v": -2.5}])
        self.assertIn("| true  |", out)
        self.assertIn("| false |", out)
        self.assertIn("| 0     |", out)
        self.assertIn("| -2.5  |", out)

    def test_huge_int_is_text_not_overflow(self) -> None:
        big = 10**50
        out = render_table([Column("v", "V")], [{"v": big}])
        self.assertIn(str(big), out)

    def test_control_characters_are_flattened(self) -> None:
        out = render_table([Column("v", "V")], [{"v": "line1\nline2"}])
        self.assertIn("| line1 line2 |", out)
        self.assertEqual(len(out.splitlines()), 5)

    def test_max_width_truncates_cells_and_header(self) -> None:
        cols = [Column("v", "Values", max_width=5)]
        out = render_table(cols, [{"v": "abcdefghi"}])
        self.assertEqual(out.splitlines()[1], "| Va... |")
        self.assertEqual(out.splitlines()[3], "| ab... |")

    def test_column_width_is_widest_cell(self) -> None:
        out = render_table([Column("v", "V")], [{"v": "wide cell"}])
        self.assertIn("| wide cell |", out)

    def test_no_rows_no_records_still_has_header(self) -> None:
        out = render_table([Column("a", "A"), Column("b", "B")], ())
        self.assertIn("| A | B |", out)

    def test_extra_record_keys_are_ignored(self) -> None:
        out = render_table([Column("a", "A")], [{"a": "x", "unused": object()}])
        self.assertIn("| x |", out)


class TestRenderMarkdown(unittest.TestCase):
    def test_exact_markdown_output(self) -> None:
        cols = [
            Column("name", "Name"),
            Column("n", "N", align="right"),
            Column("c", "C", align="center"),
        ]
        out = render_table(
            cols,
            [{"name": "alpha", "n": 1, "c": "x"}, {"name": "b", "n": 22, "c": "yy"}],
            output="markdown",
        )
        expected = (
            "| Name  | N   | C   |\n"
            "| :---- | --: | :-: |\n"
            "| alpha |   1 |  x  |\n"
            "| b     |  22 | yy  |\n"
        )
        self.assertEqual(out, expected)

    def test_pipe_and_backslash_escaped(self) -> None:
        out = render_table(
            [Column("v", "V")], [{"v": "a|b\\c"}], output="markdown"
        )
        self.assertEqual(out.splitlines()[2], "| a\\|b\\\\c |")

    def test_header_pipe_escaped(self) -> None:
        out = render_table([Column("v", "x|y")], [], output="markdown")
        self.assertTrue(out.startswith("| x\\|y |"))

    def test_min_width_three_for_markers(self) -> None:
        out = render_table([Column("v", "a")], [], output="markdown")
        self.assertEqual(out.splitlines()[1], "| :-- |")

    def test_empty_records(self) -> None:
        out = render_table([Column("v", "V")], [], output="markdown")
        self.assertEqual(out, "| V   |\n| :-- |\n")

    def test_newline_in_cell_stays_one_row(self) -> None:
        out = render_table([Column("v", "V")], [{"v": "a\nb"}], output="markdown")
        self.assertEqual(len(out.splitlines()), 3)

    def test_max_width_applies_after_escape(self) -> None:
        out = render_table(
            [Column("v", "V", max_width=4)], [{"v": "abcdef"}], output="markdown"
        )
        self.assertIn("| a... |", out)


class TestSorting(unittest.TestCase):
    def test_input_order_kept_by_default(self) -> None:
        cols = [Column("v", "V")]
        out = render_table(cols, [{"v": "b"}, {"v": "a"}])
        self.assertLess(out.index("| b"), out.index("| a"))

    def test_sort_by_single_column(self) -> None:
        cols = [Column("n", "N"), Column("v", "V")]
        recs = [{"n": "c", "v": 1}, {"n": "a", "v": 2}, {"n": "b", "v": 3}]
        out = render_table(cols, recs, sort_by=["n"])
        rows = out.splitlines()[3:-1]
        self.assertEqual([r.split("|")[1].strip() for r in rows], ["a", "b", "c"])

    def test_sort_is_stable_for_ties(self) -> None:
        cols = [Column("g", "G"), Column("v", "V")]
        recs = [{"g": "x", "v": "1"}, {"g": "x", "v": "2"}, {"g": "a", "v": "3"}]
        out = render_table(cols, recs, sort_by=("g",))
        values = [line.split("|")[2].strip() for line in out.splitlines()[3:-1]]
        self.assertEqual(values, ["3", "1", "2"])

    def test_sort_priority_order(self) -> None:
        cols = [Column("a", "A"), Column("b", "B")]
        recs = [{"a": "2", "b": "x"}, {"a": "1", "b": "z"}, {"a": "1", "b": "y"}]
        out = render_table(cols, recs, sort_by=["a", "b"])
        rows = [line.split("|")[1:3] for line in out.splitlines()[3:-1]]
        self.assertEqual([(r[0].strip(), r[1].strip()) for r in rows],
                         [("1", "y"), ("1", "z"), ("2", "x")])

    def test_sort_is_deterministic_across_calls(self) -> None:
        cols = [Column("v", "V")]
        recs = [{"v": "b"}, {"v": "c"}, {"v": "a"}]
        self.assertEqual(
            render_table(cols, recs, sort_by=["v"]),
            render_table(cols, list(recs), sort_by=["v"]),
        )

    def test_sort_by_unknown_column(self) -> None:
        with self.assertRaises(ValueError):
            render_table([Column("v", "V")], [], sort_by=["nope"])

    def test_sort_by_bare_string_rejected(self) -> None:
        with self.assertRaises(TypeError):
            render_table([Column("v", "V")], [], sort_by="v")

    def test_sort_by_non_str_entry(self) -> None:
        with self.assertRaises(TypeError):
            render_table([Column("v", "V")], [], sort_by=[0])


class TestRenderValidation(unittest.TestCase):
    def test_unknown_output(self) -> None:
        with self.assertRaises(ValueError):
            render_table([Column("v", "V")], [], output="html")

    def test_non_str_output(self) -> None:
        with self.assertRaises(TypeError):
            render_table([Column("v", "V")], [], output=None)  # type: ignore[arg-type]

    def test_empty_columns(self) -> None:
        with self.assertRaises(ValueError):
            render_table([], [])

    def test_columns_must_not_be_string(self) -> None:
        with self.assertRaises(TypeError):
            render_table("abc", [])  # type: ignore[arg-type]

    def test_column_entries_must_be_column(self) -> None:
        with self.assertRaises(TypeError):
            render_table([("v", "V")], [])  # type: ignore[list-item]

    def test_duplicate_column_keys(self) -> None:
        with self.assertRaises(ValueError):
            render_table([Column("v", "V"), Column("v", "W")], [])

    def test_records_must_not_be_mapping(self) -> None:
        with self.assertRaises(TypeError):
            render_table([Column("v", "V")], {"v": 1})  # type: ignore[arg-type]

    def test_records_must_not_be_string(self) -> None:
        with self.assertRaises(TypeError):
            render_table([Column("v", "V")], "abc")  # type: ignore[arg-type]

    def test_record_must_be_mapping(self) -> None:
        with self.assertRaises(TypeError):
            render_table([Column("v", "V")], [{"v": 1}, ["v", 1]])  # type: ignore[list-item]

    def test_record_key_must_be_str(self) -> None:
        with self.assertRaises(TypeError):
            render_table([Column("v", "V")], [{1: "x"}])  # type: ignore[dict-item]

    def test_missing_column_key(self) -> None:
        with self.assertRaises(ValueError):
            render_table([Column("v", "V")], [{"w": 1}])

    def test_unsupported_cell_type(self) -> None:
        with self.assertRaises(TypeError):
            render_table([Column("v", "V")], [{"v": [1, 2]}])
        with self.assertRaises(TypeError):
            render_table([Column("v", "V")], [{"v": {"a"}}])

    def test_non_finite_float_rejected(self) -> None:
        with self.assertRaises(ValueError):
            render_table([Column("v", "V")], [{"v": float("nan")}])
        with self.assertRaises(ValueError):
            render_table([Column("v", "V")], [{"v": float("inf")}])

    def test_bad_record_after_good_ones_is_still_rejected(self) -> None:
        with self.assertRaises(TypeError):
            render_table([Column("v", "V")], [{"v": "ok"}, {"v": "ok"}, 5])  # type: ignore[list-item]

    def test_list_value_is_not_hashed_or_compared(self) -> None:
        with self.assertRaises(TypeError):
            render_table([Column("v", "V")], [{"v": ["a"]}, {"v": ["a"]}])


if __name__ == "__main__":
    unittest.main()
