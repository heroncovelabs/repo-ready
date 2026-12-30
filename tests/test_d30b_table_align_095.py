import dataclasses
import math
import unittest

from repo_ready.d30b_table_align_095 import (
    ALIGNMENTS,
    ELLIPSIS,
    FORMATS,
    Column,
    render_table,
    truncate_text,
)


def _cols(*specs):
    return [Column(key=k, header=h, **kw) for k, h, kw in specs]


class TestColumn(unittest.TestCase):
    def test_defaults(self):
        col = Column(key="name", header="Name")
        self.assertEqual(col.align, "left")
        self.assertIsNone(col.max_width)

    def test_is_frozen(self):
        col = Column(key="name", header="Name")
        with self.assertRaises(dataclasses.FrozenInstanceError):
            col.key = "other"  # type: ignore[misc]

    def test_key_must_be_str(self):
        with self.assertRaises(TypeError):
            Column(key=1, header="x")  # type: ignore[arg-type]

    def test_key_must_be_nonempty(self):
        with self.assertRaises(ValueError):
            Column(key="", header="x")

    def test_header_must_be_str(self):
        with self.assertRaises(TypeError):
            Column(key="k", header=None)  # type: ignore[arg-type]

    def test_header_must_be_nonempty(self):
        with self.assertRaises(ValueError):
            Column(key="k", header="")

    def test_align_must_be_str_before_membership_check(self):
        with self.assertRaises(TypeError):
            Column(key="k", header="h", align=["left"])  # type: ignore[arg-type]

    def test_align_must_be_known(self):
        with self.assertRaises(ValueError):
            Column(key="k", header="h", align="justify")

    def test_max_width_rejects_bool(self):
        with self.assertRaises(TypeError):
            Column(key="k", header="h", max_width=True)  # type: ignore[arg-type]

    def test_max_width_rejects_float(self):
        with self.assertRaises(TypeError):
            Column(key="k", header="h", max_width=3.0)  # type: ignore[arg-type]

    def test_max_width_must_be_positive(self):
        with self.assertRaises(ValueError):
            Column(key="k", header="h", max_width=0)
        with self.assertRaises(ValueError):
            Column(key="k", header="h", max_width=-2)

    def test_max_width_one_is_allowed(self):
        self.assertEqual(Column(key="k", header="h", max_width=1).max_width, 1)


class TestTruncateText(unittest.TestCase):
    def test_short_text_unchanged(self):
        self.assertEqual(truncate_text("abc", 3), "abc")
        self.assertEqual(truncate_text("abc", 10), "abc")

    def test_long_text_gets_ellipsis(self):
        self.assertEqual(truncate_text("abcdefgh", 6), "abc" + ELLIPSIS)

    def test_exact_ellipsis_threshold(self):
        self.assertEqual(truncate_text("abcdef", 4), "a" + ELLIPSIS)

    def test_narrow_limit_cuts_without_ellipsis(self):
        self.assertEqual(truncate_text("abcdef", 3), "abc")
        self.assertEqual(truncate_text("abcdef", 1), "a")

    def test_empty_text(self):
        self.assertEqual(truncate_text("", 1), "")

    def test_rejects_non_str(self):
        with self.assertRaises(TypeError):
            truncate_text(12345, 3)  # type: ignore[arg-type]
        with self.assertRaises(TypeError):
            truncate_text(None, 3)  # type: ignore[arg-type]

    def test_rejects_bad_width(self):
        with self.assertRaises(TypeError):
            truncate_text("abc", "3")  # type: ignore[arg-type]
        with self.assertRaises(TypeError):
            truncate_text("abc", True)  # type: ignore[arg-type]
        with self.assertRaises(ValueError):
            truncate_text("abc", 0)


class TestRenderAscii(unittest.TestCase):
    def test_basic_table(self):
        cols = _cols(("name", "Name", {}), ("qty", "Qty", {"align": "right"}))
        out = render_table([{"name": "apple", "qty": 3}, {"name": "kiwi", "qty": 12}], cols)
        self.assertEqual(
            out,
            "\n".join([
                "+-------+-----+",
                "| Name  | Qty |",
                "+-------+-----+",
                "| apple |   3 |",
                "| kiwi  |  12 |",
                "+-------+-----+",
            ]),
        )

    def test_default_format_is_ascii(self):
        cols = _cols(("a", "A", {}))
        self.assertEqual(render_table([{"a": "x"}], cols), render_table([{"a": "x"}], cols, fmt="ascii"))

    def test_center_alignment(self):
        cols = _cols(("v", "Value", {"align": "center"}))
        out = render_table([{"v": "ab"}], cols)
        self.assertIn("|  ab   |", out)

    def test_center_odd_gap_puts_extra_space_right(self):
        cols = _cols(("v", "Value", {"align": "center"}))
        out = render_table([{"v": "a"}], cols)
        self.assertIn("|   a   |", out)

    def test_empty_records_render_header_only(self):
        cols = _cols(("a", "Alpha", {}), ("b", "B", {}))
        out = render_table([], cols)
        self.assertEqual(
            out,
            "\n".join([
                "+-------+---+",
                "| Alpha | B |",
                "+-------+---+",
                "+-------+---+",
            ]),
        )

    def test_none_renders_empty_cell(self):
        cols = _cols(("a", "A", {}))
        out = render_table([{"a": None}], cols)
        self.assertEqual(out.splitlines()[3], "|   |")

    def test_bool_and_float_and_int_values(self):
        cols = _cols(("a", "A", {}))
        out = render_table([{"a": True}, {"a": False}, {"a": 2.5}, {"a": -7}], cols)
        cells = [line.strip("| ") for line in out.splitlines()[3:-1]]
        self.assertEqual(cells, ["true", "false", "2.5", "-7"])

    def test_non_ascii_becomes_question_mark(self):
        cols = _cols(("a", "A", {}))
        out = render_table([{"a": "caf\u00e9"}], cols)
        self.assertIn("| caf? |", out)
        self.assertTrue(all(ord(ch) < 128 for ch in out))

    def test_control_characters_become_spaces(self):
        cols = _cols(("a", "A", {}))
        out = render_table([{"a": "x\ty\nz\x7f"}], cols)
        self.assertIn("| x y z  |", out)
        self.assertEqual(len(out.splitlines()), 5)

    def test_pipe_is_not_escaped_in_ascii(self):
        cols = _cols(("a", "A", {}))
        self.assertIn("| a|b |", render_table([{"a": "a|b"}], cols))

    def test_no_trailing_newline(self):
        cols = _cols(("a", "A", {}))
        self.assertFalse(render_table([{"a": "x"}], cols).endswith("\n"))


class TestRenderMarkdown(unittest.TestCase):
    def test_basic_table_with_alignment_row(self):
        cols = _cols(
            ("name", "Name", {}),
            ("qty", "Qty", {"align": "right"}),
            ("tag", "Tag", {"align": "center"}),
        )
        out = render_table(
            [{"name": "apple", "qty": 3, "tag": "x"}],
            cols,
            fmt="markdown",
        )
        self.assertEqual(
            out,
            "\n".join([
                "| Name  | Qty | Tag |",
                "| :---- | --: | :-: |",
                "| apple |   3 |  x  |",
            ]),
        )

    def test_min_separator_width_is_three(self):
        cols = _cols(("a", "A", {}))
        out = render_table([{"a": ""}], cols, fmt="markdown")
        self.assertEqual(out.splitlines()[1], "| :-- |")

    def test_pipe_and_backslash_escaped(self):
        cols = _cols(("a", "A", {}))
        out = render_table([{"a": "a|b\\c"}], cols, fmt="markdown")
        self.assertEqual(out.splitlines()[2], "| a\\|b\\\\c |")

    def test_newline_cannot_break_row(self):
        cols = _cols(("a", "A", {}))
        out = render_table([{"a": "one\ntwo"}], cols, fmt="markdown")
        self.assertEqual(len(out.splitlines()), 3)

    def test_empty_records_have_header_and_separator(self):
        cols = _cols(("a", "Alpha", {}))
        out = render_table([], cols, fmt="markdown")
        self.assertEqual(out, "| Alpha |\n| :---- |")

    def test_non_ascii_kept_in_markdown_is_question_mark(self):
        cols = _cols(("a", "A", {}))
        out = render_table([{"a": "\u00fcber"}], cols, fmt="markdown")
        self.assertIn("| ?ber |", out)


class TestTruncationInTables(unittest.TestCase):
    def test_cell_truncated_to_column_width(self):
        cols = _cols(("a", "A", {"max_width": 6}))
        out = render_table([{"a": "abcdefghij"}], cols)
        self.assertIn("| abc... |", out)
        self.assertTrue(all(len(line) == len(out.splitlines()[0]) for line in out.splitlines()))

    def test_header_truncated_too(self):
        cols = _cols(("a", "Long Header Name", {"max_width": 8}))
        out = render_table([{"a": "x"}], cols)
        self.assertIn("| Long ... |", out)

    def test_escape_sequence_not_split_by_truncation(self):
        cols = _cols(("a", "A", {"max_width": 4}))
        out = render_table([{"a": "ab|cd"}], cols, fmt="markdown")
        # "ab\|cd" is six pieces wide; budget 1 char + "..." keeps only "a".
        self.assertEqual(out.splitlines()[2], "| a... |")

    def test_max_width_one_hard_cut(self):
        cols = _cols(("a", "A", {"max_width": 1}))
        out = render_table([{"a": "xyz"}], cols)
        self.assertIn("| x |", out)


class TestOrdering(unittest.TestCase):
    def test_input_order_kept_by_default(self):
        cols = _cols(("a", "A", {}))
        out = render_table([{"a": "b"}, {"a": "a"}], cols).splitlines()
        self.assertEqual([out[3], out[4]], ["| b |", "| a |"])

    def test_sort_by_text(self):
        cols = _cols(("a", "A", {}), ("n", "N", {"align": "right"}))
        out = render_table(
            [{"a": "b", "n": 1}, {"a": "a", "n": 2}, {"a": "c", "n": 3}],
            cols,
            sort_by="a",
        ).splitlines()
        self.assertEqual([out[3].split("|")[1].strip(), out[4].split("|")[1].strip(), out[5].split("|")[1].strip()], ["a", "b", "c"])

    def test_sort_is_stable_on_ties(self):
        cols = _cols(("a", "A", {}), ("n", "N", {}))
        out = render_table(
            [{"a": "x", "n": "first"}, {"a": "x", "n": "second"}],
            cols,
            sort_by="a",
        ).splitlines()
        self.assertIn("first", out[3])
        self.assertIn("second", out[4])

    def test_sort_uses_displayed_text_of_mixed_types(self):
        cols = _cols(("v", "V", {}))
        out = render_table([{"v": 10}, {"v": 9}, {"v": "1"}], cols, sort_by="v").splitlines()
        self.assertEqual([out[3], out[4], out[5]], ["| 1  |", "| 10 |", "| 9  |"])

    def test_sort_by_unknown_key_rejected(self):
        cols = _cols(("a", "A", {}))
        with self.assertRaises(ValueError):
            render_table([], cols, sort_by="zzz")

    def test_sort_by_must_be_str(self):
        cols = _cols(("a", "A", {}))
        with self.assertRaises(TypeError):
            render_table([], cols, sort_by=["a"])  # type: ignore[arg-type]

    def test_sort_by_none_means_no_sort(self):
        cols = _cols(("a", "A", {}))
        out = render_table([{"a": "b"}, {"a": "a"}], cols, sort_by=None).splitlines()
        self.assertEqual(out[3], "| b |")


class TestInvalidArguments(unittest.TestCase):
    def setUp(self):
        self.cols = _cols(("a", "A", {}))

    def test_records_must_be_list_or_tuple(self):
        with self.assertRaises(TypeError):
            render_table({"a": "x"}, self.cols)  # type: ignore[arg-type]
        with self.assertRaises(TypeError):
            render_table("abc", self.cols)  # type: ignore[arg-type]
        with self.assertRaises(TypeError):
            render_table(None, self.cols)  # type: ignore[arg-type]

    def test_records_tuple_accepted(self):
        self.assertIn("| x |", render_table(({"a": "x"},), self.cols))

    def test_record_must_be_mapping(self):
        with self.assertRaises(TypeError):
            render_table(["x"], self.cols)  # type: ignore[list-item]
        with self.assertRaises(TypeError):
            render_table([["a", "x"]], self.cols)  # type: ignore[list-item]
        with self.assertRaises(TypeError):
            render_table([None], self.cols)  # type: ignore[list-item]

    def test_missing_key_rejected(self):
        with self.assertRaises(ValueError):
            render_table([{"b": "x"}], self.cols)

    def test_unsupported_value_type_rejected(self):
        for bad in (["list"], {"k": 1}, object(), b"bytes"):
            with self.subTest(bad=bad), self.assertRaises(TypeError):
                render_table([{"a": bad}], self.cols)

    def test_non_finite_float_rejected(self):
        for bad in (math.nan, math.inf, -math.inf):
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                render_table([{"a": bad}], self.cols)

    def test_huge_int_rejected_cleanly(self):
        huge = 10 ** 5000
        with self.assertRaises(ValueError):
            render_table([{"a": huge}], self.cols)

    def test_columns_must_be_list_or_tuple(self):
        with self.assertRaises(TypeError):
            render_table([], {"a": 1})  # type: ignore[arg-type]
        with self.assertRaises(TypeError):
            render_table([], None)  # type: ignore[arg-type]

    def test_columns_must_not_be_empty(self):
        with self.assertRaises(ValueError):
            render_table([], [])
        with self.assertRaises(ValueError):
            render_table([], ())

    def test_column_entries_must_be_column(self):
        with self.assertRaises(TypeError):
            render_table([], [{"key": "a", "header": "A"}])  # type: ignore[list-item]
        with self.assertRaises(TypeError):
            render_table([], ["a"])  # type: ignore[list-item]

    def test_duplicate_column_keys_rejected(self):
        cols = _cols(("a", "A", {}), ("a", "B", {}))
        with self.assertRaises(ValueError):
            render_table([], cols)

    def test_fmt_must_be_str(self):
        with self.assertRaises(TypeError):
            render_table([], self.cols, fmt=["ascii"])  # type: ignore[arg-type]

    def test_fmt_must_be_known(self):
        with self.assertRaises(ValueError):
            render_table([], self.cols, fmt="html")

    def test_public_constants(self):
        self.assertEqual(ALIGNMENTS, ("left", "right", "center"))
        self.assertEqual(FORMATS, ("ascii", "markdown"))
        self.assertEqual(ELLIPSIS, "...")


if __name__ == "__main__":
    unittest.main()
