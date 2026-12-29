import unittest
from dataclasses import FrozenInstanceError

from repo_ready.d29a_table_align_035 import Column, format_cell, render_table

HUGE = 10**5000  # exceeds the int->str digit limit on CPython 3.11+


class TestColumn(unittest.TestCase):
    def test_defaults(self) -> None:
        col = Column("name")
        self.assertEqual(col.title, "name")
        self.assertEqual(col.align, "left")
        self.assertIsNone(col.max_width)

    def test_header_overrides_title(self) -> None:
        self.assertEqual(Column("name", header="Name").title, "Name")

    def test_is_frozen(self) -> None:
        with self.assertRaises(FrozenInstanceError):
            Column("name").key = "other"  # type: ignore[misc]

    def test_key_must_be_str(self) -> None:
        with self.assertRaises(TypeError):
            Column(1)  # type: ignore[arg-type]

    def test_key_must_be_non_empty(self) -> None:
        with self.assertRaises(ValueError):
            Column("")

    def test_header_must_be_str_or_none(self) -> None:
        with self.assertRaises(TypeError):
            Column("a", header=3)  # type: ignore[arg-type]

    def test_align_must_be_known(self) -> None:
        with self.assertRaises(ValueError):
            Column("a", align="justify")  # type: ignore[arg-type]

    def test_align_must_be_str(self) -> None:
        with self.assertRaises(ValueError):
            Column("a", align=["left"])  # type: ignore[arg-type]

    def test_max_width_rejects_bool(self) -> None:
        with self.assertRaises(TypeError):
            Column("a", max_width=True)  # type: ignore[arg-type]

    def test_max_width_rejects_float(self) -> None:
        with self.assertRaises(TypeError):
            Column("a", max_width=3.0)  # type: ignore[arg-type]

    def test_max_width_must_be_positive(self) -> None:
        with self.assertRaises(ValueError):
            Column("a", max_width=0)


class TestFormatCell(unittest.TestCase):
    def test_none_is_empty(self) -> None:
        self.assertEqual(format_cell(None), "")

    def test_bool_is_lowercase_word(self) -> None:
        self.assertEqual(format_cell(True), "true")
        self.assertEqual(format_cell(False), "false")

    def test_int_and_float(self) -> None:
        self.assertEqual(format_cell(42), "42")
        self.assertEqual(format_cell(-1.5), "-1.5")

    def test_huge_int_is_value_error_not_overflow(self) -> None:
        with self.assertRaises(ValueError):
            format_cell(HUGE)

    def test_list_is_type_error(self) -> None:
        with self.assertRaises(TypeError):
            format_cell(["a"])

    def test_dict_is_type_error(self) -> None:
        with self.assertRaises(TypeError):
            format_cell({"a": 1})

    def test_control_whitespace_becomes_space(self) -> None:
        self.assertEqual(format_cell("a\nb\tc\rd"), "a b c d")

    def test_markdown_escapes_pipe_and_backslash(self) -> None:
        self.assertEqual(format_cell("a|b\\c"), "a\\|b\\\\c")

    def test_ascii_does_not_escape_pipe(self) -> None:
        self.assertEqual(format_cell("a|b", fmt="ascii"), "a|b")

    def test_ascii_replaces_non_ascii(self) -> None:
        self.assertEqual(format_cell("café", fmt="ascii"), "caf?")

    def test_markdown_keeps_non_ascii(self) -> None:
        self.assertEqual(format_cell("café"), "café")

    def test_truncates_with_ellipsis(self) -> None:
        self.assertEqual(format_cell("abcdefgh", max_width=6), "abc...")

    def test_truncation_at_exact_length_is_noop(self) -> None:
        self.assertEqual(format_cell("abcdef", max_width=6), "abcdef")

    def test_tiny_width_cuts_without_ellipsis(self) -> None:
        self.assertEqual(format_cell("abcdef", max_width=2), "ab")

    def test_width_three_cuts_without_ellipsis(self) -> None:
        self.assertEqual(format_cell("abcdef", max_width=3), "abc")

    def test_truncate_before_escape(self) -> None:
        # Raw text "a|bcdef" is cut to "a|..." first, then the pipe is escaped.
        self.assertEqual(format_cell("a|bcdef", max_width=5), "a\\|...")

    def test_max_width_rejects_bool(self) -> None:
        with self.assertRaises(TypeError):
            format_cell("a", max_width=True)

    def test_max_width_rejects_str(self) -> None:
        with self.assertRaises(TypeError):
            format_cell("a", max_width="3")  # type: ignore[arg-type]

    def test_max_width_must_be_positive(self) -> None:
        with self.assertRaises(ValueError):
            format_cell("a", max_width=0)

    def test_unknown_fmt(self) -> None:
        with self.assertRaises(ValueError):
            format_cell("a", fmt="html")

    def test_fmt_must_be_str(self) -> None:
        with self.assertRaises(ValueError):
            format_cell("a", fmt=None)  # type: ignore[arg-type]


class TestRenderMarkdown(unittest.TestCase):
    def test_basic_table_with_alignment(self) -> None:
        cols = [Column("name"), Column("n", header="Count", align="right"), Column("c", align="center")]
        rows = [{"name": "alpha", "n": 3, "c": "x"}, {"name": "b", "n": 120, "c": "yy"}]
        out = render_table(rows, cols)
        self.assertEqual(
            out.split("\n"),
            [
                "| name  | Count |  c  |",
                "| :---- | ----: | :-: |",
                "| alpha |     3 |  x  |",
                "| b     |   120 |  yy |",
            ],
        )

    def test_separator_width_minimum_three(self) -> None:
        out = render_table([{"a": "x"}], [Column("a", align="center")])
        self.assertEqual(out.split("\n")[1], "| :-: |")

    def test_pipe_in_cell_is_escaped(self) -> None:
        out = render_table([{"a": "x|y"}], [Column("a")])
        self.assertIn("x\\|y", out)

    def test_header_only_when_no_rows(self) -> None:
        out = render_table([], [Column("a")])
        self.assertEqual(out, "| a   |\n| :-- |")

    def test_no_trailing_newline(self) -> None:
        self.assertFalse(render_table([{"a": 1}], [Column("a")]).endswith("\n"))

    def test_missing_key_is_empty_cell(self) -> None:
        out = render_table([{}], [Column("a")])
        self.assertEqual(out.split("\n")[2], "|     |")

    def test_extra_keys_are_ignored(self) -> None:
        out = render_table([{"a": 1, "zzz": "extra"}], [Column("a")])
        self.assertEqual(out.split("\n")[2], "| 1   |")

    def test_truncated_column(self) -> None:
        out = render_table([{"a": "abcdefghij"}], [Column("a", max_width=5)])
        self.assertIn("ab...", out)

    def test_truncated_header(self) -> None:
        out = render_table([], [Column("abcdefgh", max_width=4)])
        self.assertEqual(out.split("\n")[0], "| a... |")


class TestRenderAscii(unittest.TestCase):
    def test_basic_ascii_table(self) -> None:
        cols = [Column("name"), Column("n", header="Count", align="right")]
        out = render_table([{"name": "alpha", "n": 3}], cols, fmt="ascii")
        self.assertEqual(
            out.split("\n"),
            [
                "+-------+-------+",
                "| name  | Count |",
                "+-------+-------+",
                "| alpha |     3 |",
                "+-------+-------+",
            ],
        )

    def test_ascii_header_only(self) -> None:
        out = render_table([], [Column("a")], fmt="ascii")
        self.assertEqual(out.split("\n"), ["+---+", "| a |", "+---+"])

    def test_ascii_pipe_not_escaped(self) -> None:
        out = render_table([{"a": "x|y"}], [Column("a")], fmt="ascii")
        self.assertIn("x|y", out)


class TestOrdering(unittest.TestCase):
    def test_input_order_kept_by_default(self) -> None:
        rows = [{"a": "b"}, {"a": "a"}]
        out = render_table(rows, [Column("a")])
        self.assertEqual([line.split("|")[1].strip() for line in out.split("\n")[2:]], ["b", "a"])

    def test_sort_by_single_key(self) -> None:
        rows = [{"a": "b"}, {"a": "a"}, {"a": "c"}]
        out = render_table(rows, [Column("a")], sort_by=["a"])
        self.assertEqual([line.split("|")[1].strip() for line in out.split("\n")[2:]], ["a", "b", "c"])

    def test_sort_is_stable(self) -> None:
        rows = [{"k": "1", "v": "first"}, {"k": "0", "v": "x"}, {"k": "1", "v": "second"}]
        out = render_table(rows, [Column("k"), Column("v")], sort_by=("k",))
        values = [line.split("|")[2].strip() for line in out.split("\n")[2:]]
        self.assertEqual(values, ["x", "first", "second"])

    def test_sort_by_numbers_uses_display_text(self) -> None:
        rows = [{"n": 10}, {"n": 9}]
        out = render_table(rows, [Column("n")], sort_by=["n"])
        self.assertEqual([line.split("|")[1].strip() for line in out.split("\n")[2:]], ["10", "9"])

    def test_sort_key_must_be_column(self) -> None:
        with self.assertRaises(ValueError):
            render_table([], [Column("a")], sort_by=["b"])

    def test_sort_key_must_be_str(self) -> None:
        with self.assertRaises(TypeError):
            render_table([], [Column("a")], sort_by=[1])  # type: ignore[list-item]

    def test_sort_by_str_is_rejected(self) -> None:
        with self.assertRaises(TypeError):
            render_table([], [Column("a")], sort_by="a")  # type: ignore[arg-type]

    def test_sort_on_invalid_value_still_type_error(self) -> None:
        with self.assertRaises(TypeError):
            render_table([{"a": [1]}, {"a": 2}], [Column("a")], sort_by=["a"])


class TestRenderValidation(unittest.TestCase):
    def test_no_columns(self) -> None:
        with self.assertRaises(ValueError):
            render_table([], [])

    def test_columns_must_be_sequence_not_str(self) -> None:
        with self.assertRaises(TypeError):
            render_table([], "ab")  # type: ignore[arg-type]

    def test_columns_must_be_none_safe(self) -> None:
        with self.assertRaises(TypeError):
            render_table([], None)  # type: ignore[arg-type]

    def test_column_items_must_be_column(self) -> None:
        with self.assertRaises(TypeError):
            render_table([], ["a"])  # type: ignore[list-item]

    def test_duplicate_column_keys(self) -> None:
        with self.assertRaises(ValueError):
            render_table([], [Column("a"), Column("a", header="b")])

    def test_records_must_not_be_str(self) -> None:
        with self.assertRaises(TypeError):
            render_table("abc", [Column("a")])  # type: ignore[arg-type]

    def test_records_must_not_be_single_mapping(self) -> None:
        with self.assertRaises(TypeError):
            render_table({"a": 1}, [Column("a")])  # type: ignore[arg-type]

    def test_record_must_be_mapping(self) -> None:
        with self.assertRaises(TypeError):
            render_table([["a", 1]], [Column("a")])  # type: ignore[list-item]

    def test_record_none_is_type_error(self) -> None:
        with self.assertRaises(TypeError):
            render_table([None], [Column("a")])  # type: ignore[list-item]

    def test_unsupported_value_in_record(self) -> None:
        with self.assertRaises(TypeError):
            render_table([{"a": {"nested": 1}}], [Column("a")])

    def test_unsupported_value_in_unused_column_still_rejected(self) -> None:
        # Every value in a record is validated even when a column ignores it.
        with self.assertRaises(TypeError):
            render_table([{"a": 1, "b": set()}], [Column("a")])

    def test_huge_int_in_record(self) -> None:
        with self.assertRaises(ValueError):
            render_table([{"a": HUGE}], [Column("a")])

    def test_unknown_fmt(self) -> None:
        with self.assertRaises(ValueError):
            render_table([], [Column("a")], fmt="csv")

    def test_fmt_none(self) -> None:
        with self.assertRaises(ValueError):
            render_table([], [Column("a")], fmt=None)  # type: ignore[arg-type]

    def test_records_may_be_generator(self) -> None:
        out = render_table(({"a": i} for i in range(2)), [Column("a")])
        self.assertEqual(len(out.split("\n")), 4)


if __name__ == "__main__":
    unittest.main()
