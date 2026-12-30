import unittest
from dataclasses import FrozenInstanceError

from repo_ready.d30b_table_align_105 import (
    ASCII,
    CENTER,
    ELLIPSIS,
    LEFT,
    MARKDOWN,
    MIN_COLUMN_WIDTH,
    RIGHT,
    Column,
    render_table,
)

NAME = Column("name", "Name")
COUNT = Column("count", "Count", align=RIGHT)


class TestColumn(unittest.TestCase):
    def test_defaults(self) -> None:
        column = Column("a", "A")
        self.assertEqual(column.align, LEFT)
        self.assertIsNone(column.max_width)

    def test_is_frozen(self) -> None:
        with self.assertRaises(FrozenInstanceError):
            NAME.header = "other"  # type: ignore[misc]

    def test_rejects_non_str_key(self) -> None:
        with self.assertRaises(TypeError):
            Column(1, "A")  # type: ignore[arg-type]

    def test_rejects_bad_key_format(self) -> None:
        for key in ("", "1a", "a b", "a\n", "a-b", "é"):
            with self.subTest(key=key):
                with self.assertRaises(ValueError):
                    Column(key, "A")

    def test_rejects_non_str_header(self) -> None:
        with self.assertRaises(TypeError):
            Column("a", None)  # type: ignore[arg-type]

    def test_rejects_non_str_align(self) -> None:
        with self.assertRaises(TypeError):
            Column("a", "A", align=["left"])  # type: ignore[arg-type]

    def test_rejects_unknown_align(self) -> None:
        for align in ("", "Left", "justify"):
            with self.subTest(align=align):
                with self.assertRaises(ValueError):
                    Column("a", "A", align=align)

    def test_rejects_non_int_max_width(self) -> None:
        for width in (4.0, "4", True):
            with self.subTest(width=width):
                with self.assertRaises(TypeError):
                    Column("a", "A", max_width=width)  # type: ignore[arg-type]

    def test_rejects_small_max_width(self) -> None:
        for width in (0, 1, 2, -5):
            with self.subTest(width=width):
                with self.assertRaises(ValueError):
                    Column("a", "A", max_width=width)

    def test_accepts_minimum_max_width(self) -> None:
        self.assertEqual(Column("a", "A", max_width=MIN_COLUMN_WIDTH).max_width, 3)


class TestRenderAscii(unittest.TestCase):
    def test_basic_table(self) -> None:
        text = render_table([NAME, COUNT], [{"name": "alpha", "count": 3}])
        self.assertEqual(
            text,
            "+-------+-------+\n"
            "| Name  | Count |\n"
            "+-------+-------+\n"
            "| alpha |     3 |\n"
            "+-------+-------+",
        )

    def test_header_only_when_no_rows(self) -> None:
        text = render_table([NAME], [])
        self.assertEqual(text, "+------+\n| Name |\n+------+\n+------+")

    def test_minimum_width_applies(self) -> None:
        text = render_table([Column("a", "A")], [{"a": "x"}])
        self.assertIn("| A   |", text)
        self.assertIn("| x   |", text)

    def test_center_alignment_extra_space_goes_right(self) -> None:
        text = render_table([Column("a", "H", align=CENTER)], [{"a": "ab"}])
        self.assertIn("| ab  |", text)  # width 3, gap 1 -> extra space on the right
        text = render_table([Column("a", "Header", align=CENTER)], [{"a": "x"}])
        self.assertIn("|   x    |", text)

    def test_right_alignment(self) -> None:
        text = render_table([Column("a", "Header", align=RIGHT)], [{"a": "x"}])
        self.assertIn("|      x |", text)

    def test_columns_widen_to_longest_cell(self) -> None:
        rows = [{"name": "a"}, {"name": "abcdefgh"}]
        text = render_table([NAME], rows)
        for line in text.splitlines():
            self.assertEqual(len(line), len(text.splitlines()[0]))
        self.assertIn("| abcdefgh |", text)

    def test_no_trailing_newline(self) -> None:
        self.assertFalse(render_table([NAME], [{"name": "a"}]).endswith("\n"))

    def test_rows_keep_input_order_without_sort(self) -> None:
        text = render_table([NAME], [{"name": "b"}, {"name": "a"}])
        self.assertLess(text.index("| b"), text.index("| a"))

    def test_sort_by_orders_rows_stably(self) -> None:
        rows = [
            {"name": "b", "count": 1},
            {"name": "a", "count": 2},
            {"name": "b", "count": 3},
        ]
        text = render_table([NAME, COUNT], rows, sort_by="name")
        body = [line for line in text.splitlines() if line.startswith("| ") and "Name" not in line]
        self.assertEqual([line.split("|")[2].strip() for line in body], ["2", "1", "3"])

    def test_output_is_deterministic(self) -> None:
        rows = [{"name": "x", "count": 1.5}, {"name": "y", "count": None}]
        self.assertEqual(
            render_table([NAME, COUNT], rows, sort_by="count"),
            render_table([NAME, COUNT], rows, sort_by="count"),
        )

    def test_empty_string_cell_is_blank(self) -> None:
        text = render_table([NAME], [{"name": ""}])
        self.assertIn("|      |", text)

    def test_ascii_output_is_ascii_only(self) -> None:
        text = render_table([NAME], [{"name": "café ✓"}])
        text.encode("ascii")
        self.assertIn("caf? ?", text)

    def test_control_characters_become_spaces(self) -> None:
        text = render_table([NAME], [{"name": "a\tb\nc\rd\x01e"}])
        self.assertIn("| a b c d e |", text)

    def test_ascii_style_does_not_escape_pipes(self) -> None:
        self.assertIn("| a|b  |", render_table([NAME], [{"name": "a|b"}]))


class TestRenderMarkdown(unittest.TestCase):
    def test_basic_pipe_table(self) -> None:
        text = render_table([NAME, COUNT], [{"name": "alpha", "count": 3}], style=MARKDOWN)
        self.assertEqual(
            text,
            "| Name  | Count |\n"
            "| :---- | ----: |\n"
            "| alpha |     3 |",
        )

    def test_center_separator(self) -> None:
        text = render_table([Column("a", "H", align=CENTER)], [], style=MARKDOWN)
        self.assertEqual(text.splitlines()[1], "| :-: |")

    def test_pipe_and_backslash_and_backtick_escaped(self) -> None:
        text = render_table([NAME], [{"name": "a|b\\c`d"}], style=MARKDOWN)
        self.assertIn("a\\|b\\\\c\\`d", text)

    def test_markdown_keeps_non_ascii(self) -> None:
        self.assertIn("café", render_table([NAME], [{"name": "café"}], style=MARKDOWN))

    def test_markdown_control_characters_become_spaces(self) -> None:
        text = render_table([NAME], [{"name": "a\nb"}], style=MARKDOWN)
        self.assertEqual(len(text.splitlines()), 3)

    def test_escaped_width_counts_escape_characters(self) -> None:
        text = render_table([NAME], [{"name": "||"}], style=MARKDOWN)
        self.assertIn("| \\|\\| |", text)


class TestTruncation(unittest.TestCase):
    def test_truncates_with_ellipsis(self) -> None:
        column = Column("a", "A", max_width=8)
        text = render_table([column], [{"a": "abcdefghijk"}])
        self.assertIn("| abcde" + ELLIPSIS + " |", text)

    def test_no_truncation_at_exact_limit(self) -> None:
        column = Column("a", "A", max_width=5)
        self.assertIn("| abcde |", render_table([column], [{"a": "abcde"}]))

    def test_minimum_width_gives_bare_ellipsis(self) -> None:
        column = Column("a", "A", max_width=MIN_COLUMN_WIDTH)
        self.assertIn("| ... |", render_table([column], [{"a": "abcdef"}]))

    def test_header_is_truncated_too(self) -> None:
        column = Column("a", "Very long header", max_width=6)
        self.assertIn("| Ver... |", render_table([column], []))

    def test_truncation_never_splits_escape_sequence(self) -> None:
        column = Column("a", "A", max_width=5)
        text = render_table([column], [{"a": "ab|cd"}], style=MARKDOWN)
        self.assertIn("ab...", text)
        self.assertNotIn("\\", text.splitlines()[2])

    def test_truncated_cell_fits_max_width(self) -> None:
        column = Column("a", "A", max_width=7)
        text = render_table([column], [{"a": "x" * 50}])
        self.assertIn("| xxxx... |", text)


class TestValues(unittest.TestCase):
    def test_none_renders_blank(self) -> None:
        self.assertIn("|      |", render_table([NAME], [{"name": None}]))

    def test_bool_renders_as_word(self) -> None:
        text = render_table([Column("a", "A")], [{"a": True}, {"a": False}])
        self.assertIn("| true  |", text)
        self.assertIn("| false |", text)

    def test_int_and_huge_int(self) -> None:
        big = 10**60
        text = render_table([COUNT], [{"count": 0}, {"count": -7}, {"count": big}])
        self.assertIn(str(big), text)
        self.assertIn("-7 |", text)

    def test_float_uses_repr(self) -> None:
        text = render_table([COUNT], [{"count": 1.5}, {"count": 1e300}])
        self.assertIn("1.5", text)
        self.assertIn("1e+300", text)

    def test_rejects_non_finite_float(self) -> None:
        for value in (float("nan"), float("inf"), float("-inf")):
            with self.subTest(value=value):
                with self.assertRaises(ValueError):
                    render_table([COUNT], [{"count": value}])

    def test_rejects_unsupported_value_types(self) -> None:
        for value in ([1], {"a": 1}, (1,), b"x", object(), 1j):
            with self.subTest(value=value):
                with self.assertRaises(TypeError):
                    render_table([NAME], [{"name": value}])

    def test_rejects_lone_surrogate(self) -> None:
        with self.assertRaises(ValueError):
            render_table([NAME], [{"name": "\ud800"}])

    def test_lone_surrogate_in_header_rejected(self) -> None:
        with self.assertRaises(ValueError):
            render_table([Column("a", "\udc80")], [])


class TestInvalidArguments(unittest.TestCase):
    def test_columns_must_be_list_or_tuple(self) -> None:
        for columns in (NAME, None, "name", {"name": NAME}, iter([NAME])):
            with self.subTest(columns=columns):
                with self.assertRaises(TypeError):
                    render_table(columns, [])  # type: ignore[arg-type]

    def test_columns_must_not_be_empty(self) -> None:
        with self.assertRaises(ValueError):
            render_table([], [])

    def test_each_column_must_be_column(self) -> None:
        for item in ("name", ("name", "Name"), None, {"key": "name"}):
            with self.subTest(item=item):
                with self.assertRaises(TypeError):
                    render_table([item], [])  # type: ignore[list-item]

    def test_duplicate_column_keys_rejected(self) -> None:
        with self.assertRaises(ValueError):
            render_table([NAME, Column("name", "Other")], [])

    def test_rows_must_be_list_or_tuple(self) -> None:
        for rows in ({"name": "a"}, None, "abc", ({"name": "a"} for _ in range(1))):
            with self.subTest(rows=rows):
                with self.assertRaises(TypeError):
                    render_table([NAME], rows)  # type: ignore[arg-type]

    def test_each_row_must_be_mapping(self) -> None:
        for row in (["a"], "a", None, 3, ("name", "a")):
            with self.subTest(row=row):
                with self.assertRaises(TypeError):
                    render_table([NAME], [row])  # type: ignore[list-item]

    def test_row_keys_must_be_str(self) -> None:
        with self.assertRaises(TypeError):
            render_table([NAME], [{"name": "a", 1: "b"}])

    def test_row_missing_key_rejected(self) -> None:
        with self.assertRaises(ValueError):
            render_table([NAME, COUNT], [{"name": "a"}])

    def test_row_unknown_key_rejected_even_if_unused(self) -> None:
        with self.assertRaises(ValueError):
            render_table([NAME], [{"name": "a", "extra": None}])

    def test_error_reports_row_index(self) -> None:
        with self.assertRaisesRegex(ValueError, "row 1"):
            render_table([NAME], [{"name": "a"}, {"name": "b", "x": 1}])

    def test_style_must_be_str(self) -> None:
        with self.assertRaises(TypeError):
            render_table([NAME], [], style=None)  # type: ignore[arg-type]

    def test_style_must_be_known(self) -> None:
        for style in ("", "html", "Markdown", "ascii\n"):
            with self.subTest(style=style):
                with self.assertRaises(ValueError):
                    render_table([NAME], [], style=style)

    def test_sort_by_must_be_str(self) -> None:
        with self.assertRaises(TypeError):
            render_table([NAME], [], sort_by=0)  # type: ignore[arg-type]

    def test_sort_by_must_name_a_column(self) -> None:
        with self.assertRaises(ValueError):
            render_table([NAME], [], sort_by="missing")
        with self.assertRaises(ValueError):
            render_table([NAME], [], sort_by="")

    def test_sort_by_none_keeps_order(self) -> None:
        text = render_table([NAME], [{"name": "b"}, {"name": "a"}], sort_by=None)
        self.assertLess(text.index("| b"), text.index("| a"))


class TestEdgeCases(unittest.TestCase):
    def test_tuples_are_accepted(self) -> None:
        text = render_table((NAME,), ({"name": "a"},), style=ASCII)
        self.assertIn("| a    |", text)

    def test_many_columns_align(self) -> None:
        columns = [Column(f"c{i}", f"H{i}") for i in range(12)]
        rows = [{f"c{i}": str(i) * (i + 1) for i in range(12)}]
        lines = render_table(columns, rows).splitlines()
        self.assertEqual(len({len(line) for line in lines}), 1)

    def test_input_records_not_mutated(self) -> None:
        row = {"name": "a"}
        render_table([NAME], [row])
        self.assertEqual(row, {"name": "a"})


if __name__ == "__main__":
    unittest.main()
