import unittest

from repo_ready.d30b_table_align_185 import (
    ELLIPSIS,
    MIN_MAX_WIDTH,
    Column,
    columns_from_records,
    format_cell,
    format_table,
)

RECORDS = [
    {"name": "alpha", "count": 3, "ratio": 0.5},
    {"name": "be", "count": 12, "ratio": None},
]
COLUMNS = [
    Column("name", header="Name"),
    Column("count", header="Count", align="right"),
    Column("ratio", align="center"),
]


class TestColumn(unittest.TestCase):
    def test_title_defaults_to_key(self) -> None:
        self.assertEqual(Column("k").title, "k")
        self.assertEqual(Column("k", header="Key").title, "Key")
        self.assertEqual(Column("k", header="").title, "")

    def test_invalid_key(self) -> None:
        for key in ("", None, 1):
            with self.subTest(key=key), self.assertRaises(ValueError):
                Column(key)  # type: ignore[arg-type]

    def test_invalid_header(self) -> None:
        with self.assertRaises(TypeError):
            Column("k", header=1)  # type: ignore[arg-type]

    def test_invalid_align(self) -> None:
        for align in ("LEFT", "", "middle", None):
            with self.subTest(align=align), self.assertRaises(ValueError):
                Column("k", align=align)  # type: ignore[arg-type]

    def test_max_width_bounds(self) -> None:
        self.assertEqual(Column("k", max_width=MIN_MAX_WIDTH).max_width, MIN_MAX_WIDTH)
        for width in (MIN_MAX_WIDTH - 1, 0, -5):
            with self.subTest(width=width), self.assertRaises(ValueError):
                Column("k", max_width=width)
        for width in (True, 4.0, "4"):
            with self.subTest(width=width), self.assertRaises(TypeError):
                Column("k", max_width=width)  # type: ignore[arg-type]


class TestFormatCell(unittest.TestCase):
    def test_values(self) -> None:
        expected = [
            (None, ""),
            (True, "true"),
            (False, "false"),
            (0, "0"),
            (-7, "-7"),
            (1.5, "1.5"),
            ("text", "text"),
        ]
        for value, text in expected:
            with self.subTest(value=value):
                self.assertEqual(format_cell(value), text)

    def test_non_finite_float_rejected(self) -> None:
        for value in (float("nan"), float("inf"), float("-inf")):
            with self.subTest(value=value), self.assertRaises(ValueError):
                format_cell(value)

    def test_unsupported_type_rejected(self) -> None:
        for value in (b"x", [1], {"a": 1}, object()):
            with self.subTest(value=value), self.assertRaises(TypeError):
                format_cell(value)  # type: ignore[arg-type]


class TestFormatTableAscii(unittest.TestCase):
    def test_happy_path(self) -> None:
        expected = "\n".join(
            [
                "+-------+-------+-------+",
                "| Name  | Count | ratio |",
                "+-------+-------+-------+",
                "| alpha |     3 |  0.5  |",
                "| be    |    12 |       |",
                "+-------+-------+-------+",
            ]
        )
        self.assertEqual(format_table(RECORDS, COLUMNS), expected)

    def test_empty_records_renders_header_only(self) -> None:
        expected = "\n".join(["+---+", "| a |", "+---+"])
        self.assertEqual(format_table([], [Column("a")]), expected)

    def test_empty_strings_and_header(self) -> None:
        expected = "\n".join(["+---+", "|   |", "+---+", "|   |", "+---+"])
        self.assertEqual(format_table([{"a": ""}], [Column("a", header="")]), expected)

    def test_center_puts_extra_space_on_right(self) -> None:
        table = format_table([{"a": "x"}, {"a": "wxyz"}], [Column("a", align="center")])
        self.assertIn("|  x   |", table.splitlines())

    def test_extra_keys_ignored_and_column_order_kept(self) -> None:
        table = format_table([{"b": 2, "a": 1, "z": 9}], [Column("b"), Column("a")])
        self.assertEqual(table.splitlines()[3], "| 2 | 1 |")

    def test_truncation(self) -> None:
        table = format_table([{"a": "abcdefgh"}, {"a": "abcd"}], [Column("a", max_width=5)])
        lines = table.splitlines()
        self.assertEqual(lines[3], "| ab" + ELLIPSIS + " |")
        self.assertEqual(lines[4], "| abcd  |")

    def test_truncation_boundary_exact_width_kept(self) -> None:
        table = format_table([{"a": "abcde"}], [Column("a", max_width=5)])
        self.assertEqual(table.splitlines()[3], "| abcde |")

    def test_header_truncated(self) -> None:
        table = format_table([], [Column("a", header="long header", max_width=6)])
        self.assertEqual(table.splitlines()[1], "| lon... |")

    def test_control_characters_escaped(self) -> None:
        table = format_table([{"a": "x\ny\tz\r\x00\x7f"}], [Column("a")])
        self.assertEqual(table.splitlines()[3], "| x\\ny\\tz\\r\\x00\\x7f |")
        self.assertEqual(len(table.splitlines()), 5)

    def test_c1_controls_and_line_separators_escaped(self) -> None:
        value = "a\x85b\N{LINE SEPARATOR}c\N{PARAGRAPH SEPARATOR}d"
        table = format_table([{"a": value}], [Column("a")])
        self.assertEqual(table.splitlines()[3], "| a\\x85b\\u2028c\\u2029d |")
        self.assertEqual(len(table.splitlines()), 5)

    def test_truncation_never_splits_escape(self) -> None:
        table = format_table([{"a": "ab\ncdef"}], [Column("a", max_width=6)])
        self.assertEqual(table.splitlines()[3], "| ab... |")

    def test_pipe_not_escaped_in_ascii(self) -> None:
        table = format_table([{"a": "x|y"}], [Column("a")])
        self.assertEqual(table.splitlines()[3], "| x|y |")


class TestFormatTableMarkdown(unittest.TestCase):
    def test_happy_path(self) -> None:
        expected = "\n".join(
            [
                "| Name  | Count | ratio |",
                "| :---- | ----: | :---: |",
                "| alpha |     3 |  0.5  |",
                "| be    |    12 |       |",
            ]
        )
        self.assertEqual(format_table(RECORDS, COLUMNS, style="markdown"), expected)

    def test_minimum_width_and_empty_records(self) -> None:
        expected = "\n".join(["| a   |", "| :-- |"])
        self.assertEqual(format_table([], [Column("a")], style="markdown"), expected)

    def test_pipe_and_backslash_escaped(self) -> None:
        table = format_table([{"a": "x|y\\z"}], [Column("a")], style="markdown")
        self.assertEqual(table.splitlines()[2], "| x\\|y\\\\z |")

    def test_truncation_never_splits_markdown_escape(self) -> None:
        table = format_table([{"a": "ab|cdef"}], [Column("a", max_width=6)], style="markdown")
        self.assertEqual(table.splitlines()[2], "| ab... |")


class TestSorting(unittest.TestCase):
    def test_stable_sort_with_none_first(self) -> None:
        records = [
            {"k": 2, "id": "a"},
            {"k": None, "id": "b"},
            {"k": 1, "id": "c"},
            {"k": 2, "id": "d"},
            {"k": 1.5, "id": "e"},
        ]
        table = format_table(records, [Column("id"), Column("k")], style="markdown", sort_by="k")
        self.assertEqual([line[2] for line in table.splitlines()[2:]], list("bcead"))

    def test_input_order_kept_without_sort(self) -> None:
        records = [{"id": "z"}, {"id": "a"}]
        table = format_table(records, [Column("id")], style="markdown")
        self.assertEqual([line[2] for line in table.splitlines()[2:]], ["z", "a"])

    def test_unknown_sort_key(self) -> None:
        with self.assertRaises(ValueError):
            format_table([{"a": 1}], [Column("a")], sort_by="b")

    def test_mixed_types_rejected(self) -> None:
        for values in ([1, "x"], [True, 1], ["x", False]):
            records = [{"a": value} for value in values]
            with self.subTest(values=values), self.assertRaises(TypeError):
                format_table(records, [Column("a")], sort_by="a")

    def test_non_finite_sort_value_rejected(self) -> None:
        with self.assertRaises(ValueError):
            format_table([{"a": 1.0}, {"a": float("nan")}], [Column("a")], sort_by="a")


class TestFormatTableValidation(unittest.TestCase):
    def test_invalid_style(self) -> None:
        for style in ("html", "", "ASCII", None):
            with self.subTest(style=style), self.assertRaises(ValueError):
                format_table([], [Column("a")], style=style)  # type: ignore[arg-type]

    def test_columns_validation(self) -> None:
        with self.assertRaises(ValueError):
            format_table([], [])
        with self.assertRaises(ValueError):
            format_table([], [Column("a"), Column("a", header="other")])
        for columns in ("a", ["a"], None, {Column("a")}):
            with self.subTest(columns=columns), self.assertRaises(TypeError):
                format_table([], columns)  # type: ignore[arg-type]

    def test_records_validation(self) -> None:
        for records in ("abc", None, {"a": 1}, [["a", 1]], [{"a": 1}, "x"]):
            with self.subTest(records=records), self.assertRaises(TypeError):
                format_table(records, [Column("a")])  # type: ignore[arg-type]

    def test_missing_key_rejected(self) -> None:
        with self.assertRaisesRegex(ValueError, "record 1 is missing keys"):
            format_table([{"a": 1}, {"b": 2}], [Column("a")])

    def test_non_string_record_key_rejected(self) -> None:
        with self.assertRaises(TypeError):
            format_table([{"a": 1, 2: "x"}], [Column("a")])  # type: ignore[dict-item]

    def test_bad_cell_values_rejected(self) -> None:
        with self.assertRaises(TypeError):
            format_table([{"a": [1]}], [Column("a")])  # type: ignore[dict-item]
        with self.assertRaises(ValueError):
            format_table([{"a": float("inf")}], [Column("a")])

    def test_deterministic(self) -> None:
        first = format_table(RECORDS, COLUMNS, style="markdown", sort_by="count")
        second = format_table(list(RECORDS), list(COLUMNS), style="markdown", sort_by="count")
        self.assertEqual(first, second)


class TestColumnsFromRecords(unittest.TestCase):
    def test_sorted_union_of_keys(self) -> None:
        columns = columns_from_records([{"b": 1, "a": 2}, {"c": 3, "a": 4}])
        self.assertEqual([column.key for column in columns], ["a", "b", "c"])
        self.assertTrue(all(column.align == "left" for column in columns))

    def test_empty(self) -> None:
        self.assertEqual(columns_from_records([]), [])

    def test_invalid(self) -> None:
        with self.assertRaises(TypeError):
            columns_from_records([{1: "x"}])  # type: ignore[dict-item]
        with self.assertRaises(TypeError):
            columns_from_records(["ab"])  # type: ignore[list-item]
        with self.assertRaises(ValueError):
            columns_from_records([{"": 1}])


if __name__ == "__main__":
    unittest.main()
