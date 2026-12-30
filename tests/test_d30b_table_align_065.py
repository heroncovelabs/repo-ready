import unittest

from repo_ready.d30b_table_align_065 import (
    ELLIPSIS,
    MIN_WIDTH,
    Column,
    escape_cell,
    format_value,
    render_table,
)

RECORDS = [
    {"name": "beta", "count": 12, "ok": True},
    {"name": "alpha", "count": 3, "ok": False},
]
COLUMNS = [
    Column("name", "Name"),
    Column("count", "Count", align="right"),
    Column("ok", align="center"),
]


class TestColumn(unittest.TestCase):
    def test_defaults(self) -> None:
        column = Column("key")
        self.assertEqual(column.title, "key")
        self.assertEqual(column.align, "left")
        self.assertIsNone(column.max_width)

    def test_header_overrides_title(self) -> None:
        self.assertEqual(Column("key", "Key").title, "Key")
        self.assertEqual(Column("key", "").title, "")

    def test_min_width_boundary_accepted(self) -> None:
        self.assertEqual(Column("k", max_width=MIN_WIDTH).max_width, MIN_WIDTH)

    def test_invalid_values_rejected(self) -> None:
        cases = [
            ({"key": ""}, ValueError),
            ({"key": 1}, ValueError),
            ({"key": "k", "header": 5}, TypeError),
            ({"key": "k", "align": "middle"}, ValueError),
            ({"key": "k", "align": "LEFT"}, ValueError),
            ({"key": "k", "max_width": MIN_WIDTH - 1}, ValueError),
            ({"key": "k", "max_width": 0}, ValueError),
            ({"key": "k", "max_width": -5}, ValueError),
            ({"key": "k", "max_width": True}, TypeError),
            ({"key": "k", "max_width": 5.0}, TypeError),
            ({"key": "k", "max_width": "5"}, TypeError),
        ]
        for kwargs, error in cases:
            with self.subTest(kwargs=kwargs), self.assertRaises(error):
                Column(**kwargs)


class TestFormatValue(unittest.TestCase):
    def test_supported_values(self) -> None:
        cases = [
            (None, ""),
            (True, "true"),
            (False, "false"),
            (0, "0"),
            (-42, "-42"),
            (1.5, "1.5"),
            (0.1, "0.1"),
            ("text", "text"),
            ("", ""),
        ]
        for value, expected in cases:
            with self.subTest(value=value):
                self.assertEqual(format_value(value), expected)

    def test_unsupported_types_rejected(self) -> None:
        for value in (b"bytes", [1], {"a": 1}, (1,), object()):
            with self.subTest(value=value), self.assertRaises(TypeError):
                format_value(value)

    def test_non_finite_floats_rejected(self) -> None:
        for value in (float("nan"), float("inf"), float("-inf")):
            with self.subTest(value=value), self.assertRaises(ValueError):
                format_value(value)


class TestEscapeCell(unittest.TestCase):
    def test_control_characters_escaped(self) -> None:
        self.assertEqual(escape_cell("a\nb\tc\rd"), "a\\nb\\tc\\rd")
        self.assertEqual(escape_cell("x\x00y\x1bz\x7f"), "x\\x00y\\x1bz\\x7f")

    def test_markdown_escapes_pipe_and_backslash(self) -> None:
        self.assertEqual(escape_cell("a|b\\c", "markdown"), "a\\|b\\\\c")

    def test_ascii_keeps_pipe_and_backslash(self) -> None:
        self.assertEqual(escape_cell("a|b\\c", "ascii"), "a|b\\c")
        self.assertEqual(escape_cell("a\nb", "ascii"), "a\\nb")

    def test_truncation(self) -> None:
        self.assertEqual(escape_cell("abcdefgh", max_width=8), "abcdefgh")
        self.assertEqual(escape_cell("abcdefghi", max_width=8), "abcde" + ELLIPSIS)
        self.assertEqual(escape_cell("abcd", max_width=MIN_WIDTH), ELLIPSIS)
        self.assertEqual(escape_cell("abc", max_width=MIN_WIDTH), "abc")
        self.assertEqual(escape_cell("", max_width=MIN_WIDTH), "")

    def test_truncation_keeps_escapes_whole(self) -> None:
        # Only 2 characters fit before the ellipsis, so "\|" is dropped, not split.
        result = escape_cell("ab|cdef", "markdown", max_width=5)
        self.assertEqual(result, "ab" + ELLIPSIS)
        self.assertEqual(escape_cell("ab|cdef", "markdown", max_width=7), "ab\\|" + ELLIPSIS)
        self.assertEqual(escape_cell("a\nbcdef", "ascii", max_width=6), "a\\n" + ELLIPSIS)

    def test_invalid_arguments(self) -> None:
        with self.assertRaises(TypeError):
            escape_cell(5)  # type: ignore[arg-type]
        with self.assertRaises(ValueError):
            escape_cell("x", "html")  # type: ignore[arg-type]
        with self.assertRaises(ValueError):
            escape_cell("x", max_width=MIN_WIDTH - 1)
        with self.assertRaises(TypeError):
            escape_cell("x", max_width=True)


class TestRenderMarkdown(unittest.TestCase):
    def test_happy_path(self) -> None:
        expected = "\n".join(
            [
                "| Name  | Count |  ok   |",
                "| :---- | ----: | :---: |",
                "| beta  |    12 | true  |",
                "| alpha |     3 | false |",
            ]
        )
        self.assertEqual(render_table(RECORDS, COLUMNS), expected)

    def test_empty_records_render_header_only(self) -> None:
        expected = "| a   |\n| :-- |"
        self.assertEqual(render_table([], [Column("a")]), expected)

    def test_narrow_columns_padded_to_min_width(self) -> None:
        result = render_table([{"a": "x"}], [Column("a", align="center")])
        self.assertEqual(result, "|  a  |\n| :-: |\n|  x  |")

    def test_center_puts_extra_space_on_right(self) -> None:
        result = render_table([{"k": "ab"}, {"k": "abcde"}], [Column("k", align="center")])
        self.assertEqual(result.splitlines()[2], "|  ab   |")

    def test_none_renders_empty_cell(self) -> None:
        result = render_table([{"a": None}], [Column("a")])
        self.assertEqual(result.splitlines()[2], "|     |")

    def test_cells_escaped_and_truncated(self) -> None:
        records = [{"a": "x|y\nz", "b": "long value here"}]
        columns = [Column("a"), Column("b", max_width=8)]
        row = render_table(records, columns).splitlines()[2]
        self.assertEqual(row, "| x\\|y\\nz | long ... |")

    def test_header_escaped_and_truncated(self) -> None:
        result = render_table([], [Column("a", "A|B header", max_width=6)])
        self.assertEqual(result.splitlines()[0], "| A\\|... |")

    def test_extra_keys_ignored_and_column_order_kept(self) -> None:
        records = [{"z": 1, "a": 2, "unused": "x"}]
        result = render_table(records, [Column("z"), Column("a")])
        self.assertEqual(result.splitlines()[0], "| z   | a   |")
        self.assertEqual(result.splitlines()[2], "| 1   | 2   |")

    def test_output_is_deterministic_and_input_untouched(self) -> None:
        records = [dict(record) for record in RECORDS]
        first = render_table(records, COLUMNS, sort_by="name")
        second = render_table(records, COLUMNS, sort_by="name")
        self.assertEqual(first, second)
        self.assertEqual(records, RECORDS)
        self.assertFalse(first.endswith("\n"))


class TestRenderAscii(unittest.TestCase):
    def test_happy_path(self) -> None:
        expected = "\n".join(
            [
                "+-------+-------+-------+",
                "| Name  | Count |  ok   |",
                "+-------+-------+-------+",
                "| beta  |    12 | true  |",
                "| alpha |     3 | false |",
                "+-------+-------+-------+",
            ]
        )
        self.assertEqual(render_table(RECORDS, COLUMNS, style="ascii"), expected)

    def test_empty_records(self) -> None:
        expected = "+-----+\n| a   |\n+-----+"
        self.assertEqual(render_table([], [Column("a")], style="ascii"), expected)

    def test_pipe_not_escaped(self) -> None:
        result = render_table([{"a": "x|y"}], [Column("a")], style="ascii")
        self.assertEqual(result.splitlines()[3], "| x|y |")


class TestSorting(unittest.TestCase):
    def names(self, records, **kwargs) -> list[str]:
        result = render_table(records, [Column("name"), Column("v")], style="ascii", **kwargs)
        return [line.split("|")[1].strip() for line in result.splitlines()[3:-1]]

    def test_input_order_kept_without_sort(self) -> None:
        records = [{"name": "b", "v": 1}, {"name": "a", "v": 2}]
        self.assertEqual(self.names(records), ["b", "a"])

    def test_numeric_sort_is_not_lexicographic(self) -> None:
        records = [{"name": "ten", "v": 10}, {"name": "two", "v": 2}, {"name": "half", "v": 0.5}]
        self.assertEqual(self.names(records, sort_by="v"), ["half", "two", "ten"])
        self.assertEqual(self.names(records, sort_by="v", descending=True), ["ten", "two", "half"])

    def test_mixed_types_ordered_by_kind(self) -> None:
        records = [
            {"name": "str", "v": "a"},
            {"name": "num", "v": 1},
            {"name": "none", "v": None},
            {"name": "bool", "v": True},
        ]
        self.assertEqual(self.names(records, sort_by="v"), ["none", "bool", "num", "str"])

    def test_sort_is_stable(self) -> None:
        records = [{"name": "first", "v": 1}, {"name": "second", "v": 1}, {"name": "zero", "v": 0}]
        self.assertEqual(self.names(records, sort_by="v"), ["zero", "first", "second"])
        self.assertEqual(self.names(records, sort_by="v", descending=True), ["first", "second", "zero"])

    def test_invalid_sort_arguments(self) -> None:
        records = [{"name": "a", "v": 1}]
        with self.assertRaises(ValueError):
            self.names(records, sort_by="missing")
        with self.assertRaises(ValueError):
            self.names(records, descending=True)
        with self.assertRaises(TypeError):
            self.names(records, sort_by="v", descending=1)
        with self.assertRaises(TypeError):
            self.names(records, sort_by=["v"])


class TestRenderValidation(unittest.TestCase):
    def test_invalid_style(self) -> None:
        for style in ("html", "", "Markdown", None):
            with self.subTest(style=style), self.assertRaises(ValueError):
                render_table([], [Column("a")], style=style)  # type: ignore[arg-type]

    def test_invalid_columns(self) -> None:
        with self.assertRaises(ValueError):
            render_table([], [])
        with self.assertRaises(ValueError):
            render_table([], [Column("a"), Column("a", "Other")])
        with self.assertRaises(TypeError):
            render_table([], ["a"])  # type: ignore[list-item]
        with self.assertRaises(TypeError):
            render_table([], "a")  # type: ignore[arg-type]
        with self.assertRaises(TypeError):
            render_table([], None)  # type: ignore[arg-type]

    def test_invalid_records_container(self) -> None:
        for records in (None, "abc", b"abc", {"a": 1}, 5):
            with self.subTest(records=records), self.assertRaises(TypeError):
                render_table(records, [Column("a")])  # type: ignore[arg-type]

    def test_malformed_records(self) -> None:
        cases = [
            ([["a", 1]], TypeError),
            ([None], TypeError),
            ([{"a": 1}, "row"], TypeError),
            ([{"a": 1, 2: "x"}], TypeError),
            ([{"b": 1}], ValueError),
            ([{"a": 1}, {}], ValueError),
            ([{"a": [1, 2]}], TypeError),
            ([{"a": b"raw"}], TypeError),
            ([{"a": float("nan")}], ValueError),
            ([{"a": float("inf")}], ValueError),
        ]
        for records, error in cases:
            with self.subTest(records=records), self.assertRaises(error):
                render_table(records, [Column("a")])

    def test_error_names_record_and_key(self) -> None:
        with self.assertRaisesRegex(TypeError, r"record 1, key 'a'"):
            render_table([{"a": 1}, {"a": object()}], [Column("a")])
        with self.assertRaisesRegex(ValueError, r"record 0 is missing key 'a'"):
            render_table([{}], [Column("a")])


if __name__ == "__main__":
    unittest.main()
