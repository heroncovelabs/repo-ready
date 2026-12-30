import unittest
from collections import OrderedDict

from repo_ready.d30a_table_align_125 import (
    ELLIPSIS,
    Align,
    Column,
    TableAlignError,
    TableStyle,
    escape_cell,
    format_value,
    render_table,
    truncate_cell,
)

MD = TableStyle.MARKDOWN


class TestFormatValue(unittest.TestCase):
    def test_supported_values(self) -> None:
        self.assertEqual(format_value(None), "")
        self.assertEqual(format_value(True), "true")
        self.assertEqual(format_value(False), "false")
        self.assertEqual(format_value(0), "0")
        self.assertEqual(format_value(-42), "-42")
        self.assertEqual(format_value(1.5), "1.5")
        self.assertEqual(format_value("text"), "text")

    def test_rejects_non_finite_floats(self) -> None:
        for value in (float("nan"), float("inf"), float("-inf")):
            with self.subTest(value=value), self.assertRaises(TableAlignError):
                format_value(value)

    def test_rejects_unsupported_types(self) -> None:
        for value in ([1], {"a": 1}, b"raw", object(), (1, 2)):
            with self.subTest(value=value), self.assertRaises(TableAlignError):
                format_value(value)


class TestEscaping(unittest.TestCase):
    def test_control_characters_are_visible(self) -> None:
        self.assertEqual(escape_cell("a\nb\tc\rd"), "a\\nb\\tc\\rd")
        self.assertEqual(escape_cell("\x00\x1b\x7f"), "\\x00\\x1b\\x7f")

    def test_backslash_is_doubled(self) -> None:
        self.assertEqual(escape_cell("C:\\dir"), "C:\\\\dir")

    def test_pipe_escaped_only_in_markdown(self) -> None:
        self.assertEqual(escape_cell("a|b"), "a|b")
        self.assertEqual(escape_cell("a|b", MD), "a\\|b")

    def test_rejects_invalid_style(self) -> None:
        with self.assertRaises(TableAlignError):
            escape_cell("x", "markdown")  # type: ignore[arg-type]

    def test_rejects_non_string_text(self) -> None:
        with self.assertRaises(TableAlignError):
            escape_cell(5)  # type: ignore[arg-type]


class TestTruncation(unittest.TestCase):
    def test_no_limit_or_fits(self) -> None:
        self.assertEqual(truncate_cell("hello", None), "hello")
        self.assertEqual(truncate_cell("hello", 5), "hello")

    def test_cut_with_ellipsis(self) -> None:
        self.assertEqual(truncate_cell("hello world", 8), "hello" + ELLIPSIS)

    def test_narrow_limit_has_no_ellipsis(self) -> None:
        self.assertEqual(truncate_cell("hello", 3), "hel")
        self.assertEqual(truncate_cell("hello", 1), "h")

    def test_boundary_one_over_limit(self) -> None:
        self.assertEqual(truncate_cell("abcdef", 5), "ab" + ELLIPSIS)

    def test_escape_sequences_are_not_split(self) -> None:
        # With width 6 the text budget is 3, which cannot hold "ab\|" whole.
        self.assertEqual(truncate_cell("ab|cdef", 6, MD), "ab" + ELLIPSIS)
        self.assertEqual(truncate_cell("a\nbcdef", 6), "a\\n" + ELLIPSIS)

    def test_rejects_invalid_arguments(self) -> None:
        for text, max_width in (("x", 0), ("x", -1), ("x", True), ("x", 2.0), (5, 3)):
            with self.subTest(text=text, max_width=max_width), self.assertRaises(TableAlignError):
                truncate_cell(text, max_width)  # type: ignore[arg-type]


class TestColumn(unittest.TestCase):
    def test_title_defaults_to_key(self) -> None:
        self.assertEqual(Column("name").title, "name")
        self.assertEqual(Column("name", header="Name").title, "Name")

    def test_invalid_columns(self) -> None:
        cases = [
            {"key": ""},
            {"key": 3},
            {"key": "a", "header": 1},
            {"key": "a", "align": "left"},
            {"key": "a", "max_width": 0},
            {"key": "a", "max_width": -1},
            {"key": "a", "max_width": True},
            {"key": "a", "max_width": 2.0},
        ]
        for kwargs in cases:
            with self.subTest(kwargs=kwargs), self.assertRaises(TableAlignError):
                Column(**kwargs)  # type: ignore[arg-type]

    def test_max_width_one_is_allowed(self) -> None:
        self.assertEqual(Column("a", max_width=1).max_width, 1)


class TestRenderAscii(unittest.TestCase):
    def test_happy_path(self) -> None:
        records = [{"name": "alpha", "count": 3}, {"name": "be", "count": 12}]
        columns = [Column("name", "Name"), Column("count", "N", Align.RIGHT)]
        self.assertEqual(
            render_table(records, columns),
            "+-------+----+\n"
            "| Name  |  N |\n"
            "+-------+----+\n"
            "| alpha |  3 |\n"
            "| be    | 12 |\n"
            "+-------+----+",
        )

    def test_center_alignment_puts_extra_space_right(self) -> None:
        table = render_table([{"k": "ab"}], [Column("k", "head", Align.CENTER)])
        self.assertEqual(table.splitlines()[3], "|  ab  |")
        table = render_table([{"k": "a"}], [Column("k", "head", Align.CENTER)])
        self.assertEqual(table.splitlines()[3], "|  a   |")

    def test_derived_columns_follow_first_seen_order(self) -> None:
        records = [{"b": 1, "a": 2}, {"c": 3, "a": 4}]
        header = render_table(records).splitlines()[1]
        self.assertEqual(header, "| b | a | c |")

    def test_missing_keys_use_placeholder(self) -> None:
        records = [{"a": 1, "b": 2}, {"a": 3}]
        table = render_table(records, missing="-")
        self.assertEqual(table.splitlines()[4], "| 3 | - |")

    def test_empty_inputs(self) -> None:
        self.assertEqual(render_table([]), "")
        self.assertEqual(render_table([], []), "")
        self.assertEqual(render_table([{}]), "")
        self.assertEqual(
            render_table([], [Column("a", "Alpha")]),
            "+-------+\n| Alpha |\n+-------+",
        )

    def test_truncation_applies_to_headers_and_cells(self) -> None:
        records = [{"t": "a very long value"}]
        table = render_table(records, [Column("t", "Title text", max_width=7)])
        self.assertEqual(
            table,
            "+---------+\n| Titl... |\n+---------+\n| a ve... |\n+---------+",
        )

    def test_escaping_in_cells(self) -> None:
        table = render_table([{"a": "x\ny"}])
        self.assertEqual(table.splitlines()[3], "| x\\ny |")
        self.assertEqual(len(table.splitlines()), 5)

    def test_deterministic_and_mapping_type_independent(self) -> None:
        records = [OrderedDict([("x", 1.25), ("y", None)]), {"x": False, "y": "z"}]
        first = render_table(records)
        self.assertEqual(first, render_table(list(records)))
        self.assertEqual(first.splitlines()[3], "| 1.25  |   |")
        self.assertEqual(first.splitlines()[4], "| false | z |")


class TestRenderMarkdown(unittest.TestCase):
    def test_happy_path_with_alignment_rules(self) -> None:
        records = [{"l": "a", "c": "b", "r": 1}]
        columns = [
            Column("l", "Left"),
            Column("c", "Mid", Align.CENTER),
            Column("r", "Right", Align.RIGHT),
        ]
        self.assertEqual(
            render_table(records, columns, style=MD),
            "| Left | Mid | Right |\n"
            "| :--- | :-: | ----: |\n"
            "| a    |  b  |     1 |",
        )

    def test_minimum_width_and_pipe_escaping(self) -> None:
        table = render_table([{"k": "a|b"}], style=MD)
        self.assertEqual(table, "| k    |\n| :--- |\n| a\\|b |")

    def test_narrow_column_padded_to_minimum(self) -> None:
        self.assertEqual(
            render_table([{"k": 1}], style=MD),
            "| k   |\n| :-- |\n| 1   |",
        )

    def test_header_only(self) -> None:
        self.assertEqual(
            render_table([], [Column("a")], style=MD),
            "| a   |\n| :-- |",
        )


class TestRenderValidation(unittest.TestCase):
    def test_records_must_be_sequence_of_mappings(self) -> None:
        for records in ("abc", b"abc", {"a": 1}, None, 5, [1], [{"a": 1}, "x"]):
            with self.subTest(records=records), self.assertRaises(TableAlignError):
                render_table(records)  # type: ignore[arg-type]

    def test_record_keys_must_be_non_empty_strings(self) -> None:
        for record in ({1: "a"}, {"": "a"}, {None: "a"}):
            with self.subTest(record=record), self.assertRaises(TableAlignError):
                render_table([record])  # type: ignore[list-item]

    def test_unsupported_cell_values(self) -> None:
        for value in ([1], float("nan"), {"x": 1}):
            with self.subTest(value=value), self.assertRaises(TableAlignError):
                render_table([{"a": value}])

    def test_unknown_record_keys_with_explicit_columns(self) -> None:
        with self.assertRaisesRegex(TableAlignError, "unknown keys: b, c"):
            render_table([{"a": 1, "c": 2, "b": 3}], [Column("a")])

    def test_invalid_columns_argument(self) -> None:
        for columns in ("a", [Column("a"), "b"], [Column("a"), Column("a")], 3):
            with self.subTest(columns=columns), self.assertRaises(TableAlignError):
                render_table([], columns)  # type: ignore[arg-type]

    def test_invalid_style_and_missing(self) -> None:
        with self.assertRaises(TableAlignError):
            render_table([], style="ascii")  # type: ignore[arg-type]
        with self.assertRaises(TableAlignError):
            render_table([], missing=None)  # type: ignore[arg-type]


if __name__ == "__main__":
    unittest.main()
