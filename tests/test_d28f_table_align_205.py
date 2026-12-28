import unittest
from collections import OrderedDict

from repo_ready.d28f_table_align_205 import (
    ELLIPSIS,
    Column,
    TableAlignError,
    escape_markdown,
    format_cell,
    render_table,
    truncate,
)

RECORDS = [
    {"name": "alpha", "count": 3},
    {"name": "be", "count": 12},
]


class TestColumn(unittest.TestCase):
    def test_title_defaults_to_key(self) -> None:
        self.assertEqual(Column("name").title, "name")
        self.assertEqual(Column("name", header="Name").title, "Name")

    def test_invalid_columns_rejected(self) -> None:
        bad_kwargs = [
            {"key": ""},
            {"key": 1},
            {"key": "a", "header": 5},
            {"key": "a", "align": "justify"},
            {"key": "a", "max_width": 0},
            {"key": "a", "max_width": -2},
            {"key": "a", "max_width": True},
            {"key": "a", "max_width": 2.5},
        ]
        for kwargs in bad_kwargs:
            with self.subTest(kwargs=kwargs):
                with self.assertRaises(TableAlignError):
                    Column(**kwargs)  # type: ignore[arg-type]

    def test_max_width_boundary_of_one_is_allowed(self) -> None:
        self.assertEqual(Column("a", max_width=1).max_width, 1)


class TestFormatCell(unittest.TestCase):
    def test_scalars(self) -> None:
        self.assertEqual(format_cell(None), "")
        self.assertEqual(format_cell(True), "true")
        self.assertEqual(format_cell(False), "false")
        self.assertEqual(format_cell(0), "0")
        self.assertEqual(format_cell(-7), "-7")
        self.assertEqual(format_cell(1.5), "1.5")
        self.assertEqual(format_cell("x"), "x")
        self.assertEqual(format_cell(""), "")

    def test_whitespace_normalised(self) -> None:
        self.assertEqual(format_cell("a\nb\r\nc\td"), "a b  c d")

    def test_rejects_unsupported_values(self) -> None:
        for value in (float("nan"), float("inf"), [1], {"a": 1}, b"x", object()):
            with self.subTest(value=value):
                with self.assertRaises(TableAlignError):
                    format_cell(value)  # type: ignore[arg-type]


class TestTruncate(unittest.TestCase):
    def test_no_change_when_fits(self) -> None:
        self.assertEqual(truncate("abcde", None), "abcde")
        self.assertEqual(truncate("abcde", 5), "abcde")
        self.assertEqual(truncate("", 1), "")

    def test_ellipsis_when_room(self) -> None:
        self.assertEqual(truncate("abcdef", 5), "ab" + ELLIPSIS)
        self.assertEqual(truncate("abcdef", 4), "a" + ELLIPSIS)

    def test_hard_cut_when_too_narrow_for_ellipsis(self) -> None:
        self.assertEqual(truncate("abcdef", 3), "abc")
        self.assertEqual(truncate("abcdef", 1), "a")


class TestEscapeMarkdown(unittest.TestCase):
    def test_pipe_and_backslash(self) -> None:
        self.assertEqual(escape_markdown("a|b"), "a\\|b")
        self.assertEqual(escape_markdown("a\\b"), "a\\\\b")
        self.assertEqual(escape_markdown("plain"), "plain")


class TestRenderMarkdown(unittest.TestCase):
    def test_basic_table_with_alignment(self) -> None:
        columns = [Column("name", header="Name"), Column("count", align="right")]
        expected = "\n".join(
            [
                "| Name  | count |",
                "| :---- | ----: |",
                "| alpha |     3 |",
                "| be    |    12 |",
            ]
        )
        self.assertEqual(render_table(RECORDS, columns), expected)

    def test_center_alignment_puts_extra_space_right(self) -> None:
        table = render_table([{"k": "ab"}, {"k": "abcde"}], [Column("k", align="center")])
        self.assertEqual(
            table.splitlines(),
            ["|   k   |", "| :---: |", "|  ab   |", "| abcde |"],
        )

    def test_minimum_markdown_width(self) -> None:
        self.assertEqual(
            render_table([{"a": 1}]).splitlines(),
            ["| a   |", "| :-- |", "| 1   |"],
        )

    def test_inferred_columns_are_sorted(self) -> None:
        records = [OrderedDict([("zeta", 1), ("alpha", 2)]), {"mid": "x"}]
        header = render_table(records).splitlines()[0]
        self.assertEqual(header, "| alpha | mid | zeta |")

    def test_missing_fields_are_empty_and_extra_fields_ignored(self) -> None:
        table = render_table([{"a": "x", "extra": "y"}, {}], ["a"])
        self.assertEqual(table.splitlines(), ["| a   |", "| :-- |", "| x   |", "|     |"])

    def test_escaping_and_truncation(self) -> None:
        records = [{"v": "a|b"}, {"v": "line1\nline2"}]
        table = render_table(records, [Column("v", max_width=6)])
        self.assertEqual(
            table.splitlines(),
            ["| v      |", "| :----- |", "| a\\|b   |", "| lin... |"],
        )

    def test_truncation_never_splits_escape(self) -> None:
        table = render_table([{"v": "|||||"}], [Column("v", max_width=4)])
        self.assertEqual(table.splitlines()[2], "| \\|... |")

    def test_header_is_truncated_and_escaped(self) -> None:
        table = render_table([{"k": 1}], [Column("k", header="A|very long", max_width=5)])
        self.assertEqual(table.splitlines()[0], "| A\\|... |")

    def test_empty_records_with_columns_renders_header_only(self) -> None:
        self.assertEqual(render_table([], ["a", "b"]), "| a   | b   |\n| :-- | :-- |")

    def test_empty_everything_renders_empty_string(self) -> None:
        self.assertEqual(render_table([]), "")
        self.assertEqual(render_table([{}]), "")
        self.assertEqual(render_table([{"a": 1}], []), "")


class TestRenderAscii(unittest.TestCase):
    def test_basic_grid(self) -> None:
        columns = [Column("name"), Column("count", align="right")]
        expected = "\n".join(
            [
                "+-------+-------+",
                "| name  | count |",
                "+-------+-------+",
                "| alpha |     3 |",
                "| be    |    12 |",
                "+-------+-------+",
            ]
        )
        self.assertEqual(render_table(RECORDS, columns, style="ascii"), expected)

    def test_no_markdown_escaping(self) -> None:
        table = render_table([{"v": "a|b\\c"}], style="ascii")
        self.assertIn("| a|b\\c |", table)

    def test_header_only(self) -> None:
        self.assertEqual(
            render_table([], ["a"], style="ascii"),
            "+---+\n| a |\n+---+",
        )

    def test_narrow_column_width_one(self) -> None:
        table = render_table([{"a": "xyz"}], [Column("a", max_width=1)], style="ascii")
        self.assertEqual(table, "+---+\n| a |\n+---+\n| x |\n+---+")


class TestSorting(unittest.TestCase):
    RECORDS = [
        {"id": "b", "n": 10},
        {"id": "a", "n": 2},
        {"id": "c"},
        {"id": "d", "n": 2.5},
        {"id": "e", "n": 2},
    ]

    def _ids(self, table: str) -> list[str]:
        return [line.split("|")[1].strip() for line in table.splitlines()[2:]]

    def test_input_order_preserved_by_default(self) -> None:
        table = render_table(self.RECORDS, ["id", "n"])
        self.assertEqual(self._ids(table), ["b", "a", "c", "d", "e"])

    def test_numeric_stable_sort_missing_last(self) -> None:
        table = render_table(self.RECORDS, ["id", "n"], sort_by="n")
        self.assertEqual(self._ids(table), ["a", "e", "d", "b", "c"])

    def test_descending(self) -> None:
        table = render_table(self.RECORDS, ["id", "n"], sort_by="id", descending=True)
        self.assertEqual(self._ids(table), ["e", "d", "c", "b", "a"])

    def test_input_not_mutated_and_output_deterministic(self) -> None:
        records = [dict(r) for r in self.RECORDS]
        first = render_table(records, ["id", "n"], sort_by="n")
        second = render_table(records, ["id", "n"], sort_by="n")
        self.assertEqual(first, second)
        self.assertEqual(records, self.RECORDS)


class TestInvalidInput(unittest.TestCase):
    def test_records_must_be_sequence_of_mappings(self) -> None:
        for records in ("abc", None, {"a": 1}, [1], [{"a": 1}, ["a"]], [{1: "x"}]):
            with self.subTest(records=records):
                with self.assertRaises(TableAlignError):
                    render_table(records)  # type: ignore[arg-type]

    def test_bad_cell_value(self) -> None:
        with self.assertRaises(TableAlignError):
            render_table([{"a": [1, 2]}])  # type: ignore[dict-item]

    def test_bad_columns(self) -> None:
        for columns in ("a", ["a", "a"], [Column("a"), "a"], [3]):
            with self.subTest(columns=columns):
                with self.assertRaises(TableAlignError):
                    render_table([{"a": 1}], columns)  # type: ignore[arg-type]

    def test_bad_style(self) -> None:
        with self.assertRaises(TableAlignError):
            render_table([{"a": 1}], style="html")  # type: ignore[arg-type]

    def test_bad_sort_options(self) -> None:
        with self.assertRaises(TableAlignError):
            render_table([{"a": 1}], sort_by="missing")
        with self.assertRaises(TableAlignError):
            render_table([{"a": 1}], sort_by="a", descending=1)  # type: ignore[arg-type]

    def test_table_align_error_is_value_error(self) -> None:
        self.assertTrue(issubclass(TableAlignError, ValueError))


if __name__ == "__main__":
    unittest.main()
