import unittest
from dataclasses import FrozenInstanceError

from repo_ready.d30b_table_align_055 import (
    Column,
    escape_cell,
    format_value,
    render_table,
    truncate,
)

COLUMNS = [
    Column("name", "Name"),
    Column("count", "Count", align="right"),
    Column("state", "State", align="center"),
]
RECORDS = [
    {"name": "alpha", "count": 3, "state": "ok"},
    {"name": "be", "count": 12, "state": "failed"},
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

    def test_is_frozen(self) -> None:
        with self.assertRaises(FrozenInstanceError):
            Column("key").align = "right"  # type: ignore[misc]

    def test_max_width_boundary(self) -> None:
        self.assertEqual(Column("k", max_width=3).max_width, 3)
        for bad in (2, 0, -1, True, 3.0, "4"):
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                Column("k", max_width=bad)  # type: ignore[arg-type]

    def test_invalid_fields_raise(self) -> None:
        for kwargs in (
            {"key": ""},
            {"key": "  "},
            {"key": 1},
            {"key": "k", "header": 5},
            {"key": "k", "align": "middle"},
            {"key": "k", "align": "LEFT"},
        ):
            with self.subTest(kwargs=kwargs), self.assertRaises(ValueError):
                Column(**kwargs)  # type: ignore[arg-type]


class TestHelpers(unittest.TestCase):
    def test_truncate(self) -> None:
        self.assertEqual(truncate("abcdef", None), "abcdef")
        self.assertEqual(truncate("abcdef", 6), "abcdef")
        self.assertEqual(truncate("abcdefg", 6), "abc...")
        self.assertEqual(truncate("abcd", 3), "...")
        self.assertEqual(truncate("", 3), "")

    def test_truncate_rejects_invalid_width(self) -> None:
        for bad in (2, 0, -1, True, 3.0):
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                truncate("abcdef", bad)  # type: ignore[arg-type]

    def test_escape_cell_rejects_unknown_style(self) -> None:
        with self.assertRaises(ValueError):
            escape_cell("a", "html")  # type: ignore[arg-type]

    def test_escape_cell(self) -> None:
        self.assertEqual(escape_cell("a|b\\c", "markdown"), "a\\|b\\\\c")
        self.assertEqual(escape_cell("a|b\\c", "ascii"), "a|b\\c")
        self.assertEqual(escape_cell("a\r\nb\nc\rd\te", "ascii"), "a b c d e")

    def test_escape_rejects_other_control_characters(self) -> None:
        for bad in ("a\x00b", "\x1b[31m", "x\x7f"):
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                escape_cell(bad, "markdown")

    def test_format_value(self) -> None:
        self.assertEqual(format_value(None), "")
        self.assertEqual(format_value(None, "-"), "-")
        self.assertEqual(format_value(True), "true")
        self.assertEqual(format_value(False), "false")
        self.assertEqual(format_value(0), "0")
        self.assertEqual(format_value(-7), "-7")
        self.assertEqual(format_value(1.5), "1.5")
        self.assertEqual(format_value("x"), "x")

    def test_format_value_rejects_unsupported(self) -> None:
        for bad in (float("nan"), float("inf"), float("-inf"), [1], {"a": 1}, b"x", object()):
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                format_value(bad)


class TestRenderMarkdown(unittest.TestCase):
    def test_happy_path_alignment(self) -> None:
        self.assertEqual(
            render_table(RECORDS, COLUMNS),
            "| Name  | Count | State  |\n"
            "| ----- | ----: | :----: |\n"
            "| alpha |     3 |   ok   |\n"
            "| be    |    12 | failed |\n",
        )

    def test_empty_records_render_header_only(self) -> None:
        self.assertEqual(
            render_table([], [Column("a"), Column("b", align="right")]),
            "| a   |   b |\n| --- | --: |\n",
        )

    def test_minimum_rule_width_with_empty_header(self) -> None:
        self.assertEqual(
            render_table([{"k": None}], [Column("k", "", align="center")]),
            "|     |\n| :-: |\n|     |\n",
        )

    def test_escapes_pipes_backslashes_and_newlines(self) -> None:
        table = render_table([{"v": "a|b\\c\nd"}], [Column("v")])
        self.assertEqual(table.splitlines()[2], "| a\\|b\\\\c d |")

    def test_truncates_cells_and_headers(self) -> None:
        table = render_table(
            [{"desc": "a very long description"}],
            [Column("desc", "Description", max_width=8)],
        )
        self.assertEqual(table, "| Descr... |\n| -------- |\n| a ver... |\n")

    def test_value_formatting_and_placeholder(self) -> None:
        records = [{"a": None, "b": True, "c": 2.5, "d": 0}]
        columns = [Column(k) for k in "abcd"]
        self.assertEqual(
            render_table(records, columns, placeholder="-").splitlines()[2],
            "| -   | true | 2.5 | 0   |",
        )

    def test_extra_keys_ignored_and_column_order_respected(self) -> None:
        records = [{"z": 1, "a": 2, "extra": object()}]
        table = render_table(records, [Column("z"), Column("a")])
        self.assertEqual(table.splitlines()[2], "| 1   | 2   |")

    def test_generator_input(self) -> None:
        records = ({"n": i} for i in range(2))
        self.assertEqual(render_table(records, [Column("n")]).count("\n"), 4)


class TestRenderAscii(unittest.TestCase):
    def test_happy_path(self) -> None:
        self.assertEqual(
            render_table(RECORDS, COLUMNS, style="ascii"),
            "+-------+-------+--------+\n"
            "| Name  | Count | State  |\n"
            "+-------+-------+--------+\n"
            "| alpha |     3 |   ok   |\n"
            "| be    |    12 | failed |\n"
            "+-------+-------+--------+\n",
        )

    def test_empty_records(self) -> None:
        self.assertEqual(
            render_table([], [Column("a")], style="ascii"),
            "+---+\n| a |\n+---+\n",
        )

    def test_does_not_escape_pipes(self) -> None:
        table = render_table([{"v": "a|b"}], [Column("v")], style="ascii")
        self.assertIn("| a|b |", table)


class TestOrdering(unittest.TestCase):
    def test_input_order_kept_without_sort_by(self) -> None:
        records = [{"n": "b"}, {"n": "a"}]
        lines = render_table(records, [Column("n")]).splitlines()
        self.assertEqual(lines[2:], ["| b   |", "| a   |"])

    def test_sort_by_numbers_then_text_then_none(self) -> None:
        records = [
            {"k": None, "id": 1},
            {"k": "b", "id": 2},
            {"k": 10, "id": 3},
            {"k": 9.5, "id": 4},
            {"k": "a", "id": 5},
            {"k": 10, "id": 6},
        ]
        table = render_table(records, [Column("k"), Column("id")], sort_by="k")
        ids = [line.split("|")[2].strip() for line in table.splitlines()[2:]]
        self.assertEqual(ids, ["4", "3", "6", "5", "2", "1"])

    def test_sort_is_independent_of_input_order(self) -> None:
        records = [{"k": i % 3, "v": str(i % 3)} for i in range(6)]
        columns = [Column("k"), Column("v")]
        forward = render_table(records, columns, sort_by="k")
        backward = render_table(records[::-1], columns, sort_by="k")
        self.assertEqual(forward, backward)

    def test_repeated_calls_identical(self) -> None:
        self.assertEqual(render_table(RECORDS, COLUMNS), render_table(RECORDS, COLUMNS))


class TestInvalidInput(unittest.TestCase):
    def test_invalid_columns(self) -> None:
        for columns in ([], "name", [Column("a"), Column("a")], ["a"], None):
            with self.subTest(columns=columns), self.assertRaises(ValueError):
                render_table(RECORDS, columns)  # type: ignore[arg-type]

    def test_invalid_records_container(self) -> None:
        for records in ("abc", b"abc", {"name": "x"}, None, 5):
            with self.subTest(records=records), self.assertRaises(ValueError):
                render_table(records, COLUMNS)  # type: ignore[arg-type]

    def test_malformed_records(self) -> None:
        for record in (
            ["alpha", 3, "ok"],
            None,
            {"name": "alpha", "count": 3},
            {"name": "alpha", "count": [3], "state": "ok"},
            {"name": "alpha", "count": float("nan"), "state": "ok"},
            {"name": "a\x00", "count": 1, "state": "ok"},
        ):
            with self.subTest(record=record), self.assertRaises(ValueError):
                render_table([record], COLUMNS)  # type: ignore[list-item]

    def test_malformed_record_reports_index(self) -> None:
        with self.assertRaisesRegex(ValueError, "record 1 is missing keys: count, state"):
            render_table([RECORDS[0], {"name": "x"}], COLUMNS)

    def test_invalid_options(self) -> None:
        cases = (
            {"style": "html"},
            {"style": "Markdown"},
            {"placeholder": None},
            {"placeholder": 0},
            {"placeholder": "\x00"},
            {"sort_by": "missing"},
            {"sort_by": ""},
        )
        for kwargs in cases:
            with self.subTest(kwargs=kwargs), self.assertRaises(ValueError):
                render_table(RECORDS + [{"name": None, "count": 1, "state": "x"}], COLUMNS, **kwargs)  # type: ignore[arg-type]

    def test_unused_placeholder_still_validated(self) -> None:
        with self.assertRaises(ValueError):
            render_table(RECORDS, COLUMNS, placeholder="\x00")

    def test_options_are_keyword_only(self) -> None:
        with self.assertRaises(TypeError):
            render_table(RECORDS, COLUMNS, "ascii")  # type: ignore[misc]


if __name__ == "__main__":
    unittest.main()
