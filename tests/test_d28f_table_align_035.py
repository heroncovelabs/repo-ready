import unittest
from dataclasses import FrozenInstanceError

from repo_ready.d28f_table_align_035 import Column, format_table

RECORDS = [
    {"name": "alice", "age": 30, "city": "Paris"},
    {"name": "bob", "age": 4, "city": "Rome"},
]


class TestColumn(unittest.TestCase):
    def test_defaults(self) -> None:
        column = Column("name")
        self.assertEqual(column.title, "name")
        self.assertEqual(column.align, "left")
        self.assertIsNone(column.max_width)

    def test_header_overrides_title(self) -> None:
        self.assertEqual(Column("name", header="Name").title, "Name")
        self.assertEqual(Column("name", header="").title, "")

    def test_is_frozen(self) -> None:
        with self.assertRaises(FrozenInstanceError):
            Column("name").align = "right"  # type: ignore[misc]

    def test_invalid_values_raise_value_error(self) -> None:
        for kwargs in (
            {"key": ""},
            {"key": "a", "align": "middle"},
            {"key": "a", "max_width": 0},
            {"key": "a", "max_width": -2},
        ):
            with self.subTest(kwargs=kwargs), self.assertRaises(ValueError):
                Column(**kwargs)  # type: ignore[arg-type]

    def test_invalid_types_raise(self) -> None:
        for kwargs in (
            {"key": 3},
            {"key": "a", "header": 1},
            {"key": "a", "max_width": True},
            {"key": "a", "max_width": 2.5},
        ):
            with self.subTest(kwargs=kwargs), self.assertRaises(TypeError):
                Column(**kwargs)  # type: ignore[arg-type]


class TestMarkdown(unittest.TestCase):
    def test_happy_path_with_alignment(self) -> None:
        columns = [Column("name", header="Name"), Column("age", align="right"), Column("city", align="center")]
        self.assertEqual(
            format_table(RECORDS, columns),
            "| Name  | age | city  |\n"
            "| ----- | --: | :---: |\n"
            "| alice |  30 | Paris |\n"
            "| bob   |   4 | Rome  |\n",
        )

    def test_default_columns_are_sorted_union_of_keys(self) -> None:
        records = [{"b": 1}, {"a": 2, "c": 3}]
        self.assertEqual(
            format_table(records),
            "| a   | b   | c   |\n"
            "| --- | --- | --- |\n"
            "|     | 1   |     |\n"
            "| 2   |     | 3   |\n",
        )

    def test_string_columns(self) -> None:
        self.assertEqual(
            format_table([{"x": "1", "y": "2"}], ["y"]),
            "| y   |\n| --- |\n| 2   |\n",
        )

    def test_escapes_pipes_and_backslashes(self) -> None:
        table = format_table([{"v": "a|b\\c"}], [Column("v", header="p|q")])
        self.assertEqual(
            table,
            "| p\\|q    |\n"
            "| ------- |\n"
            "| a\\|b\\\\c |\n",
        )

    def test_line_breaks_and_tabs_become_spaces(self) -> None:
        table = format_table([{"v": "one\ntwo\r\nthree\tfour"}])
        self.assertIn("| one two three four |", table)
        self.assertEqual(len(table.splitlines()), 3)

    def test_value_rendering(self) -> None:
        record = {"a": None, "b": True, "c": False, "d": 1.5, "e": -7}
        self.assertEqual(
            format_table([record]).splitlines()[-1],
            "|     | true | false | 1.5 | -7  |",
        )

    def test_center_puts_extra_padding_right(self) -> None:
        table = format_table([{"k": "ab"}], [Column("k", header="title", align="center")])
        self.assertEqual(table.splitlines()[-1], "|  ab   |")


class TestTruncation(unittest.TestCase):
    def test_truncates_with_ellipsis(self) -> None:
        table = format_table([{"v": "abcdefghij"}], [Column("v", max_width=6)])
        self.assertEqual(table.splitlines()[-1], "| abc... |")

    def test_value_at_limit_is_untouched(self) -> None:
        table = format_table([{"v": "abcdef"}], [Column("v", max_width=6)])
        self.assertEqual(table.splitlines()[-1], "| abcdef |")

    def test_narrow_limit_hard_cuts(self) -> None:
        for width, expected in ((1, "a"), (3, "abc"), (4, "a...")):
            with self.subTest(width=width):
                table = format_table([{"v": "abcdef"}], [Column("v", header="", max_width=width)], style="ascii")
                self.assertEqual(table.splitlines()[3], f"| {expected} |")

    def test_header_is_truncated_too(self) -> None:
        table = format_table([{"v": "x"}], [Column("v", header="Very long header", max_width=7)])
        self.assertEqual(table.splitlines()[0], "| Very... |")

    def test_truncates_before_escaping(self) -> None:
        table = format_table([{"v": "ab|cdef"}], [Column("v", max_width=3)])
        self.assertEqual(table.splitlines()[-1], "| ab\\| |")


class TestAscii(unittest.TestCase):
    def test_happy_path(self) -> None:
        columns = [Column("name"), Column("age", align="right")]
        self.assertEqual(
            format_table(RECORDS, columns, style="ascii"),
            "+-------+-----+\n"
            "| name  | age |\n"
            "+-------+-----+\n"
            "| alice |  30 |\n"
            "| bob   |   4 |\n"
            "+-------+-----+\n",
        )

    def test_does_not_escape(self) -> None:
        table = format_table([{"v": "a|b"}], style="ascii")
        self.assertIn("| a|b |", table)

    def test_header_only_when_no_records(self) -> None:
        self.assertEqual(
            format_table([], ["id"], style="ascii"),
            "+----+\n| id |\n+----+\n",
        )


class TestEdgeCases(unittest.TestCase):
    def test_empty_records_without_columns(self) -> None:
        self.assertEqual(format_table([]), "")
        self.assertEqual(format_table([{}]), "")
        self.assertEqual(format_table([], style="ascii"), "")

    def test_empty_records_with_columns_renders_header(self) -> None:
        self.assertEqual(format_table([], ["id"]), "| id  |\n| --- |\n")

    def test_empty_header_and_cells_keep_minimum_rule(self) -> None:
        self.assertEqual(
            format_table([{"v": ""}], [Column("v", header="", align="center")]),
            "|     |\n| :-: |\n|     |\n",
        )

    def test_deterministic_regardless_of_key_order(self) -> None:
        forward = format_table([{"a": 1, "b": 2}, {"c": 3}])
        backward = format_table([{"b": 2, "a": 1}, {"c": 3}])
        self.assertEqual(forward, backward)

    def test_row_order_follows_input(self) -> None:
        lines = format_table([{"n": "z"}, {"n": "a"}]).splitlines()
        self.assertEqual(lines[2:], ["| z   |", "| a   |"])

    def test_tuple_records_accepted(self) -> None:
        self.assertEqual(format_table(tuple(RECORDS), ["name"]), format_table(RECORDS, ["name"]))


class TestInvalidInput(unittest.TestCase):
    def test_unknown_style(self) -> None:
        with self.assertRaises(ValueError):
            format_table(RECORDS, style="html")

    def test_records_not_a_sequence(self) -> None:
        for bad in ("abc", b"abc", {"a": 1}, None, (r for r in RECORDS)):
            with self.subTest(bad=bad), self.assertRaises(TypeError):
                format_table(bad)  # type: ignore[arg-type]

    def test_malformed_records(self) -> None:
        for bad in ([1], [["a", 1]], [{1: "x"}], [{"a": [1]}], [{"a": object()}], [{"a": b"x"}]):
            with self.subTest(bad=bad), self.assertRaises(TypeError):
                format_table(bad)  # type: ignore[arg-type]

    def test_malformed_record_reports_index(self) -> None:
        with self.assertRaisesRegex(TypeError, "record 1"):
            format_table([{"a": 1}, "oops"])  # type: ignore[list-item]

    def test_invalid_columns(self) -> None:
        with self.assertRaises(ValueError):
            format_table(RECORDS, [])
        with self.assertRaisesRegex(ValueError, "duplicate column keys: name"):
            format_table(RECORDS, ["name", Column("name", header="Again")])
        for bad in ("name", [1], [None]):
            with self.subTest(bad=bad), self.assertRaises(TypeError):
                format_table(RECORDS, bad)  # type: ignore[arg-type]


if __name__ == "__main__":
    unittest.main()
