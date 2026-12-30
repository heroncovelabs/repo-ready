import unittest
from collections import OrderedDict
from dataclasses import FrozenInstanceError

from repo_ready.d30b_table_align_215 import (
    Column,
    format_cell,
    render_table,
    truncate,
)

RECORDS = [
    {"name": "alpha", "count": 3, "ok": True},
    {"name": "beta", "count": 12, "ok": False},
]
COLUMNS = [
    Column("name", header="Name"),
    Column("count", header="Count", align="right"),
    Column("ok", header="OK", align="center"),
]


class TestRenderMarkdown(unittest.TestCase):
    def test_aligned_table(self) -> None:
        self.assertEqual(
            render_table(RECORDS, COLUMNS),
            "| Name  | Count |  OK   |\n"
            "| :---- | ----: | :---: |\n"
            "| alpha |     3 | true  |\n"
            "| beta  |    12 | false |",
        )

    def test_header_only_when_no_records(self) -> None:
        self.assertEqual(
            render_table([], ["a"]),
            "| a   |\n| :-- |",
        )

    def test_empty_without_columns_renders_nothing(self) -> None:
        self.assertEqual(render_table([]), "")
        self.assertEqual(render_table([{}]), "")

    def test_escapes_pipes_and_backslashes(self) -> None:
        table = render_table([{"v": "a|b\\c"}], ["v"])
        self.assertEqual(table.splitlines()[2], "| a\\|b\\\\c |")

    def test_newlines_and_controls_stay_on_one_line(self) -> None:
        table = render_table([{"v": "x\r\ny\tz\x00"}], ["v"], style="ascii")
        self.assertEqual(table.splitlines()[3], "| x y z\\x00 |")
        self.assertEqual(len(table.splitlines()), 5)
        markdown = render_table([{"v": "a\nb\x7f"}], ["v"])
        self.assertEqual(markdown.splitlines()[2], "| a b\\\\x7f |")

    def test_header_is_escaped(self) -> None:
        table = render_table([], [Column("k", header="a|b")])
        self.assertEqual(table.splitlines()[0], "| a\\|b |")


class TestRenderAscii(unittest.TestCase):
    def test_bordered_table(self) -> None:
        self.assertEqual(
            render_table(RECORDS, COLUMNS, style="ascii"),
            "+-------+-------+-------+\n"
            "| Name  | Count |  OK   |\n"
            "+=======+=======+=======+\n"
            "| alpha |     3 | true  |\n"
            "| beta  |    12 | false |\n"
            "+-------+-------+-------+",
        )

    def test_pipes_not_escaped(self) -> None:
        table = render_table([{"v": "a|b"}], ["v"], style="ascii")
        self.assertIn("| a|b |", table)

    def test_minimum_width_is_one(self) -> None:
        self.assertEqual(
            render_table([{"v": ""}], ["v"], style="ascii"),
            "+---+\n| v |\n+===+\n|   |\n+---+",
        )


class TestOrderingAndValues(unittest.TestCase):
    def test_derived_columns_are_sorted(self) -> None:
        records = [OrderedDict([("b", 1), ("a", 2)]), {"c": "x"}]
        self.assertEqual(
            render_table(records).splitlines()[0],
            "| a   | b   | c   |",
        )

    def test_rows_keep_input_order(self) -> None:
        lines = render_table([{"k": "z"}, {"k": "a"}], ["k"]).splitlines()
        self.assertEqual(lines[2:], ["| z   |", "| a   |"])

    def test_missing_keys_and_none_are_empty(self) -> None:
        lines = render_table([{"a": None}, {}], ["a"]).splitlines()
        self.assertEqual(lines[2:], ["|     |", "|     |"])

    def test_extra_keys_are_ignored_with_explicit_columns(self) -> None:
        self.assertNotIn("secret", render_table([{"a": 1, "b": "secret"}], ["a"]))

    def test_deterministic_output(self) -> None:
        self.assertEqual(render_table(RECORDS, COLUMNS), render_table(RECORDS, COLUMNS))

    def test_format_cell(self) -> None:
        self.assertEqual(format_cell(None), "")
        self.assertEqual(format_cell(True), "true")
        self.assertEqual(format_cell(False), "false")
        self.assertEqual(format_cell(0), "0")
        self.assertEqual(format_cell(-7), "-7")
        self.assertEqual(format_cell(1.5), "1.5")
        self.assertEqual(format_cell(""), "")

    def test_center_puts_extra_space_right(self) -> None:
        lines = render_table([{"k": "ab"}], [Column("k", header="12345", align="center")])
        self.assertEqual(lines.splitlines()[2], "|  ab   |")


class TestTruncation(unittest.TestCase):
    def test_truncate_boundaries(self) -> None:
        self.assertEqual(truncate("abcdef", None), "abcdef")
        self.assertEqual(truncate("abcdef", 6), "abcdef")
        self.assertEqual(truncate("abcdef", 5), "ab...")
        self.assertEqual(truncate("abcdef", 4), "a...")
        self.assertEqual(truncate("abcdef", 3), "abc")
        self.assertEqual(truncate("abcdef", 1), "a")
        self.assertEqual(truncate("", 1), "")

    def test_column_max_width_applies_to_header_and_cells(self) -> None:
        table = render_table(
            [{"k": "abcdefgh"}],
            [Column("k", header="Longheader", max_width=5)],
        )
        self.assertEqual(table, "| Lo... |\n| :---- |\n| ab... |")

    def test_truncates_before_escaping(self) -> None:
        table = render_table([{"k": "|||||"}], [Column("k", max_width=4)])
        self.assertEqual(table.splitlines()[2], "| \\|... |")


class TestValidation(unittest.TestCase):
    def test_column_validation(self) -> None:
        for kwargs in (
            {"key": ""},
            {"key": 1},
            {"key": "a", "header": 2},
            {"key": "a", "align": "middle"},
            {"key": "a", "align": "LEFT"},
            {"key": "a", "max_width": 0},
            {"key": "a", "max_width": -1},
            {"key": "a", "max_width": True},
            {"key": "a", "max_width": 2.0},
        ):
            with self.subTest(kwargs=kwargs), self.assertRaises(ValueError):
                Column(**kwargs)

    def test_column_is_frozen(self) -> None:
        with self.assertRaises(FrozenInstanceError):
            Column("a").key = "b"  # type: ignore[misc]

    def test_bad_columns(self) -> None:
        with self.assertRaises(ValueError):
            render_table([], [])
        with self.assertRaises(ValueError):
            render_table([], ["a", Column("a")])
        with self.assertRaises(TypeError):
            render_table([], "abc")
        with self.assertRaises(TypeError):
            render_table([], [3])
        with self.assertRaises(ValueError):
            render_table([], [""])

    def test_bad_style(self) -> None:
        for style in ("html", "", "Markdown"):
            with self.subTest(style=style), self.assertRaises(ValueError):
                render_table(RECORDS, COLUMNS, style=style)  # type: ignore[arg-type]

    def test_malformed_records(self) -> None:
        for records in ("abc", b"abc", {"a": 1}, None, 5, [["a", 1]], [None], [{1: "a"}]):
            with self.subTest(records=records), self.assertRaises(TypeError):
                render_table(records, ["a"])  # type: ignore[arg-type]

    def test_unsupported_cell_values(self) -> None:
        for value in ([1], {"x": 1}, b"x", object()):
            with self.subTest(value=value), self.assertRaises(TypeError) as ctx:
                render_table([{"a": value}], ["a"])  # type: ignore[dict-item]
            self.assertIn("record 0, column 'a'", str(ctx.exception))

    def test_non_finite_floats_rejected(self) -> None:
        for value in (float("nan"), float("inf"), float("-inf")):
            with self.subTest(value=value), self.assertRaises(ValueError):
                render_table([{"a": value}], ["a"])


if __name__ == "__main__":
    unittest.main()
