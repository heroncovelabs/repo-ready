import unittest
from dataclasses import FrozenInstanceError

from repo_ready.d30b_table_align_175 import Column, format_table

RECORDS = [
    {"name": "beta", "qty": 12, "price": 2.5},
    {"name": "alpha", "qty": 3, "price": 10.0},
]


class TestAsciiTables(unittest.TestCase):
    def test_renders_bordered_grid(self) -> None:
        table = format_table(RECORDS, ["name", Column("qty", align="right"), Column("price", "Price", "center")])
        self.assertEqual(
            table,
            "+-------+-----+-------+\n"
            "| name  | qty | Price |\n"
            "+-------+-----+-------+\n"
            "| beta  |  12 |  2.5  |\n"
            "| alpha |   3 | 10.0  |\n"
            "+-------+-----+-------+\n",
        )

    def test_empty_records_render_header_only(self) -> None:
        self.assertEqual(format_table([], ["a", "bb"]), "+---+----+\n| a | bb |\n+---+----+\n")

    def test_center_puts_odd_gap_on_the_right(self) -> None:
        table = format_table([{"k": "ab"}], [Column("k", "abcde", "center")])
        self.assertEqual(table.splitlines()[3], "|  ab   |")

    def test_missing_and_none_use_placeholder(self) -> None:
        table = format_table([{"a": None}, {}], ["a"], missing="-")
        self.assertEqual(table, "+---+\n| a |\n+---+\n| - |\n| - |\n+---+\n")

    def test_value_types_are_stringified(self) -> None:
        table = format_table([{"v": True}, {"v": False}, {"v": 0.1}, {"v": -7}], ["v"])
        self.assertEqual([line[2:-2].strip() for line in table.splitlines()[3:-1]], ["true", "false", "0.1", "-7"])

    def test_extra_record_keys_are_ignored(self) -> None:
        self.assertEqual(format_table([{"a": 1, "zzz": "x"}], ["a"]), format_table([{"a": 1}], ["a"]))

    def test_generator_input(self) -> None:
        records = ({"a": n} for n in (1, 2))
        self.assertEqual(format_table(records, ["a"]).count("\n"), 6)


class TestMarkdownTables(unittest.TestCase):
    def test_alignment_rule_row(self) -> None:
        table = format_table(
            RECORDS,
            ["name", Column("qty", align="right"), Column("price", align="center")],
            style="markdown",
        )
        self.assertEqual(
            table,
            "| name  | qty | price |\n"
            "| :---- | --: | :---: |\n"
            "| beta  |  12 |  2.5  |\n"
            "| alpha |   3 | 10.0  |\n",
        )

    def test_minimum_width_fits_rule(self) -> None:
        table = format_table([{"a": 1}], ["a"], style="markdown")
        self.assertEqual(table, "| a   |\n| :-- |\n| 1   |\n")

    def test_empty_records(self) -> None:
        self.assertEqual(format_table([], ["x"], style="markdown"), "| x   |\n| :-- |\n")

    def test_escapes_pipes_and_backslashes(self) -> None:
        table = format_table([{"a": "x|y\\"}], ["a"], style="markdown")
        self.assertIn("| x\\|y\\\\ |", table)

    def test_ascii_does_not_escape_pipes(self) -> None:
        self.assertIn("| x|y |", format_table([{"a": "x|y"}], ["a"]))


class TestEscapingAndTruncation(unittest.TestCase):
    def test_control_characters_stay_on_one_line(self) -> None:
        table = format_table([{"a": "l1\nl2\tz\r\x1b\x7f"}], ["a"])
        self.assertIn("| l1\\nl2\\tz\\r\\x1b\\x7f |", table)
        self.assertEqual(len(table.splitlines()), 5)

    def test_truncates_with_ellipsis(self) -> None:
        table = format_table([{"a": "abcdefghij"}], [Column("a", "header-long", max_width=6)])
        self.assertIn("| abc... |", table)
        self.assertIn("| hea... |", table)

    def test_boundary_widths(self) -> None:
        cases = [
            ("abcdef", 6, "abcdef"),
            ("abcdefg", 6, "abc..."),
            ("abcd", 4, "abcd"),
            ("abcde", 4, "a..."),
            ("abcd", 3, "abc"),
            ("abcd", 1, "a"),
        ]
        for text, width, expected in cases:
            with self.subTest(text=text, width=width):
                table = format_table([{"k": text}], [Column("k", "k", max_width=width)])
                self.assertEqual(table.splitlines()[3], f"| {expected.ljust(max(width, 1))} |")

    def test_truncation_never_splits_escapes(self) -> None:
        table = format_table([{"a": "ab|cdef"}], [Column("a", "a", max_width=6)], style="markdown")
        self.assertIn("| ab... |", table)
        table = format_table([{"a": "a\ncdefg"}], [Column("a", "a", max_width=6)])
        self.assertIn("| a\\n... |", table)

    def test_truncated_widths_respect_limit(self) -> None:
        table = format_table([{"a": "x" * 50}, {"a": "y|" * 20}], [Column("a", max_width=8)], style="markdown")
        for line in table.splitlines():
            self.assertLessEqual(len(line), 8 + 4)


class TestOrdering(unittest.TestCase):
    def test_input_order_kept_without_sort(self) -> None:
        table = format_table(RECORDS, ["name"])
        self.assertLess(table.index("beta"), table.index("alpha"))

    def test_sort_by_is_stable_and_multi_key(self) -> None:
        records = [
            {"g": "b", "n": 2, "id": "r1"},
            {"g": "a", "n": 2, "id": "r2"},
            {"g": "b", "n": 1, "id": "r3"},
            {"g": "a", "n": 2, "id": "r4"},
        ]
        table = format_table(records, ["id", "g", "n"], sort_by=["g", "n"])
        ids = [line.split("|")[1].strip() for line in table.splitlines()[3:-1]]
        self.assertEqual(ids, ["r2", "r4", "r3", "r1"])

    def test_sort_mixed_types_numbers_strings_missing(self) -> None:
        records = [{"v": None}, {"v": "b"}, {"v": 2}, {}, {"v": "a"}, {"v": 1.5}, {"v": True}]
        table = format_table(records, ["v"], sort_by=("v",), missing="-")
        values = [line[2:-2].strip() for line in table.splitlines()[3:-1]]
        self.assertEqual(values, ["true", "1.5", "2", "a", "b", "-", "-"])

    def test_deterministic_across_input_order(self) -> None:
        first = format_table(RECORDS, ["name", "qty"], sort_by=["name"], style="markdown")
        second = format_table(RECORDS[::-1], ["name", "qty"], sort_by=["name"], style="markdown")
        self.assertEqual(first, second)
        self.assertEqual(first, format_table(RECORDS, ["name", "qty"], sort_by=["name"], style="markdown"))


class TestColumnValidation(unittest.TestCase):
    def test_defaults_and_title(self) -> None:
        col = Column("k")
        self.assertEqual((col.title, col.align, col.max_width), ("k", "left", None))
        self.assertEqual(Column("k", "Key").title, "Key")
        self.assertEqual(Column("k", "").title, "")

    def test_is_frozen(self) -> None:
        with self.assertRaises(FrozenInstanceError):
            Column("k").align = "right"  # type: ignore[misc]

    def test_invalid_key(self) -> None:
        for key in ("", "  ", None, 3):
            with self.subTest(key=key), self.assertRaises(ValueError):
                Column(key)  # type: ignore[arg-type]

    def test_invalid_header(self) -> None:
        with self.assertRaises(TypeError):
            Column("k", 5)  # type: ignore[arg-type]

    def test_invalid_align(self) -> None:
        for align in ("", "Left", "justify", " left", "left\n", None):
            with self.subTest(align=align), self.assertRaises(ValueError):
                Column("k", align=align)  # type: ignore[arg-type]

    def test_invalid_max_width(self) -> None:
        for width in (0, -1):
            with self.subTest(width=width), self.assertRaises(ValueError):
                Column("k", max_width=width)
        for width in (True, 2.0, "4"):
            with self.subTest(width=width), self.assertRaises(TypeError):
                Column("k", max_width=width)  # type: ignore[arg-type]


class TestFormatValidation(unittest.TestCase):
    def test_invalid_style(self) -> None:
        for style in ("", "ASCII", "html", "markdown\n", None):
            with self.subTest(style=style), self.assertRaises(ValueError):
                format_table([], ["a"], style=style)  # type: ignore[arg-type]

    def test_invalid_columns(self) -> None:
        with self.assertRaises(ValueError):
            format_table([], [])
        with self.assertRaises(ValueError):
            format_table([], ["a", Column("a", "other")])
        for columns in ("abc", None, {"a"}, [3], [""]):
            with self.subTest(columns=columns), self.assertRaises((TypeError, ValueError)):
                format_table([], columns)  # type: ignore[arg-type]

    def test_malformed_records(self) -> None:
        for records in ([["a", 1]], ["a"], [None], "ab", {"a": 1}):
            with self.subTest(records=records), self.assertRaises(TypeError):
                format_table(records, ["a"])  # type: ignore[arg-type]

    def test_unsupported_cell_values(self) -> None:
        for value in (b"x", [1], {"a": 1}, object()):
            with self.subTest(value=value), self.assertRaises(TypeError):
                format_table([{"a": value}], ["a"])
        for value in (float("nan"), float("inf"), float("-inf")):
            with self.subTest(value=value), self.assertRaises(ValueError):
                format_table([{"a": value}], ["a"])

    def test_invalid_sort_by(self) -> None:
        for sort_by in (["missing"], ["a", "a"], [1], [""]):
            with self.subTest(sort_by=sort_by), self.assertRaises(ValueError):
                format_table([], ["a"], sort_by=sort_by)  # type: ignore[arg-type]
        for sort_by in ("a", None):
            with self.subTest(sort_by=sort_by), self.assertRaises(TypeError):
                format_table([], ["a"], sort_by=sort_by)  # type: ignore[arg-type]

    def test_invalid_missing(self) -> None:
        with self.assertRaises(TypeError):
            format_table([], ["a"], missing=None)  # type: ignore[arg-type]

    def test_keyword_only_options(self) -> None:
        with self.assertRaises(TypeError):
            format_table([], ["a"], "markdown")  # type: ignore[misc]


if __name__ == "__main__":
    unittest.main()
