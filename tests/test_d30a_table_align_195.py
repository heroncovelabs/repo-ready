import unittest
from dataclasses import FrozenInstanceError

from repo_ready.d30a_table_align_195 import Column, format_table

RECORDS = [
    {"name": "beta", "count": 10, "ok": True},
    {"name": "alpha", "count": 2.5, "ok": None},
]
COLUMNS = [
    Column("name", "Name"),
    Column("count", "Count", align="right"),
    Column("ok", align="center"),
]


class TestColumn(unittest.TestCase):
    def test_defaults(self) -> None:
        col = Column("name")
        self.assertEqual(col.title, "name")
        self.assertEqual(col.align, "left")
        self.assertIsNone(col.max_width)
        self.assertEqual(Column("name", "Name").title, "Name")

    def test_frozen(self) -> None:
        with self.assertRaises(FrozenInstanceError):
            Column("x").align = "right"  # type: ignore[misc]

    def test_invalid_columns_raise(self) -> None:
        for kwargs in (
            {"key": ""},
            {"key": "   "},
            {"key": 3},
            {"key": "x", "header": 5},
            {"key": "x", "align": "middle"},
            {"key": "x", "align": "LEFT"},
            {"key": "x", "max_width": 0},
            {"key": "x", "max_width": -1},
            {"key": "x", "max_width": True},
            {"key": "x", "max_width": 2.0},
            {"key": "x", "max_width": "5"},
        ):
            with self.subTest(kwargs=kwargs), self.assertRaises(ValueError):
                Column(**kwargs)  # type: ignore[arg-type]


class TestMarkdown(unittest.TestCase):
    def test_happy_path_with_alignment(self) -> None:
        self.assertEqual(
            format_table(RECORDS, COLUMNS),
            "| Name  | Count |  ok  |\n"
            "| :---- | ----: | :--: |\n"
            "| beta  |    10 | true |\n"
            "| alpha |   2.5 |      |\n",
        )

    def test_string_column_shorthand_and_minimum_width(self) -> None:
        self.assertEqual(
            format_table([{"a": 1}], ["a"]),
            "| a   |\n| :-- |\n| 1   |\n",
        )

    def test_empty_records_render_header_only(self) -> None:
        self.assertEqual(format_table([], ["a", "b"]), "| a   | b   |\n| :-- | :-- |\n")

    def test_escapes_pipes_and_backslashes(self) -> None:
        table = format_table([{"v": "a|b\\c"}], ["v"])
        self.assertIn("| a\\|b\\\\c |", table)

    def test_escapes_header(self) -> None:
        table = format_table([], [Column("v", "x|y")])
        self.assertTrue(table.startswith("| x\\|y |\n"))

    def test_line_breaks_and_tabs_collapse(self) -> None:
        table = format_table([{"v": "a\r\nb\nc\td"}], ["v"])
        self.assertIn("| a b c d |", table)

    def test_missing_placeholder(self) -> None:
        table = format_table([{"v": None}], ["v"], missing="-")
        self.assertEqual(table, "| v   |\n| :-- |\n| -   |\n")

    def test_value_formatting(self) -> None:
        records = [{"v": False}, {"v": 0}, {"v": -3}, {"v": 1.0}, {"v": ""}]
        lines = format_table(records, ["v"]).splitlines()[2:]
        self.assertEqual(lines, ["| false |", "| 0     |", "| -3    |", "| 1.0   |", "|       |"])

    def test_extra_keys_ignored(self) -> None:
        self.assertEqual(format_table([{"a": "x", "b": "y"}], ["a"]), "| a   |\n| :-- |\n| x   |\n")


class TestTruncation(unittest.TestCase):
    def test_ellipsis_when_wide_enough(self) -> None:
        table = format_table([{"v": "abcdefgh"}], [Column("v", max_width=5)])
        self.assertIn("| ab... |", table)

    def test_exact_width_not_truncated(self) -> None:
        table = format_table([{"v": "abcde"}], [Column("v", max_width=5)])
        self.assertIn("| abcde |", table)

    def test_hard_cut_when_narrow(self) -> None:
        for width, expected in ((1, "a"), (3, "abc"), (4, "a...")):
            with self.subTest(width=width):
                table = format_table([{"v": "abcdef"}], [Column("v", max_width=width)], style="ascii")
                self.assertIn(f"| {expected} |", table)

    def test_header_truncated(self) -> None:
        table = format_table([], [Column("v", "Very long header", max_width=6)], style="ascii")
        self.assertIn("| Ver... |", table)

    def test_truncates_before_escaping(self) -> None:
        table = format_table([{"v": "||||||"}], [Column("v", max_width=2)])
        self.assertIn("| \\|\\| |", table)


class TestAscii(unittest.TestCase):
    def test_happy_path(self) -> None:
        self.assertEqual(
            format_table(RECORDS, COLUMNS, style="ascii", missing="-"),
            "+-------+-------+------+\n"
            "| Name  | Count |  ok  |\n"
            "+-------+-------+------+\n"
            "| beta  |    10 | true |\n"
            "| alpha |   2.5 |  -   |\n"
            "+-------+-------+------+\n",
        )

    def test_empty_records(self) -> None:
        self.assertEqual(format_table([], ["x"], style="ascii"), "+---+\n| x |\n+---+\n")

    def test_no_markdown_escaping(self) -> None:
        self.assertIn("| a|b |", format_table([{"v": "a|b"}], ["v"], style="ascii"))


class TestOrdering(unittest.TestCase):
    def test_input_order_kept_by_default(self) -> None:
        records = [{"v": "b"}, {"v": "a"}]
        self.assertEqual(format_table(records, ["v"]).splitlines()[2:], ["| b   |", "| a   |"])

    def test_sort_numbers_before_text_and_none_last(self) -> None:
        records = [{"v": None}, {"v": "b"}, {"v": 10}, {"v": 9}, {"v": 2.5}, {"v": "a"}]
        lines = format_table(records, ["v"], style="ascii", sort_by=["v"], missing="-").splitlines()[3:-1]
        self.assertEqual(lines, ["| 2.5 |", "| 9   |", "| 10  |", "| a   |", "| b   |", "| -   |"])

    def test_multi_key_sort_is_stable(self) -> None:
        records = [
            {"g": "y", "n": 2, "id": "p"},
            {"g": "x", "n": 2, "id": "q"},
            {"g": "x", "n": 1, "id": "r"},
            {"g": "x", "n": 2, "id": "s"},
        ]
        table = format_table(records, ["g", "n", "id"], style="ascii", sort_by=["g", "n"])
        ids = [line.split("|")[3].strip() for line in table.splitlines()[3:-1]]
        self.assertEqual(ids, ["r", "q", "s", "p"])

    def test_sorted_output_independent_of_input_order(self) -> None:
        records = [{"k": k} for k in ("c", "a", "b")]
        forward = format_table(records, ["k"], sort_by=["k"])
        backward = format_table(list(reversed(records)), ["k"], sort_by=["k"])
        self.assertEqual(forward, backward)

    def test_generator_input(self) -> None:
        table = format_table(({"v": n} for n in (2, 1)), ["v"], sort_by=("v",))
        self.assertEqual(table.splitlines()[2:], ["| 1   |", "| 2   |"])


class TestInvalidInput(unittest.TestCase):
    def test_invalid_options_raise(self) -> None:
        for kwargs in (
            {"style": "html"},
            {"style": ""},
            {"missing": None},
            {"sort_by": "a"},
            {"sort_by": ["z"]},
            {"sort_by": ["a", "a"]},
            {"sort_by": None},
        ):
            with self.subTest(kwargs=kwargs), self.assertRaises(ValueError):
                format_table([{"a": 1}], ["a"], **kwargs)  # type: ignore[arg-type]

    def test_invalid_columns_raise(self) -> None:
        for columns in ([], "a", None, ["a", "a"], ["a", Column("a")], [3], [""]):
            with self.subTest(columns=columns), self.assertRaises(ValueError):
                format_table([], columns)  # type: ignore[arg-type]

    def test_non_mapping_record_raises(self) -> None:
        for records in ([["a"]], ["a"], [None], [{"a": 1}, ("a", 1)]):
            with self.subTest(records=records), self.assertRaises(TypeError):
                format_table(records, ["a"])  # type: ignore[arg-type]

    def test_missing_key_raises_with_index(self) -> None:
        with self.assertRaisesRegex(ValueError, r"record 1 is missing column\(s\): b"):
            format_table([{"a": 1, "b": 2}, {"a": 1}], ["a", "b"])

    def test_unsupported_cell_types_raise(self) -> None:
        for value in ([1], {"x": 1}, b"bytes", object(), (1,)):
            with self.subTest(value=value), self.assertRaises(TypeError):
                format_table([{"a": value}], ["a"])

    def test_non_finite_float_raises(self) -> None:
        for value in (float("nan"), float("inf"), float("-inf")):
            with self.subTest(value=value), self.assertRaises(ValueError):
                format_table([{"a": value}], ["a"])

    def test_control_characters_raise(self) -> None:
        with self.assertRaises(ValueError):
            format_table([{"a": "x\x00y"}], ["a"])
        with self.assertRaises(ValueError):
            format_table([{"a": "x\x1b[31m"}], ["a"])
        with self.assertRaises(ValueError):
            format_table([{"a": "x\x9b31m"}], ["a"])
        with self.assertRaises(ValueError):
            format_table([], [Column("a", "bad\x7f")])
        with self.assertRaises(ValueError):
            format_table([{"a": None}], ["a"], missing="\x07")


if __name__ == "__main__":
    unittest.main()
