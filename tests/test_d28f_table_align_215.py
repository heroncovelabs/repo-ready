import unittest
from dataclasses import FrozenInstanceError

from repo_ready.d28f_table_align_215 import Column, render_table

RECORDS = [
    {"name": "alpha", "count": 3, "ratio": 0.5},
    {"name": "beta", "count": 12, "ratio": None},
]

COLUMNS = [
    Column("name", header="Name"),
    Column("count", header="Count", align="right"),
    Column("ratio", header="Ratio", align="center"),
]


class TestColumn(unittest.TestCase):
    def test_title_defaults_to_key(self) -> None:
        self.assertEqual(Column("name").title, "name")
        self.assertEqual(Column("name", header="Name").title, "Name")
        self.assertEqual(Column("name", header="").title, "")

    def test_is_frozen(self) -> None:
        column = Column("name")
        with self.assertRaises(FrozenInstanceError):
            column.key = "other"  # type: ignore[misc]

    def test_invalid_columns_raise(self) -> None:
        for kwargs in (
            {"key": ""},
            {"key": 3},
            {"key": "a", "header": 1},
            {"key": "a", "align": "justify"},
            {"key": "a", "max_width": 0},
            {"key": "a", "max_width": -1},
            {"key": "a", "max_width": 2.5},
            {"key": "a", "max_width": True},
        ):
            with self.subTest(kwargs=kwargs), self.assertRaises(ValueError):
                Column(**kwargs)  # type: ignore[arg-type]


class TestRenderMarkdown(unittest.TestCase):
    def test_aligned_table(self) -> None:
        self.assertEqual(
            render_table(RECORDS, COLUMNS),
            "| Name  | Count | Ratio |\n"
            "| ----- | ----: | :---: |\n"
            "| alpha |     3 |  0.5  |\n"
            "| beta  |    12 |       |\n",
        )

    def test_minimum_separator_width(self) -> None:
        self.assertEqual(
            render_table([{"a": 1}], [Column("a", align="center")]),
            "|  a  |\n| :-: |\n|  1  |\n",
        )

    def test_escapes_pipes_and_backslashes(self) -> None:
        table = render_table([{"a": "x|y", "b": "c:\\d"}], [Column("a"), Column("b", header="b|h")])
        self.assertEqual(
            table,
            "| a    | b\\|h  |\n| ---- | ----- |\n| x\\|y | c:\\\\d |\n",
        )

    def test_header_only_for_no_records(self) -> None:
        self.assertEqual(render_table([], [Column("name")]), "| name |\n| ---- |\n")


class TestRenderAscii(unittest.TestCase):
    def test_aligned_table(self) -> None:
        self.assertEqual(
            render_table(RECORDS, COLUMNS, style="ascii"),
            "+-------+-------+-------+\n"
            "| Name  | Count | Ratio |\n"
            "+-------+-------+-------+\n"
            "| alpha |     3 |  0.5  |\n"
            "| beta  |    12 |       |\n"
            "+-------+-------+-------+\n",
        )

    def test_does_not_escape(self) -> None:
        self.assertIn("| x|y |", render_table([{"a": "x|y"}], style="ascii"))

    def test_no_records(self) -> None:
        self.assertEqual(render_table([], [Column("a")], style="ascii"), "+---+\n| a |\n+---+\n")


class TestCellText(unittest.TestCase):
    def test_value_types(self) -> None:
        records = [{"v": True}, {"v": 0}, {"v": -1.25}, {"v": None}, {"v": ""}]
        table = render_table(records, [Column("v")], style="ascii")
        self.assertEqual(
            table.splitlines()[3:-1],
            ["| True  |", "| 0     |", "| -1.25 |", "|       |", "|       |"],
        )

    def test_missing_key_renders_empty(self) -> None:
        table = render_table([{"a": 1}, {"b": 2}], [Column("a"), Column("b")])
        self.assertEqual(table.splitlines()[2:], ["| 1   |     |", "|     | 2   |"])

    def test_control_characters_replaced(self) -> None:
        table = render_table([{"a": "one\ntwo\tthree\r"}], [Column("a")])
        self.assertEqual(table.splitlines()[2], "| one two three  |")
        self.assertEqual(len(table.splitlines()), 3)


class TestTruncation(unittest.TestCase):
    def test_truncates_with_ellipsis(self) -> None:
        table = render_table([{"a": "abcdefgh"}], [Column("a", max_width=6)], style="ascii")
        self.assertIn("| abc... |", table)

    def test_exact_width_is_untouched(self) -> None:
        table = render_table([{"a": "abcdef"}], [Column("a", max_width=6)], style="ascii")
        self.assertIn("| abcdef |", table)

    def test_width_not_larger_than_ellipsis(self) -> None:
        for width, expected in ((1, "a"), (3, "abc"), (4, "a...")):
            with self.subTest(width=width):
                table = render_table([{"a": "abcdef"}], [Column("a", max_width=width)], style="ascii")
                self.assertEqual(table.splitlines()[3].strip("| ").rstrip(), expected)

    def test_custom_and_empty_ellipsis(self) -> None:
        records = [{"a": "abcdef"}]
        self.assertIn("| ab~ |", render_table(records, [Column("a", max_width=3)], style="ascii", ellipsis="~"))
        self.assertIn("| abc |", render_table(records, [Column("a", max_width=3)], style="ascii", ellipsis=""))

    def test_truncation_happens_before_escaping(self) -> None:
        table = render_table([{"a": "||||||"}], [Column("a", max_width=4)])
        self.assertEqual(table.splitlines()[2], "| \\|... |")

    def test_header_is_not_truncated(self) -> None:
        table = render_table([{"a": "xy"}], [Column("a", header="Long header", max_width=2)], style="ascii")
        self.assertIn("| Long header |", table)


class TestOrdering(unittest.TestCase):
    def test_inferred_columns_are_sorted(self) -> None:
        records = [{"b": 1, "a": 2}, {"c": 3}]
        self.assertEqual(render_table(records).splitlines()[0], "| a   | b   | c   |")

    def test_input_order_preserved_without_sort_by(self) -> None:
        table = render_table([{"a": "z"}, {"a": "m"}], [Column("a")])
        self.assertEqual(table.splitlines()[2:], ["| z   |", "| m   |"])

    def test_sort_by_is_stable_and_order_independent(self) -> None:
        records = [
            {"team": "b", "name": "x"},
            {"team": "a", "name": "y"},
            {"team": "b", "name": "w"},
        ]
        columns = [Column("team"), Column("name")]
        forward = render_table(records, columns, sort_by=["team", "name"])
        backward = render_table(records[::-1], columns, sort_by=["team", "name"])
        self.assertEqual(forward, backward)
        self.assertEqual(forward.splitlines()[2:], ["| a    | y    |", "| b    | w    |", "| b    | x    |"])
        stable = render_table(records, columns, sort_by=["team"])
        self.assertEqual(stable.splitlines()[3:], ["| b    | x    |", "| b    | w    |"])

    def test_generator_input(self) -> None:
        records = ({"n": n} for n in ("b", "a"))
        self.assertEqual(render_table(records, [Column("n")], sort_by=["n"]).splitlines()[2:], ["| a   |", "| b   |"])

    def test_deterministic(self) -> None:
        self.assertEqual(render_table(RECORDS, COLUMNS), render_table(list(RECORDS), list(COLUMNS)))


class TestEmptyInputs(unittest.TestCase):
    def test_no_records_and_no_columns(self) -> None:
        self.assertEqual(render_table([]), "")
        self.assertEqual(render_table([], style="ascii"), "")

    def test_records_without_keys(self) -> None:
        self.assertEqual(render_table([{}, {}]), "")


class TestInvalidInput(unittest.TestCase):
    def test_non_mapping_record_raises(self) -> None:
        for record in (["a", 1], "abc", None, 3):
            with self.subTest(record=record), self.assertRaises(TypeError):
                render_table([record], [Column("a")])  # type: ignore[list-item]

    def test_non_string_key_raises(self) -> None:
        with self.assertRaises(TypeError):
            render_table([{1: "a"}])  # type: ignore[dict-item]

    def test_unsupported_value_raises(self) -> None:
        for value in ([1], {"x": 1}, b"raw", object()):
            with self.subTest(value=value), self.assertRaises(TypeError):
                render_table([{"a": value}], [Column("a")])  # type: ignore[dict-item]

    def test_unknown_style_raises(self) -> None:
        with self.assertRaises(ValueError):
            render_table(RECORDS, COLUMNS, style="html")

    def test_invalid_ellipsis_raises(self) -> None:
        for ellipsis in ("\n", "..\t", 3):
            with self.subTest(ellipsis=ellipsis), self.assertRaises(ValueError):
                render_table(RECORDS, COLUMNS, ellipsis=ellipsis)  # type: ignore[arg-type]

    def test_empty_columns_raise(self) -> None:
        with self.assertRaises(ValueError):
            render_table(RECORDS, [])

    def test_duplicate_columns_raise(self) -> None:
        with self.assertRaises(ValueError):
            render_table(RECORDS, [Column("name"), Column("name", header="Again")])

    def test_non_column_entries_raise(self) -> None:
        for columns in (["name"], "name", ({"key": "name"},)):
            with self.subTest(columns=columns), self.assertRaises(TypeError):
                render_table(RECORDS, columns)  # type: ignore[arg-type]

    def test_unknown_sort_key_raises(self) -> None:
        with self.assertRaises(ValueError):
            render_table(RECORDS, COLUMNS, sort_by=["missing"])

    def test_options_are_keyword_only(self) -> None:
        with self.assertRaises(TypeError):
            render_table(RECORDS, COLUMNS, "ascii")  # type: ignore[misc]


if __name__ == "__main__":
    unittest.main()
