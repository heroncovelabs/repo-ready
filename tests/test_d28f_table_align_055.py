import unittest
from dataclasses import FrozenInstanceError

from repo_ready.d28f_table_align_055 import Column, format_table, truncate

RECORDS = [
    {"name": "beta", "qty": 12, "note": "ok"},
    {"name": "alpha", "qty": 3, "note": None},
]


class TestColumn(unittest.TestCase):
    def test_defaults(self) -> None:
        column = Column("name")
        self.assertEqual(column.title, "name")
        self.assertEqual(column.align, "left")
        self.assertIsNone(column.max_width)
        self.assertEqual(Column("qty", header="Quantity").title, "Quantity")

    def test_is_frozen(self) -> None:
        with self.assertRaises(FrozenInstanceError):
            Column("name").align = "right"  # type: ignore[misc]

    def test_invalid_values_raise(self) -> None:
        for kwargs in (
            {"key": ""},
            {"key": "a", "align": "justify"},
            {"key": "a", "max_width": 0},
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


class TestTruncate(unittest.TestCase):
    def test_boundaries(self) -> None:
        self.assertEqual(truncate("abcdef", None), "abcdef")
        self.assertEqual(truncate("abcdef", 6), "abcdef")
        self.assertEqual(truncate("abcdef", 5), "ab...")
        self.assertEqual(truncate("abcdef", 4), "a...")
        self.assertEqual(truncate("abcdef", 3), "abc")
        self.assertEqual(truncate("abcdef", 1), "a")
        self.assertEqual(truncate("", 1), "")


class TestFormatMarkdown(unittest.TestCase):
    def test_renders_aligned_table(self) -> None:
        columns = [
            Column("name", header="Name"),
            Column("qty", header="Qty", align="right"),
            Column("note", header="Note", align="center"),
        ]
        self.assertEqual(
            format_table(RECORDS, columns, placeholder="-"),
            "| Name  | Qty | Note |\n"
            "| :---- | --: | :--: |\n"
            "| beta  |  12 |  ok  |\n"
            "| alpha |   3 |  -   |\n",
        )

    def test_string_columns_shorthand(self) -> None:
        self.assertEqual(
            format_table([{"a": 1}], ["a"]),
            "| a   |\n| :-- |\n| 1   |\n",
        )

    def test_empty_records_renders_header_only(self) -> None:
        self.assertEqual(
            format_table([], ["name", Column("qty", align="right")]),
            "| name | qty |\n| :--- | --: |\n",
        )

    def test_escapes_pipes_and_collapses_whitespace(self) -> None:
        records = [{"cmd": "a | b", "text": "line1\nline2\t end"}]
        self.assertEqual(
            format_table(records, ["cmd", "text"]),
            "| cmd    | text            |\n"
            "| :----- | :-------------- |\n"
            "| a \\| b | line1 line2 end |\n",
        )

    def test_truncates_values_and_headers(self) -> None:
        records = [{"description": "a very long description"}]
        self.assertEqual(
            format_table(records, [Column("description", max_width=8)]),
            "| descr... |\n| :------- |\n| a ver... |\n",
        )

    def test_value_types(self) -> None:
        records = [{"v": True}, {"v": False}, {"v": 1.5}, {"v": -0}, {"v": None}, {}]
        table = format_table(records, ["v"], placeholder="n/a")
        self.assertEqual(
            [row.strip("| ").strip() for row in table.splitlines()[2:]],
            ["true", "false", "1.5", "0", "n/a", "n/a"],
        )

    def test_extra_keys_ignored(self) -> None:
        self.assertEqual(
            format_table([{"a": "x", "b": "y"}], ["a"]),
            "| a   |\n| :-- |\n| x   |\n",
        )


class TestFormatAscii(unittest.TestCase):
    def test_renders_grid(self) -> None:
        columns = ["name", Column("qty", align="right")]
        self.assertEqual(
            format_table(RECORDS, columns, style="ascii"),
            "+-------+-----+\n"
            "| name  | qty |\n"
            "+-------+-----+\n"
            "| beta  |  12 |\n"
            "| alpha |   3 |\n"
            "+-------+-----+\n",
        )

    def test_no_pipe_escaping_and_narrow_columns(self) -> None:
        self.assertEqual(
            format_table([{"x": "|"}], ["x"], style="ascii"),
            "+---+\n| x |\n+---+\n| | |\n+---+\n",
        )

    def test_empty_records(self) -> None:
        self.assertEqual(
            format_table([], [Column("id", align="center")], style="ascii"),
            "+----+\n| id |\n+----+\n+----+\n",
        )


class TestOrdering(unittest.TestCase):
    def test_keeps_input_order_without_sort_by(self) -> None:
        table = format_table(RECORDS, ["name"])
        self.assertLess(table.index("beta"), table.index("alpha"))

    def test_sort_by_text(self) -> None:
        table = format_table(RECORDS, ["name"], sort_by=["name"])
        self.assertLess(table.index("alpha"), table.index("beta"))

    def test_sort_by_numbers_numeric_then_text_then_empty(self) -> None:
        records = [{"v": "b"}, {"v": None}, {"v": 10}, {"v": 2.5}, {"v": ""}, {"v": "a"}]
        table = format_table(records, ["v"], sort_by=["v"], placeholder="-")
        self.assertEqual(
            [row.strip("| ").strip() for row in table.splitlines()[2:]],
            ["2.5", "10", "a", "b", "-", ""],
        )

    def test_sort_is_independent_of_input_order(self) -> None:
        records = [
            {"team": "b", "name": "y"},
            {"team": "a", "name": "z"},
            {"team": "b", "name": "x"},
        ]
        forward = format_table(records, ["team", "name"], sort_by=["team", "name"])
        backward = format_table(records[::-1], ["team", "name"], sort_by=["team", "name"])
        self.assertEqual(forward, backward)

    def test_accepts_generator(self) -> None:
        records = ({"n": n} for n in (2, 1))
        self.assertEqual(
            format_table(records, ["n"], sort_by=["n"]),
            "| n   |\n| :-- |\n| 1   |\n| 2   |\n",
        )


class TestInvalidInput(unittest.TestCase):
    def test_value_errors(self) -> None:
        cases = (
            {"columns": []},
            {"columns": ["a", Column("a")]},
            {"columns": ["a"], "style": "html"},
            {"columns": ["a"], "sort_by": ["b"]},
        )
        for kwargs in cases:
            with self.subTest(kwargs=kwargs), self.assertRaises(ValueError):
                format_table([{"a": 1}], **kwargs)  # type: ignore[arg-type]

    def test_type_errors(self) -> None:
        cases = (
            {"columns": "a"},
            {"columns": [1]},
            {"columns": ["a"], "sort_by": "a"},
            {"columns": ["a"], "placeholder": None},
        )
        for kwargs in cases:
            with self.subTest(kwargs=kwargs), self.assertRaises(TypeError):
                format_table([{"a": 1}], **kwargs)  # type: ignore[arg-type]

    def test_malformed_records(self) -> None:
        for records in ([["a", 1]], [{"a": 1}, "a"], [{"a": [1, 2]}], [{"a": {"b": 1}}]):
            with self.subTest(records=records), self.assertRaises(TypeError):
                format_table(records, ["a"])  # type: ignore[arg-type]

    def test_error_names_record_index(self) -> None:
        with self.assertRaisesRegex(TypeError, "record 1 column 'a'"):
            format_table([{"a": 1}, {"a": object()}], ["a"])


if __name__ == "__main__":
    unittest.main()
