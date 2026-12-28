import unittest
from dataclasses import FrozenInstanceError

from repo_ready.d28f_table_align_235 import MIN_MAX_WIDTH, Column, format_table

RECORDS = [
    {"name": "beta", "count": 12, "ratio": 0.5},
    {"name": "alpha", "count": 3, "ratio": 1.25},
]


class TestColumn(unittest.TestCase):
    def test_defaults(self) -> None:
        col = Column("name")
        self.assertEqual(col.title, "name")
        self.assertEqual(col.align, "left")
        self.assertIsNone(col.max_width)
        self.assertEqual(Column("name", header="Name").title, "Name")

    def test_is_frozen(self) -> None:
        with self.assertRaises(FrozenInstanceError):
            Column("name").align = "right"  # type: ignore[misc]

    def test_invalid_values_raise(self) -> None:
        for kwargs in (
            {"key": ""},
            {"key": "  "},
            {"key": 1},
            {"key": "x", "align": "justify"},
            {"key": "x", "max_width": MIN_MAX_WIDTH - 1},
            {"key": "x", "max_width": 0},
        ):
            with self.subTest(kwargs=kwargs), self.assertRaises(ValueError):
                Column(**kwargs)  # type: ignore[arg-type]

    def test_invalid_types_raise(self) -> None:
        for kwargs in (
            {"key": "x", "header": 3},
            {"key": "x", "max_width": 5.0},
            {"key": "x", "max_width": True},
        ):
            with self.subTest(kwargs=kwargs), self.assertRaises(TypeError):
                Column(**kwargs)  # type: ignore[arg-type]

    def test_min_max_width_accepted(self) -> None:
        self.assertEqual(Column("x", max_width=MIN_MAX_WIDTH).max_width, MIN_MAX_WIDTH)


class TestFormatTableMarkdown(unittest.TestCase):
    def test_renders_aligned_columns(self) -> None:
        columns = [
            Column("name", header="Name"),
            Column("count", header="Count", align="right"),
            Column("ratio", header="Ratio", align="center"),
        ]
        self.assertEqual(
            format_table(RECORDS, columns),
            "| Name  | Count | Ratio |\n"
            "| :---- | ----: | :---: |\n"
            "| beta  |    12 |  0.5  |\n"
            "| alpha |     3 | 1.25  |\n",
        )

    def test_infers_columns_in_first_seen_order(self) -> None:
        records = [{"b": 1}, {"a": 2, "b": 3}]
        self.assertEqual(
            format_table(records),
            "| b   | a   |\n"
            "| :-- | :-- |\n"
            "| 1   |     |\n"
            "| 3   | 2   |\n",
        )

    def test_string_column_specs(self) -> None:
        self.assertEqual(
            format_table(RECORDS, ["name"]),
            format_table(RECORDS, [Column("name")]),
        )

    def test_empty_records_render_header_only(self) -> None:
        self.assertEqual(
            format_table([], ["id", Column("value", align="right")]),
            "| id  | value |\n| :-- | ----: |\n",
        )

    def test_escapes_pipes_and_collapses_line_breaks(self) -> None:
        records = [{"text": "a|b\nc\r\nd\te"}]
        self.assertEqual(
            format_table(records),
            "| text       |\n| :--------- |\n| a\\|b c d e |\n",
        )

    def test_escapes_pipes_in_header(self) -> None:
        output = format_table([{"k": 1}], [Column("k", header="a|b")])
        self.assertTrue(output.startswith("| a\\|b |\n"))

    def test_truncates_long_cells(self) -> None:
        records = [{"text": "abcdefghij"}, {"text": "abcd"}]
        self.assertEqual(
            format_table(records, [Column("text", max_width=6)]),
            "| text   |\n| :----- |\n| abc... |\n| abcd   |\n",
        )

    def test_truncation_boundary(self) -> None:
        exact = format_table([{"t": "abcd"}], [Column("t", max_width=4)])
        over = format_table([{"t": "abcde"}], [Column("t", max_width=4)])
        self.assertIn("| abcd |", exact)
        self.assertIn("| a... |", over)

    def test_value_rendering_and_placeholder(self) -> None:
        records = [{"a": True, "b": False, "c": None, "d": -0.25}]
        output = format_table(records, ["a", "b", "c", "d", "missing"], placeholder="-")
        self.assertEqual(output.splitlines()[2], "| true | false | -   | -0.25 | -       |")


class TestFormatTableAscii(unittest.TestCase):
    def test_renders_bordered_table(self) -> None:
        columns = [Column("name"), Column("count", align="right")]
        self.assertEqual(
            format_table(RECORDS, columns, style="ascii"),
            "+-------+-------+\n"
            "| name  | count |\n"
            "+-------+-------+\n"
            "| beta  |    12 |\n"
            "| alpha |     3 |\n"
            "+-------+-------+\n",
        )

    def test_does_not_escape_pipes(self) -> None:
        self.assertIn("| a|b |", format_table([{"x": "a|b"}], style="ascii"))

    def test_empty_records(self) -> None:
        self.assertEqual(format_table([], ["x"], style="ascii"), "+---+\n| x |\n+---+\n")


class TestSorting(unittest.TestCase):
    def test_sorts_by_keys(self) -> None:
        output = format_table(RECORDS, ["name"], sort_by=["name"])
        self.assertEqual(output.splitlines()[2:], ["| alpha |", "| beta  |"])

    def test_numbers_before_strings_and_none_last(self) -> None:
        records = [{"v": None}, {"v": "b"}, {"v": 10}, {"v": 2.5}, {"v": "a"}]
        output = format_table(records, sort_by=["v"], placeholder="-")
        self.assertEqual(
            [line.strip("| ").strip() for line in output.splitlines()[2:]],
            ["2.5", "10", "a", "b", "-"],
        )

    def test_stable_and_multi_key(self) -> None:
        records = [
            {"g": 1, "n": "z", "id": 1},
            {"g": 0, "n": "y", "id": 2},
            {"g": 1, "n": "a", "id": 3},
            {"g": 1, "n": "z", "id": 4},
        ]
        output = format_table(records, ["id", "g", "n"], sort_by=["g", "n"])
        ids = [line.split("|")[1].strip() for line in output.splitlines()[2:]]
        self.assertEqual(ids, ["2", "3", "1", "4"])

    def test_deterministic_for_reordered_input(self) -> None:
        first = format_table(RECORDS, ["name", "count"], sort_by=["name"])
        second = format_table(list(reversed(RECORDS)), ["name", "count"], sort_by=["name"])
        self.assertEqual(first, second)

    def test_without_sort_keeps_input_order(self) -> None:
        output = format_table(RECORDS, ["name"])
        self.assertEqual(output.splitlines()[2:], ["| beta  |", "| alpha |"])

    def test_accepts_generator_records(self) -> None:
        records = ({"n": n} for n in ("b", "a"))
        self.assertEqual(format_table(records, sort_by=["n"]).splitlines()[2:], ["| a   |", "| b   |"])


class TestInvalidInput(unittest.TestCase):
    def test_type_errors(self) -> None:
        cases = [
            ({"records": None}, {}),
            ({"records": "abc"}, {}),
            ({"records": {"a": 1}}, {}),
            ({"records": [{"a": 1}, ["a", 1]]}, {}),
            ({"records": [{1: "a"}]}, {}),
            ({"records": [{"a": [1]}]}, {}),
            ({"records": [{"a": b"x"}]}, {}),
            ({"records": [{"a": 1}]}, {"columns": "a"}),
            ({"records": [{"a": 1}]}, {"columns": [3]}),
            ({"records": [{"a": 1}]}, {"sort_by": "a"}),
            ({"records": [{"a": 1}]}, {"placeholder": None}),
        ]
        for args, kwargs in cases:
            with self.subTest(args=args, kwargs=kwargs), self.assertRaises(TypeError):
                format_table(args["records"], **kwargs)  # type: ignore[arg-type]

    def test_value_errors(self) -> None:
        cases = [
            ([], {}),
            ([{}], {}),
            ([{"a": 1}], {"columns": []}),
            ([{"a": 1}], {"columns": ["a", Column("a")]}),
            ([{"a": 1}], {"style": "html"}),
            ([{"a": 1}], {"sort_by": ["b"]}),
            ([{"a": float("nan")}], {}),
        ]
        for records, kwargs in cases:
            with self.subTest(records=records, kwargs=kwargs), self.assertRaises(ValueError):
                format_table(records, **kwargs)  # type: ignore[arg-type]

    def test_style_is_keyword_only(self) -> None:
        with self.assertRaises(TypeError):
            format_table(RECORDS, None, "ascii")  # type: ignore[misc]


if __name__ == "__main__":
    unittest.main()
