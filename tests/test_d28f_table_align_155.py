import unittest
from dataclasses import FrozenInstanceError

from repo_ready.d28f_table_align_155 import (
    Column,
    escape_markdown_cell,
    render_table,
    truncate_cell,
)

RECORDS = [
    {"name": "widget", "qty": 3, "price": 2.5},
    {"name": "gadget", "qty": 12, "price": 10.0},
]


class TestColumn(unittest.TestCase):
    def test_title_defaults_to_key(self) -> None:
        self.assertEqual(Column("qty").title, "qty")
        self.assertEqual(Column("qty", header="Quantity").title, "Quantity")
        self.assertEqual(Column("qty", header="").title, "")

    def test_is_frozen(self) -> None:
        with self.assertRaises(FrozenInstanceError):
            Column("qty").align = "right"  # type: ignore[misc]

    def test_invalid_columns_raise(self) -> None:
        for kwargs in (
            {"key": ""},
            {"key": 3},
            {"key": "a", "header": 1},
            {"key": "a", "align": "middle"},
            {"key": "a", "max_width": 0},
            {"key": "a", "max_width": -1},
            {"key": "a", "max_width": True},
            {"key": "a", "max_width": 2.0},
        ):
            with self.subTest(kwargs=kwargs), self.assertRaises(ValueError):
                Column(**kwargs)  # type: ignore[arg-type]


class TestHelpers(unittest.TestCase):
    def test_truncate_cell(self) -> None:
        self.assertEqual(truncate_cell("abcdef", None), "abcdef")
        self.assertEqual(truncate_cell("abcdef", 6), "abcdef")
        self.assertEqual(truncate_cell("abcdef", 5), "ab...")
        self.assertEqual(truncate_cell("abcdef", 4), "a...")
        self.assertEqual(truncate_cell("abcdef", 3), "abc")
        self.assertEqual(truncate_cell("abcdef", 1), "a")
        self.assertEqual(truncate_cell("", 1), "")

    def test_escape_markdown_cell(self) -> None:
        self.assertEqual(escape_markdown_cell("a|b"), "a\\|b")
        self.assertEqual(escape_markdown_cell("a\\b"), "a\\\\b")
        self.assertEqual(escape_markdown_cell("plain"), "plain")


class TestRenderMarkdown(unittest.TestCase):
    def test_aligned_table(self) -> None:
        columns = [
            Column("name", header="Name"),
            Column("qty", header="Qty", align="right"),
            Column("price", header="Price", align="center"),
        ]
        self.assertEqual(
            render_table(RECORDS, columns),
            "| Name   | Qty | Price |\n"
            "| :----- | --: | :---: |\n"
            "| widget |   3 |  2.5  |\n"
            "| gadget |  12 | 10.0  |\n",
        )

    def test_inferred_columns_are_sorted(self) -> None:
        records = [{"b": 1}, {"a": "x", "c": None}]
        self.assertEqual(
            render_table(records),
            "| a   | b   | c   |\n"
            "| :-- | :-- | :-- |\n"
            "|     | 1   |     |\n"
            "| x   |     |     |\n",
        )

    def test_escapes_after_truncation(self) -> None:
        records = [{"v": "a|b|c|d"}]
        table = render_table(records, [Column("v", max_width=6)])
        self.assertIn("| a\\|b... |", table)
        self.assertIn("| a\\|b\\|c\\|d |", render_table(records, ["v"]))

    def test_header_truncated_and_escaped(self) -> None:
        table = render_table([], [Column("k", header="long|header", max_width=5)])
        self.assertEqual(table, "| lo... |\n| :---- |\n")

    def test_newlines_and_tabs_collapse(self) -> None:
        table = render_table([{"v": "one\ntwo\r\nthree\tfour"}], ["v"])
        self.assertIn("| one two three four |", table)

    def test_value_formatting(self) -> None:
        records = [{"a": True, "b": False, "c": None, "d": 0, "e": -1.25}]
        table = render_table(records, missing="-")
        self.assertEqual(table.splitlines()[-1], "| true | false | -   | 0   | -1.25 |")


class TestRenderAscii(unittest.TestCase):
    def test_aligned_table(self) -> None:
        columns = [Column("name"), Column("qty", align="right")]
        self.assertEqual(
            render_table(RECORDS, columns, style="ascii"),
            "+--------+-----+\n"
            "| name   | qty |\n"
            "+--------+-----+\n"
            "| widget |   3 |\n"
            "| gadget |  12 |\n"
            "+--------+-----+\n",
        )

    def test_no_escaping_and_min_width_one(self) -> None:
        self.assertEqual(
            render_table([{"x": "|"}], ["x"], style="ascii"),
            "+---+\n| x |\n+---+\n| | |\n+---+\n",
        )

    def test_center_puts_extra_space_right(self) -> None:
        table = render_table([{"k": "ab"}], [Column("k", header="head", align="center")], style="ascii")
        self.assertIn("|  ab  |", table)
        table = render_table([{"k": "a"}], [Column("k", header="head", align="center")], style="ascii")
        self.assertIn("|  a   |", table)

    def test_empty_records_render_header_only(self) -> None:
        self.assertEqual(
            render_table([], ["id"], style="ascii"),
            "+----+\n| id |\n+----+\n",
        )


class TestOrderingAndEmptyInput(unittest.TestCase):
    def test_empty_inputs(self) -> None:
        self.assertEqual(render_table([]), "")
        self.assertEqual(render_table([{}]), "")
        self.assertEqual(render_table([], ["a"]), "| a   |\n| :-- |\n")

    def test_generator_input(self) -> None:
        records = ({"n": n} for n in ("x", "y"))
        self.assertEqual(render_table(records, ["n"]), render_table([{"n": "x"}, {"n": "y"}], ["n"]))

    def test_rows_keep_input_order_by_default(self) -> None:
        table = render_table([{"n": "b"}, {"n": "a"}], ["n"])
        self.assertLess(table.index("| b"), table.index("| a"))

    def test_sort_by_is_stable_and_typed(self) -> None:
        records = [
            {"k": "zeta", "id": 1},
            {"id": 2},
            {"k": 10, "id": 3},
            {"k": 9.5, "id": 4},
            {"k": "alpha", "id": 5},
            {"k": "alpha", "id": 6},
        ]
        table = render_table(records, ["id", "k"], sort_by="k", style="ascii")
        ids = [line.split("|")[1].strip() for line in table.splitlines()[3:-1]]
        self.assertEqual(ids, ["4", "3", "5", "6", "1", "2"])

    def test_deterministic(self) -> None:
        records = [{"b": 2, "a": "x"}, {"a": "y", "b": 1}]
        self.assertEqual(render_table(records, sort_by="b"), render_table(records[::-1], sort_by="b"))


class TestInvalidInput(unittest.TestCase):
    def test_malformed_records_raise_type_error(self) -> None:
        for records in ("abc", {"a": 1}, 5, [1], [{"a": [1]}], [{1: "a"}], [{"a": {"b": 1}}]):
            with self.subTest(records=records), self.assertRaises(TypeError):
                render_table(records)  # type: ignore[arg-type]

    def test_non_finite_float_raises(self) -> None:
        for value in (float("nan"), float("inf")):
            with self.subTest(value=value), self.assertRaises(ValueError):
                render_table([{"a": value}])

    def test_invalid_columns(self) -> None:
        with self.assertRaises(ValueError):
            render_table([], [])
        with self.assertRaises(ValueError):
            render_table([], ["a", Column("a")])
        with self.assertRaises(TypeError):
            render_table([], "a")
        with self.assertRaises(TypeError):
            render_table([], [3])  # type: ignore[list-item]

    def test_invalid_options(self) -> None:
        with self.assertRaises(ValueError):
            render_table([], ["a"], style="html")  # type: ignore[arg-type]
        with self.assertRaises(ValueError):
            render_table([], ["a"], sort_by="b")
        with self.assertRaises(ValueError):
            render_table([], ["a"], missing=None)  # type: ignore[arg-type]


if __name__ == "__main__":
    unittest.main()
