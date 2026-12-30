import unittest
from dataclasses import FrozenInstanceError

from repo_ready.d30b_table_align_075 import Column, render_table

FRUIT = [
    {"name": "apple", "qty": 3, "price": 1.5},
    {"name": "kiwi", "qty": 12, "price": 0.25},
]


class TestColumn(unittest.TestCase):
    def test_defaults_and_title(self) -> None:
        column = Column("name")
        self.assertEqual((column.header, column.align, column.max_width), (None, "left", None))
        self.assertEqual(column.title, "name")
        self.assertEqual(Column("name", header="Name").title, "Name")

    def test_is_frozen(self) -> None:
        with self.assertRaises(FrozenInstanceError):
            Column("name").align = "right"  # type: ignore[misc]

    def test_invalid_fields_raise(self) -> None:
        for kwargs in (
            {"key": ""},
            {"key": "   "},
            {"key": 1},
            {"key": "a", "header": ""},
            {"key": "a", "header": 2},
            {"key": "a", "align": "Left"},
            {"key": "a", "align": "justify"},
            {"key": "a", "max_width": 0},
            {"key": "a", "max_width": -1},
            {"key": "a", "max_width": True},
            {"key": "a", "max_width": 2.0},
        ):
            with self.subTest(kwargs=kwargs), self.assertRaises(ValueError):
                Column(**kwargs)  # type: ignore[arg-type]


class TestRenderMarkdown(unittest.TestCase):
    def test_happy_path_with_alignment(self) -> None:
        columns = [
            Column("name", header="Fruit"),
            Column("qty", header="Qty", align="right"),
            Column("price", header="Price", align="center"),
        ]
        self.assertEqual(
            render_table(FRUIT, columns),
            "| Fruit | Qty | Price |\n"
            "| :---- | --: | :---: |\n"
            "| apple |   3 |  1.5  |\n"
            "| kiwi  |  12 | 0.25  |\n",
        )

    def test_string_columns_and_value_types(self) -> None:
        records = [{"a": True, "b": None, "c": -7}, {"a": False, "b": "x", "c": 0}]
        self.assertEqual(
            render_table(records, ["a", "b", "c"], null_text="-"),
            "| a     | b   | c   |\n"
            "| :---- | :-- | :-- |\n"
            "| true  | -   | -7  |\n"
            "| false | x   | 0   |\n",
        )

    def test_empty_records_render_header_only(self) -> None:
        self.assertEqual(render_table([], ["id"]), "| id  |\n| :-- |\n")

    def test_extra_keys_are_ignored(self) -> None:
        output = render_table([{"id": 1, "secret": "hunter2"}], ["id"])
        self.assertNotIn("hunter2", output)

    def test_escapes_pipes_backslashes_and_controls(self) -> None:
        records = [{"v": "a|b\\c\nd\te\x07"}]
        self.assertIn("| a\\|b\\\\c\\nd\\te\\x07 |", render_table(records, ["v"]))

    def test_generator_input(self) -> None:
        records = ({"n": n} for n in (2, 1))
        self.assertEqual(render_table(records, ["n"]), "| n   |\n| :-- |\n| 2   |\n| 1   |\n")


class TestRenderAscii(unittest.TestCase):
    def test_happy_path(self) -> None:
        columns = [Column("name"), Column("qty", align="right")]
        self.assertEqual(
            render_table(FRUIT, columns, style="ascii"),
            "+-------+-----+\n"
            "| name  | qty |\n"
            "+-------+-----+\n"
            "| apple |   3 |\n"
            "| kiwi  |  12 |\n"
            "+-------+-----+\n",
        )

    def test_pipes_not_escaped_but_newlines_are(self) -> None:
        output = render_table([{"v": "a|b\nc"}], ["v"], style="ascii")
        self.assertIn("| a|b\\nc |", output)

    def test_minimum_width_and_empty_records(self) -> None:
        self.assertEqual(
            render_table([{"x": ""}], ["x"], style="ascii"),
            "+---+\n| x |\n+---+\n|   |\n+---+\n",
        )
        self.assertEqual(render_table([], ["x"], style="ascii"), "+---+\n| x |\n+---+\n+---+\n")

    def test_center_puts_extra_space_on_right(self) -> None:
        output = render_table([{"k": "ab"}, {"k": "a"}, {"k": "abcd"}], [Column("k", align="center")], style="ascii")
        self.assertIn("|  ab  |\n|  a   |\n| abcd |", output)


class TestTruncation(unittest.TestCase):
    def test_truncates_with_ellipsis_at_boundary(self) -> None:
        records = [{"t": "abcdef"}, {"t": "abcdefg"}, {"t": "abc"}]
        output = render_table(records, [Column("t", max_width=6)], style="ascii")
        self.assertIn("| abcdef |\n| abc... |\n| abc    |", output)

    def test_header_is_truncated(self) -> None:
        output = render_table([], [Column("k", header="Description", max_width=7)], style="ascii")
        self.assertIn("| Desc... |", output)

    def test_tiny_widths_cut_without_ellipsis(self) -> None:
        records = [{"t": "abcdef"}]
        self.assertIn("| a |", render_table(records, [Column("t", max_width=1)], style="ascii"))
        self.assertIn("| abc |", render_table(records, [Column("t", max_width=3)], style="ascii"))
        self.assertIn("| a... |", render_table(records, [Column("t", max_width=4)], style="ascii"))

    def test_never_splits_escape_sequence(self) -> None:
        output = render_table([{"t": "ab|cdef"}], [Column("t", max_width=6)])
        self.assertIn("| ab... |", output)
        self.assertNotIn("ab\\...", output)


class TestOrdering(unittest.TestCase):
    def test_input_order_kept_by_default(self) -> None:
        output = render_table([{"n": "b"}, {"n": "a"}], ["n"], style="ascii")
        self.assertLess(output.index("| b"), output.index("| a"))

    def test_sort_by_multiple_keys_is_stable_and_deterministic(self) -> None:
        records = [
            {"team": "red", "name": "zed"},
            {"team": "blue", "name": "amy"},
            {"team": "red", "name": "bob"},
            {"team": "blue", "name": "amy"},
        ]
        forward = render_table(records, ["team", "name"], sort_by=["team", "name"], style="ascii")
        backward = render_table(records[::-1], ["team", "name"], sort_by=["team", "name"], style="ascii")
        self.assertEqual(forward, backward)
        rows = forward.splitlines()[3:-1]
        self.assertEqual(
            rows,
            ["| blue | amy  |", "| blue | amy  |", "| red  | bob  |", "| red  | zed  |"],
        )

    def test_sort_mixed_types_numbers_then_strings_then_none(self) -> None:
        records = [{"v": "b"}, {"v": None}, {"v": 10}, {"v": 2.5}, {"v": "a"}, {"v": 9}]
        output = render_table(records, ["v"], sort_by=["v"], style="ascii", null_text="null")
        cells = [line.strip("| ") for line in output.splitlines()[3:-1]]
        self.assertEqual(cells, ["2.5", "9", "10", "a", "b", "null"])


class TestInvalidInput(unittest.TestCase):
    def test_invalid_style(self) -> None:
        for style in ("", "Markdown", "html", "ascii\n"):
            with self.subTest(style=style), self.assertRaises(ValueError):
                render_table([], ["a"], style=style)

    def test_invalid_columns(self) -> None:
        for columns in ([], "abc", None, ["a", "a"], [Column("a"), "a"], [3], [None]):
            with self.subTest(columns=columns), self.assertRaises(ValueError):
                render_table([], columns)  # type: ignore[arg-type]

    def test_invalid_records_container(self) -> None:
        for records in (None, "abc", b"abc", {"a": 1}, 5):
            with self.subTest(records=records), self.assertRaises(ValueError):
                render_table(records, ["a"])  # type: ignore[arg-type]

    def test_malformed_records(self) -> None:
        for record in (
            ["a", 1],
            "a",
            None,
            {"b": 1},
            {"a": [1]},
            {"a": {"x": 1}},
            {"a": b"bytes"},
            {"a": float("nan")},
            {"a": float("inf")},
            {"a": float("-inf")},
        ):
            with self.subTest(record=record), self.assertRaises(ValueError):
                render_table([{"a": 1}, record], ["a"])  # type: ignore[list-item]

    def test_invalid_sort_by(self) -> None:
        for sort_by in ("a", ["b"], ["a", "a"], [1], None, ["A"]):
            with self.subTest(sort_by=sort_by), self.assertRaises(ValueError):
                render_table([], ["a"], sort_by=sort_by)  # type: ignore[arg-type]

    def test_invalid_null_text(self) -> None:
        with self.assertRaises(ValueError):
            render_table([], ["a"], null_text=None)  # type: ignore[arg-type]

    def test_options_are_keyword_only(self) -> None:
        with self.assertRaises(TypeError):
            render_table([], ["a"], "ascii")  # type: ignore[misc]


if __name__ == "__main__":
    unittest.main()
