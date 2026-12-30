import unittest
from dataclasses import FrozenInstanceError

from repo_ready.d30a_table_align_155 import Column, render_table

RECORDS = [
    {"name": "beta", "qty": 12, "note": "ok"},
    {"name": "alpha", "qty": 3, "note": None},
]
COLUMNS = [
    Column("name", header="Name"),
    Column("qty", header="Qty", align="right"),
    Column("note", align="center"),
]


class TestColumn(unittest.TestCase):
    def test_defaults(self) -> None:
        column = Column("name")
        self.assertEqual(column.title, "name")
        self.assertEqual(column.align, "left")
        self.assertIsNone(column.max_width)

    def test_header_overrides_title(self) -> None:
        self.assertEqual(Column("name", header="Name").title, "Name")

    def test_is_frozen(self) -> None:
        with self.assertRaises(FrozenInstanceError):
            Column("name").key = "other"  # type: ignore[misc]

    def test_minimum_max_width_accepted(self) -> None:
        self.assertEqual(Column("a", max_width=3).max_width, 3)

    def test_invalid_columns_rejected(self) -> None:
        bad = [
            {"key": ""},
            {"key": "   "},
            {"key": 1},
            {"key": "a", "header": 5},
            {"key": "a", "align": "middle"},
            {"key": "a", "align": "LEFT"},
            {"key": "a", "max_width": 2},
            {"key": "a", "max_width": 0},
            {"key": "a", "max_width": -4},
            {"key": "a", "max_width": True},
            {"key": "a", "max_width": 5.0},
            {"key": "a", "max_width": "5"},
        ]
        for kwargs in bad:
            with self.subTest(kwargs=kwargs), self.assertRaises(ValueError):
                Column(**kwargs)  # type: ignore[arg-type]


class TestRenderMarkdown(unittest.TestCase):
    def test_happy_path(self) -> None:
        self.assertEqual(
            render_table(RECORDS, COLUMNS),
            "| Name  | Qty | note |\n"
            "| :---- | --: | :--: |\n"
            "| beta  |  12 |  ok  |\n"
            "| alpha |   3 |      |",
        )

    def test_empty_records_render_header_only(self) -> None:
        self.assertEqual(
            render_table([], [Column("id")]),
            "| id  |\n| :-- |",
        )

    def test_escapes_pipes_backslashes_and_control_characters(self) -> None:
        records = [{"v": "a|b\\c\nd\te\x00"}]
        self.assertEqual(
            render_table(records, [Column("v")]).splitlines()[2],
            "| a\\|b\\\\c\\nd\\te\\x00 |",
        )

    def test_header_is_escaped(self) -> None:
        out = render_table([], [Column("v", header="a|b")])
        self.assertEqual(out.splitlines()[0], "| a\\|b |")

    def test_value_types(self) -> None:
        records = [{"b": True, "f": 1.5, "i": -7, "n": None, "s": "x"}]
        cols = [Column(key) for key in ("b", "f", "i", "n", "s")]
        self.assertEqual(
            render_table(records, cols).splitlines()[2],
            "| true | 1.5 | -7  |     | x   |",
        )

    def test_extra_keys_ignored(self) -> None:
        out = render_table([{"a": "x", "secret": "hunter2"}], [Column("a")])
        self.assertNotIn("hunter2", out)

    def test_center_puts_extra_space_on_the_right(self) -> None:
        out = render_table([{"v": "ab"}, {"v": "abcde"}], [Column("v", align="center")])
        self.assertEqual(out.splitlines()[2], "|  ab   |")

    def test_output_is_deterministic(self) -> None:
        self.assertEqual(render_table(RECORDS, COLUMNS), render_table(RECORDS, COLUMNS))

    def test_tuple_records_accepted(self) -> None:
        self.assertEqual(render_table(tuple(RECORDS), COLUMNS), render_table(RECORDS, COLUMNS))


class TestTruncation(unittest.TestCase):
    def test_long_cell_truncated_with_ellipsis(self) -> None:
        out = render_table([{"v": "abcdefgh"}], [Column("v", max_width=6)])
        self.assertEqual(out.splitlines()[2], "| abc... |")

    def test_cell_at_limit_not_truncated(self) -> None:
        out = render_table([{"v": "abcdef"}], [Column("v", max_width=6)])
        self.assertEqual(out.splitlines()[2], "| abcdef |")

    def test_minimum_width_is_ellipsis_only(self) -> None:
        out = render_table([{"v": "abcd"}], [Column("v", max_width=3)])
        self.assertEqual(out.splitlines()[2], "| ... |")

    def test_header_truncated(self) -> None:
        out = render_table([], [Column("v", header="Very long header", max_width=5)])
        self.assertEqual(out.splitlines()[0], "| Ve... |")

    def test_truncation_never_splits_escape(self) -> None:
        out = render_table([{"v": "ab|cdef"}], [Column("v", max_width=6)])
        self.assertEqual(out.splitlines()[2], "| ab... |")
        out = render_table([{"v": "a\nbcdef"}], [Column("v", max_width=6)], style="ascii")
        self.assertEqual(out.splitlines()[3], "| a\\n... |")


class TestRenderAscii(unittest.TestCase):
    def test_happy_path(self) -> None:
        self.assertEqual(
            render_table(RECORDS, COLUMNS, style="ascii"),
            "+-------+-----+------+\n"
            "| Name  | Qty | note |\n"
            "+-------+-----+------+\n"
            "| beta  |  12 |  ok  |\n"
            "| alpha |   3 |      |\n"
            "+-------+-----+------+",
        )

    def test_empty_records(self) -> None:
        self.assertEqual(
            render_table([], [Column("id")], style="ascii"),
            "+-----+\n| id  |\n+-----+\n+-----+",
        )

    def test_pipe_not_escaped_but_newline_is(self) -> None:
        out = render_table([{"v": "a|b\nc"}], [Column("v")], style="ascii")
        self.assertEqual(out.splitlines()[3], "| a|b\\nc |")


class TestSorting(unittest.TestCase):
    def test_input_order_kept_by_default(self) -> None:
        out = render_table(RECORDS, COLUMNS)
        self.assertLess(out.index("beta"), out.index("alpha"))

    def test_sort_ascending_and_descending(self) -> None:
        records = [{"k": 2}, {"k": 10}, {"k": 1.5}]
        asc = render_table(records, [Column("k")], sort_by=["k"])
        self.assertEqual([r.strip("| ") for r in asc.splitlines()[2:]], ["1.5", "2", "10"])
        desc = render_table(records, [Column("k")], sort_by=["k"], descending=True)
        self.assertEqual([r.strip("| ") for r in desc.splitlines()[2:]], ["10", "2", "1.5"])

    def test_mixed_types_order_none_numbers_strings(self) -> None:
        records = [{"k": "b"}, {"k": 3}, {"k": None}, {"k": "a"}, {"k": False}]
        out = render_table(records, [Column("k")], sort_by=["k"], style="ascii")
        cells = [r.strip("| ") for r in out.splitlines()[3:-1]]
        self.assertEqual(cells, ["", "false", "3", "a", "b"])

    def test_multi_key_sort_is_stable(self) -> None:
        records = [
            {"g": "x", "n": 2, "id": "first"},
            {"g": "a", "n": 2, "id": "second"},
            {"g": "x", "n": 1, "id": "third"},
            {"g": "x", "n": 2, "id": "fourth"},
        ]
        cols = [Column("g"), Column("n"), Column("id")]
        out = render_table(records, cols, sort_by=("g", "n"))
        ids = [line.split("|")[3].strip() for line in out.splitlines()[2:]]
        self.assertEqual(ids, ["second", "third", "first", "fourth"])
        out = render_table(records, cols, sort_by=("g", "n"), descending=True)
        ids = [line.split("|")[3].strip() for line in out.splitlines()[2:]]
        self.assertEqual(ids, ["first", "fourth", "third", "second"])


class TestInvalidInput(unittest.TestCase):
    def assertInvalid(self, *args: object, **kwargs: object) -> None:
        with self.assertRaises(ValueError):
            render_table(*args, **kwargs)  # type: ignore[arg-type]

    def test_records_must_be_list_or_tuple(self) -> None:
        for records in ({"a": 1}, "abc", None, iter([{"a": 1}]), {"a"}):
            with self.subTest(records=records):
                self.assertInvalid(records, [Column("a")])

    def test_record_must_be_mapping(self) -> None:
        self.assertInvalid([{"a": 1}, ["a", 1]], [Column("a")])
        self.assertInvalid([None], [Column("a")])

    def test_missing_key(self) -> None:
        self.assertInvalid([{"a": 1}, {"b": 2}], [Column("a")])

    def test_unsupported_values(self) -> None:
        for value in (b"x", [1], {"x": 1}, float("nan"), float("inf"), float("-inf"), object()):
            with self.subTest(value=value):
                self.assertInvalid([{"a": value}], [Column("a")])

    def test_columns_validation(self) -> None:
        self.assertInvalid([], [])
        self.assertInvalid([], "a")
        self.assertInvalid([], ["a"])
        self.assertInvalid([], None)
        self.assertInvalid([], [Column("a"), Column("a", header="again")])

    def test_style_validation(self) -> None:
        for style in ("html", "Markdown", "", None):
            with self.subTest(style=style):
                self.assertInvalid([], [Column("a")], style=style)

    def test_sort_by_validation(self) -> None:
        self.assertInvalid([], [Column("a")], sort_by="a")
        self.assertInvalid([], [Column("a")], sort_by=["b"])
        self.assertInvalid([], [Column("a")], sort_by=["a", "a"])
        self.assertInvalid([], [Column("a")], sort_by=[1])
        self.assertInvalid([], [Column("a")], sort_by=None)

    def test_descending_must_be_bool(self) -> None:
        self.assertInvalid([], [Column("a")], descending=1)


if __name__ == "__main__":
    unittest.main()
