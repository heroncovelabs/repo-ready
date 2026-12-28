import unittest

from repo_ready.d28f_table_align_105 import Column, TableError, format_table

COLUMNS = [Column("name"), Column("qty", "Qty", "right"), Column("tag", align="center")]


class TestLayout(unittest.TestCase):
    def test_ascii_alignment(self) -> None:
        records = [{"tag": "x", "qty": 5, "name": "apple"}]
        self.assertEqual(
            format_table(records, COLUMNS),
            "+-------+-----+-----+\n"
            "| name  | Qty | tag |\n"
            "+-------+-----+-----+\n"
            "| apple |   5 |  x  |\n"
            "+-------+-----+-----+\n",
        )

    def test_markdown_alignment(self) -> None:
        records = [{"name": "a", "qty": 5, "tag": None}]
        self.assertEqual(
            format_table(records, COLUMNS, style="markdown"),
            "| name | Qty | tag |\n"
            "| :--- | --: | :-: |\n"
            "| a    |   5 |     |\n",
        )

    def test_empty_records(self) -> None:
        self.assertEqual(format_table([], [Column("a")]), "+---+\n| a |\n+---+\n")
        self.assertEqual(
            format_table([], [Column("a")], style="markdown"), "| a   |\n| :-- |\n"
        )


class TestCells(unittest.TestCase):
    def cell(self, value, style="markdown", max_width=None) -> str:
        columns = [Column("v", max_width=max_width)]
        output = format_table([{"v": value}], columns, style=style)
        line = output.splitlines()[2 if style == "markdown" else 3]
        return line[2:-2].rstrip()

    def test_escaping(self) -> None:
        self.assertEqual(self.cell("a|b\\c"), "a\\|b\\\\c")
        self.assertEqual(self.cell("*<x>*"), "\\*\\<x\\>\\*")
        self.assertEqual(self.cell("*<x>*", "ascii"), "*<x>*")
        self.assertEqual(self.cell("a\r\n\tb"), "a\\r\\n\\tb")
        self.assertEqual(self.cell("\x1b\u2028\ud800"), "\\x1b\\u2028\\ud800")

    def test_truncation_boundaries(self) -> None:
        self.assertEqual(self.cell("abcde", max_width=5), "abcde")
        self.assertEqual(self.cell("abcdef", max_width=5), "ab...")
        self.assertEqual(self.cell("abcd", max_width=3), "...")

    def test_truncation_keeps_escapes_whole(self) -> None:
        self.assertEqual(self.cell("a|bcdef", max_width=5), "a...")

    def test_header_is_truncated_and_escaped(self) -> None:
        output = format_table([], [Column("k", "a|bcdef", max_width=6)])
        self.assertEqual(output.splitlines()[1], "| a\\|... |")


class TestOrdering(unittest.TestCase):
    def rows(self, values, sort_by=()) -> list[str]:
        records = [{"v": value} for value in values]
        output = format_table(records, [Column("v")], style="markdown", sort_by=sort_by)
        return [line[2:-2].rstrip() for line in output.splitlines()[2:]]

    def test_input_order_is_kept(self) -> None:
        self.assertEqual(self.rows(["b", "a"]), ["b", "a"])

    def test_mixed_types_sort_deterministically(self) -> None:
        self.assertEqual(
            self.rows(["a", 10, None, 2.5, True], ["v"]), ["", "True", "2.5", "10", "a"]
        )

    def test_sort_is_stable(self) -> None:
        records = [{"g": 2, "n": "a"}, {"g": 1, "n": "c"}, {"g": 1, "n": "b"}]
        output = format_table(
            records, [Column("g"), Column("n")], style="markdown", sort_by=["g"]
        )
        self.assertEqual([line[-5] for line in output.splitlines()[2:]], ["c", "b", "a"])


class TestInvalidInput(unittest.TestCase):
    def test_bad_columns(self) -> None:
        for kwargs in (
            {"key": ""},
            {"key": 1},
            {"key": "a", "header": ""},
            {"key": "a", "align": "middle"},
            {"key": "a", "max_width": 2},
            {"key": "a", "max_width": True},
            {"key": "a", "max_width": 4.0},
        ):
            with self.subTest(kwargs=kwargs), self.assertRaises(TableError):
                Column(**kwargs)
        for columns in ([], None, ["a"], [Column("a"), Column("a")]):
            with self.subTest(columns=columns), self.assertRaises(TableError):
                format_table([], columns)

    def test_bad_records(self) -> None:
        for records in (
            None,
            "a",
            [None],
            [{}],
            [{"a": 1, "b": 2}],
            [{"a": 1, 2: 3}],
            [{"a": []}],
            [{"a": b"x"}],
            [{"a": float("nan")}],
            [{"a": float("inf")}],
            [{"a": 10**5000}],
        ):
            with self.subTest(records=type(records)), self.assertRaises(TableError):
                format_table(records, [Column("a")])

    def test_bad_options(self) -> None:
        for options in (
            {"style": "html"},
            {"style": None},
            {"sort_by": "a"},
            {"sort_by": ["b"]},
            {"sort_by": [""]},
            {"sort_by": ["a", "a"]},
        ):
            with self.subTest(options=options), self.assertRaises(TableError):
                format_table([], [Column("a")], **options)


if __name__ == "__main__":
    unittest.main()
