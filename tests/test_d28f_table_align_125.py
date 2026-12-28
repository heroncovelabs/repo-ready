import unittest

from repo_ready.d28f_table_align_125 import Column, TableError, format_table


def cells(value: object, max_width: "int | None" = None) -> str:
    """Return the rendered body cell of a one-column Markdown table, unpadded."""
    table = format_table([{"v": value}], [Column("v", max_width=max_width)], style="markdown")
    return table.splitlines()[2][2:-2].rstrip(" ")


class TestLayout(unittest.TestCase):
    columns = [
        Column("name", header="Name"),
        Column("state", align="center"),
        Column("n", align="right"),
    ]
    records = [{"n": 7, "state": "ok", "name": "alpha"}]

    def test_ascii(self) -> None:
        self.assertEqual(
            format_table(self.records, self.columns),
            "+-------+-------+-----+\n"
            "| Name  | state |   n |\n"
            "+-------+-------+-----+\n"
            "| alpha |  ok   |   7 |\n"
            "+-------+-------+-----+\n",
        )

    def test_markdown(self) -> None:
        self.assertEqual(
            format_table(self.records, self.columns, style="markdown"),
            "| Name  | state |   n |\n"
            "| :---- | :---: | --: |\n"
            "| alpha |  ok   |   7 |\n",
        )

    def test_empty_records_render_header_only(self) -> None:
        self.assertEqual(format_table([], [Column("a")]), "+-----+\n| a   |\n+-----+\n")
        self.assertEqual(format_table([], [Column("a")], style="markdown"), "| a   |\n| :-- |\n")

    def test_scalar_values(self) -> None:
        for value, text in ((None, ""), ("", ""), (True, "True"), (0, "0"), (-0.5, "-0.5")):
            with self.subTest(value=value):
                self.assertEqual(cells(value), text)


class TestEscapingAndTruncation(unittest.TestCase):
    def test_escapes(self) -> None:
        self.assertEqual(cells("a|b\\c"), "a\\|b\\\\c")
        self.assertEqual(cells("\n\r\t"), "\\n\\r\\t")
        self.assertEqual(cells("\x1b\u202e\U000e0001"), "\\x1b\\u202e\\U000e0001")

    def test_truncation_boundaries(self) -> None:
        self.assertEqual(cells("abcde", 5), "abcde")
        self.assertEqual(cells("abcdef", 5), "ab...")
        self.assertEqual(cells("abcd", 3), "...")

    def test_truncation_keeps_escapes_whole(self) -> None:
        self.assertEqual(cells("a|bcdef", 5), "a...")
        self.assertEqual(cells("a|bcdef", 6), "a\\|...")

    def test_header_is_escaped_and_truncated(self) -> None:
        table = format_table([], [Column("k", header="a|bcdef", max_width=6)], style="markdown")
        self.assertEqual(table.splitlines()[0], "| a\\|... |")

    def test_wide_and_combining_characters(self) -> None:
        table = format_table([{"v": "界界"}, {"v": "e\u0301"}], [Column("v")])
        self.assertIn("| 界界 |\n| e\u0301    |\n", table)
        self.assertEqual(cells("界界界", 5), "界...")


class TestOrdering(unittest.TestCase):
    def rows(self, records: list, **options: object) -> list:
        table = format_table(records, [Column("k"), Column("id")], style="markdown", **options)
        return [line.split("|")[2].strip() for line in table.splitlines()[2:]]

    def test_input_order_by_default(self) -> None:
        self.assertEqual(self.rows([{"k": 2, "id": "a"}, {"k": 1, "id": "b"}]), ["a", "b"])

    def test_mixed_types_and_stable_ties(self) -> None:
        values = ["x", 10, None, 2.5, True, 10]
        records = [{"k": value, "id": index} for index, value in enumerate(values)]
        self.assertEqual(self.rows(records, sort_by=["k"]), ["2", "4", "3", "1", "5", "0"])
        self.assertEqual(
            self.rows(records, sort_by=["k"], descending=True), ["0", "1", "5", "3", "4", "2"]
        )

    def test_secondary_key(self) -> None:
        records = [{"k": 1, "id": "b"}, {"k": 1, "id": "a"}]
        self.assertEqual(self.rows(records, sort_by=("k", "id")), ["a", "b"])


class TestInvalidInput(unittest.TestCase):
    def test_invalid_column(self) -> None:
        for options in (
            {"key": ""},
            {"key": 1},
            {"key": "a", "header": ""},
            {"key": "a", "header": 1},
            {"key": "a", "align": "middle"},
            {"key": "a", "max_width": 2},
            {"key": "a", "max_width": True},
            {"key": "a", "max_width": 3.0},
        ):
            with self.subTest(options=options):
                with self.assertRaises(TableError):
                    Column(**options)

    def test_invalid_columns(self) -> None:
        for columns in ([], None, "a", ["a"], {Column("a")}, [Column("a"), Column("a")]):
            with self.subTest(columns=columns):
                with self.assertRaises(TableError):
                    format_table([], columns)

    def test_invalid_records(self) -> None:
        for records in (
            None,
            "a",
            {"a": 1},
            [None],
            [["a"]],
            [{}],
            [{"a": 1, "b": 2}],
            [{"a": 1, 2: 3}],
            [{"a": [1]}],
            [{"a": b"x"}],
            [{"a": float("nan")}],
            [{"a": float("-inf")}],
            [{"a": 10**5000}],
        ):
            with self.subTest(records=type(records)):
                with self.assertRaises(TableError):
                    format_table(records, [Column("a")])

    def test_invalid_options(self) -> None:
        for options in (
            {"style": "html"},
            {"style": None},
            {"sort_by": "a"},
            {"sort_by": ["b"]},
            {"sort_by": [[]]},
            {"sort_by": ["a", "a"]},
            {"sort_by": ["a"], "descending": 1},
            {"descending": True},
        ):
            with self.subTest(options=options):
                with self.assertRaises(TableError):
                    format_table([], [Column("a")], **options)


if __name__ == "__main__":
    unittest.main()
