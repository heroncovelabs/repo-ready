import unittest

from repo_ready.d30b_table_align_205 import Column, TableAlignError, format_table

COLUMNS = [Column("name", "Name"), Column("count", "Count", align="right")]


def one(value: object, max_width: int | None = None) -> str:
    """Return the rendered cell for a single value."""
    table = format_table([{"v": value}], [Column("v", "V", max_width=max_width)])
    return table.splitlines()[2][2:-2].rstrip()


class TestLayout(unittest.TestCase):
    def test_markdown(self) -> None:
        records = [{"name": "alpha", "count": 3}, {"name": "b", "count": 12}]
        self.assertEqual(
            format_table(records, COLUMNS),
            "| Name  | Count |\n"
            "| :---- | ----: |\n"
            "| alpha |     3 |\n"
            "| b     |    12 |\n",
        )

    def test_ascii_and_center(self) -> None:
        columns = [Column("v", "Value", align="center")]
        self.assertEqual(
            format_table([{"v": "ab"}], columns, style="ascii"),
            "+-------+\n| Value |\n+-------+\n|  ab   |\n+-------+\n",
        )
        self.assertIn("| :---: |", format_table([], columns))

    def test_empty_records(self) -> None:
        self.assertEqual(
            format_table([], COLUMNS), "| Name | Count |\n| :--- | ----: |\n"
        )
        self.assertEqual(
            format_table((), COLUMNS, style="ascii"),
            "+------+-------+\n| Name | Count |\n+------+-------+\n",
        )

    def test_value_types(self) -> None:
        for value, shown in ((None, ""), ("", ""), (True, "True"), (-0.5, "-0.5")):
            with self.subTest(value=value):
                self.assertEqual(one(value), shown)


class TestEscapingAndTruncation(unittest.TestCase):
    def test_escapes(self) -> None:
        cases = {
            "a|b": "a\\|b",
            "a\\b": "a\\\\b",
            "a\r\n\tb": "a\\r\\n\\tb",
            "\x1b\u2028\ud800\U000e0001": "\\x1b\\u2028\\ud800\\U000e0001",
            "é ✓": "é ✓",
        }
        for value, shown in cases.items():
            with self.subTest(value=value):
                self.assertEqual(one(value), shown)

    def test_truncation_boundaries(self) -> None:
        self.assertEqual(one("abcde", 5), "abcde")
        self.assertEqual(one("abcdef", 5), "ab...")
        self.assertEqual(one("abcd", 3), "...")

    def test_truncation_keeps_escapes_whole(self) -> None:
        self.assertEqual(one("a|bcdef", 5), "a...")
        self.assertEqual(one("a|bcdef", 6), "a\\|...")

    def test_header_is_escaped_and_truncated(self) -> None:
        table = format_table([], [Column("v", "a|bcdefgh", max_width=6)])
        self.assertTrue(table.startswith("| a\\|... |\n"))


class TestOrdering(unittest.TestCase):
    def order(self, values: list[object], **options: object) -> list[str]:
        table = format_table(
            [{"v": v} for v in values], [Column("v", "V")], **options
        )
        return [line[2:-2].rstrip() for line in table.splitlines()[2:]]

    def test_input_order_by_default(self) -> None:
        self.assertEqual(self.order(["b", "a"]), ["b", "a"])

    def test_sort_mixed_values(self) -> None:
        self.assertEqual(
            self.order(["a", 10, None, 2.5, True, "B"], sort_by=["v"]),
            ["", "True", "2.5", "10", "B", "a"],
        )

    def test_ties_keep_input_order_and_input_is_unchanged(self) -> None:
        records = [{"name": n, "count": c} for n, c in (("z", 1), ("y", 1), ("x", 0))]
        before = list(records)
        table = format_table(records, COLUMNS, sort_by=("count",))
        names = [line.split()[1] for line in table.splitlines()[2:]]
        self.assertEqual(names, ["x", "z", "y"])
        self.assertEqual(records, before)


class TestInvalidInput(unittest.TestCase):
    def test_columns(self) -> None:
        for kwargs in (
            {"key": ""},
            {"key": 1},
            {"header": "  "},
            {"align": "Left"},
            {"align": None},
            {"max_width": 2},
            {"max_width": True},
            {"max_width": 4.0},
        ):
            with self.subTest(kwargs=kwargs):
                with self.assertRaises(TableAlignError):
                    Column(**{"key": "k", "header": "K", **kwargs})
        for columns in ([], None, ["name"], [COLUMNS[0], COLUMNS[0]]):
            with self.subTest(columns=columns):
                with self.assertRaises(TableAlignError):
                    format_table([], columns)

    def test_records(self) -> None:
        good = {"name": "a", "count": 1}
        for records in (
            None,
            "abc",
            good,
            [None],
            [{"name": "a"}],
            [{**good, "extra": 1}],
            [{**good, 5: 1}],
            [{**good, "count": [1]}],
            [{**good, "name": b"a"}],
            [{**good, "count": float("nan")}],
            [{**good, "count": float("inf")}],
            [{**good, "count": 10**5000}],
        ):
            with self.subTest(records=type(records)):
                with self.assertRaises(TableAlignError):
                    format_table(records, COLUMNS)

    def test_options(self) -> None:
        for options in (
            {"style": "html"},
            {"style": None},
            {"sort_by": "name"},
            {"sort_by": ["nope"]},
            {"sort_by": [""]},
            {"sort_by": ["name", "name"]},
        ):
            with self.subTest(options=options):
                with self.assertRaises(TableAlignError):
                    format_table([], COLUMNS, **options)


if __name__ == "__main__":
    unittest.main()
