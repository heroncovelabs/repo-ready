import unittest

from repo_ready.d28f_table_align_025 import (
    ELLIPSIS,
    Column,
    TableFormatError,
    format_cell,
    format_table,
    truncate,
)


class TestColumn(unittest.TestCase):
    def test_defaults(self) -> None:
        column = Column("name")
        self.assertEqual(column.title, "name")
        self.assertEqual(column.align, "left")
        self.assertIsNone(column.max_width)

    def test_header_overrides_title(self) -> None:
        self.assertEqual(Column("n", header="Name").title, "Name")
        self.assertEqual(Column("n", header="").title, "")

    def test_invalid_columns_rejected(self) -> None:
        bad = [
            {"key": ""},
            {"key": 3},
            {"key": "a", "header": 1},
            {"key": "a", "align": "middle"},
            {"key": "a", "max_width": 0},
            {"key": "a", "max_width": -1},
            {"key": "a", "max_width": True},
            {"key": "a", "max_width": 2.0},
        ]
        for kwargs in bad:
            with self.subTest(kwargs=kwargs), self.assertRaises(TableFormatError):
                Column(**kwargs)

    def test_error_is_value_error(self) -> None:
        self.assertTrue(issubclass(TableFormatError, ValueError))


class TestTruncate(unittest.TestCase):
    def test_boundaries(self) -> None:
        self.assertEqual(truncate("abcdef", None), "abcdef")
        self.assertEqual(truncate("abcdef", 6), "abcdef")
        self.assertEqual(truncate("abcdef", 5), "ab" + ELLIPSIS)
        self.assertEqual(truncate("abcdef", 4), "a" + ELLIPSIS)
        self.assertEqual(truncate("abcdef", 3), "abc")
        self.assertEqual(truncate("abcdef", 1), "a")
        self.assertEqual(truncate("", 1), "")


class TestFormatCell(unittest.TestCase):
    def test_supported_values(self) -> None:
        self.assertEqual(format_cell(None), "")
        self.assertEqual(format_cell(True), "true")
        self.assertEqual(format_cell(False), "false")
        self.assertEqual(format_cell(0), "0")
        self.assertEqual(format_cell(-12), "-12")
        self.assertEqual(format_cell(1.5), "1.5")
        self.assertEqual(format_cell("plain"), "plain")

    def test_whitespace_escaped(self) -> None:
        self.assertEqual(format_cell("a\nb\tc\rd"), "a\\nb\\tc\\rd")

    def test_invalid_values_rejected(self) -> None:
        for value in (float("nan"), float("inf"), b"x", [1], {"a": 1}, "bad\x00", "bad\x7f"):
            with self.subTest(value=value), self.assertRaises(TableFormatError):
                format_cell(value)  # type: ignore[arg-type]


class TestAsciiTable(unittest.TestCase):
    def test_alignment(self) -> None:
        records = [{"name": "alpha", "n": 1, "tag": "x"}, {"name": "b", "n": 100, "tag": "yy"}]
        columns = [Column("name"), Column("n", align="right"), Column("tag", align="center")]
        expected = "\n".join(
            [
                "+-------+-----+-----+",
                "| name  |   n | tag |",
                "+-------+-----+-----+",
                "| alpha |   1 |  x  |",
                "| b     | 100 | yy  |",
                "+-------+-----+-----+",
            ]
        )
        self.assertEqual(format_table(records, columns), expected)

    def test_inferred_columns_are_sorted(self) -> None:
        records = [{"b": 2, "a": 1}, {"c": 3}]
        expected = "\n".join(
            [
                "+---+---+---+",
                "| a | b | c |",
                "+---+---+---+",
                "| 1 | 2 |   |",
                "|   |   | 3 |",
                "+---+---+---+",
            ]
        )
        self.assertEqual(format_table(records), expected)

    def test_string_columns_and_ignored_keys(self) -> None:
        records = [{"a": "x", "secret": "hunter2"}]
        out = format_table(records, ["a"])
        self.assertNotIn("hunter2", out)
        self.assertIn("| x |", out)

    def test_truncation_applies_to_header_and_cells(self) -> None:
        records = [{"desc": "a very long description"}]
        out = format_table(records, [Column("desc", header="Description", max_width=8)])
        self.assertEqual(
            out.splitlines(),
            [
                "+----------+",
                "| Descr... |",
                "+----------+",
                "| a ver... |",
                "+----------+",
            ],
        )

    def test_pipe_not_escaped_in_ascii(self) -> None:
        out = format_table([{"a": "x|y"}])
        self.assertIn("| x|y |", out)

    def test_newlines_escaped_keep_single_line_rows(self) -> None:
        out = format_table([{"a": "one\ntwo"}])
        self.assertEqual(len(out.splitlines()), 5)
        self.assertIn("one\\ntwo", out)

    def test_header_only_when_no_records(self) -> None:
        self.assertEqual(
            format_table([], ["a"]),
            "+---+\n| a |\n+---+\n+---+",
        )

    def test_empty_inputs_render_empty(self) -> None:
        self.assertEqual(format_table([]), "")
        self.assertEqual(format_table([{}, {}]), "")

    def test_deterministic(self) -> None:
        records = [{"k": i, "v": f"value-{i}"} for i in range(5)]
        self.assertEqual(format_table(records), format_table(list(records)))


class TestMarkdownTable(unittest.TestCase):
    def test_alignment_rule(self) -> None:
        records = [{"name": "alpha", "n": 1, "tag": "x"}]
        columns = [Column("name"), Column("n", align="right"), Column("tag", align="center")]
        expected = "\n".join(
            [
                "| name  |   n | tag |",
                "| :---- | --: | :-: |",
                "| alpha |   1 |  x  |",
            ]
        )
        self.assertEqual(format_table(records, columns, style="markdown"), expected)

    def test_minimum_width(self) -> None:
        out = format_table([{"a": 1}], style="markdown")
        self.assertEqual(out, "| a   |\n| :-- |\n| 1   |")

    def test_pipe_escaped_after_truncation(self) -> None:
        records = [{"a": "x|y|z|w"}]
        out = format_table(records, [Column("a", max_width=6)], style="markdown")
        self.assertIn("| x\\|y... |", out)

    def test_header_only_when_no_records(self) -> None:
        self.assertEqual(format_table([], ["a"], style="markdown"), "| a   |\n| :-- |")


class TestSorting(unittest.TestCase):
    def test_sort_numbers_by_value_with_missing_first(self) -> None:
        records = [{"n": 10}, {"n": 9}, {}, {"n": None}, {"n": 2.5}]
        out = format_table(records, [Column("n")], sort_by="n")
        cells = [line.strip("| ") for line in out.splitlines()[3:-1]]
        self.assertEqual(cells, ["", "", "2.5", "9", "10"])

    def test_sort_mixed_types_numbers_before_text(self) -> None:
        records = [{"v": "b"}, {"v": 3}, {"v": True}, {"v": "a"}]
        out = format_table(records, ["v"], sort_by="v")
        cells = [line.strip("| ") for line in out.splitlines()[3:-1]]
        self.assertEqual(cells, ["3", "a", "b", "true"])

    def test_sort_is_stable(self) -> None:
        records = [{"k": 1, "id": "first"}, {"k": 0, "id": "zero"}, {"k": 1, "id": "second"}]
        out = format_table(records, ["k", "id"], sort_by="k")
        ids = [line.split("|")[2].strip() for line in out.splitlines()[3:-1]]
        self.assertEqual(ids, ["zero", "first", "second"])

    def test_input_not_mutated(self) -> None:
        records = [{"k": 2}, {"k": 1}]
        format_table(records, sort_by="k")
        self.assertEqual(records, [{"k": 2}, {"k": 1}])


class TestInvalidInput(unittest.TestCase):
    def test_bad_records(self) -> None:
        cases = ["abc", b"abc", {"a": 1}, 5, [1], [{"a": 1}, "row"], [{1: "x"}]]
        for records in cases:
            with self.subTest(records=records), self.assertRaises(TableFormatError):
                format_table(records)  # type: ignore[arg-type]

    def test_bad_cell_value(self) -> None:
        with self.assertRaises(TableFormatError):
            format_table([{"a": object()}])  # type: ignore[dict-item]

    def test_bad_columns(self) -> None:
        cases = ["a", [], [1], ["a", "a"], [Column("a"), "a"]]
        for columns in cases:
            with self.subTest(columns=columns), self.assertRaises(TableFormatError):
                format_table([{"a": 1}], columns)  # type: ignore[arg-type]

    def test_bad_style(self) -> None:
        with self.assertRaises(TableFormatError):
            format_table([{"a": 1}], style="html")

    def test_bad_sort_by(self) -> None:
        with self.assertRaises(TableFormatError):
            format_table([{"a": 1, "b": 2}], ["a"], sort_by="b")

    def test_control_character_in_header(self) -> None:
        with self.assertRaises(TableFormatError):
            format_table([{"a": 1}], [Column("a", header="x\x1b")])


if __name__ == "__main__":
    unittest.main()
