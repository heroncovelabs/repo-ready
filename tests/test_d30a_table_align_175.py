import unittest
from dataclasses import FrozenInstanceError

from repo_ready.d30a_table_align_175 import Column, format_table

RECORDS = [
    {"name": "bob", "age": 3, "city": "Oslo"},
    {"name": "alexandra", "age": 41, "city": "Rome"},
]


class TestColumn(unittest.TestCase):
    def test_defaults(self) -> None:
        col = Column("name")
        self.assertEqual(col.title, "name")
        self.assertEqual(col.align, "left")
        self.assertIsNone(col.max_width)

    def test_header_overrides_title(self) -> None:
        self.assertEqual(Column("n", header="Name").title, "Name")

    def test_frozen(self) -> None:
        col = Column("name")
        with self.assertRaises(FrozenInstanceError):
            col.key = "other"  # type: ignore[misc]

    def test_invalid_key(self) -> None:
        for key in ("", None, 3):
            with self.subTest(key=key), self.assertRaises(ValueError):
                Column(key)  # type: ignore[arg-type]

    def test_invalid_header(self) -> None:
        with self.assertRaises(TypeError):
            Column("a", header=5)  # type: ignore[arg-type]

    def test_invalid_align(self) -> None:
        for align in ("LEFT", "middle", "", None):
            with self.subTest(align=align), self.assertRaises(ValueError):
                Column("a", align=align)  # type: ignore[arg-type]

    def test_invalid_max_width(self) -> None:
        for width in (0, -1):
            with self.subTest(width=width), self.assertRaises(ValueError):
                Column("a", max_width=width)
        for width in (True, 2.0, "3"):
            with self.subTest(width=width), self.assertRaises(TypeError):
                Column("a", max_width=width)  # type: ignore[arg-type]

    def test_max_width_lower_bound_accepted(self) -> None:
        self.assertEqual(Column("a", max_width=1).max_width, 1)


class TestAsciiTable(unittest.TestCase):
    def test_happy_path_with_alignment(self) -> None:
        cols = [
            Column("name", header="Name"),
            Column("age", align="right"),
            Column("city", align="center"),
        ]
        expected = "\n".join(
            [
                "+-----------+-----+------+",
                "| Name      | age | city |",
                "+-----------+-----+------+",
                "| bob       |   3 | Oslo |",
                "| alexandra |  41 | Rome |",
                "+-----------+-----+------+",
            ]
        )
        self.assertEqual(format_table(RECORDS, cols), expected)

    def test_center_puts_extra_space_on_right(self) -> None:
        out = format_table([{"x": "ab"}], [Column("x", header="xxxxx", align="center")])
        self.assertEqual(out.splitlines()[3], "|  ab   |")

    def test_empty_records_renders_header_only(self) -> None:
        out = format_table([], [Column("a")])
        self.assertEqual(out, "+---+\n| a |\n+---+\n+---+")

    def test_column_order_follows_spec_not_record(self) -> None:
        out = format_table([{"b": 1, "a": 2}], [Column("a"), Column("b")])
        self.assertEqual(out.splitlines()[3], "| 2 | 1 |")

    def test_extra_record_keys_ignored(self) -> None:
        out = format_table([{"a": 1, "zzz": "hidden"}], [Column("a")])
        self.assertNotIn("hidden", out)

    def test_value_conversion(self) -> None:
        records = [{"v": None}, {"v": True}, {"v": False}, {"v": 1.5}, {"v": -7}]
        lines = format_table(records, [Column("v")]).splitlines()
        cells = [ln.strip("| ").rstrip() for ln in lines[3:-1]]
        self.assertEqual(cells, ["", "true", "false", "1.5", "-7"])

    def test_no_trailing_newline(self) -> None:
        self.assertFalse(format_table(RECORDS, [Column("name")]).endswith("\n"))

    def test_deterministic_output(self) -> None:
        cols = [Column("city"), Column("name")]
        self.assertEqual(format_table(RECORDS, cols), format_table(list(RECORDS), cols))

    def test_tuple_inputs_accepted(self) -> None:
        out = format_table(tuple(RECORDS), (Column("name"),))
        self.assertEqual(out, format_table(RECORDS, [Column("name")]))


class TestTruncation(unittest.TestCase):
    def test_truncates_with_ellipsis(self) -> None:
        out = format_table([{"a": "abcdefgh"}], [Column("a", max_width=6)])
        self.assertEqual(out.splitlines()[3], "| abc... |")

    def test_exact_width_not_truncated(self) -> None:
        out = format_table([{"a": "abcdef"}], [Column("a", max_width=6)])
        self.assertEqual(out.splitlines()[3], "| abcdef |")

    def test_tiny_width_hard_cuts(self) -> None:
        for width, cell in ((1, "a"), (3, "abc")):
            with self.subTest(width=width):
                out = format_table([{"a": "abcdef"}], [Column("a", max_width=width)])
                self.assertEqual(out.splitlines()[3].strip("| ").rstrip(), cell)

    def test_ellipsis_starts_at_four(self) -> None:
        out = format_table([{"a": "abcdef"}], [Column("a", max_width=4)])
        self.assertEqual(out.splitlines()[3], "| a... |")

    def test_header_is_truncated(self) -> None:
        out = format_table([], [Column("a", header="long header", max_width=5)])
        self.assertEqual(out.splitlines()[1], "| lo... |")

    def test_truncation_never_splits_escape(self) -> None:
        out = format_table([{"a": "ab\ncdef"}], [Column("a", max_width=6)])
        self.assertEqual(out.splitlines()[3], "| ab... |")


class TestEscaping(unittest.TestCase):
    def test_control_characters_escaped(self) -> None:
        out = format_table([{"a": "x\ny\tz\r\x00\x7f"}], [Column("a")])
        self.assertEqual(len(out.splitlines()), 5)
        self.assertIn("x\\ny\\tz\\r\\x00\\x7f", out)

    def test_ascii_keeps_pipes(self) -> None:
        out = format_table([{"a": "a|b"}], [Column("a")])
        self.assertIn("| a|b |", out)

    def test_markdown_escapes_pipe_and_backslash(self) -> None:
        out = format_table([{"a": "a|b\\c"}], [Column("a")], style="markdown")
        self.assertEqual(out.splitlines()[2], "| a\\|b\\\\c |")

    def test_markdown_header_escaped(self) -> None:
        out = format_table([], [Column("a", header="x|y")], style="markdown")
        self.assertEqual(out.splitlines()[0], "| x\\|y |")


class TestMarkdownTable(unittest.TestCase):
    def test_happy_path(self) -> None:
        cols = [Column("name"), Column("age", align="right"), Column("city", align="center")]
        expected = "\n".join(
            [
                "| name      | age | city |",
                "| :-------- | --: | :--: |",
                "| bob       |   3 | Oslo |",
                "| alexandra |  41 | Rome |",
            ]
        )
        self.assertEqual(format_table(RECORDS, cols, style="markdown"), expected)

    def test_minimum_width_three(self) -> None:
        cols = [Column("a"), Column("b", align="right"), Column("c", align="center")]
        out = format_table([], cols, style="markdown")
        self.assertEqual(out, "| a   |   b |  c  |\n| :-- | --: | :-: |")


class TestSorting(unittest.TestCase):
    def test_sort_by_numeric(self) -> None:
        records = [{"n": 10}, {"n": 2}, {"n": 2.5}]
        lines = format_table(records, [Column("n")], sort_by="n").splitlines()
        self.assertEqual([ln.strip("| ").rstrip() for ln in lines[3:-1]], ["2", "2.5", "10"])

    def test_sort_is_stable(self) -> None:
        records = [{"k": 1, "id": "first"}, {"k": 0, "id": "x"}, {"k": 1, "id": "second"}]
        out = format_table(records, [Column("k"), Column("id")], sort_by="k")
        self.assertLess(out.index("first"), out.index("second"))

    def test_sort_mixed_types_deterministic(self) -> None:
        records = [{"v": "b"}, {"v": True}, {"v": 3}, {"v": None}, {"v": "a"}]
        lines = format_table(records, [Column("v")], sort_by="v").splitlines()
        cells = [ln.strip("| ").rstrip() for ln in lines[3:-1]]
        self.assertEqual(cells, ["", "3", "true", "a", "b"])

    def test_input_order_preserved_without_sort(self) -> None:
        out = format_table(RECORDS, [Column("name")])
        self.assertLess(out.index("bob"), out.index("alexandra"))

    def test_sort_by_unknown_column(self) -> None:
        with self.assertRaises(ValueError):
            format_table(RECORDS, [Column("name")], sort_by="age")


class TestInvalidInput(unittest.TestCase):
    def test_no_columns(self) -> None:
        with self.assertRaises(ValueError):
            format_table(RECORDS, [])

    def test_duplicate_columns(self) -> None:
        with self.assertRaises(ValueError):
            format_table(RECORDS, [Column("name"), Column("name", header="again")])

    def test_columns_wrong_type(self) -> None:
        for columns in ("name", None, ["name"], [{"key": "name"}]):
            with self.subTest(columns=columns), self.assertRaises(TypeError):
                format_table(RECORDS, columns)  # type: ignore[arg-type]

    def test_records_wrong_type(self) -> None:
        for records in ("abc", None, {"name": "bob"}, 5):
            with self.subTest(records=records), self.assertRaises(TypeError):
                format_table(records, [Column("name")])  # type: ignore[arg-type]

    def test_record_not_mapping(self) -> None:
        for bad in (["bob"], "bob", None, ("name", "bob")):
            with self.subTest(bad=bad), self.assertRaises(TypeError):
                format_table([RECORDS[0], bad], [Column("name")])  # type: ignore[list-item]

    def test_record_missing_key(self) -> None:
        with self.assertRaisesRegex(ValueError, "record 1 is missing key 'age'"):
            format_table([RECORDS[0], {"name": "x"}], [Column("name"), Column("age")])

    def test_unsupported_value_type(self) -> None:
        for value in ([1], {"a": 1}, b"bytes", object()):
            with self.subTest(value=value), self.assertRaises(TypeError):
                format_table([{"a": value}], [Column("a")])

    def test_non_finite_float(self) -> None:
        for value in (float("nan"), float("inf"), float("-inf")):
            with self.subTest(value=value), self.assertRaises(ValueError):
                format_table([{"a": value}], [Column("a")])

    def test_invalid_style(self) -> None:
        for style in ("html", "ASCII", "", None):
            with self.subTest(style=style), self.assertRaises(ValueError):
                format_table(RECORDS, [Column("name")], style=style)  # type: ignore[arg-type]


if __name__ == "__main__":
    unittest.main()
