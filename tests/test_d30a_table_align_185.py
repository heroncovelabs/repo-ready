import unittest

from repo_ready.d30a_table_align_185 import (
    MIN_MAX_WIDTH,
    TRUNCATION_MARKER,
    Column,
    format_cell,
    format_table,
)

RECORDS = [
    {"name": "ada", "age": 36},
    {"name": "grace", "age": 85},
]


class TestColumn(unittest.TestCase):
    def test_defaults(self) -> None:
        column = Column("name")
        self.assertEqual(column.title, "name")
        self.assertEqual(column.align, "left")
        self.assertIsNone(column.max_width)

    def test_custom_header(self) -> None:
        self.assertEqual(Column("name", header="Name").title, "Name")

    def test_accepts_min_max_width(self) -> None:
        self.assertEqual(Column("a", max_width=MIN_MAX_WIDTH).max_width, MIN_MAX_WIDTH)

    def test_rejects_invalid_fields(self) -> None:
        cases = [
            {"key": ""},
            {"key": "   "},
            {"key": None},
            {"key": 3},
            {"key": "a", "header": 5},
            {"key": "a\x00"},
            {"key": "a", "header": "x\x1b"},
            {"key": "a", "align": "middle"},
            {"key": "a", "align": "LEFT"},
            {"key": "a", "max_width": MIN_MAX_WIDTH - 1},
            {"key": "a", "max_width": 0},
            {"key": "a", "max_width": -5},
            {"key": "a", "max_width": 5.0},
            {"key": "a", "max_width": True},
            {"key": "a", "max_width": "10"},
        ]
        for kwargs in cases:
            with self.subTest(kwargs=kwargs):
                with self.assertRaises(ValueError):
                    Column(**kwargs)


class TestFormatCell(unittest.TestCase):
    def test_value_types(self) -> None:
        expected = [
            (None, ""),
            (True, "true"),
            (False, "false"),
            (0, "0"),
            (-12, "-12"),
            (1.5, "1.5"),
            (0.1, "0.1"),
            ("text", "text"),
            ("", ""),
        ]
        for value, text in expected:
            with self.subTest(value=value):
                self.assertEqual(format_cell(value), text)

    def test_escapes_whitespace_and_backslash(self) -> None:
        self.assertEqual(format_cell("a\tb\nc\rd\\e"), "a\\tb\\nc\\rd\\\\e")

    def test_pipe_escaped_only_in_markdown(self) -> None:
        self.assertEqual(format_cell("a|b"), "a|b")
        self.assertEqual(format_cell("a|b", style="markdown"), "a\\|b")

    def test_unicode_passes_through(self) -> None:
        self.assertEqual(format_cell("café ✓"), "café ✓")

    def test_truncation(self) -> None:
        self.assertEqual(format_cell("abcdefgh", max_width=6), "abc" + TRUNCATION_MARKER)
        self.assertEqual(format_cell("abcdef", max_width=6), "abcdef")
        self.assertEqual(format_cell("abcdefg", max_width=MIN_MAX_WIDTH), "a" + TRUNCATION_MARKER)

    def test_truncation_never_splits_escapes(self) -> None:
        self.assertEqual(format_cell("a|bcdefg", style="markdown", max_width=5), "a" + TRUNCATION_MARKER)
        self.assertEqual(format_cell("a\nbcdefg", max_width=6), "a\\n" + TRUNCATION_MARKER)

    def test_rejects_invalid_values(self) -> None:
        for value in (float("nan"), float("inf"), -float("inf"), b"x", [1], {"a": 1}, object()):
            with self.subTest(value=value):
                with self.assertRaises(ValueError):
                    format_cell(value)

    def test_rejects_control_characters(self) -> None:
        for text in ("a\x00b", "\x1b[31m", "x\x0bz", "\x7f", "\x85", "\ud800"):
            with self.subTest(text=text):
                with self.assertRaises(ValueError):
                    format_cell(text)

    def test_rejects_invalid_options(self) -> None:
        with self.assertRaises(ValueError):
            format_cell("a", style="html")
        with self.assertRaises(ValueError):
            format_cell("a", max_width=MIN_MAX_WIDTH - 1)


class TestFormatTableAscii(unittest.TestCase):
    def test_happy_path(self) -> None:
        table = format_table(RECORDS, ["name", Column("age", align="right")])
        self.assertEqual(
            table,
            "+-------+-----+\n"
            "| name  | age |\n"
            "+-------+-----+\n"
            "| ada   |  36 |\n"
            "| grace |  85 |\n"
            "+-------+-----+\n",
        )

    def test_inferred_columns_are_sorted(self) -> None:
        records = [{"b": 1, "a": 2}, {"c": 3}]
        self.assertEqual(
            format_table(records),
            "+---+---+---+\n"
            "| a | b | c |\n"
            "+---+---+---+\n"
            "| 2 | 1 |   |\n"
            "|   |   | 3 |\n"
            "+---+---+---+\n",
        )

    def test_key_order_does_not_matter(self) -> None:
        first = [{"x": 1, "y": 2}]
        second = [{"y": 2, "x": 1}]
        self.assertEqual(format_table(first), format_table(second))

    def test_center_alignment_puts_extra_space_right(self) -> None:
        table = format_table([{"k": "ab"}, {"k": "abcde"}], [Column("k", align="center")])
        self.assertIn("|  ab   |", table.splitlines())

    def test_header_wider_than_cells(self) -> None:
        table = format_table([{"k": 1}], [Column("k", header="Count", align="right")])
        self.assertIn("|     1 |", table.splitlines())

    def test_truncation_applies_to_cells_and_headers(self) -> None:
        column = Column("k", header="Long header", max_width=6)
        table = format_table([{"k": "abcdefghij"}], [column])
        self.assertEqual(
            table,
            "+--------+\n"
            "| Lon... |\n"
            "+--------+\n"
            "| abc... |\n"
            "+--------+\n",
        )

    def test_empty_records_with_columns_renders_header(self) -> None:
        self.assertEqual(format_table([], ["a"]), "+---+\n| a |\n+---+\n")

    def test_no_columns_renders_empty_string(self) -> None:
        self.assertEqual(format_table([]), "")
        self.assertEqual(format_table([{}, {}]), "")
        self.assertEqual(format_table([], []), "")

    def test_empty_strings_get_minimum_width(self) -> None:
        self.assertEqual(format_table([{"a": ""}], [Column("a", header="")]), "+---+\n|   |\n+---+\n|   |\n+---+\n")

    def test_accepts_tuple_records(self) -> None:
        self.assertEqual(format_table(tuple(RECORDS)), format_table(RECORDS))

    def test_deterministic(self) -> None:
        self.assertEqual(format_table(RECORDS), format_table(RECORDS))


class TestFormatTableMarkdown(unittest.TestCase):
    def test_happy_path(self) -> None:
        columns = [Column("name"), Column("age", align="right"), Column("ok", align="center")]
        records = [{"name": "ada", "age": 36, "ok": True}, {"name": "a|b", "age": 7, "ok": None}]
        self.assertEqual(
            format_table(records, columns, style="markdown"),
            "| name | age |  ok  |\n"
            "| :--- | --: | :--: |\n"
            "| ada  |  36 | true |\n"
            "| a\\|b |   7 |      |\n",
        )

    def test_minimum_width_fits_alignment_rule(self) -> None:
        table = format_table([{"a": 1}], [Column("a", align="center")], style="markdown")
        self.assertEqual(table, "|  a  |\n| :-: |\n|  1  |\n")

    def test_empty_records(self) -> None:
        self.assertEqual(format_table([], ["a"], style="markdown"), "| a   |\n| :-- |\n")


class TestSorting(unittest.TestCase):
    def test_sort_ascending_and_descending(self) -> None:
        records = [{"n": "b", "v": 2}, {"n": "a", "v": 1}, {"n": "c", "v": 3}]
        ascending = format_table(records, ["n", "v"], sort_by="v").splitlines()[3:6]
        self.assertEqual([line[2] for line in ascending], ["a", "b", "c"])
        descending = format_table(records, ["n", "v"], sort_by="v", descending=True).splitlines()[3:6]
        self.assertEqual([line[2] for line in descending], ["c", "b", "a"])

    def test_sort_is_stable_and_none_last(self) -> None:
        records = [{"n": "x", "v": None}, {"n": "y", "v": 1}, {"n": "z"}, {"n": "w", "v": 1}]
        for descending in (False, True):
            with self.subTest(descending=descending):
                lines = format_table(records, ["n", "v"], sort_by="v", descending=descending).splitlines()
                self.assertEqual([line[2] for line in lines[3:7]], ["y", "w", "x", "z"])

    def test_input_order_kept_without_sort(self) -> None:
        lines = format_table([{"n": "b"}, {"n": "a"}]).splitlines()
        self.assertEqual([line[2] for line in lines[3:5]], ["b", "a"])

    def test_rejects_mixed_types(self) -> None:
        with self.assertRaises(ValueError):
            format_table([{"v": 1}, {"v": "a"}], sort_by="v")

    def test_rejects_unknown_sort_key(self) -> None:
        with self.assertRaises(ValueError):
            format_table(RECORDS, sort_by="missing")

    def test_rejects_non_bool_descending(self) -> None:
        with self.assertRaises(ValueError):
            format_table(RECORDS, sort_by="age", descending=1)


class TestFormatTableValidation(unittest.TestCase):
    def test_rejects_invalid_records_container(self) -> None:
        for records in (None, "abc", b"abc", {"a": 1}, 5, iter(RECORDS)):
            with self.subTest(records=records):
                with self.assertRaises(ValueError):
                    format_table(records)

    def test_rejects_malformed_records(self) -> None:
        for record in (None, ["a", 1], "a", 3, {1: "a"}, {"": 1}, {" ": 1}):
            with self.subTest(record=record):
                with self.assertRaises(ValueError):
                    format_table([{"a": 1}, record])

    def test_rejects_bad_cell_values(self) -> None:
        for value in (float("nan"), [1], "bad\x07"):
            with self.subTest(value=value):
                with self.assertRaises(ValueError):
                    format_table([{"a": value}])

    def test_rejects_control_characters_in_headers(self) -> None:
        with self.assertRaises(ValueError):
            format_table([], [Column("a", header="x\x00")])

    def test_rejects_unknown_keys_with_explicit_columns(self) -> None:
        with self.assertRaises(ValueError):
            format_table([{"a": 1, "b": 2}], ["a"])

    def test_rejects_invalid_columns(self) -> None:
        for columns in ("a", 5, [5], [None], ["a", "a"], [Column("a"), "a"], [""]):
            with self.subTest(columns=columns):
                with self.assertRaises(ValueError):
                    format_table([], columns)

    def test_rejects_invalid_style(self) -> None:
        for style in ("html", "", "ASCII", None):
            with self.subTest(style=style):
                with self.assertRaises(ValueError):
                    format_table(RECORDS, style=style)


if __name__ == "__main__":
    unittest.main()
