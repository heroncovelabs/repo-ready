import unittest

from repo_ready.d28f_table_align_185 import (
    ELLIPSIS,
    Column,
    format_cell,
    format_table,
    truncate,
)

RECORDS = [
    {"name": "alpha", "count": 3, "ok": True},
    {"name": "be", "count": 120, "ok": False},
]


class TestColumn(unittest.TestCase):
    def test_title_defaults_to_key(self) -> None:
        self.assertEqual(Column("name").title, "name")
        self.assertEqual(Column("name", header="Name").title, "Name")

    def test_rejects_invalid_fields(self) -> None:
        with self.assertRaises(ValueError):
            Column("")
        with self.assertRaises(TypeError):
            Column(3)  # type: ignore[arg-type]
        with self.assertRaises(TypeError):
            Column("a", header=5)  # type: ignore[arg-type]
        with self.assertRaises(ValueError):
            Column("a", align="justify")  # type: ignore[arg-type]
        with self.assertRaises(ValueError):
            Column("a", max_width=0)
        with self.assertRaises(TypeError):
            Column("a", max_width=True)
        with self.assertRaises(TypeError):
            Column("a", max_width=2.5)  # type: ignore[arg-type]


class TestTruncate(unittest.TestCase):
    def test_short_text_unchanged(self) -> None:
        self.assertEqual(truncate("abc", None), "abc")
        self.assertEqual(truncate("abc", 3), "abc")

    def test_long_text_gets_ellipsis(self) -> None:
        self.assertEqual(truncate("abcdefgh", 6), "abc" + ELLIPSIS)
        self.assertEqual(truncate("abcdefgh", 4), "a" + ELLIPSIS)

    def test_tiny_width_hard_cuts(self) -> None:
        self.assertEqual(truncate("abcdefgh", 3), "abc")
        self.assertEqual(truncate("abcdefgh", 1), "a")


class TestFormatCell(unittest.TestCase):
    def test_supported_values(self) -> None:
        self.assertEqual(format_cell(None), "")
        self.assertEqual(format_cell(True), "true")
        self.assertEqual(format_cell(False), "false")
        self.assertEqual(format_cell(0), "0")
        self.assertEqual(format_cell(-1.5), "-1.5")
        self.assertEqual(format_cell("x"), "x")

    def test_line_breaks_and_tabs_become_spaces(self) -> None:
        self.assertEqual(format_cell("a\r\nb\nc\rd\te"), "a b c d e")

    def test_rejects_other_control_characters(self) -> None:
        with self.assertRaises(ValueError):
            format_cell("a\x00b")
        with self.assertRaises(ValueError):
            format_cell("a\x7fb")

    def test_rejects_unsupported_types(self) -> None:
        for value in ([1], {"a": 1}, b"x", object()):
            with self.assertRaises(TypeError):
                format_cell(value)


class TestMarkdown(unittest.TestCase):
    def test_happy_path_with_alignment(self) -> None:
        columns = [
            Column("name", header="Name"),
            Column("count", align="right"),
            Column("ok", align="center"),
        ]
        expected = "\n".join(
            [
                "| Name  | count |  ok   |",
                "| :---- | ----: | :---: |",
                "| alpha |     3 | true  |",
                "| be    |   120 | false |",
            ]
        )
        self.assertEqual(format_table(RECORDS, columns), expected)

    def test_derived_columns_are_sorted(self) -> None:
        records = [{"b": 1, "a": 2}, {"c": 3}]
        expected = "\n".join(
            [
                "| a   | b   | c   |",
                "| :-- | :-- | :-- |",
                "| 2   | 1   |     |",
                "|     |     | 3   |",
            ]
        )
        self.assertEqual(format_table(records), expected)

    def test_escapes_pipes_and_backslashes(self) -> None:
        table = format_table([{"v": "a|b\\c"}])
        self.assertIn("| a\\|b\\\\c |", table)

    def test_truncation_applies_to_cells_and_header(self) -> None:
        columns = [Column("description", max_width=6)]
        table = format_table([{"description": "a long sentence"}], columns)
        self.assertEqual(
            table,
            "\n".join(["| des... |", "| :----- |", "| a l... |"]),
        )

    def test_minimum_width_for_delimiter(self) -> None:
        table = format_table([{"x": 1}], [Column("x", align="center")])
        self.assertEqual(table, "\n".join(["|  x  |", "| :-: |", "|  1  |"]))

    def test_columns_without_records_render_header_only(self) -> None:
        self.assertEqual(
            format_table([], [Column("id")]),
            "\n".join(["| id  |", "| :-- |"]),
        )

    def test_empty_input_returns_empty_string(self) -> None:
        self.assertEqual(format_table([]), "")
        self.assertEqual(format_table([{}, {}]), "")
        self.assertEqual(format_table(RECORDS, []), "")


class TestAscii(unittest.TestCase):
    def test_happy_path(self) -> None:
        columns = [Column("name"), Column("count", align="right")]
        expected = "\n".join(
            [
                "+-------+-------+",
                "| name  | count |",
                "+-------+-------+",
                "| alpha |     3 |",
                "| be    |   120 |",
                "+-------+-------+",
            ]
        )
        self.assertEqual(format_table(RECORDS, columns, style="ascii"), expected)

    def test_does_not_escape_pipes(self) -> None:
        table = format_table([{"v": "a|b"}], style="ascii")
        self.assertIn("| a|b |", table)

    def test_header_only(self) -> None:
        self.assertEqual(
            format_table([], [Column("k")], style="ascii"),
            "\n".join(["+---+", "| k |", "+---+"]),
        )

    def test_center_puts_extra_space_on_right(self) -> None:
        table = format_table([{"k": "ab"}, {"k": "abcde"}], [Column("k", align="center")], style="ascii")
        self.assertIn("|  ab   |", table)


class TestDeterminism(unittest.TestCase):
    def test_key_order_does_not_change_output(self) -> None:
        first = format_table([{"a": 1, "b": 2}])
        second = format_table([{"b": 2, "a": 1}])
        self.assertEqual(first, second)
        self.assertEqual(first, format_table([{"a": 1, "b": 2}]))

    def test_inputs_are_not_mutated(self) -> None:
        records = [{"a": 1}]
        columns = [Column("a")]
        format_table(records, columns)
        self.assertEqual(records, [{"a": 1}])
        self.assertEqual(columns, [Column("a")])


class TestInvalidInput(unittest.TestCase):
    def test_rejects_bad_style(self) -> None:
        with self.assertRaises(ValueError):
            format_table(RECORDS, style="html")  # type: ignore[arg-type]

    def test_rejects_non_sequence_records(self) -> None:
        for records in ("abc", {"a": 1}, None, 5):
            with self.assertRaises(TypeError):
                format_table(records)  # type: ignore[arg-type]

    def test_rejects_malformed_records(self) -> None:
        with self.assertRaises(TypeError):
            format_table([{"a": 1}, ["a", 1]])  # type: ignore[list-item]
        with self.assertRaises(TypeError):
            format_table([{1: "a"}])  # type: ignore[dict-item]

    def test_rejects_bad_columns(self) -> None:
        with self.assertRaises(TypeError):
            format_table(RECORDS, ["name"])  # type: ignore[list-item]
        with self.assertRaises(TypeError):
            format_table(RECORDS, "name")  # type: ignore[arg-type]
        with self.assertRaises(ValueError):
            format_table(RECORDS, [Column("name"), Column("name")])

    def test_rejects_bad_cell_values(self) -> None:
        with self.assertRaises(TypeError):
            format_table([{"a": [1, 2]}])
        with self.assertRaises(ValueError):
            format_table([{"a": "bell\x07"}])


if __name__ == "__main__":
    unittest.main()
