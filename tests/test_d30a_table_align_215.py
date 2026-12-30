import unittest
from dataclasses import FrozenInstanceError

from repo_ready.d30a_table_align_215 import Column, format_table

RECORDS = [
    {"name": "apple", "qty": 3},
    {"name": "kiwi", "qty": 12},
]


class TestFormatTableAscii(unittest.TestCase):
    def test_infers_columns_in_first_seen_order(self) -> None:
        self.assertEqual(
            format_table(RECORDS),
            "+-------+-----+\n"
            "| name  | qty |\n"
            "+-------+-----+\n"
            "| apple | 3   |\n"
            "| kiwi  | 12  |\n"
            "+-------+-----+",
        )

    def test_alignment_and_headers(self) -> None:
        columns = [Column("name", "Fruit", align="center"), Column("qty", "Qty", align="right")]
        self.assertEqual(
            format_table(RECORDS, columns),
            "+-------+-----+\n"
            "| Fruit | Qty |\n"
            "+-------+-----+\n"
            "| apple |   3 |\n"
            "| kiwi  |  12 |\n"
            "+-------+-----+",
        )

    def test_missing_and_none_render_empty(self) -> None:
        records = [{"a": None}, {"b": True}, {"a": 1.5, "b": False}]
        self.assertEqual(
            format_table(records),
            "+-----+-------+\n"
            "| a   | b     |\n"
            "+-----+-------+\n"
            "|     |       |\n"
            "|     | true  |\n"
            "| 1.5 | false |\n"
            "+-----+-------+",
        )

    def test_explicit_columns_ignore_extra_keys(self) -> None:
        table = format_table([{"a": "x", "secret": "hunter2"}], [Column("a")])
        self.assertNotIn("hunter2", table)
        self.assertNotIn("secret", table)

    def test_empty_records_without_columns(self) -> None:
        self.assertEqual(format_table([]), "")
        self.assertEqual(format_table(()), "")

    def test_empty_records_with_columns_renders_header(self) -> None:
        self.assertEqual(
            format_table([], [Column("id")]),
            "+----+\n| id |\n+----+\n+----+",
        )

    def test_empty_header_uses_minimum_width(self) -> None:
        self.assertEqual(
            format_table([{"k": ""}], [Column("k", "")]),
            "+---+\n|   |\n+---+\n|   |\n+---+",
        )

    def test_input_is_not_mutated(self) -> None:
        records = [{"n": 2}, {"n": 1}]
        format_table(records, sort_by="n")
        self.assertEqual(records, [{"n": 2}, {"n": 1}])


class TestFormatTableMarkdown(unittest.TestCase):
    def test_alignment_rules(self) -> None:
        columns = [
            Column("name"),
            Column("qty", align="right"),
            Column("note", align="center"),
        ]
        records = [{"name": "a", "qty": 1, "note": "ok"}]
        self.assertEqual(
            format_table(records, columns, style="markdown"),
            "| name | qty | note |\n"
            "| :--- | --: | :--: |\n"
            "| a    |   1 |  ok  |",
        )

    def test_escapes_pipes_and_backslashes(self) -> None:
        table = format_table([{"v": "a|b\\c"}], style="markdown")
        self.assertEqual(table.splitlines()[-1], "| a\\|b\\\\c |")

    def test_ascii_does_not_escape_pipes(self) -> None:
        table = format_table([{"v": "a|b"}])
        self.assertIn("| a|b |", table)


class TestEscapingAndTruncation(unittest.TestCase):
    def test_control_characters_are_escaped(self) -> None:
        table = format_table([{"v": "a\nb\tc\rd\x00e\x7f"}])
        self.assertEqual(len(table.splitlines()), 5)
        self.assertIn("a\\nb\\tc\\rd\\x00e\\x7f", table)

    def test_truncates_with_ellipsis(self) -> None:
        table = format_table([{"v": "abcdefgh"}], [Column("v", max_width=6)])
        self.assertIn("| abc... |", table)

    def test_exact_width_is_not_truncated(self) -> None:
        table = format_table([{"v": "abcdef"}], [Column("v", max_width=6)])
        self.assertIn("| abcdef |", table)

    def test_tiny_width_hard_cuts(self) -> None:
        columns = [Column("v", max_width=3)]
        self.assertIn("| abc |", format_table([{"v": "abcdef"}], columns))
        columns = [Column("v", max_width=1)]
        self.assertIn("| a |", format_table([{"v": "abcdef"}], columns))

    def test_header_is_truncated(self) -> None:
        table = format_table([{"v": 1}], [Column("v", "Very long header", max_width=7)])
        self.assertIn("| Very... |", table)

    def test_truncation_never_splits_escape(self) -> None:
        table = format_table([{"v": "ab|cdefg"}], [Column("v", max_width=6)], style="markdown")
        self.assertEqual(table.splitlines()[-1], "| ab... |")


class TestSorting(unittest.TestCase):
    def test_sort_numbers_then_strings_then_empty(self) -> None:
        records = [{"k": "b"}, {"k": None}, {"k": 10}, {"k": "a"}, {"k": 2.5}, {}]
        table = format_table(records, [Column("k")], sort_by="k")
        cells = [row.strip("| ").strip() for row in table.splitlines()[3:-1]]
        self.assertEqual(cells, ["2.5", "10", "a", "b", "", ""])

    def test_sort_handles_huge_integers(self) -> None:
        records = [{"k": 10**400}, {"k": 1.5}]
        table = format_table(records, [Column("k", max_width=5)], sort_by="k")
        cells = [row.strip("| ").strip() for row in table.splitlines()[3:-1]]
        self.assertEqual(cells, ["1.5", "10..."])

    def test_sort_is_stable(self) -> None:
        records = [{"k": 1, "id": "x"}, {"k": 0, "id": "y"}, {"k": 1, "id": "z"}]
        table = format_table(records, sort_by="k", style="markdown")
        self.assertEqual(
            table.splitlines()[2:],
            ["| 0   | y   |", "| 1   | x   |", "| 1   | z   |"],
        )

    def test_output_is_deterministic(self) -> None:
        self.assertEqual(format_table(RECORDS), format_table(list(RECORDS)))


class TestValidation(unittest.TestCase):
    def test_column_is_frozen(self) -> None:
        with self.assertRaises(FrozenInstanceError):
            Column("a").key = "b"  # type: ignore[misc]

    def test_invalid_column_specs(self) -> None:
        bad = [
            {"key": ""},
            {"key": 1},
            {"key": "a", "header": 2},
            {"key": "a", "align": "LEFT"},
            {"key": "a", "align": "justify"},
            {"key": "a", "max_width": 0},
            {"key": "a", "max_width": -1},
            {"key": "a", "max_width": True},
            {"key": "a", "max_width": 2.0},
            {"key": "a", "max_width": "5"},
        ]
        for kwargs in bad:
            with self.subTest(kwargs=kwargs), self.assertRaises(ValueError):
                Column(**kwargs)  # type: ignore[arg-type]

    def test_invalid_records_container(self) -> None:
        for records in ["abc", b"abc", {"a": 1}, None, 5, {1, 2}]:
            with self.subTest(records=records), self.assertRaises(ValueError):
                format_table(records)  # type: ignore[arg-type]

    def test_malformed_records(self) -> None:
        bad = [
            [["a", 1]],
            [None],
            [{"a": 1}, "row"],
            [{1: "x"}],
            [{"": "x"}],
            [{"a": [1]}],
            [{"a": {"b": 1}}],
            [{"a": b"x"}],
            [{"a": float("nan")}],
            [{"a": float("inf")}],
        ]
        for records in bad:
            with self.subTest(records=records), self.assertRaises(ValueError):
                format_table(records)  # type: ignore[arg-type]

    def test_malformed_record_rejected_even_if_column_unused(self) -> None:
        with self.assertRaises(ValueError):
            format_table([{"a": 1, "b": object()}], [Column("a")])

    def test_invalid_columns(self) -> None:
        for columns in [[], "a", ["a"], [Column("a"), Column("a")], 3]:
            with self.subTest(columns=columns), self.assertRaises(ValueError):
                format_table(RECORDS, columns)  # type: ignore[arg-type]

    def test_invalid_style(self) -> None:
        for style in ["", "ASCII", "html", "markdown\n", None]:
            with self.subTest(style=style), self.assertRaises(ValueError):
                format_table(RECORDS, style=style)  # type: ignore[arg-type]

    def test_invalid_sort_by(self) -> None:
        for sort_by in ["missing", "", ["name"], 1]:
            with self.subTest(sort_by=sort_by), self.assertRaises(ValueError):
                format_table(RECORDS, sort_by=sort_by)  # type: ignore[arg-type]


if __name__ == "__main__":
    unittest.main()
