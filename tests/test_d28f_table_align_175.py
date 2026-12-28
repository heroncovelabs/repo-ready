import unittest
from dataclasses import FrozenInstanceError

from repo_ready.d28f_table_align_175 import Column, format_table

RECORDS = [
    {"name": "alpha", "count": 3, "ratio": 0.5},
    {"name": "beta", "count": 12, "ratio": None},
]


class TestColumn(unittest.TestCase):
    def test_header_defaults_to_key(self) -> None:
        self.assertEqual(Column("name").header, "name")
        self.assertEqual(Column("name", title="Name").header, "Name")

    def test_is_frozen(self) -> None:
        column = Column("name")
        with self.assertRaises(FrozenInstanceError):
            column.align = "right"  # type: ignore[misc]

    def test_invalid_columns_raise(self) -> None:
        for kwargs in (
            {"key": ""},
            {"key": "  "},
            {"key": 3},
            {"key": "a", "title": 1},
            {"key": "a", "align": "middle"},
            {"key": "a", "max_width": 2},
            {"key": "a", "max_width": True},
            {"key": "a", "max_width": 4.0},
        ):
            with self.subTest(kwargs=kwargs), self.assertRaises(ValueError):
                Column(**kwargs)  # type: ignore[arg-type]

    def test_max_width_boundary(self) -> None:
        self.assertEqual(Column("a", max_width=3).max_width, 3)


class TestFormatTableMarkdown(unittest.TestCase):
    def test_inferred_columns_in_first_seen_order(self) -> None:
        self.assertEqual(
            format_table(RECORDS),
            "| name  | count | ratio |\n"
            "| :---- | :---- | :---- |\n"
            "| alpha | 3     | 0.5   |\n"
            "| beta  | 12    |       |\n",
        )

    def test_alignment_and_titles(self) -> None:
        columns = [
            Column("name", title="Name"),
            Column("count", title="N", align="right"),
            Column("ratio", align="center"),
        ]
        self.assertEqual(
            format_table(RECORDS, columns, placeholder="-"),
            "| Name  |   N | ratio |\n"
            "| :---- | --: | :---: |\n"
            "| alpha |   3 |  0.5  |\n"
            "| beta  |  12 |   -   |\n",
        )

    def test_string_columns_select_and_order(self) -> None:
        self.assertEqual(
            format_table(RECORDS, ["count", "name"]),
            "| count | name  |\n| :---- | :---- |\n| 3     | alpha |\n| 12    | beta  |\n",
        )

    def test_missing_keys_use_placeholder(self) -> None:
        records = [{"a": "x"}, {"b": "y"}]
        self.assertEqual(
            format_table(records, placeholder="?"),
            "| a   | b   |\n| :-- | :-- |\n| x   | ?   |\n| ?   | y   |\n",
        )

    def test_value_rendering(self) -> None:
        records = [{"v": True}, {"v": False}, {"v": -7}, {"v": 1.25}]
        table = format_table(records)
        self.assertEqual(
            table.splitlines()[2:],
            ["| true  |", "| false |", "| -7    |", "| 1.25  |"],
        )

    def test_escapes_pipes_and_backslashes(self) -> None:
        table = format_table([{"path": "a|b\\c"}])
        self.assertIn("| a\\|b\\\\c |", table)

    def test_line_breaks_collapse(self) -> None:
        table = format_table([{"note": "one\ntwo\r\nthree\tfour"}])
        self.assertIn("| one two  three four |", table)

    def test_truncation(self) -> None:
        columns = [Column("text", max_width=5)]
        records = [{"text": "abcde"}, {"text": "abcdef"}]
        self.assertEqual(
            format_table(records, columns).splitlines()[2:],
            ["| abcde |", "| ab... |"],
        )

    def test_truncation_applies_to_header(self) -> None:
        table = format_table([], [Column("k", title="Long header", max_width=6)])
        self.assertEqual(table, "| Lon... |\n| :----- |\n")

    def test_truncation_happens_before_escaping(self) -> None:
        table = format_table([{"t": "a|bcdef"}], [Column("t", max_width=5)])
        self.assertIn("| a\\|... |", table)

    def test_minimum_width_boundary(self) -> None:
        self.assertEqual(format_table([{"a": ""}]), "| a   |\n| :-- |\n|     |\n")


class TestFormatTableAscii(unittest.TestCase):
    def test_renders_borders(self) -> None:
        columns = [Column("name"), Column("count", align="right")]
        self.assertEqual(
            format_table(RECORDS, columns, style="ascii"),
            "+-------+-------+\n"
            "| name  | count |\n"
            "+-------+-------+\n"
            "| alpha |     3 |\n"
            "| beta  |    12 |\n"
            "+-------+-------+\n",
        )

    def test_does_not_escape_pipes(self) -> None:
        self.assertIn("| a|b |", format_table([{"x": "a|b"}], style="ascii"))

    def test_header_only_when_no_records(self) -> None:
        self.assertEqual(
            format_table([], ["id"], style="ascii"),
            "+-----+\n| id  |\n+-----+\n",
        )


class TestFormatTableEdgeCases(unittest.TestCase):
    def test_empty_inputs_return_empty_string(self) -> None:
        self.assertEqual(format_table([]), "")
        self.assertEqual(format_table([{}, {}]), "")
        self.assertEqual(format_table(RECORDS, []), "")

    def test_header_only_markdown(self) -> None:
        self.assertEqual(format_table([], ["id"]), "| id  |\n| :-- |\n")

    def test_accepts_generators(self) -> None:
        records = ({"n": n} for n in (1, 2))
        self.assertEqual(format_table(records), "| n   |\n| :-- |\n| 1   |\n| 2   |\n")

    def test_deterministic(self) -> None:
        self.assertEqual(format_table(RECORDS), format_table(list(RECORDS)))

    def test_does_not_mutate_input(self) -> None:
        records = [{"a": 1}]
        format_table(records)
        self.assertEqual(records, [{"a": 1}])


class TestFormatTableInvalidInput(unittest.TestCase):
    def test_invalid_records_raise(self) -> None:
        for records in ("abc", {"a": 1}, [["a", 1]], [{"a": 1}, None], [{1: "a"}]):
            with self.subTest(records=records), self.assertRaises(ValueError):
                format_table(records)  # type: ignore[arg-type]

    def test_unsupported_values_raise(self) -> None:
        for value in ([1], {"x": 1}, object(), b"bytes"):
            with self.subTest(value=value), self.assertRaises(ValueError):
                format_table([{"a": value}])

    def test_invalid_columns_raise(self) -> None:
        for columns in ("ab", ["a", "a"], [Column("a"), "a"], [3], {"a"}):
            with self.subTest(columns=columns), self.assertRaises(ValueError):
                format_table([{"a": 1}], columns)  # type: ignore[arg-type]

    def test_invalid_options_raise(self) -> None:
        with self.assertRaises(ValueError):
            format_table([], style="html")
        with self.assertRaises(ValueError):
            format_table([], placeholder=None)  # type: ignore[arg-type]

    def test_options_are_keyword_only(self) -> None:
        with self.assertRaises(TypeError):
            format_table([], None, "ascii")  # type: ignore[misc]


if __name__ == "__main__":
    unittest.main()
