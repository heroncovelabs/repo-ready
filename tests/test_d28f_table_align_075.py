import unittest
from dataclasses import FrozenInstanceError

from repo_ready.d28f_table_align_075 import Column, format_cell, render_table

RECORDS = [
    {"name": "beta", "qty": 10, "note": "b"},
    {"name": "alpha", "qty": 9, "note": None},
]


class TestColumn(unittest.TestCase):
    def test_defaults_and_title(self) -> None:
        column = Column("qty")
        self.assertEqual((column.align, column.max_width, column.title), ("left", None, "qty"))
        self.assertEqual(Column("qty", header="Quantity").title, "Quantity")
        self.assertEqual(Column("qty", header="").title, "")

    def test_is_frozen(self) -> None:
        with self.assertRaises(FrozenInstanceError):
            Column("qty").align = "right"  # type: ignore[misc]

    def test_rejects_invalid_fields(self) -> None:
        invalid = [
            {"key": ""},
            {"key": 1},
            {"key": "k", "header": 3},
            {"key": "k", "align": "justify"},
            {"key": "k", "max_width": 0},
            {"key": "k", "max_width": -2},
            {"key": "k", "max_width": True},
            {"key": "k", "max_width": 2.5},
        ]
        for kwargs in invalid:
            with self.subTest(kwargs=kwargs), self.assertRaises(ValueError):
                Column(**kwargs)  # type: ignore[arg-type]

    def test_accepts_boundary_width(self) -> None:
        self.assertEqual(Column("k", max_width=1).max_width, 1)


class TestFormatCell(unittest.TestCase):
    def test_supported_values(self) -> None:
        cases = [(None, ""), (True, "true"), (False, "false"), (0, "0"), (-3, "-3"), (1.5, "1.5"), ("x", "x"), ("", "")]
        for value, expected in cases:
            with self.subTest(value=value):
                self.assertEqual(format_cell(value), expected)

    def test_rejects_unsupported_values(self) -> None:
        for value in ([1], {"a": 1}, b"raw", object()):
            with self.subTest(value=value), self.assertRaises(TypeError):
                format_cell(value)


class TestRenderAscii(unittest.TestCase):
    def test_happy_path_with_alignment(self) -> None:
        table = render_table(
            RECORDS,
            [Column("name", header="Name"), Column("qty", align="right"), Column("note", align="center")],
        )
        self.assertEqual(
            table,
            "\n".join(
                [
                    "+-------+-----+------+",
                    "| Name  | qty | note |",
                    "+-------+-----+------+",
                    "| beta  |  10 |  b   |",
                    "| alpha |   9 |      |",
                    "+-------+-----+------+",
                ]
            ),
        )

    def test_string_columns_shorthand(self) -> None:
        self.assertEqual(
            render_table(RECORDS, ["name", "qty"]),
            render_table(RECORDS, [Column("name"), Column("qty")]),
        )

    def test_empty_records_render_header_only(self) -> None:
        self.assertEqual(
            render_table([], ["name"]),
            "+------+\n| name |\n+------+",
        )

    def test_empty_header_and_values_keep_minimum_width(self) -> None:
        self.assertEqual(
            render_table([{"k": ""}], [Column("k", header="")]),
            "+---+\n|   |\n+---+\n|   |\n+---+",
        )

    def test_extra_record_keys_are_ignored(self) -> None:
        self.assertEqual(
            render_table([{"a": 1, "z": "ignored"}], ["a"]),
            "+---+\n| a |\n+---+\n| 1 |\n+---+",
        )

    def test_control_characters_are_escaped(self) -> None:
        table = render_table([{"t": "a\nb\tc\r\x1b|\\"}], ["t"])
        self.assertIn("| a\\nb\\tc\\r\\x1b|\\ |", table)
        self.assertEqual(len(table.splitlines()), 5)

    def test_output_is_deterministic(self) -> None:
        columns = [Column("name"), Column("qty", align="right")]
        self.assertEqual(render_table(RECORDS, columns), render_table(list(RECORDS), columns))

    def test_records_are_not_mutated(self) -> None:
        records = [dict(record) for record in RECORDS]
        render_table(records, ["name"], sort_by=["name"])
        self.assertEqual(records, RECORDS)


class TestRenderMarkdown(unittest.TestCase):
    def test_happy_path_with_alignment_rules(self) -> None:
        table = render_table(
            RECORDS,
            [Column("name"), Column("qty", align="right"), Column("note", align="center")],
            style="markdown",
        )
        self.assertEqual(
            table,
            "\n".join(
                [
                    "| name  | qty | note |",
                    "| :---- | --: | :--: |",
                    "| beta  |  10 |  b   |",
                    "| alpha |   9 |      |",
                ]
            ),
        )

    def test_minimum_rule_width(self) -> None:
        table = render_table([], [Column("a", align="center")], style="markdown")
        self.assertEqual(table, "| a   |\n| :-: |")

    def test_pipes_and_backslashes_are_escaped(self) -> None:
        table = render_table([{"c": "a|b\\c\nd"}], ["c"], style="markdown")
        self.assertEqual(table.splitlines()[2], "| a\\|b\\\\c\\nd |")

    def test_header_is_escaped(self) -> None:
        table = render_table([], [Column("c", header="x|y")], style="markdown")
        self.assertEqual(table.splitlines()[0], "| x\\|y |")


class TestTruncation(unittest.TestCase):
    def test_truncates_with_ellipsis(self) -> None:
        table = render_table([{"t": "abcdefghij"}], [Column("t", max_width=6)])
        self.assertIn("| abc... |", table)

    def test_exact_width_is_not_truncated(self) -> None:
        table = render_table([{"t": "abcdef"}], [Column("t", max_width=6)])
        self.assertIn("| abcdef |", table)

    def test_width_not_larger_than_ellipsis_hard_cuts(self) -> None:
        for width, expected in [(1, "a"), (3, "abc")]:
            with self.subTest(width=width):
                table = render_table([{"t": "abcdef"}], [Column("t", header="", max_width=width)])
                self.assertEqual(table.splitlines()[3], f"| {expected} |")

    def test_custom_and_empty_ellipsis(self) -> None:
        records = [{"t": "abcdef"}]
        self.assertIn("| abc~ |", render_table(records, [Column("t", max_width=4)], ellipsis="~"))
        self.assertIn("| abcd |", render_table(records, [Column("t", max_width=4)], ellipsis=""))

    def test_header_is_truncated(self) -> None:
        table = render_table([], [Column("k", header="Quantity", max_width=5)])
        self.assertIn("| Qu... |", table)

    def test_never_splits_escape_sequences(self) -> None:
        table = render_table([{"t": "ab|cdef"}], [Column("t", max_width=6)], style="markdown")
        self.assertEqual(table.splitlines()[2], "| ab... |")
        table = render_table([{"t": "a\nbcdef"}], [Column("t", max_width=6)])
        self.assertIn("| a\\n... |", table)


class TestSorting(unittest.TestCase):
    def test_input_order_is_kept_by_default(self) -> None:
        table = render_table(RECORDS, ["name"])
        self.assertEqual(table.splitlines()[3:5], ["| beta  |", "| alpha |"])

    def test_numbers_sort_numerically(self) -> None:
        table = render_table(RECORDS, ["qty"], sort_by=["qty"])
        self.assertEqual(table.splitlines()[3:5], ["| 9   |", "| 10  |"])

    def test_mixed_values_and_tie_breakers(self) -> None:
        records = [
            {"g": "b", "v": None},
            {"g": "a", "v": "text"},
            {"g": "a", "v": 2},
            {"g": "b", "v": 1.5},
            {"g": "a", "v": float("nan")},
        ]
        table = render_table(records, ["g", "v"], sort_by=["g", "v"])
        self.assertEqual(
            [line.split("|")[1:3] for line in table.splitlines()[3:8]],
            [[" a ", " 2    "], [" a ", " nan  "], [" a ", " text "], [" b ", " 1.5  "], [" b ", "      "]],
        )

    def test_sort_is_stable(self) -> None:
        records = [{"k": 1, "id": "first"}, {"k": 1, "id": "second"}, {"k": 0, "id": "zero"}]
        table = render_table(records, ["id", "k"], sort_by=["k"])
        self.assertEqual(
            [line.split("|")[1].strip() for line in table.splitlines()[3:6]],
            ["zero", "first", "second"],
        )


class TestInvalidInput(unittest.TestCase):
    def test_rejects_bad_columns(self) -> None:
        with self.assertRaises(ValueError):
            render_table([], [])
        with self.assertRaises(ValueError):
            render_table([], ["a", Column("a")])
        with self.assertRaises(TypeError):
            render_table([], "a")  # type: ignore[arg-type]
        with self.assertRaises(TypeError):
            render_table([], [3])  # type: ignore[list-item]
        with self.assertRaises(ValueError):
            render_table([], [""])

    def test_rejects_malformed_records(self) -> None:
        with self.assertRaises(TypeError):
            render_table("abc", ["a"])  # type: ignore[arg-type]
        with self.assertRaises(TypeError):
            render_table({"a": 1}, ["a"])  # type: ignore[arg-type]
        with self.assertRaisesRegex(TypeError, "record 1 must be a mapping"):
            render_table([{"a": 1}, ["a"]], ["a"])  # type: ignore[list-item]
        with self.assertRaisesRegex(ValueError, "record 0 is missing column 'b'"):
            render_table([{"a": 1}], ["a", "b"])
        with self.assertRaisesRegex(TypeError, "record 0, column 'a'"):
            render_table([{"a": [1]}], ["a"])

    def test_rejects_bad_options(self) -> None:
        with self.assertRaises(ValueError):
            render_table([], ["a"], style="html")
        with self.assertRaises(TypeError):
            render_table([], ["a"], ellipsis=None)  # type: ignore[arg-type]
        with self.assertRaises(TypeError):
            render_table([], ["a"], sort_by="a")
        with self.assertRaisesRegex(ValueError, "unknown columns"):
            render_table([], ["a"], sort_by=["b"])


if __name__ == "__main__":
    unittest.main()
