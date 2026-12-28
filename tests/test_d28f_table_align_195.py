import unittest

from repo_ready.d28f_table_align_195 import (
    ELLIPSIS,
    MIN_MAX_WIDTH,
    Column,
    escape_cell,
    format_table,
    truncate,
)

RECORDS = [
    {"name": "beta", "count": 10, "ok": True},
    {"name": "alpha", "count": 2, "ok": False},
]


class TestColumn(unittest.TestCase):
    def test_title_defaults_to_key(self) -> None:
        self.assertEqual(Column("name").title, "name")
        self.assertEqual(Column("name", header="Name").title, "Name")

    def test_invalid_columns_rejected(self) -> None:
        with self.assertRaises(ValueError):
            Column("")
        with self.assertRaises(ValueError):
            Column(5)  # type: ignore[arg-type]
        with self.assertRaises(TypeError):
            Column("a", header=1)  # type: ignore[arg-type]
        with self.assertRaises(ValueError):
            Column("a", align="justify")
        with self.assertRaises(TypeError):
            Column("a", max_width=True)  # type: ignore[arg-type]
        with self.assertRaises(TypeError):
            Column("a", max_width=5.0)  # type: ignore[arg-type]
        with self.assertRaises(ValueError):
            Column("a", max_width=MIN_MAX_WIDTH - 1)

    def test_minimum_max_width_accepted(self) -> None:
        self.assertEqual(Column("a", max_width=MIN_MAX_WIDTH).max_width, MIN_MAX_WIDTH)


class TestEscapeCell(unittest.TestCase):
    def test_control_characters(self) -> None:
        self.assertEqual(escape_cell("a\nb\tc\rd"), "a\\nb\\tc\\rd")
        self.assertEqual(escape_cell("\x1b[0m\x7f"), "\\x1b[0m\\x7f")

    def test_pipe_only_escaped_for_markdown(self) -> None:
        self.assertEqual(escape_cell("a|b"), "a|b")
        self.assertEqual(escape_cell("a|b", markdown=True), "a\\|b")

    def test_plain_text_unchanged(self) -> None:
        self.assertEqual(escape_cell("héllo wörld"), "héllo wörld")
        self.assertEqual(escape_cell(""), "")


class TestTruncate(unittest.TestCase):
    def test_boundaries(self) -> None:
        self.assertEqual(truncate("abcdef", None), "abcdef")
        self.assertEqual(truncate("abcdef", 6), "abcdef")
        self.assertEqual(truncate("abcdefg", 6), "abc" + ELLIPSIS)
        self.assertEqual(truncate("abcde", MIN_MAX_WIDTH), "a" + ELLIPSIS)

    def test_too_small_width_rejected(self) -> None:
        with self.assertRaises(ValueError):
            truncate("abcdef", MIN_MAX_WIDTH - 1)


class TestFormatTableAscii(unittest.TestCase):
    def test_inferred_columns_sorted(self) -> None:
        expected = (
            "+-------+-------+-------+\n"
            "| count | name  | ok    |\n"
            "+=======+=======+=======+\n"
            "| 10    | beta  | true  |\n"
            "| 2     | alpha | false |\n"
            "+-------+-------+-------+\n"
        )
        self.assertEqual(format_table(RECORDS), expected)

    def test_alignment_and_headers(self) -> None:
        columns = [
            Column("name", header="Name"),
            Column("count", header="N", align="right"),
            Column("ok", align="center"),
        ]
        expected = (
            "+-------+----+-------+\n"
            "| Name  |  N |  ok   |\n"
            "+=======+====+=======+\n"
            "| beta  | 10 | true  |\n"
            "| alpha |  2 | false |\n"
            "+-------+----+-------+\n"
        )
        self.assertEqual(format_table(RECORDS, columns), expected)

    def test_empty_records_render_header_only(self) -> None:
        expected = "+---+\n| a |\n+===+\n+---+\n"
        self.assertEqual(format_table([], [Column("a")]), expected)

    def test_missing_and_none_values(self) -> None:
        records = [{"a": None}, {}]
        table = format_table(records, [Column("a"), Column("b")], missing="-")
        self.assertEqual(
            table.splitlines()[3:5],
            ["| - | - |", "| - | - |"],
        )

    def test_extra_keys_ignored_when_columns_given(self) -> None:
        table = format_table([{"a": 1, "zzz": 2}], [Column("a")])
        self.assertNotIn("zzz", table)

    def test_truncation_and_escaping(self) -> None:
        records = [{"text": "line one\nline two"}]
        table = format_table(records, [Column("text", max_width=10)])
        self.assertIn("| line on... |", table)
        self.assertNotIn("\n" + "line two", table)

    def test_number_formatting(self) -> None:
        table = format_table([{"x": 1.5}, {"x": -3}, {"x": 0}], [Column("x")])
        self.assertEqual([line[2:-2].strip() for line in table.splitlines()[3:6]], ["1.5", "-3", "0"])

    def test_output_is_deterministic(self) -> None:
        shuffled = [dict(reversed(list(r.items()))) for r in RECORDS]
        self.assertEqual(format_table(RECORDS), format_table(shuffled))


class TestFormatTableMarkdown(unittest.TestCase):
    def test_markdown_rules_and_escaping(self) -> None:
        columns = [
            Column("name"),
            Column("count", align="right"),
            Column("ok", align="center"),
        ]
        records = [{"name": "a|b", "count": 7, "ok": True}]
        expected = (
            "| name | count |  ok  |\n"
            "| :--- | ----: | :--: |\n"
            "| a\\|b |     7 | true |\n"
        )
        self.assertEqual(format_table(records, columns, style="markdown"), expected)

    def test_markdown_minimum_width(self) -> None:
        expected = "| a   |\n| :-- |\n| x   |\n"
        self.assertEqual(format_table([{"a": "x"}], style="markdown"), expected)

    def test_markdown_truncation_never_exceeds_width(self) -> None:
        table = format_table([{"a": "|" * 10}], [Column("a", max_width=5)], style="markdown")
        self.assertEqual(table.splitlines()[2], "| \\|... |")


class TestSorting(unittest.TestCase):
    def test_sort_numbers_ascending_and_descending(self) -> None:
        asc = format_table(RECORDS, [Column("name")], sort_by="name")
        self.assertLess(asc.index("alpha"), asc.index("beta"))
        desc = format_table(RECORDS, [Column("count")], sort_by="count", descending=True)
        self.assertLess(desc.index("10"), desc.index("2 "))

    def test_sort_is_stable_and_none_last(self) -> None:
        records = [
            {"k": None, "id": "n"},
            {"k": 1, "id": "first"},
            {"k": 0, "id": "zero"},
            {"k": 1, "id": "second"},
        ]
        table = format_table(records, [Column("id"), Column("k")], sort_by="k")
        ids = [line.split("|")[1].strip() for line in table.splitlines()[3:7]]
        self.assertEqual(ids, ["zero", "first", "second", "n"])

    def test_sort_does_not_mutate_input(self) -> None:
        records = list(RECORDS)
        format_table(records, sort_by="name")
        self.assertEqual(records, RECORDS)

    def test_sort_errors(self) -> None:
        with self.assertRaises(ValueError):
            format_table(RECORDS, [Column("name")], sort_by="count")
        with self.assertRaises(TypeError):
            format_table([{"a": 1}, {"a": "x"}], sort_by="a")


class TestInvalidInput(unittest.TestCase):
    def test_bad_records(self) -> None:
        for records in ("abc", {"a": 1}, None, [1], [{1: "a"}], [{"a": [1]}], [{"a": b"x"}]):
            with self.subTest(records=records):
                with self.assertRaises(TypeError):
                    format_table(records, [Column("a")])  # type: ignore[arg-type]

    def test_non_finite_float_rejected(self) -> None:
        for value in (float("nan"), float("inf")):
            with self.subTest(value=value):
                with self.assertRaises(ValueError):
                    format_table([{"a": value}])

    def test_bad_columns(self) -> None:
        with self.assertRaises(ValueError):
            format_table(RECORDS, [])
        with self.assertRaises(ValueError):
            format_table(RECORDS, [Column("a"), Column("a")])
        with self.assertRaises(TypeError):
            format_table(RECORDS, ["name"])  # type: ignore[list-item]
        with self.assertRaises(TypeError):
            format_table(RECORDS, "name")  # type: ignore[arg-type]

    def test_cannot_infer_columns(self) -> None:
        with self.assertRaises(ValueError):
            format_table([])
        with self.assertRaises(ValueError):
            format_table([{}])

    def test_bad_options(self) -> None:
        with self.assertRaises(ValueError):
            format_table(RECORDS, style="html")
        with self.assertRaises(TypeError):
            format_table(RECORDS, missing=None)  # type: ignore[arg-type]


if __name__ == "__main__":
    unittest.main()
