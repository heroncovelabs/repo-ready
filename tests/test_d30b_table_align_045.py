import unittest

from repo_ready.d30b_table_align_045 import (
    ELLIPSIS,
    MAX_WIDTH,
    MIN_WIDTH,
    Column,
    TableError,
    escape_cell,
    format_value,
    render_table,
    truncate,
)

RECORDS = [
    {"name": "beta", "count": 12, "ok": True},
    {"name": "alpha", "count": 3, "ok": False},
]


class TestColumn(unittest.TestCase):
    def test_defaults(self) -> None:
        column = Column("name")
        self.assertEqual(column.title, "name")
        self.assertEqual(column.align, "left")
        self.assertIsNone(column.max_width)

    def test_header_overrides_title(self) -> None:
        self.assertEqual(Column("n", header="Name").title, "Name")
        self.assertEqual(Column("n", header="").title, "")

    def test_width_boundaries(self) -> None:
        self.assertEqual(Column("k", max_width=MIN_WIDTH).max_width, MIN_WIDTH)
        self.assertEqual(Column("k", max_width=MAX_WIDTH).max_width, MAX_WIDTH)
        for bad in (MIN_WIDTH - 1, MAX_WIDTH + 1, 0, -5):
            with self.assertRaises(TableError):
                Column("k", max_width=bad)

    def test_invalid_fields(self) -> None:
        cases = [
            {"key": ""},
            {"key": 5},
            {"key": "a\x00b"},
            {"key": "k", "header": 3},
            {"key": "k", "header": "x\x1b"},
            {"key": "k", "align": "middle"},
            {"key": "k", "align": "LEFT"},
            {"key": "k", "max_width": True},
            {"key": "k", "max_width": 10.0},
            {"key": "k", "max_width": "10"},
        ]
        for kwargs in cases:
            with self.subTest(kwargs=kwargs), self.assertRaises(TableError):
                Column(**kwargs)


class TestFormatValue(unittest.TestCase):
    def test_supported_types(self) -> None:
        self.assertEqual(format_value(None), "")
        self.assertEqual(format_value(True), "true")
        self.assertEqual(format_value(False), "false")
        self.assertEqual(format_value(0), "0")
        self.assertEqual(format_value(-42), "-42")
        self.assertEqual(format_value(0.1), "0.1")
        self.assertEqual(format_value(1e20), "1e+20")
        self.assertEqual(format_value("text"), "text")

    def test_rejects_unsupported(self) -> None:
        for bad in (float("nan"), float("inf"), -float("inf"), [1], {"a": 1},
                    b"x", object(), "bell\x07"):
            with self.subTest(value=bad), self.assertRaises(TableError):
                format_value(bad)


class TestTruncate(unittest.TestCase):
    def test_short_text_untouched(self) -> None:
        self.assertEqual(truncate("abcd", 4), "abcd")
        self.assertEqual(truncate("abcd", None), "abcd")
        self.assertEqual(truncate("", 4), "")

    def test_long_text_cut_with_ellipsis(self) -> None:
        self.assertEqual(truncate("abcde", 4), "a" + ELLIPSIS)
        self.assertEqual(truncate("abcdefghij", 7), "abcd" + ELLIPSIS)
        self.assertEqual(len(truncate("x" * 50, 10)), 10)


class TestEscapeCell(unittest.TestCase):
    def test_ascii_escapes(self) -> None:
        self.assertEqual(escape_cell("a\nb\tc\rd", "ascii"), "a\\nb\\tc\\rd")
        self.assertEqual(escape_cell("C:\\x", "ascii"), "C:\\\\x")
        self.assertEqual(escape_cell("a|b", "ascii"), "a|b")

    def test_markdown_escapes_pipe(self) -> None:
        self.assertEqual(escape_cell("a|b", "markdown"), "a\\|b")
        self.assertEqual(escape_cell("\\|", "markdown"), "\\\\\\|")

    def test_rejects_bad_input(self) -> None:
        with self.assertRaises(TableError):
            escape_cell("x", "html")
        with self.assertRaises(TableError):
            escape_cell("a\x00", "ascii")
        with self.assertRaises(TableError):
            escape_cell("a\x85", "markdown")


class TestRenderAscii(unittest.TestCase):
    def test_happy_path(self) -> None:
        columns = [
            Column("name", header="Name"),
            Column("count", align="right"),
            Column("ok", align="center"),
        ]
        expected = "\n".join([
            "+-------+-------+-------+",
            "| Name  | count |  ok   |",
            "+-------+-------+-------+",
            "| beta  |    12 | true  |",
            "| alpha |     3 | false |",
            "+-------+-------+-------+",
        ])
        self.assertEqual(render_table(RECORDS, columns), expected)

    def test_derived_columns_are_sorted(self) -> None:
        expected = "\n".join([
            "+-------+-------+-------+",
            "| count | name  | ok    |",
            "+-------+-------+-------+",
            "| 12    | beta  | true  |",
            "| 3     | alpha | false |",
            "+-------+-------+-------+",
        ])
        self.assertEqual(render_table(RECORDS), expected)

    def test_string_columns_select_subset(self) -> None:
        expected = "\n".join([
            "+-------+",
            "| name  |",
            "+-------+",
            "| beta  |",
            "| alpha |",
            "+-------+",
        ])
        self.assertEqual(render_table(RECORDS, ["name"]), expected)

    def test_header_only_when_no_records(self) -> None:
        expected = "\n".join(["+---+", "| a |", "+---+"])
        self.assertEqual(render_table([], ["a"]), expected)

    def test_empty_everything(self) -> None:
        self.assertEqual(render_table([]), "")
        self.assertEqual(render_table((), []), "")

    def test_truncation_and_escaping(self) -> None:
        records = [{"t": "line one\nline two"}]
        out = render_table(records, [Column("t", max_width=8)])
        self.assertIn("| line ... |", out)
        out = render_table([{"t": "a\nb"}], ["t"])
        self.assertIn("| a\\nb |", out)

    def test_header_truncated(self) -> None:
        out = render_table([{"k": 1}], [Column("k", header="very long", max_width=5)])
        self.assertIn("| ve... |", out)

    def test_none_renders_empty(self) -> None:
        out = render_table([{"a": None}], [Column("a", align="right")])
        self.assertEqual(out.splitlines()[3], "|   |")

    def test_center_puts_extra_space_right(self) -> None:
        out = render_table([{"abcd": "x"}], [Column("abcd", align="center")])
        self.assertEqual(out.splitlines()[3], "|  x   |")

    def test_deterministic(self) -> None:
        self.assertEqual(render_table(RECORDS), render_table(list(RECORDS)))


class TestRenderMarkdown(unittest.TestCase):
    def test_happy_path(self) -> None:
        columns = [
            Column("name"),
            Column("count", align="right"),
            Column("ok", align="center"),
        ]
        expected = "\n".join([
            "| name  | count |  ok   |",
            "| :---- | ----: | :---: |",
            "| beta  |    12 | true  |",
            "| alpha |     3 | false |",
        ])
        self.assertEqual(render_table(RECORDS, columns, style="markdown"), expected)

    def test_minimum_rule_width(self) -> None:
        expected = "\n".join(["| a   |", "| :-- |", "| x   |"])
        self.assertEqual(render_table([{"a": "x"}], style="markdown"), expected)

    def test_pipe_escaped(self) -> None:
        out = render_table([{"a": "x|y"}], style="markdown")
        self.assertEqual(out.splitlines()[2], "| x\\|y |")

    def test_header_only(self) -> None:
        expected = "\n".join(["|  a  |", "| :-: |"])
        self.assertEqual(
            render_table([], [Column("a", align="center")], style="markdown"),
            expected,
        )


class TestSorting(unittest.TestCase):
    def names(self, records, **kwargs) -> list[str]:
        out = render_table(records, ["name"], style="markdown", **kwargs)
        return [line.strip("| ").strip() for line in out.splitlines()[2:]]

    def test_sort_by_ascending_and_descending(self) -> None:
        records = [{"name": "b", "n": 2}, {"name": "a", "n": 1}, {"name": "c", "n": 3}]
        out = render_table(records, ["name", "n"], sort_by="n")
        self.assertLess(out.index("| a"), out.index("| b"))
        self.assertLess(out.index("| b"), out.index("| c"))
        self.assertEqual(self.names(records, sort_by="name"), ["a", "b", "c"])
        self.assertEqual(
            self.names(records, sort_by="name", descending=True), ["c", "b", "a"]
        )

    def test_sort_by_must_be_a_column(self) -> None:
        with self.assertRaises(TableError):
            render_table([{"name": "a", "n": 1}], ["name"], sort_by="n")

    def test_mixed_types_total_order(self) -> None:
        records = [
            {"name": "s", "v": "x"},
            {"name": "b", "v": True},
            {"name": "f", "v": 1.5},
            {"name": "z", "v": None},
            {"name": "i", "v": 1},
        ]
        out = render_table(records, ["name", "v"], style="markdown", sort_by="v")
        names = [line.split("|")[1].strip() for line in out.splitlines()[2:]]
        self.assertEqual(names, ["z", "i", "f", "b", "s"])

    def test_stable_for_ties(self) -> None:
        records = [{"name": "first", "k": 1}, {"name": "second", "k": 1}]
        out = render_table(records, ["name", "k"], style="markdown", sort_by="k")
        self.assertLess(out.index("first"), out.index("second"))

    def test_input_order_preserved_without_sort(self) -> None:
        self.assertEqual(self.names(RECORDS), ["beta", "alpha"])

    def test_input_not_mutated(self) -> None:
        records = [{"name": "b"}, {"name": "a"}]
        render_table(records, sort_by="name")
        self.assertEqual(records, [{"name": "b"}, {"name": "a"}])


class TestRenderInvalid(unittest.TestCase):
    def test_bad_records(self) -> None:
        for bad in ("abc", b"abc", None, 5, {"a": 1}, [1], [{"a": 1}, "x"],
                    [{1: "a"}]):
            with self.subTest(records=bad), self.assertRaises(TableError):
                render_table(bad)

    def test_missing_key(self) -> None:
        with self.assertRaises(TableError):
            render_table([{"a": 1}, {"b": 2}])
        with self.assertRaises(TableError):
            render_table([{"a": 1}], ["a", "b"])

    def test_bad_cell_values(self) -> None:
        for bad in (float("nan"), [1], {"x": 1}, "tab ok\x01"):
            with self.subTest(value=bad), self.assertRaises(TableError):
                render_table([{"a": bad}])

    def test_bad_columns(self) -> None:
        for bad in ("a", [1], [Column("a"), "a"], 5):
            with self.subTest(columns=bad), self.assertRaises(TableError):
                render_table([{"a": 1}], bad)

    def test_records_without_keys(self) -> None:
        with self.assertRaises(TableError):
            render_table([{}])

    def test_bad_options(self) -> None:
        with self.assertRaises(TableError):
            render_table([{"a": 1}], style="html")
        with self.assertRaises(TableError):
            render_table([{"a": 1}], sort_by="b")
        with self.assertRaises(TableError):
            render_table([{"a": 1}], sort_by="a", descending=1)


if __name__ == "__main__":
    unittest.main()
