import unittest

from repo_ready.d28f_table_align_165 import (
    ELLIPSIS,
    Column,
    escape_cell,
    format_value,
    render_table,
    truncate,
)

RECORDS = [
    {"name": "beta", "count": 7, "ok": True},
    {"name": "alpha", "count": 12, "ok": False},
]


class TestColumn(unittest.TestCase):
    def test_title_defaults_to_key(self) -> None:
        self.assertEqual(Column("name").title, "name")
        self.assertEqual(Column("name", header="Name").title, "Name")

    def test_invalid_columns(self) -> None:
        cases = [
            (ValueError, {"key": ""}),
            (TypeError, {"key": 3}),
            (TypeError, {"key": "a", "header": 1}),
            (ValueError, {"key": "a", "align": "justify"}),
            (TypeError, {"key": "a", "max_width": "5"}),
            (TypeError, {"key": "a", "max_width": True}),
            (ValueError, {"key": "a", "max_width": 0}),
        ]
        for error, kwargs in cases:
            with self.subTest(kwargs=kwargs), self.assertRaises(error):
                Column(**kwargs)


class TestFormatValue(unittest.TestCase):
    def test_supported_values(self) -> None:
        expected = [(None, ""), (True, "true"), (False, "false"), (0, "0"), (-3, "-3"), (1.5, "1.5"), ("x", "x")]
        for value, text in expected:
            with self.subTest(value=value):
                self.assertEqual(format_value(value), text)

    def test_unsupported_values(self) -> None:
        for value in ([1], {"a": 1}, b"bytes", object()):
            with self.subTest(value=value), self.assertRaises(TypeError):
                format_value(value)  # type: ignore[arg-type]


class TestTruncate(unittest.TestCase):
    def test_no_limit_or_fits(self) -> None:
        self.assertEqual(truncate("hello", None), "hello")
        self.assertEqual(truncate("hello", 5), "hello")
        self.assertEqual(truncate("", 1), "")

    def test_cut_with_ellipsis(self) -> None:
        self.assertEqual(truncate("hello world", 8), "hello" + ELLIPSIS)
        self.assertEqual(truncate("hello", 4), "h" + ELLIPSIS)

    def test_cut_without_room_for_ellipsis(self) -> None:
        self.assertEqual(truncate("hello", 3), "hel")
        self.assertEqual(truncate("hello", 1), "h")

    def test_invalid_limit(self) -> None:
        with self.assertRaises(ValueError):
            truncate("hello", 0)


class TestEscapeCell(unittest.TestCase):
    def test_markdown_escapes_pipes(self) -> None:
        self.assertEqual(escape_cell("a|b", "markdown"), "a\\|b")
        self.assertEqual(escape_cell("a|b", "ascii"), "a|b")

    def test_whitespace_collapses(self) -> None:
        self.assertEqual(escape_cell("a\r\nb\nc\rd\te", "ascii"), "a b c d e")

    def test_control_characters_rejected(self) -> None:
        for text in ("a\x00b", "a\x1bb", "a\x7fb"):
            with self.subTest(text=text), self.assertRaises(ValueError):
                escape_cell(text, "markdown")

    def test_unknown_style(self) -> None:
        with self.assertRaises(ValueError):
            escape_cell("a", "html")


class TestRenderMarkdown(unittest.TestCase):
    def test_alignment(self) -> None:
        columns = [
            Column("name", header="Name"),
            Column("count", header="Count", align="right"),
            Column("ok", header="OK", align="center"),
        ]
        self.assertEqual(
            render_table(RECORDS, columns),
            "| Name  | Count |  OK   |\n"
            "| ----- | ----: | :---: |\n"
            "| beta  |     7 | true  |\n"
            "| alpha |    12 | false |\n",
        )

    def test_inferred_columns_are_sorted(self) -> None:
        self.assertEqual(
            render_table([{"b": 1}, {"a": 2}]),
            "| a   | b   |\n"
            "| --- | --- |\n"
            "|     | 1   |\n"
            "| 2   |     |\n",
        )

    def test_sort_by_is_stable(self) -> None:
        records = [{"k": "b", "v": 1}, {"k": "a", "v": 2}, {"k": "b", "v": 3}]
        output = render_table(records, [Column("k"), Column("v")], sort_by=["k"])
        self.assertEqual(
            output.splitlines()[2:],
            ["| a   | 2   |", "| b   | 1   |", "| b   | 3   |"],
        )

    def test_truncation_and_escaping(self) -> None:
        records = [{"text": "a|b\nlonger than ten"}]
        output = render_table(records, [Column("text", max_width=10)])
        self.assertEqual(output.splitlines()[2], "| a\\|b lon... |")

    def test_header_is_truncated(self) -> None:
        output = render_table([{"x": 1}], [Column("x", header="Extremely", max_width=4)])
        self.assertEqual(output.splitlines()[0], "| E... |")

    def test_no_records_renders_header_only(self) -> None:
        self.assertEqual(
            render_table([], [Column("name")]),
            "| name |\n| ---- |\n",
        )

    def test_empty_table(self) -> None:
        self.assertEqual(render_table([]), "")
        self.assertEqual(render_table([{}]), "")
        self.assertEqual(render_table(RECORDS, []), "")

    def test_deterministic(self) -> None:
        reordered = [{"ok": True, "count": 7, "name": "beta"}, {"ok": False, "name": "alpha", "count": 12}]
        self.assertEqual(render_table(RECORDS), render_table(reordered))


class TestRenderAscii(unittest.TestCase):
    def test_boxed_table(self) -> None:
        columns = [Column("name"), Column("count", align="right")]
        self.assertEqual(
            render_table(RECORDS, columns, style="ascii"),
            "+-------+-------+\n"
            "| name  | count |\n"
            "+-------+-------+\n"
            "| beta  |     7 |\n"
            "| alpha |    12 |\n"
            "+-------+-------+\n",
        )

    def test_pipes_are_not_escaped(self) -> None:
        output = render_table([{"a": "x|y"}], style="ascii")
        self.assertIn("| x|y |", output)

    def test_no_records(self) -> None:
        self.assertEqual(
            render_table([], [Column("a")], style="ascii"),
            "+---+\n| a |\n+---+\n",
        )


class TestRenderValidation(unittest.TestCase):
    def test_invalid_records(self) -> None:
        cases = [
            "not records",
            {"a": 1},
            None,
            [["a", 1]],
            [{1: "a"}],
        ]
        for records in cases:
            with self.subTest(records=records), self.assertRaises(TypeError):
                render_table(records)  # type: ignore[arg-type]

    def test_unsupported_value(self) -> None:
        with self.assertRaises(TypeError):
            render_table([{"a": [1, 2]}])  # type: ignore[list-item]

    def test_control_character_value(self) -> None:
        with self.assertRaises(ValueError):
            render_table([{"a": "bad\x00"}])

    def test_invalid_columns(self) -> None:
        with self.assertRaises(TypeError):
            render_table(RECORDS, ["name"])  # type: ignore[list-item]
        with self.assertRaises(TypeError):
            render_table(RECORDS, "name")  # type: ignore[arg-type]
        with self.assertRaises(ValueError):
            render_table(RECORDS, [Column("name"), Column("name")])

    def test_invalid_style(self) -> None:
        with self.assertRaises(ValueError):
            render_table(RECORDS, style="html")

    def test_invalid_sort_by(self) -> None:
        with self.assertRaises(ValueError):
            render_table(RECORDS, sort_by=["missing"])
        with self.assertRaises(TypeError):
            render_table(RECORDS, sort_by="name")


if __name__ == "__main__":
    unittest.main()
