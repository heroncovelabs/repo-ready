import unittest

from repo_ready.d28f_table_align_115 import (
    Column,
    escape_cell,
    format_table,
    truncate_cell,
)

ROWS = [
    {"name": "python", "version": "3.10", "days": -49},
    {"name": "node", "version": "22", "days": 72},
]


class TestColumn(unittest.TestCase):
    def test_defaults(self) -> None:
        col = Column("name")
        self.assertEqual(col.header, "name")
        self.assertEqual(col.align, "left")
        self.assertIsNone(col.max_width)

    def test_title_overrides_header(self) -> None:
        self.assertEqual(Column("name", title="Dependency").header, "Dependency")

    def test_invalid_key(self) -> None:
        for bad in ("", "   ", 3):
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                Column(bad)  # type: ignore[arg-type]

    def test_invalid_title(self) -> None:
        with self.assertRaises(ValueError):
            Column("name", title=5)  # type: ignore[arg-type]

    def test_invalid_align(self) -> None:
        with self.assertRaises(ValueError):
            Column("name", align="justify")  # type: ignore[arg-type]

    def test_invalid_max_width(self) -> None:
        for bad in (0, -1, True, 2.5, "10"):
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                Column("name", max_width=bad)  # type: ignore[arg-type]

    def test_max_width_one_is_valid(self) -> None:
        self.assertEqual(Column("name", max_width=1).max_width, 1)


class TestEscapeAndTruncate(unittest.TestCase):
    def test_escape_pipe(self) -> None:
        self.assertEqual(escape_cell("a|b"), "a\\|b")

    def test_escape_newlines(self) -> None:
        self.assertEqual(escape_cell("a\nb\r\nc\rd"), "a b c d")

    def test_truncate_none_is_unlimited(self) -> None:
        self.assertEqual(truncate_cell("abcdefgh", None), "abcdefgh")

    def test_truncate_exact_fit_unchanged(self) -> None:
        self.assertEqual(truncate_cell("abcd", 4), "abcd")

    def test_truncate_with_ellipsis(self) -> None:
        self.assertEqual(truncate_cell("abcdefgh", 6), "abc...")

    def test_truncate_width_four_keeps_one_char(self) -> None:
        self.assertEqual(truncate_cell("abcdefgh", 4), "a...")

    def test_truncate_small_width_has_no_ellipsis(self) -> None:
        self.assertEqual(truncate_cell("abcdefgh", 3), "abc")
        self.assertEqual(truncate_cell("abcdefgh", 1), "a")

    def test_truncate_invalid_width(self) -> None:
        for bad in (0, -2, True, 1.5):
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                truncate_cell("abc", bad)  # type: ignore[arg-type]


class TestFormatTableMarkdown(unittest.TestCase):
    def test_basic_markdown(self) -> None:
        columns = [Column("name", title="Dependency"), Column("version"), Column("days", align="right")]
        out = format_table(ROWS, columns)
        self.assertEqual(
            out,
            "| Dependency | version | days |\n"
            "| ---------- | ------- | ---: |\n"
            "| python     | 3.10    |  -49 |\n"
            "| node       | 22      |   72 |\n",
        )

    def test_center_alignment(self) -> None:
        out = format_table([{"a": "x"}], [Column("a", align="center")])
        self.assertEqual(out, "| a |\n| :-: |\n| x |\n")

    def test_missing_and_none_values_are_empty(self) -> None:
        out = format_table([{"a": None}, {}], [Column("a")])
        self.assertEqual(out, "| a |\n| --- |\n|   |\n|   |\n")

    def test_bool_float_and_int_values(self) -> None:
        out = format_table([{"a": True, "b": 1.5, "c": 0}], [Column("a"), Column("b"), Column("c")])
        self.assertIn("| True | 1.5 | 0 |", out)

    def test_pipe_and_newline_escaped(self) -> None:
        out = format_table([{"a": "x|y\nz"}], [Column("a")])
        self.assertEqual(out, "| a      |\n| ------ |\n| x\\|y z |\n")

    def test_truncation_applied_per_column(self) -> None:
        out = format_table([{"a": "abcdefgh"}], [Column("a", max_width=6)])
        self.assertEqual(out, "| a      |\n| ------ |\n| abc... |\n")

    def test_truncation_never_splits_escaped_pipe(self) -> None:
        out = format_table([{"a": "a|bcdefgh"}], [Column("a", max_width=5)])
        self.assertEqual(out, "| a    |\n| ---- |\n| a... |\n")

    def test_right_aligned_word_in_numeric_column(self) -> None:
        out = format_table([{"n": "12"}, {"n": "abc"}], [Column("n", align="right")])
        self.assertEqual(out, "| n   |\n| --: |\n|  12 |\n| abc |\n")

    def test_last_record_is_truncated(self) -> None:
        out = format_table([{"a": "x"}, {"a": "abcdefgh"}], [Column("a", max_width=6)])
        self.assertEqual(out, "| a      |\n| ------ |\n| x      |\n| abc... |\n")

    def test_empty_string_cell(self) -> None:
        self.assertEqual(format_table([{"a": ""}], [Column("a")]), "| a |\n| --- |\n|   |\n")

    def test_valid_call_works_after_refused_one(self) -> None:
        with self.assertRaises(TypeError):
            format_table([{"a": [1]}], [Column("a")])
        self.assertEqual(format_table([{"a": "ok"}], [Column("a")]), "| a  |\n| --- |\n| ok |\n")

    def test_header_wider_than_cells(self) -> None:
        out = format_table([{"longheader": "1"}], [Column("longheader")])
        self.assertEqual(out, "| longheader |\n| ---------- |\n| 1          |\n")

    def test_empty_records_render_header_only(self) -> None:
        self.assertEqual(format_table([], [Column("a")]), "| a |\n| --- |\n")

    def test_generator_records(self) -> None:
        gen = ({"a": str(i)} for i in range(2))
        self.assertEqual(format_table(gen, [Column("a")]), "| a |\n| --- |\n| 0 |\n| 1 |\n")

    def test_record_order_preserved(self) -> None:
        out = format_table([{"a": "b"}, {"a": "a"}], [Column("a")])
        self.assertEqual(out.splitlines()[2:], ["| b |", "| a |"])

    def test_deterministic(self) -> None:
        columns = [Column("name"), Column("days", align="right")]
        self.assertEqual(format_table(ROWS, columns), format_table(list(ROWS), columns))


class TestFormatTableAscii(unittest.TestCase):
    def test_basic_ascii(self) -> None:
        out = format_table(ROWS[:1], [Column("name"), Column("days", align="right")], style="ascii")
        self.assertEqual(
            out,
            "+--------+------+\n"
            "| name   | days |\n"
            "+--------+------+\n"
            "| python |  -49 |\n"
            "+--------+------+\n",
        )

    def test_ascii_empty_records(self) -> None:
        self.assertEqual(format_table([], [Column("a")], style="ascii"), "+---+\n| a |\n+---+\n")

    def test_ascii_escapes_pipe_without_breaking_grid(self) -> None:
        out = format_table([{"a": "x|y"}], [Column("a")], style="ascii")
        self.assertEqual(out, "+------+\n| a    |\n+------+\n| x\\|y |\n+------+\n")


class TestFormatTableValidation(unittest.TestCase):
    def test_no_columns_raises(self) -> None:
        with self.assertRaises(ValueError):
            format_table(ROWS, [])

    def test_non_column_raises(self) -> None:
        with self.assertRaises(TypeError):
            format_table(ROWS, ["name"])  # type: ignore[list-item]

    def test_duplicate_keys_raise(self) -> None:
        with self.assertRaises(ValueError):
            format_table(ROWS, [Column("name"), Column("name", title="Again")])

    def test_unknown_style_raises(self) -> None:
        with self.assertRaises(ValueError):
            format_table(ROWS, [Column("name")], style="html")  # type: ignore[arg-type]

    def test_non_mapping_record_raises(self) -> None:
        with self.assertRaises(ValueError):
            format_table(["python"], [Column("name")])  # type: ignore[list-item]

    def test_unsupported_value_type_raises(self) -> None:
        for bad in ([1], {"x": 1}, object()):
            with self.subTest(bad=bad), self.assertRaises(TypeError):
                format_table([{"a": bad}], [Column("a")])

    def test_style_is_keyword_only(self) -> None:
        with self.assertRaises(TypeError):
            format_table(ROWS, [Column("name")], "ascii")  # type: ignore[misc]


if __name__ == "__main__":
    unittest.main()
