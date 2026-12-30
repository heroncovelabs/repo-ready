import unittest

from repo_ready.d30a_table_align_085 import (
    Align,
    Column,
    escape_cell,
    format_cell,
    render_ascii_table,
    render_markdown_table,
)

COLS = [Column("name", "Name"), Column("score", "Score", Align.RIGHT)]


class TestColumn(unittest.TestCase):
    def test_defaults(self) -> None:
        col = Column("k", "H")
        self.assertIs(col.align, Align.LEFT)
        self.assertIsNone(col.max_width)

    def test_rejects_empty_key(self) -> None:
        with self.assertRaises(ValueError):
            Column("", "H")

    def test_rejects_non_str_key(self) -> None:
        with self.assertRaises(ValueError):
            Column(1, "H")  # type: ignore[arg-type]

    def test_rejects_non_str_header(self) -> None:
        with self.assertRaises(TypeError):
            Column("k", None)  # type: ignore[arg-type]

    def test_rejects_non_align(self) -> None:
        with self.assertRaises(TypeError):
            Column("k", "H", "left")  # type: ignore[arg-type]

    def test_rejects_bool_max_width(self) -> None:
        with self.assertRaises(TypeError):
            Column("k", "H", max_width=True)  # type: ignore[arg-type]

    def test_rejects_float_max_width(self) -> None:
        with self.assertRaises(TypeError):
            Column("k", "H", max_width=5.0)  # type: ignore[arg-type]

    def test_rejects_zero_max_width(self) -> None:
        with self.assertRaises(ValueError):
            Column("k", "H", max_width=0)


class TestFormatCell(unittest.TestCase):
    def test_none_is_empty(self) -> None:
        self.assertEqual(format_cell(None), "")

    def test_bool(self) -> None:
        self.assertEqual(format_cell(True), "true")
        self.assertEqual(format_cell(False), "false")

    def test_int_and_str(self) -> None:
        self.assertEqual(format_cell(-7), "-7")
        self.assertEqual(format_cell("x"), "x")
        self.assertEqual(format_cell(""), "")

    def test_float_uses_repr(self) -> None:
        self.assertEqual(format_cell(1.5), "1.5")

    def test_rejects_nan(self) -> None:
        with self.assertRaises(ValueError):
            format_cell(float("nan"))

    def test_rejects_infinity(self) -> None:
        with self.assertRaises(ValueError):
            format_cell(float("inf"))
        with self.assertRaises(ValueError):
            format_cell(float("-inf"))

    def test_rejects_huge_int(self) -> None:
        with self.assertRaises(ValueError):
            format_cell(10 ** 5000)

    def test_rejects_list(self) -> None:
        with self.assertRaises(TypeError):
            format_cell([1])

    def test_rejects_dict(self) -> None:
        with self.assertRaises(TypeError):
            format_cell({"a": 1})

    def test_rejects_bytes(self) -> None:
        with self.assertRaises(TypeError):
            format_cell(b"x")


class TestEscapeCell(unittest.TestCase):
    def test_markdown_pipe_and_backslash(self) -> None:
        self.assertEqual(escape_cell("a|b\\c", "markdown"), "a\\|b\\\\c")

    def test_whitespace_controls_become_space(self) -> None:
        self.assertEqual(escape_cell("a\nb\rc\td", "markdown"), "a b c d")

    def test_other_control_rejected(self) -> None:
        for text in ("\x00", "\x1b", "\x7f"):
            with self.subTest(text=repr(text)):
                with self.assertRaises(ValueError):
                    escape_cell(text, "ascii")

    def test_ascii_escapes_non_ascii_bmp(self) -> None:
        self.assertEqual(escape_cell("é", "ascii"), "\\u00E9")

    def test_ascii_escapes_non_bmp(self) -> None:
        self.assertEqual(escape_cell("\U0001F600", "ascii"), "\\U0001F600")

    def test_markdown_keeps_non_ascii(self) -> None:
        self.assertEqual(escape_cell("é", "markdown"), "é")

    def test_rejects_unknown_style(self) -> None:
        with self.assertRaises(ValueError):
            escape_cell("x", "html")

    def test_rejects_non_str(self) -> None:
        with self.assertRaises(TypeError):
            escape_cell(1, "ascii")  # type: ignore[arg-type]


class TestMarkdownTable(unittest.TestCase):
    def test_happy_path(self) -> None:
        out = render_markdown_table(COLS, [{"name": "alpha", "score": 94}])
        self.assertEqual(
            out,
            "| Name  | Score |\n"
            "| :---- | ----: |\n"
            "| alpha |    94 |",
        )

    def test_alignment_markers(self) -> None:
        cols = [
            Column("a", "A", Align.LEFT),
            Column("b", "B", Align.RIGHT),
            Column("c", "C", Align.CENTER),
        ]
        sep = render_markdown_table(cols, []).split("\n")[1]
        self.assertEqual(sep, "| :-- | --: | :-: |")

    def test_center_alignment_padding(self) -> None:
        cols = [Column("a", "Hdr", Align.CENTER)]
        out = render_markdown_table(cols, [{"a": "x"}])
        self.assertEqual(out.split("\n")[2], "|  x  |")

    def test_empty_rows_renders_header_only(self) -> None:
        out = render_markdown_table(COLS, [])
        self.assertEqual(out.count("\n"), 1)
        self.assertTrue(out.startswith("| Name | Score |"))

    def test_pipe_escaped_in_cell(self) -> None:
        out = render_markdown_table(COLS, [{"name": "a|b", "score": None}])
        self.assertIn("a\\|b", out)

    def test_none_and_bool_cells(self) -> None:
        out = render_markdown_table(COLS, [{"name": None, "score": False}])
        self.assertEqual(out.split("\n")[2], "|      | false |")

    def test_no_trailing_newline(self) -> None:
        self.assertFalse(render_markdown_table(COLS, []).endswith("\n"))

    def test_deterministic(self) -> None:
        rows = [{"name": "b", "score": 1}, {"name": "a", "score": 2}]
        self.assertEqual(
            render_markdown_table(COLS, rows), render_markdown_table(COLS, rows)
        )


class TestAsciiTable(unittest.TestCase):
    def test_happy_path(self) -> None:
        out = render_ascii_table(COLS, [{"name": "alpha", "score": 94}])
        self.assertEqual(
            out,
            "+-------+-------+\n"
            "| Name  | Score |\n"
            "+-------+-------+\n"
            "| alpha |    94 |\n"
            "+-------+-------+",
        )

    def test_header_only_when_no_rows(self) -> None:
        out = render_ascii_table(COLS, [])
        self.assertEqual(len(out.split("\n")), 4)

    def test_width_follows_longest_cell(self) -> None:
        out = render_ascii_table([Column("a", "A")], [{"a": "wider-cell"}])
        self.assertEqual(out.split("\n")[0], "+" + "-" * 12 + "+")

    def test_non_ascii_escaped_so_output_is_ascii(self) -> None:
        out = render_ascii_table([Column("a", "A")], [{"a": "é"}])
        self.assertTrue(out.isascii())
        self.assertIn("\\u00E9", out)

    def test_center_and_right(self) -> None:
        cols = [Column("a", "Wide Header", Align.RIGHT)]
        out = render_ascii_table(cols, [{"a": 1}])
        self.assertEqual(out.split("\n")[3], "|           1 |")


class TestTruncation(unittest.TestCase):
    def test_truncates_with_ellipsis(self) -> None:
        cols = [Column("a", "A", max_width=6)]
        out = render_markdown_table(cols, [{"a": "abcdefgh"}])
        self.assertEqual(out.split("\n")[2], "| abc... |")

    def test_exact_fit_not_truncated(self) -> None:
        cols = [Column("a", "A", max_width=4)]
        out = render_markdown_table(cols, [{"a": "abcd"}])
        self.assertIn("abcd", out)

    def test_width_below_ellipsis_cuts_plainly(self) -> None:
        cols = [Column("a", "A", max_width=2)]
        out = render_ascii_table(cols, [{"a": "abcdef"}])
        self.assertIn("| ab |", out)

    def test_width_three_cuts_plainly(self) -> None:
        cols = [Column("a", "A", max_width=3)]
        out = render_ascii_table(cols, [{"a": "abcdef"}])
        self.assertIn("| abc |", out)

    def test_width_one(self) -> None:
        cols = [Column("a", "A", max_width=1)]
        out = render_ascii_table(cols, [{"a": "xyz"}])
        self.assertIn("| x |", out)

    def test_ascii_escape_never_split(self) -> None:
        cols = [Column("a", "A", max_width=10)]
        out = render_ascii_table(cols, [{"a": "éé"}])
        self.assertIn("| \\u00E9... |", out)
        cols = [Column("a", "A", max_width=5)]
        out = render_ascii_table(cols, [{"a": "éé"}])
        self.assertIn("| ... |", out)

    def test_markdown_pipe_escape_never_split(self) -> None:
        cols = [Column("a", "A", max_width=5)]
        out = render_markdown_table(cols, [{"a": "a|bcdef"}])
        self.assertIn("| a... |", out)
        cols = [Column("a", "A", max_width=6)]
        out = render_markdown_table(cols, [{"a": "a|bcdef"}])
        self.assertIn("| a\\|... |", out)


class TestOrderingAndValidation(unittest.TestCase):
    def test_sort_by_is_stable(self) -> None:
        rows = [
            {"name": "b", "score": 1},
            {"name": "a", "score": 2},
            {"name": "b", "score": 3},
        ]
        out = render_markdown_table(COLS, rows, sort_by="name").split("\n")
        self.assertEqual([r.split("|")[1].strip() for r in out[2:]], ["a", "b", "b"])
        self.assertEqual([r.split("|")[2].strip() for r in out[2:]], ["2", "1", "3"])

    def test_no_sort_keeps_input_order(self) -> None:
        rows = [{"name": "b", "score": 1}, {"name": "a", "score": 2}]
        out = render_ascii_table(COLS, rows).split("\n")
        self.assertIn("| b", out[3])

    def test_sort_by_unknown_key(self) -> None:
        with self.assertRaises(ValueError):
            render_markdown_table(COLS, [], sort_by="missing")

    def test_sort_by_non_str(self) -> None:
        with self.assertRaises(TypeError):
            render_markdown_table(COLS, [], sort_by=0)  # type: ignore[arg-type]

    def test_empty_columns_rejected(self) -> None:
        with self.assertRaises(ValueError):
            render_markdown_table([], [])

    def test_columns_must_be_sequence(self) -> None:
        with self.assertRaises(TypeError):
            render_ascii_table("ab", [])  # type: ignore[arg-type]
        with self.assertRaises(TypeError):
            render_ascii_table(None, [])  # type: ignore[arg-type]

    def test_column_entries_must_be_column(self) -> None:
        with self.assertRaises(TypeError):
            render_ascii_table([("a", "A")], [])  # type: ignore[list-item]

    def test_duplicate_column_keys(self) -> None:
        with self.assertRaises(ValueError):
            render_ascii_table([Column("a", "A"), Column("a", "B")], [])

    def test_rows_must_be_sequence(self) -> None:
        with self.assertRaises(TypeError):
            render_ascii_table(COLS, None)  # type: ignore[arg-type]
        with self.assertRaises(TypeError):
            render_ascii_table(COLS, {"name": "a"})  # type: ignore[arg-type]

    def test_row_must_be_mapping(self) -> None:
        with self.assertRaises(TypeError):
            render_ascii_table(COLS, [["a", 1]])  # type: ignore[list-item]

    def test_row_missing_key(self) -> None:
        with self.assertRaises(ValueError):
            render_ascii_table(COLS, [{"name": "a"}])

    def test_row_extra_key_rejected(self) -> None:
        with self.assertRaises(ValueError):
            render_ascii_table(COLS, [{"name": "a", "score": 1, "junk": 2}])

    def test_row_with_non_str_key_rejected(self) -> None:
        with self.assertRaises(ValueError):
            render_ascii_table(COLS, [{"name": "a", "score": 1, 3: "x"}])

    def test_extra_key_rejected_even_when_unused(self) -> None:
        with self.assertRaises(ValueError):
            render_markdown_table(COLS, [{"name": "a", "score": 1, "zz": None}])

    def test_cell_type_rejected(self) -> None:
        with self.assertRaises(TypeError):
            render_ascii_table(COLS, [{"name": ["x"], "score": 1}])

    def test_cell_nan_rejected(self) -> None:
        with self.assertRaises(ValueError):
            render_ascii_table(COLS, [{"name": "a", "score": float("nan")}])

    def test_cell_control_char_rejected(self) -> None:
        with self.assertRaises(ValueError):
            render_markdown_table(COLS, [{"name": "a\x01", "score": 1}])

    def test_header_control_char_rejected(self) -> None:
        with self.assertRaises(ValueError):
            render_markdown_table([Column("a", "A\x07")], [])

    def test_unknown_style_path_not_reachable_publicly(self) -> None:
        # Public renderers always pick a fixed style; invalid styles only
        # reach escape_cell, which rejects them.
        with self.assertRaises(ValueError):
            escape_cell("x", "")


if __name__ == "__main__":
    unittest.main()
