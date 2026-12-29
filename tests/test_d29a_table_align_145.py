import unittest

from repo_ready.d29a_table_align_145 import (
    ALIGNMENTS,
    STYLES,
    Column,
    TableAlignError,
    escape_cell,
    format_cell,
    render_table,
    truncate_cell,
)


class TestColumn(unittest.TestCase):
    def test_defaults(self) -> None:
        column = Column("name", "Name")
        self.assertEqual(column.align, "left")
        self.assertIsNone(column.max_width)

    def test_rejects_bad_key_and_header(self) -> None:
        for key in ("", None, 3):
            with self.subTest(key=key):
                with self.assertRaises(TableAlignError):
                    Column(key, "H")  # type: ignore[arg-type]
        with self.assertRaises(TableAlignError):
            Column("k", None)  # type: ignore[arg-type]

    def test_rejects_bad_align(self) -> None:
        for align in ("justify", "", None, 1):
            with self.subTest(align=align):
                with self.assertRaises(TableAlignError):
                    Column("k", "H", align=align)  # type: ignore[arg-type]

    def test_rejects_bad_max_width(self) -> None:
        for width in (0, -1, True, 2.0, "3"):
            with self.subTest(width=width):
                with self.assertRaises(TableAlignError):
                    Column("k", "H", max_width=width)  # type: ignore[arg-type]

    def test_accepts_boundary_max_width(self) -> None:
        self.assertEqual(Column("k", "H", max_width=1).max_width, 1)

    def test_public_constants(self) -> None:
        self.assertEqual(ALIGNMENTS, ("left", "right", "center"))
        self.assertEqual(STYLES, ("markdown", "ascii"))


class TestFormatCell(unittest.TestCase):
    def test_none_is_empty(self) -> None:
        self.assertEqual(format_cell(None), "")

    def test_scalars(self) -> None:
        self.assertEqual(format_cell("txt"), "txt")
        self.assertEqual(format_cell(0), "0")
        self.assertEqual(format_cell(-7), "-7")
        self.assertEqual(format_cell(1.5), "1.5")
        self.assertEqual(format_cell(True), "true")
        self.assertEqual(format_cell(False), "false")

    def test_non_finite_float_rejected(self) -> None:
        for value in (float("nan"), float("inf"), float("-inf")):
            with self.subTest(value=value):
                with self.assertRaises(TableAlignError):
                    format_cell(value)

    def test_huge_int_rejected_cleanly(self) -> None:
        with self.assertRaises(TableAlignError):
            format_cell(10**5000)

    def test_unsupported_types_rejected(self) -> None:
        for value in ([1], {"a": 1}, (1,), b"x", object()):
            with self.subTest(value=value):
                with self.assertRaises(TypeError):
                    format_cell(value)


class TestEscapeCell(unittest.TestCase):
    def test_markdown_escapes_pipe_and_backslash(self) -> None:
        self.assertEqual(escape_cell("a|b\\c", "markdown"), "a\\|b\\\\c")

    def test_markdown_flattens_line_breaks(self) -> None:
        self.assertEqual(escape_cell("a\r\nb\tc", "markdown"), "a  b c")

    def test_ascii_replaces_non_ascii(self) -> None:
        self.assertEqual(escape_cell("café ✓", "ascii"), "caf? ?")

    def test_ascii_keeps_pipes(self) -> None:
        self.assertEqual(escape_cell("a|b", "ascii"), "a|b")

    def test_rejects_bad_arguments(self) -> None:
        with self.assertRaises(TypeError):
            escape_cell(b"x", "markdown")  # type: ignore[arg-type]
        with self.assertRaises(TypeError):
            escape_cell("x", None)  # type: ignore[arg-type]
        with self.assertRaises(TableAlignError):
            escape_cell("x", "html")


class TestTruncateCell(unittest.TestCase):
    def test_none_keeps_text(self) -> None:
        self.assertEqual(truncate_cell("abcdefgh", None), "abcdefgh")

    def test_text_within_width_is_unchanged(self) -> None:
        self.assertEqual(truncate_cell("abc", 3), "abc")

    def test_truncates_with_ellipsis(self) -> None:
        self.assertEqual(truncate_cell("abcdefgh", 6), "abc...")

    def test_width_boundaries(self) -> None:
        self.assertEqual(truncate_cell("abcdefgh", 1), "a")
        self.assertEqual(truncate_cell("abcdefgh", 3), "abc")
        self.assertEqual(truncate_cell("abcdefgh", 4), "a...")

    def test_rendered_width_includes_escapes(self) -> None:
        result = truncate_cell("a|bcdef", 6, "markdown")
        self.assertEqual(len(result), 6)
        self.assertEqual(result, "a\\|...")

    def test_rejects_bad_width(self) -> None:
        for width in (0, -2, True, 1.0):
            with self.subTest(width=width):
                with self.assertRaises(TableAlignError):
                    truncate_cell("abc", width)  # type: ignore[arg-type]


class TestRenderTableMarkdown(unittest.TestCase):
    def test_happy_path(self) -> None:
        cols = [Column("name", "Name"), Column("score", "Score", "right")]
        recs = [{"name": "alpha", "score": 94}, {"name": "b", "score": 7}]
        self.assertEqual(
            render_table(recs, cols),
            "| Name  | Score |\n"
            "| :---- | ----: |\n"
            "| alpha |    94 |\n"
            "| b     |     7 |\n",
        )

    def test_center_alignment_and_none(self) -> None:
        cols = [Column("k", "Key", "center")]
        out = render_table([{"k": None}, {"k": "xy"}], cols)
        self.assertEqual(
            out,
            "| Key |\n| :-: |\n|     |\n|  xy |\n",
        )

    def test_empty_records_render_header_only(self) -> None:
        cols = [Column("a", "A"), Column("b", "Bee")]
        self.assertEqual(render_table([], cols), "| A   | Bee |\n| :-- | :-- |\n")

    def test_tuple_inputs_and_bool_values(self) -> None:
        cols = (Column("ok", "OK"),)
        self.assertEqual(render_table(({"ok": True},), cols), "| OK   |\n| :--- |\n| true |\n")

    def test_truncation_applies_to_header_and_cells(self) -> None:
        cols = [Column("v", "Very long header", max_width=6)]
        out = render_table([{"v": "abcdefghij"}], cols)
        self.assertEqual(out, "| Ver... |\n| :----- |\n| abc... |\n")

    def test_escaping_keeps_row_shape(self) -> None:
        cols = [Column("v", "V")]
        out = render_table([{"v": "x|y"}], cols)
        self.assertIn("| x\\|y |", out)
        self.assertEqual(len(out.splitlines()), 3)

    def test_sort_by_is_stable(self) -> None:
        cols = [Column("k", "K"), Column("id", "ID")]
        recs = [
            {"k": "b", "id": 1},
            {"k": "a", "id": 2},
            {"k": "b", "id": 3},
            {"k": "a", "id": 4},
        ]
        out = render_table(recs, cols, sort_by="k")
        ids = [line.split("|")[2].strip() for line in out.splitlines()[2:]]
        self.assertEqual(ids, ["2", "4", "1", "3"])

    def test_input_order_kept_without_sort(self) -> None:
        cols = [Column("k", "K")]
        out = render_table([{"k": "z"}, {"k": "a"}], cols)
        self.assertEqual(out.splitlines()[2:], ["| z   |", "| a   |"])

    def test_extra_keys_are_ignored(self) -> None:
        cols = [Column("k", "K")]
        self.assertEqual(
            render_table([{"k": "a", "other": object()}], cols),
            render_table([{"k": "a"}], cols),
        )

    def test_deterministic(self) -> None:
        cols = [Column("k", "K", "right", max_width=5)]
        recs = [{"k": 1.25}, {"k": "longer text"}]
        self.assertEqual(render_table(recs, cols), render_table(recs, cols))


class TestRenderTableAscii(unittest.TestCase):
    def test_happy_path(self) -> None:
        cols = [Column("name", "Name"), Column("n", "N", "right")]
        out = render_table([{"name": "ab", "n": 5}], cols, style="ascii")
        self.assertEqual(
            out,
            "+------+-----+\n"
            "| Name |   N |\n"
            "+------+-----+\n"
            "| ab   |   5 |\n"
            "+------+-----+\n",
        )

    def test_output_is_ascii(self) -> None:
        out = render_table([{"k": "café"}], [Column("k", "K")], style="ascii")
        self.assertTrue(out.isascii())

    def test_empty_records(self) -> None:
        out = render_table([], [Column("k", "K")], style="ascii")
        self.assertEqual(out, "+-----+\n| K   |\n+-----+\n+-----+\n")

    def test_truncation(self) -> None:
        cols = [Column("k", "K", max_width=4)]
        out = render_table([{"k": "abcdef"}], cols, style="ascii")
        self.assertIn("| a... |", out)


class TestRenderTableValidation(unittest.TestCase):
    def setUp(self) -> None:
        self.cols = [Column("k", "K")]

    def test_rejects_non_sequence_records(self) -> None:
        for records in ("abc", b"x", {"k": "a"}, None, 3):
            with self.subTest(records=records):
                with self.assertRaises(TypeError):
                    render_table(records, self.cols)  # type: ignore[arg-type]

    def test_rejects_non_mapping_record(self) -> None:
        for record in (["a"], "a", None, 1):
            with self.subTest(record=record):
                with self.assertRaises(TypeError):
                    render_table([record], self.cols)  # type: ignore[list-item]

    def test_rejects_non_string_record_key_even_if_unused(self) -> None:
        with self.assertRaises(TypeError):
            render_table([{"k": "a", 1: "extra"}], self.cols)  # type: ignore[dict-item]

    def test_rejects_list_key_without_hashing_error(self) -> None:
        record = {"k": "a"}
        with self.assertRaises(TypeError):
            render_table([record, {"k": "b", ("x",): 1}], self.cols)  # type: ignore[dict-item]

    def test_rejects_missing_column_key(self) -> None:
        with self.assertRaises(TableAlignError):
            render_table([{"other": "a"}], self.cols)

    def test_rejects_unsupported_value_type(self) -> None:
        with self.assertRaises(TypeError):
            render_table([{"k": ["list"]}], self.cols)

    def test_rejects_non_finite_float_cell(self) -> None:
        with self.assertRaises(TableAlignError):
            render_table([{"k": float("nan")}], self.cols)

    def test_rejects_huge_int_cell(self) -> None:
        with self.assertRaises(TableAlignError):
            render_table([{"k": 10**5000}], self.cols)

    def test_rejects_bad_columns(self) -> None:
        for columns in ([], (), "k", None, [("k", "K")]):
            with self.subTest(columns=columns):
                with self.assertRaises((TypeError, TableAlignError)):
                    render_table([], columns)  # type: ignore[arg-type]

    def test_rejects_duplicate_column_keys(self) -> None:
        with self.assertRaises(TableAlignError):
            render_table([], [Column("k", "A"), Column("k", "B")])

    def test_rejects_bad_style(self) -> None:
        with self.assertRaises(TableAlignError):
            render_table([], self.cols, style="html")
        with self.assertRaises(TypeError):
            render_table([], self.cols, style=None)  # type: ignore[arg-type]

    def test_rejects_bad_sort_by(self) -> None:
        for sort_by in ("missing", 0, ["k"]):
            with self.subTest(sort_by=sort_by):
                with self.assertRaises(TableAlignError):
                    render_table([], self.cols, sort_by=sort_by)  # type: ignore[arg-type]


if __name__ == "__main__":
    unittest.main()
