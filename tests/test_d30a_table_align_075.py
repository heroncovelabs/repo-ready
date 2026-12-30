import unittest
from dataclasses import FrozenInstanceError

from repo_ready.d30a_table_align_075 import (
    ALIGNMENTS,
    STYLES,
    Column,
    escape_cell,
    format_value,
    render_table,
)

COLS = [Column("name", "Name"), Column("count", "Count", align="right")]


class TestColumn(unittest.TestCase):
    def test_defaults(self) -> None:
        column = Column("k", "Header")
        self.assertEqual((column.align, column.max_width), ("left", None))

    def test_is_frozen(self) -> None:
        with self.assertRaises(FrozenInstanceError):
            Column("k", "H").key = "other"  # type: ignore[misc]

    def test_key_must_be_str(self) -> None:
        with self.assertRaises(TypeError):
            Column(1, "H")  # type: ignore[arg-type]

    def test_key_must_not_be_empty(self) -> None:
        with self.assertRaises(ValueError):
            Column("", "H")

    def test_header_must_be_str(self) -> None:
        with self.assertRaises(TypeError):
            Column("k", ["H"])  # type: ignore[arg-type]

    def test_header_must_not_be_empty(self) -> None:
        with self.assertRaises(ValueError):
            Column("k", "")

    def test_align_must_be_str(self) -> None:
        with self.assertRaises(TypeError):
            Column("k", "H", align=["left"])  # type: ignore[arg-type]

    def test_align_must_be_known(self) -> None:
        with self.assertRaises(ValueError):
            Column("k", "H", align="justify")

    def test_every_alignment_accepted(self) -> None:
        for align in ALIGNMENTS:
            with self.subTest(align=align):
                self.assertEqual(Column("k", "H", align=align).align, align)

    def test_max_width_none_is_accepted(self) -> None:
        self.assertIsNone(Column("k", "H", max_width=None).max_width)

    def test_max_width_must_be_int(self) -> None:
        with self.assertRaises(TypeError):
            Column("k", "H", max_width="10")  # type: ignore[arg-type]

    def test_max_width_rejects_bool(self) -> None:
        with self.assertRaises(TypeError):
            Column("k", "H", max_width=True)  # type: ignore[arg-type]

    def test_max_width_must_be_positive(self) -> None:
        for bad in (0, -1):
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                Column("k", "H", max_width=bad)

    def test_max_width_one_is_accepted(self) -> None:
        self.assertEqual(Column("k", "H", max_width=1).max_width, 1)


class TestFormatValue(unittest.TestCase):
    def test_none_is_empty(self) -> None:
        self.assertEqual(format_value(None), "")

    def test_str_passes_through(self) -> None:
        self.assertEqual(format_value("a|b"), "a|b")

    def test_bool_is_lowercase_word(self) -> None:
        self.assertEqual(format_value(True), "true")
        self.assertEqual(format_value(False), "false")

    def test_int_including_huge(self) -> None:
        self.assertEqual(format_value(0), "0")
        self.assertEqual(format_value(-7), "-7")
        self.assertEqual(format_value(10**30), "1" + "0" * 30)

    def test_finite_float(self) -> None:
        self.assertEqual(format_value(1.5), "1.5")

    def test_non_finite_float_raises(self) -> None:
        for bad in (float("nan"), float("inf"), float("-inf")):
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                format_value(bad)

    def test_unsupported_types_raise(self) -> None:
        for bad in ([1], {"a": 1}, b"x", object(), 1 + 2j):
            with self.subTest(bad=bad), self.assertRaises(TypeError):
                format_value(bad)


class TestEscapeCell(unittest.TestCase):
    def test_markdown_escapes_pipe_and_backslash(self) -> None:
        self.assertEqual(escape_cell("a|b\\c"), "a\\|b\\\\c")

    def test_markdown_line_breaks_become_spaces(self) -> None:
        self.assertEqual(escape_cell("a\nb\r\nc\td"), "a b  c d")

    def test_markdown_keeps_non_ascii(self) -> None:
        self.assertEqual(escape_cell("café"), "café")

    def test_ascii_replaces_non_ascii_and_controls(self) -> None:
        self.assertEqual(escape_cell("café\x01", style="ascii"), "caf??")

    def test_ascii_does_not_escape_pipe(self) -> None:
        self.assertEqual(escape_cell("a|b", style="ascii"), "a|b")

    def test_text_must_be_str(self) -> None:
        with self.assertRaises(TypeError):
            escape_cell(1)  # type: ignore[arg-type]

    def test_style_must_be_known(self) -> None:
        with self.assertRaises(ValueError):
            escape_cell("x", style="html")

    def test_styles_constant(self) -> None:
        self.assertEqual(STYLES, ("markdown", "ascii"))


class TestRenderMarkdown(unittest.TestCase):
    def test_happy_path_with_alignment(self) -> None:
        records = [{"name": "alpha", "count": 3}, {"name": "b", "count": 120}]
        self.assertEqual(
            render_table(records, COLS),
            "| Name  | Count |\n"
            "| :---- | ----: |\n"
            "| alpha |     3 |\n"
            "| b     |   120 |",
        )

    def test_center_alignment(self) -> None:
        columns = [Column("k", "Key", align="center")]
        self.assertEqual(
            render_table([{"k": "ab"}], columns),
            "| Key |\n| :-: |\n|  ab |",
        )

    def test_minimum_separator_width(self) -> None:
        self.assertEqual(
            render_table([{"k": "x"}], [Column("k", "a")]),
            "| a   |\n| :-- |\n| x   |",
        )

    def test_empty_records_render_header_only(self) -> None:
        self.assertEqual(render_table([], COLS), "| Name | Count |\n| :--- | ----: |")

    def test_generator_records(self) -> None:
        records = ({"name": n, "count": i} for i, n in enumerate(["x", "y"]))
        self.assertIn("| y ", render_table(records, COLS))

    def test_cell_escaping(self) -> None:
        output = render_table([{"name": "a|b", "count": None}], COLS)
        self.assertIn("| a\\|b ", output)

    def test_truncation_with_ellipsis(self) -> None:
        columns = [Column("k", "K", max_width=6)]
        output = render_table([{"k": "abcdefghij"}], columns)
        self.assertEqual(output.splitlines()[2], "| abc... |")

    def test_truncation_counts_escapes(self) -> None:
        columns = [Column("k", "K", max_width=5)]
        output = render_table([{"k": "a|b|c"}], columns)
        # "a\|b\|c" renders as pieces a, \|, b, \|, c; budget 2 keeps only "a".
        self.assertEqual(output.splitlines()[2], "| a... |")

    def test_truncation_below_ellipsis_width_hard_cuts(self) -> None:
        columns = [Column("k", "K", max_width=2)]
        output = render_table([{"k": "abcdef"}], columns)
        self.assertEqual(output.splitlines()[2], "| ab  |")

    def test_header_truncation(self) -> None:
        columns = [Column("k", "LongHeader", max_width=4)]
        self.assertEqual(render_table([], columns).splitlines()[0], "| L... |")

    def test_sort_by_orders_rows(self) -> None:
        records = [{"name": "b", "count": 1}, {"name": "a", "count": 2}]
        output = render_table(records, COLS, sort_by=["name"])
        self.assertEqual([line.split("|")[1].strip() for line in output.splitlines()[2:]], ["a", "b"])

    def test_sort_is_stable_and_deterministic(self) -> None:
        records = [{"name": "x", "count": 2}, {"name": "x", "count": 1}]
        forward = render_table(records, COLS, sort_by=("name",))
        backward = render_table(records[::-1], COLS, sort_by=("name",))
        self.assertEqual(forward.splitlines()[2].split("|")[2].strip(), "2")
        self.assertEqual(backward.splitlines()[2].split("|")[2].strip(), "1")

    def test_no_sort_keeps_input_order(self) -> None:
        records = [{"name": "b", "count": 1}, {"name": "a", "count": 2}]
        output = render_table(records, COLS)
        self.assertEqual([line.split("|")[1].strip() for line in output.splitlines()[2:]], ["b", "a"])

    def test_extra_record_keys_are_ignored(self) -> None:
        output = render_table([{"name": "a", "count": 1, "extra": 9}], COLS)
        self.assertNotIn("9", output)

    def test_no_trailing_newline(self) -> None:
        self.assertFalse(render_table([{"name": "a", "count": 1}], COLS).endswith("\n"))


class TestRenderAscii(unittest.TestCase):
    def test_box_table(self) -> None:
        records = [{"name": "alpha", "count": 3}, {"name": "b", "count": 120}]
        self.assertEqual(
            render_table(records, COLS, style="ascii"),
            "+-------+-------+\n"
            "| Name  | Count |\n"
            "+-------+-------+\n"
            "| alpha |     3 |\n"
            "| b     |   120 |\n"
            "+-------+-------+",
        )

    def test_empty_records_box(self) -> None:
        self.assertEqual(
            render_table([], COLS, style="ascii"),
            "+------+-------+\n| Name | Count |\n+------+-------+\n+------+-------+",
        )

    def test_pipe_not_escaped_in_ascii(self) -> None:
        output = render_table([{"name": "a|b", "count": 1}], COLS, style="ascii")
        self.assertIn("| a|b ", output)

    def test_non_ascii_replaced(self) -> None:
        output = render_table([{"name": "café", "count": 1}], COLS, style="ascii")
        self.assertIn("caf?", output)
        output.encode("ascii")

    def test_truncation_applies(self) -> None:
        columns = [Column("k", "K", max_width=5)]
        output = render_table([{"k": "abcdefgh"}], columns, style="ascii")
        self.assertEqual(output.splitlines()[3], "| ab... |")

    def test_centered_ascii(self) -> None:
        columns = [Column("k", "Key", align="center")]
        output = render_table([{"k": "x"}], columns, style="ascii")
        self.assertEqual(output.splitlines()[3], "|  x  |")
        self.assertEqual(len(output.splitlines()[3]), len(output.splitlines()[0]))


class TestRenderValidation(unittest.TestCase):
    def test_columns_must_not_be_empty(self) -> None:
        with self.assertRaises(ValueError):
            render_table([], [])

    def test_columns_must_be_a_sequence(self) -> None:
        for bad in ("name", b"x", {"name": 1}, 5, None):
            with self.subTest(bad=bad), self.assertRaises(TypeError):
                render_table([], bad)  # type: ignore[arg-type]

    def test_columns_must_hold_column_instances(self) -> None:
        with self.assertRaises(TypeError):
            render_table([], ["name"])  # type: ignore[list-item]

    def test_column_keys_must_be_unique(self) -> None:
        with self.assertRaises(ValueError):
            render_table([], [Column("k", "A"), Column("k", "B")])

    def test_records_must_be_iterable(self) -> None:
        for bad in ({"name": "a"}, "abc", b"abc", 3, None):
            with self.subTest(bad=bad), self.assertRaises(TypeError):
                render_table(bad, COLS)  # type: ignore[arg-type]

    def test_each_record_must_be_a_mapping(self) -> None:
        for bad in (["a", 1], ("a", 1), "a", None, 7):
            with self.subTest(bad=bad), self.assertRaises(TypeError):
                render_table([{"name": "a", "count": 1}, bad], COLS)  # type: ignore[list-item]

    def test_record_missing_column_key_raises(self) -> None:
        with self.assertRaises(ValueError):
            render_table([{"name": "a"}], COLS)

    def test_cell_value_wrong_type_raises(self) -> None:
        for bad in ([1], {"x": 1}, object()):
            with self.subTest(bad=bad), self.assertRaises(TypeError):
                render_table([{"name": bad, "count": 1}], COLS)

    def test_cell_nan_raises(self) -> None:
        with self.assertRaises(ValueError):
            render_table([{"name": "a", "count": float("nan")}], COLS)

    def test_cell_huge_int_is_formatted_not_converted(self) -> None:
        output = render_table([{"name": "a", "count": 10**40}], COLS)
        self.assertIn(str(10**40), output)

    def test_style_must_be_str(self) -> None:
        with self.assertRaises(TypeError):
            render_table([], COLS, style=["markdown"])  # type: ignore[arg-type]

    def test_style_must_be_known(self) -> None:
        with self.assertRaises(ValueError):
            render_table([], COLS, style="html")

    def test_sort_by_must_be_sequence_of_known_keys(self) -> None:
        with self.assertRaises(TypeError):
            render_table([], COLS, sort_by="name")
        with self.assertRaises(TypeError):
            render_table([], COLS, sort_by=[["name"]])  # type: ignore[list-item]
        with self.assertRaises(ValueError):
            render_table([], COLS, sort_by=["missing"])

    def test_sort_by_none_is_accepted(self) -> None:
        self.assertEqual(render_table([], COLS, sort_by=None), render_table([], COLS))


if __name__ == "__main__":
    unittest.main()
