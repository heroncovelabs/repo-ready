import dataclasses
import unittest

from repo_ready.d30b_table_align_135 import (
    ALIGNMENTS,
    STYLES,
    Column,
    escape_markdown_cell,
    format_cell,
    normalize_text,
    render_table,
    truncate_text,
)

NAME = Column("name", "Name")
QTY = Column("qty", "Qty", align="right")


class TestColumn(unittest.TestCase):
    def test_defaults(self) -> None:
        col = Column("k", "Header")
        self.assertEqual((col.align, col.max_width), ("left", None))

    def test_is_frozen(self) -> None:
        with self.assertRaises(dataclasses.FrozenInstanceError):
            NAME.header = "x"  # type: ignore[misc]

    def test_key_must_be_str(self) -> None:
        with self.assertRaises(TypeError):
            Column(1, "H")  # type: ignore[arg-type]

    def test_key_must_not_be_empty(self) -> None:
        with self.assertRaises(ValueError):
            Column("", "H")

    def test_header_must_be_str(self) -> None:
        with self.assertRaises(TypeError):
            Column("k", ["H"])  # type: ignore[arg-type]

    def test_header_must_not_be_blank(self) -> None:
        with self.assertRaises(ValueError):
            Column("k", "   ")

    def test_align_must_be_str(self) -> None:
        with self.assertRaises(TypeError):
            Column("k", "H", align=None)  # type: ignore[arg-type]

    def test_align_must_be_known(self) -> None:
        with self.assertRaises(ValueError):
            Column("k", "H", align="justify")

    def test_max_width_rejects_bool(self) -> None:
        with self.assertRaises(TypeError):
            Column("k", "H", max_width=True)  # type: ignore[arg-type]

    def test_max_width_rejects_float(self) -> None:
        with self.assertRaises(TypeError):
            Column("k", "H", max_width=4.0)  # type: ignore[arg-type]

    def test_max_width_must_be_positive(self) -> None:
        with self.assertRaises(ValueError):
            Column("k", "H", max_width=0)

    def test_max_width_one_is_accepted(self) -> None:
        self.assertEqual(Column("k", "H", max_width=1).max_width, 1)


class TestFormatCell(unittest.TestCase):
    def test_none_is_empty(self) -> None:
        self.assertEqual(format_cell(None), "")

    def test_bool_before_int(self) -> None:
        self.assertEqual(format_cell(True), "true")
        self.assertEqual(format_cell(False), "false")

    def test_int(self) -> None:
        self.assertEqual(format_cell(-42), "-42")

    def test_float_repr(self) -> None:
        self.assertEqual(format_cell(1.5), "1.5")

    def test_float_nan_rejected(self) -> None:
        with self.assertRaises(ValueError):
            format_cell(float("nan"))

    def test_float_infinity_rejected(self) -> None:
        with self.assertRaises(ValueError):
            format_cell(float("inf"))
        with self.assertRaises(ValueError):
            format_cell(float("-inf"))

    def test_large_int_formats_exactly(self) -> None:
        self.assertEqual(format_cell(10 ** 40), str(10 ** 40))

    def test_huge_int_gives_value_error_not_overflow(self) -> None:
        big = 10 ** 5000
        with self.assertRaises(ValueError) as ctx:
            format_cell(big)
        self.assertNotIsInstance(ctx.exception, OverflowError)

    def test_list_rejected(self) -> None:
        with self.assertRaises(TypeError):
            format_cell([1])

    def test_dict_rejected(self) -> None:
        with self.assertRaises(TypeError):
            format_cell({"a": 1})

    def test_control_characters_become_spaces(self) -> None:
        self.assertEqual(format_cell("a\tb\nc\x7f"), "a b c ")


class TestHelpers(unittest.TestCase):
    def test_normalize_text_rejects_non_str(self) -> None:
        with self.assertRaises(TypeError):
            normalize_text(b"x")  # type: ignore[arg-type]

    def test_truncate_fits_unchanged(self) -> None:
        self.assertEqual(truncate_text("abc", 3), "abc")

    def test_truncate_adds_ellipsis(self) -> None:
        self.assertEqual(truncate_text("abcdefgh", 6), "abc...")

    def test_truncate_width_three_is_plain_cut(self) -> None:
        self.assertEqual(truncate_text("abcdef", 3), "abc")

    def test_truncate_width_one(self) -> None:
        self.assertEqual(truncate_text("abcdef", 1), "a")

    def test_truncate_rejects_zero_width(self) -> None:
        with self.assertRaises(ValueError):
            truncate_text("abc", 0)

    def test_truncate_rejects_bool_width(self) -> None:
        with self.assertRaises(TypeError):
            truncate_text("abc", True)  # type: ignore[arg-type]

    def test_truncate_rejects_non_str_text(self) -> None:
        with self.assertRaises(TypeError):
            truncate_text(None, 3)  # type: ignore[arg-type]

    def test_markdown_escapes_pipe(self) -> None:
        self.assertEqual(escape_markdown_cell("a|b"), "a\\|b")

    def test_markdown_escapes_backslash_before_pipe(self) -> None:
        self.assertEqual(escape_markdown_cell("a\\|b"), "a\\\\\\|b")

    def test_markdown_newline_becomes_space(self) -> None:
        self.assertEqual(escape_markdown_cell("a\nb"), "a b")


class TestRenderAscii(unittest.TestCase):
    def test_basic_table(self) -> None:
        out = render_table([{"name": "alpha", "qty": 3}], [NAME, QTY])
        self.assertEqual(
            out,
            "\n".join(
                [
                    "+-------+-----+",
                    "| Name  | Qty |",
                    "+-------+-----+",
                    "| alpha |   3 |",
                    "+-------+-----+",
                ]
            ),
        )

    def test_empty_records_gives_header_only(self) -> None:
        out = render_table([], [NAME])
        self.assertEqual(out, "+------+\n| Name |\n+------+\n+------+")

    def test_no_trailing_newline(self) -> None:
        self.assertFalse(render_table([], [NAME]).endswith("\n"))

    def test_center_alignment_biases_left(self) -> None:
        col = Column("v", "V", align="center")
        out = render_table([{"v": "ab"}, {"v": "abcde"}], [col])
        self.assertIn("|  ab   |", out)

    def test_right_alignment(self) -> None:
        col = Column("v", "V", align="right")
        out = render_table([{"v": "x"}, {"v": "long"}], [col])
        self.assertIn("|    x |", out)

    def test_none_and_bool_cells(self) -> None:
        out = render_table([{"name": None, "qty": True}], [NAME, QTY])
        self.assertIn("|      | true |", out)

    def test_truncation_applied_per_column(self) -> None:
        col = Column("name", "Name", max_width=6)
        out = render_table([{"name": "abcdefghij"}], [col])
        self.assertIn("| abc... |", out)

    def test_control_characters_do_not_break_rows(self) -> None:
        out = render_table([{"name": "a\nb"}], [NAME])
        self.assertEqual(len(out.split("\n")), 5)


class TestRenderMarkdown(unittest.TestCase):
    def test_basic_markdown(self) -> None:
        out = render_table([{"name": "alpha", "qty": 3}], [NAME, QTY], style="markdown")
        self.assertEqual(
            out,
            "\n".join(
                [
                    "| Name  | Qty |",
                    "|:------|----:|",
                    "| alpha |   3 |",
                ]
            ),
        )

    def test_center_marker(self) -> None:
        col = Column("v", "V", align="center")
        out = render_table([{"v": "x"}], [col], style="markdown")
        self.assertEqual(out.split("\n")[1], "|:---:|")

    def test_minimum_width_three(self) -> None:
        col = Column("k", "A")
        out = render_table([{"k": "a"}], [col], style="markdown")
        self.assertEqual(out.split("\n"), ["| A   |", "|:----|", "| a   |"])

    def test_pipe_in_cell_is_escaped(self) -> None:
        out = render_table([{"name": "a|b"}], [NAME], style="markdown")
        self.assertIn("a\\|b", out)

    def test_header_pipe_is_escaped(self) -> None:
        out = render_table([], [Column("k", "a|b")], style="markdown")
        self.assertIn("a\\|b", out.split("\n")[0])

    def test_empty_records_markdown(self) -> None:
        out = render_table([], [NAME], style="markdown")
        self.assertEqual(out.split("\n"), ["| Name |", "|:-----|"])


class TestOrdering(unittest.TestCase):
    def test_input_order_by_default(self) -> None:
        out = render_table([{"name": "b", "qty": 1}, {"name": "a", "qty": 2}], [NAME, QTY])
        lines = out.split("\n")
        self.assertIn("| b", lines[3])
        self.assertIn("| a", lines[4])

    def test_sort_by_column(self) -> None:
        out = render_table(
            [{"name": "b", "qty": 1}, {"name": "a", "qty": 2}], [NAME, QTY], sort_by="name"
        )
        lines = out.split("\n")
        self.assertIn("| a", lines[3])
        self.assertIn("| b", lines[4])

    def test_ties_broken_by_full_row(self) -> None:
        records = [{"name": "x", "qty": 2}, {"name": "x", "qty": 1}]
        first = render_table(records, [NAME, QTY], sort_by="name")
        second = render_table(list(reversed(records)), [NAME, QTY], sort_by="name")
        self.assertEqual(first, second)

    def test_sort_by_unknown_column(self) -> None:
        with self.assertRaises(ValueError):
            render_table([], [NAME], sort_by="zzz")

    def test_sort_by_must_be_str(self) -> None:
        with self.assertRaises(TypeError):
            render_table([], [NAME], sort_by=1)  # type: ignore[arg-type]


class TestValidation(unittest.TestCase):
    def test_records_must_be_sequence(self) -> None:
        with self.assertRaises(TypeError):
            render_table({"name": "a"}, [NAME])  # type: ignore[arg-type]

    def test_records_must_not_be_str(self) -> None:
        with self.assertRaises(TypeError):
            render_table("abc", [NAME])  # type: ignore[arg-type]

    def test_record_must_be_mapping(self) -> None:
        with self.assertRaises(TypeError):
            render_table([["a"]], [NAME])  # type: ignore[list-item]

    def test_record_with_list_value_rejected(self) -> None:
        with self.assertRaises(TypeError):
            render_table([{"name": ["a"]}], [NAME])

    def test_record_key_must_be_str(self) -> None:
        with self.assertRaises(TypeError):
            render_table([{"name": "a", 1: "b"}], [NAME])

    def test_missing_key_rejected(self) -> None:
        with self.assertRaises(ValueError):
            render_table([{"qty": 1}], [NAME, QTY])

    def test_extra_key_rejected(self) -> None:
        with self.assertRaises(ValueError):
            render_table([{"name": "a", "qty": 1, "zzz": 2}], [NAME, QTY])

    def test_non_finite_float_rejected_in_table(self) -> None:
        with self.assertRaises(ValueError):
            render_table([{"name": float("nan")}], [NAME])

    def test_columns_must_be_sequence(self) -> None:
        with self.assertRaises(TypeError):
            render_table([], NAME)  # type: ignore[arg-type]

    def test_columns_must_not_be_empty(self) -> None:
        with self.assertRaises(ValueError):
            render_table([], [])

    def test_columns_must_be_column_objects(self) -> None:
        with self.assertRaises(TypeError):
            render_table([], ["name"])  # type: ignore[list-item]

    def test_duplicate_column_keys_rejected(self) -> None:
        with self.assertRaises(ValueError):
            render_table([], [NAME, Column("name", "Other")])

    def test_style_must_be_str(self) -> None:
        with self.assertRaises(TypeError):
            render_table([], [NAME], style=None)  # type: ignore[arg-type]

    def test_style_must_be_known(self) -> None:
        with self.assertRaises(ValueError):
            render_table([], [NAME], style="html")

    def test_constants(self) -> None:
        self.assertEqual(ALIGNMENTS, ("left", "right", "center"))
        self.assertEqual(STYLES, ("ascii", "markdown"))


if __name__ == "__main__":
    unittest.main()
