import math
import unittest
from dataclasses import FrozenInstanceError

from repo_ready.d30b_table_align_115 import (
    Column,
    escape_markdown_cell,
    format_cell,
    render_table,
    truncate_text,
)

NAME = Column("name", "Name")
QTY = Column("qty", "Qty", align="right")


class TestColumn(unittest.TestCase):
    def test_defaults(self) -> None:
        col = Column("k", "H")
        self.assertEqual((col.align, col.max_width), ("left", None))

    def test_frozen(self) -> None:
        with self.assertRaises(FrozenInstanceError):
            NAME.key = "other"  # type: ignore[misc]

    def test_key_must_be_str(self) -> None:
        with self.assertRaises(TypeError):
            Column(1, "H")  # type: ignore[arg-type]

    def test_key_must_not_be_empty(self) -> None:
        with self.assertRaises(ValueError):
            Column("", "H")

    def test_header_must_be_str(self) -> None:
        with self.assertRaises(TypeError):
            Column("k", ["H"])  # type: ignore[arg-type]

    def test_align_must_be_str(self) -> None:
        with self.assertRaises(TypeError):
            Column("k", "H", align=["left"])  # type: ignore[arg-type]

    def test_align_must_be_known(self) -> None:
        with self.assertRaises(ValueError):
            Column("k", "H", align="justify")  # type: ignore[arg-type]

    def test_max_width_rejects_bool(self) -> None:
        with self.assertRaises(TypeError):
            Column("k", "H", max_width=True)  # type: ignore[arg-type]

    def test_max_width_rejects_float(self) -> None:
        with self.assertRaises(TypeError):
            Column("k", "H", max_width=3.0)  # type: ignore[arg-type]

    def test_max_width_must_be_positive(self) -> None:
        with self.assertRaises(ValueError):
            Column("k", "H", max_width=0)


class TestFormatCell(unittest.TestCase):
    def test_scalar_types(self) -> None:
        self.assertEqual(format_cell(None), "")
        self.assertEqual(format_cell(True), "true")
        self.assertEqual(format_cell(False), "false")
        self.assertEqual(format_cell(-12), "-12")
        self.assertEqual(format_cell(1.5), "1.5")
        self.assertEqual(format_cell("text"), "text")

    def test_flattens_control_characters(self) -> None:
        self.assertEqual(format_cell("a\nb\tc\rd\x7fe"), "a b c d e")

    def test_huge_int_is_text_not_overflow(self) -> None:
        big = 10**400
        self.assertEqual(format_cell(big), str(big))

    def test_rejects_non_finite_float(self) -> None:
        for value in (math.nan, math.inf, -math.inf):
            with self.subTest(value=value), self.assertRaises(ValueError):
                format_cell(value)

    def test_rejects_unsupported_type(self) -> None:
        for value in ([1], {"a": 1}, object()):
            with self.subTest(value=value), self.assertRaises(TypeError):
                format_cell(value)


class TestTruncateText(unittest.TestCase):
    def test_none_keeps_text(self) -> None:
        self.assertEqual(truncate_text("abcdef", None), "abcdef")

    def test_fits_unchanged(self) -> None:
        self.assertEqual(truncate_text("abc", 3), "abc")

    def test_ellipsis_when_room(self) -> None:
        self.assertEqual(truncate_text("abcdefgh", 6), "abc...")
        self.assertEqual(truncate_text("abcdefgh", 4), "a...")

    def test_no_ellipsis_when_too_narrow(self) -> None:
        self.assertEqual(truncate_text("abcdefgh", 3), "abc")
        self.assertEqual(truncate_text("abcdefgh", 1), "a")

    def test_rejects_bad_text(self) -> None:
        with self.assertRaises(TypeError):
            truncate_text(None, 3)  # type: ignore[arg-type]

    def test_rejects_bad_width(self) -> None:
        with self.assertRaises(TypeError):
            truncate_text("abc", "3")  # type: ignore[arg-type]
        with self.assertRaises(ValueError):
            truncate_text("abc", 0)


class TestEscapeMarkdownCell(unittest.TestCase):
    def test_escapes_pipe_and_backslash(self) -> None:
        self.assertEqual(escape_markdown_cell("a|b"), "a\\|b")
        self.assertEqual(escape_markdown_cell("a\\b"), "a\\\\b")
        self.assertEqual(escape_markdown_cell("\\|"), "\\\\\\|")

    def test_rejects_non_str(self) -> None:
        with self.assertRaises(TypeError):
            escape_markdown_cell(1)  # type: ignore[arg-type]


class TestRenderAscii(unittest.TestCase):
    def test_happy_path_with_alignment(self) -> None:
        records = [{"name": "alpha", "qty": 3}, {"name": "b", "qty": 120}]
        out = render_table(records, [NAME, QTY])
        self.assertEqual(
            out,
            "\n".join(
                [
                    "+-------+-----+",
                    "| Name  | Qty |",
                    "+-------+-----+",
                    "| alpha |   3 |",
                    "| b     | 120 |",
                    "+-------+-----+",
                ]
            ),
        )

    def test_center_alignment(self) -> None:
        out = render_table([{"k": "ab"}], [Column("k", "K", align="center")])
        self.assertEqual(out.splitlines()[3], "| ab |")
        out = render_table([{"k": "a"}], [Column("k", "Hello", align="center")])
        self.assertEqual(out.splitlines()[3], "|   a   |")

    def test_empty_records_render_header_only(self) -> None:
        out = render_table([], [NAME])
        self.assertEqual(out, "+------+\n| Name |\n+------+\n+------+")

    def test_no_trailing_newline_or_trailing_spaces(self) -> None:
        out = render_table([{"name": "x", "qty": 1}], [NAME, QTY])
        self.assertFalse(out.endswith("\n"))
        self.assertTrue(all(line == line.rstrip() for line in out.split("\n")))

    def test_missing_value_renders_empty(self) -> None:
        out = render_table([{"name": None, "qty": True}], [NAME, QTY])
        self.assertIn("|      | true |", out)

    def test_max_width_truncates_cells(self) -> None:
        col = Column("name", "Name", max_width=6)
        out = render_table([{"name": "abcdefghij"}], [col])
        self.assertIn("| abc... |", out)

    def test_sort_by_orders_rows_stably(self) -> None:
        records = [
            {"name": "b", "qty": 1},
            {"name": "a", "qty": 2},
            {"name": "b", "qty": 3},
        ]
        out = render_table(records, [NAME, QTY], sort_by="name")
        body = out.splitlines()[3:-1]
        self.assertEqual([line.split("|")[2].strip() for line in body], ["2", "1", "3"])

    def test_same_input_same_output(self) -> None:
        records = [{"name": "z", "qty": 1}, {"name": "a", "qty": 2}]
        self.assertEqual(
            render_table(records, [NAME, QTY], sort_by="name"),
            render_table(records, [NAME, QTY], sort_by="name"),
        )

    def test_tuple_inputs_accepted(self) -> None:
        out = render_table(({"name": "x", "qty": 1},), (NAME, QTY))
        self.assertIn("| x", out)

    def test_control_characters_stay_on_one_line(self) -> None:
        out = render_table([{"name": "a\nb"}], [NAME])
        self.assertEqual(len(out.splitlines()), 5)

    def test_empty_header_and_no_rows(self) -> None:
        out = render_table([], [Column("k", "")])
        self.assertEqual(out.splitlines()[1], "|  |")


class TestRenderMarkdown(unittest.TestCase):
    def test_happy_path_with_alignment_row(self) -> None:
        records = [{"name": "alpha", "qty": 3}]
        out = render_table(records, [NAME, QTY], fmt="markdown")
        self.assertEqual(
            out.splitlines(),
            [
                "| Name  | Qty |",
                "| :---- | --: |",
                "| alpha |   3 |",
            ],
        )

    def test_center_rule(self) -> None:
        out = render_table([], [Column("k", "Key", align="center")], fmt="markdown")
        self.assertEqual(out.splitlines()[1], "| :-: |")

    def test_pipe_escaped_in_cells_and_header(self) -> None:
        out = render_table([{"name": "a|b"}], [Column("name", "x|y")], fmt="markdown")
        self.assertEqual(out.splitlines()[0], "| x\\|y |")
        self.assertEqual(out.splitlines()[2], "| a\\|b |")

    def test_truncation_does_not_split_escape(self) -> None:
        col = Column("name", "N", max_width=4)
        out = render_table([{"name": "a|bcdef"}], [col], fmt="markdown")
        self.assertEqual(out.splitlines()[2], "| a... |")
        out = render_table([{"name": "ab|"}], [Column("name", "N", max_width=3)], fmt="markdown")
        self.assertEqual(out.splitlines()[2], "| ab\\| |")

    def test_empty_records(self) -> None:
        out = render_table([], [NAME], fmt="markdown")
        self.assertEqual(out, "| Name |\n| :--- |")


class TestRenderValidation(unittest.TestCase):
    def test_records_must_be_list_or_tuple(self) -> None:
        with self.assertRaises(TypeError):
            render_table({"name": "x"}, [NAME])  # type: ignore[arg-type]
        with self.assertRaises(TypeError):
            render_table("abc", [NAME])  # type: ignore[arg-type]
        with self.assertRaises(TypeError):
            render_table(None, [NAME])  # type: ignore[arg-type]

    def test_columns_must_be_list_or_tuple(self) -> None:
        with self.assertRaises(TypeError):
            render_table([], NAME)  # type: ignore[arg-type]
        with self.assertRaises(TypeError):
            render_table([], "name")  # type: ignore[arg-type]

    def test_columns_required(self) -> None:
        with self.assertRaises(ValueError):
            render_table([], [])

    def test_columns_must_be_column_instances(self) -> None:
        with self.assertRaises(TypeError):
            render_table([], ["name"])  # type: ignore[list-item]

    def test_duplicate_column_keys(self) -> None:
        with self.assertRaises(ValueError):
            render_table([], [NAME, Column("name", "Other")])

    def test_unknown_format(self) -> None:
        with self.assertRaises(ValueError):
            render_table([], [NAME], fmt="html")

    def test_format_must_be_str(self) -> None:
        with self.assertRaises(TypeError):
            render_table([], [NAME], fmt=["ascii"])  # type: ignore[arg-type]

    def test_sort_by_must_be_known_column(self) -> None:
        with self.assertRaises(ValueError):
            render_table([], [NAME], sort_by="qty")

    def test_sort_by_must_be_str_or_none(self) -> None:
        with self.assertRaises(TypeError):
            render_table([], [NAME], sort_by=0)  # type: ignore[arg-type]

    def test_record_must_be_mapping(self) -> None:
        for record in (["name", "x"], "name", None, 1):
            with self.subTest(record=record), self.assertRaises(TypeError):
                render_table([record], [NAME])  # type: ignore[list-item]

    def test_missing_key_raises(self) -> None:
        with self.assertRaises(ValueError):
            render_table([{"other": 1}], [NAME])

    def test_unsupported_cell_type_raises(self) -> None:
        with self.assertRaises(TypeError):
            render_table([{"name": [1, 2]}], [NAME])
        with self.assertRaises(TypeError):
            render_table([{"name": {"a": 1}}], [NAME])

    def test_non_finite_float_raises(self) -> None:
        with self.assertRaises(ValueError):
            render_table([{"name": math.nan}], [NAME])

    def test_huge_int_cell_renders(self) -> None:
        out = render_table([{"name": 10**50}], [NAME])
        self.assertIn(str(10**50), out)


if __name__ == "__main__":
    unittest.main()
