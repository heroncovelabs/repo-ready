import unittest
from dataclasses import FrozenInstanceError

from repo_ready.d28f_table_align_135 import (
    Column,
    format_cell,
    render_ascii_table,
    render_markdown_table,
)

NAME = Column("name", "Name")
COUNT = Column("count", "Count", align="right")


class TestColumn(unittest.TestCase):
    def test_defaults(self) -> None:
        column = Column("name")
        self.assertEqual(column.header, "")
        self.assertEqual(column.align, "left")
        self.assertIsNone(column.max_width)

    def test_frozen(self) -> None:
        with self.assertRaises(FrozenInstanceError):
            NAME.header = "x"  # type: ignore[misc]

    def test_invalid_key(self) -> None:
        for key in ("", 3):
            with self.subTest(key=key), self.assertRaises(ValueError):
                Column(key)  # type: ignore[arg-type]

    def test_invalid_header(self) -> None:
        with self.assertRaises(ValueError):
            Column("a", header=None)  # type: ignore[arg-type]

    def test_invalid_align(self) -> None:
        with self.assertRaises(ValueError):
            Column("a", align="justify")

    def test_invalid_max_width(self) -> None:
        for width in (0, 3, True, "10", 2.5):
            with self.subTest(width=width), self.assertRaises(ValueError):
                Column("a", max_width=width)  # type: ignore[arg-type]

    def test_minimum_max_width_accepted(self) -> None:
        self.assertEqual(Column("a", max_width=4).max_width, 4)


class TestFormatCell(unittest.TestCase):
    def test_none_is_empty(self) -> None:
        self.assertEqual(format_cell(None), "")

    def test_non_string_values(self) -> None:
        self.assertEqual(format_cell(42), "42")
        self.assertEqual(format_cell(3.5), "3.5")

    def test_newlines_flattened(self) -> None:
        self.assertEqual(format_cell("a\nb"), "a b")
        self.assertEqual(format_cell("a\rb"), "a b")

    def test_truncation_boundary(self) -> None:
        self.assertEqual(format_cell("abcd", 4), "abcd")
        self.assertEqual(format_cell("abcde", 4), "a...")
        self.assertEqual(format_cell("abcdefgh", 6), "abc...")

    def test_truncation_strips_trailing_space(self) -> None:
        self.assertEqual(format_cell("ab cdef", 6), "ab...")


class TestRenderAsciiTable(unittest.TestCase):
    def test_basic_table_from_mappings(self) -> None:
        records = [{"name": "python", "count": 3}, {"name": "go", "count": 12}]
        self.assertEqual(
            render_ascii_table([NAME, COUNT], records),
            "+--------+-------+\n"
            "|  Name  | Count |\n"
            "+--------+-------+\n"
            "| python |     3 |\n"
            "| go     |    12 |\n"
            "+--------+-------+",
        )

    def test_sequence_records(self) -> None:
        self.assertEqual(
            render_ascii_table([NAME, COUNT], [("a", 1)]),
            "+------+-------+\n"
            "| Name | Count |\n"
            "+------+-------+\n"
            "| a    |     1 |\n"
            "+------+-------+",
        )

    def test_center_alignment(self) -> None:
        column = Column("v", "V", align="center")
        self.assertEqual(
            render_ascii_table([column], [("ab",), ("abcde",)]),
            "+-------+\n"
            "|   V   |\n"
            "+-------+\n"
            "|   ab  |\n"
            "| abcde |\n"
            "+-------+",
        )

    def test_header_defaults_to_key(self) -> None:
        text = render_ascii_table([Column("size")], [("1",)])
        self.assertIn("| size |", text)

    def test_empty_records_render_header_only(self) -> None:
        self.assertEqual(
            render_ascii_table([NAME], []),
            "+------+\n| Name |\n+------+\n+------+",
        )

    def test_truncation_in_table(self) -> None:
        column = Column("t", "T", max_width=6)
        self.assertEqual(
            render_ascii_table([column], [("abcdefghi",)]),
            "+--------+\n"
            "|   T    |\n"
            "+--------+\n"
            "| abc... |\n"
            "+--------+",
        )

    def test_none_and_newlines_in_cells(self) -> None:
        text = render_ascii_table([NAME], [{"name": None}, {"name": "x\ny"}])
        self.assertIn("|      |", text)
        self.assertIn("| x y  |", text)

    def test_deterministic_and_order_preserved(self) -> None:
        records = [{"name": "b", "count": 1}, {"name": "a", "count": 2}]
        first = render_ascii_table([NAME, COUNT], records)
        self.assertEqual(first, render_ascii_table([NAME, COUNT], records))
        self.assertLess(first.index("| b"), first.index("| a"))

    def test_column_order_follows_definitions(self) -> None:
        text = render_ascii_table([COUNT, NAME], [{"name": "x", "count": 9}])
        self.assertIn("| Count | Name |", text)

    def test_extra_mapping_keys_ignored(self) -> None:
        text = render_ascii_table([NAME], [{"name": "x", "extra": 1}])
        self.assertNotIn("extra", text)

    def test_no_columns_raises(self) -> None:
        with self.assertRaises(ValueError):
            render_ascii_table([], [])

    def test_non_column_raises(self) -> None:
        with self.assertRaises(ValueError):
            render_ascii_table(["name"], [])  # type: ignore[list-item]

    def test_duplicate_keys_raise(self) -> None:
        with self.assertRaises(ValueError):
            render_ascii_table([Column("a"), Column("a")], [])

    def test_missing_key_raises(self) -> None:
        with self.assertRaises(ValueError):
            render_ascii_table([NAME, COUNT], [{"name": "x"}])

    def test_wrong_sequence_length_raises(self) -> None:
        with self.assertRaises(ValueError):
            render_ascii_table([NAME, COUNT], [("only-one",)])

    def test_malformed_record_type_raises(self) -> None:
        for record in ("text", b"bytes", 7, None):
            with self.subTest(record=record), self.assertRaises(ValueError):
                render_ascii_table([NAME], [record])


class TestRenderMarkdownTable(unittest.TestCase):
    def test_basic_markdown(self) -> None:
        records = [{"name": "python", "count": 3}]
        self.assertEqual(
            render_markdown_table([NAME, COUNT], records),
            "| Name | Count |\n"
            "| :--- | ---: |\n"
            "| python | 3 |",
        )

    def test_center_marker(self) -> None:
        column = Column("v", "V", align="center")
        self.assertEqual(
            render_markdown_table([column], [("x",)]),
            "| V |\n| :---: |\n| x |",
        )

    def test_pipe_and_backslash_escaped(self) -> None:
        text = render_markdown_table([NAME], [{"name": "a|b\\c"}])
        self.assertIn("| a\\|b\\\\c |", text)

    def test_header_pipe_escaped(self) -> None:
        text = render_markdown_table([Column("k", "x|y")], [("1",)])
        self.assertTrue(text.startswith("| x\\|y |"))

    def test_empty_records(self) -> None:
        self.assertEqual(
            render_markdown_table([NAME], []),
            "| Name |\n| :--- |",
        )

    def test_truncation_applied(self) -> None:
        column = Column("t", "T", max_width=5)
        self.assertIn("| ab... |", render_markdown_table([column], [("abcdefg",)]))

    def test_deterministic(self) -> None:
        records = [{"name": "z", "count": 1}, {"name": "y", "count": 2}]
        self.assertEqual(
            render_markdown_table([NAME, COUNT], records),
            render_markdown_table([NAME, COUNT], records),
        )

    def test_truncation_and_escaping_apply_together(self) -> None:
        column = Column("t", "T", max_width=6)
        text = render_markdown_table([column], [("a|bcdefgh",)])
        self.assertIn("| a\\|b... |", text)

    def test_none_value_in_right_aligned_column(self) -> None:
        column = Column("n", "N", align="right")
        self.assertEqual(
            render_markdown_table([column], [(None,), (7,)]),
            "| N |\n| ---: |\n|  |\n| 7 |",
        )

    def test_validation_errors(self) -> None:
        with self.assertRaises(ValueError):
            render_markdown_table([], [])
        with self.assertRaises(ValueError):
            render_markdown_table([NAME, COUNT], [{"name": "x"}])
        with self.assertRaises(ValueError):
            render_markdown_table([NAME], [42])


if __name__ == "__main__":
    unittest.main()
