import unittest

from repo_ready.d29a_table_align_195 import ALIGNMENTS, Column, render_table


class TestColumn(unittest.TestCase):
    def test_defaults(self) -> None:
        column = Column("name", "Name")
        self.assertEqual(column.align, "left")
        self.assertIsNone(column.max_width)

    def test_rejects_non_string_key_or_header(self) -> None:
        with self.assertRaises(TypeError):
            Column(1, "Name")  # type: ignore[arg-type]
        with self.assertRaises(TypeError):
            Column("name", None)  # type: ignore[arg-type]

    def test_rejects_empty_key_or_header(self) -> None:
        with self.assertRaises(ValueError):
            Column("", "Name")
        with self.assertRaises(ValueError):
            Column("name", "   ")

    def test_rejects_unknown_alignment(self) -> None:
        with self.assertRaises(ValueError):
            Column("name", "Name", align="justify")  # type: ignore[arg-type]

    def test_rejects_invalid_max_width(self) -> None:
        with self.assertRaises(ValueError):
            Column("name", "Name", max_width=0)
        with self.assertRaises(ValueError):
            Column("name", "Name", max_width=-4)
        with self.assertRaises(TypeError):
            Column("name", "Name", max_width=True)
        with self.assertRaises(TypeError):
            Column("name", "Name", max_width=2.5)  # type: ignore[arg-type]

    def test_alignments_constant(self) -> None:
        self.assertEqual(ALIGNMENTS, ("left", "right", "center"))


class TestRenderTable(unittest.TestCase):
    def test_renders_aligned_markdown(self) -> None:
        cols = [
            Column("name", "Name"),
            Column("count", "Count", align="right"),
            Column("note", "Note", align="center"),
        ]
        records = [
            {"name": "bb", "count": 2, "note": "x"},
            {"name": "a", "count": 10, "note": "yy"},
        ]
        expected = "\n".join(
            [
                "| Name | Count | Note |",
                "| :--- | ----: | :--: |",
                "| bb   |     2 |  x   |",
                "| a    |    10 |  yy  |",
            ]
        )
        self.assertEqual(render_table(records, cols), expected)

    def test_header_wider_than_values(self) -> None:
        out = render_table([{"k": "v"}], [Column("k", "LongHeader")])
        self.assertEqual(out.splitlines()[0], "| LongHeader |")
        self.assertEqual(out.splitlines()[2], "| v          |")

    def test_minimum_width_is_three(self) -> None:
        out = render_table([{"k": ""}], [Column("k", "a", align="right")])
        self.assertEqual(out.splitlines()[1], "| --: |")

    def test_separator_markers_per_alignment(self) -> None:
        cols = [
            Column("a", "A", align="left"),
            Column("b", "B", align="right"),
            Column("c", "C", align="center"),
        ]
        separator = render_table([], cols).splitlines()[1]
        self.assertEqual(separator, "| :-- | --: | :-: |")

    def test_empty_records_render_header_only(self) -> None:
        out = render_table([], [Column("a", "Alpha")])
        self.assertEqual(out, "| Alpha |\n| :---- |")

    def test_accepts_generator_of_records(self) -> None:
        cols = [Column("a", "A")]
        out = render_table(({"a": str(i)} for i in range(2)), cols)
        self.assertEqual(out.splitlines()[2:], ["| 0   |", "| 1   |"])

    def test_none_renders_as_empty_cell(self) -> None:
        out = render_table([{"a": None}], [Column("a", "A")])
        self.assertEqual(out.splitlines()[2], "|     |")

    def test_scalar_values_are_stringified(self) -> None:
        cols = [Column("a", "A", align="right")]
        records = [{"a": 3}, {"a": 2.5}, {"a": True}, {"a": -7}]
        lines = render_table(records, cols).splitlines()[2:]
        self.assertEqual([line.strip("| ") for line in lines], ["3", "2.5", "True", "-7"])
        self.assertEqual(lines[0], "|    3 |")

    def test_no_trailing_newline(self) -> None:
        self.assertFalse(render_table([{"a": "x"}], [Column("a", "A")]).endswith("\n"))

    def test_newlines_become_spaces(self) -> None:
        out = render_table([{"a": "one\ntwo\r\nthree\rfour"}], [Column("a", "A")])
        self.assertIn("one two three four", out)
        self.assertEqual(len(out.splitlines()), 3)

    def test_pipes_and_backslashes_are_escaped(self) -> None:
        out = render_table([{"a": "a|b\\c"}], [Column("a", "A")])
        self.assertIn("a\\|b\\\\c", out)

    def test_header_is_escaped(self) -> None:
        out = render_table([], [Column("a", "x|y")])
        self.assertEqual(out.splitlines()[0], "| x\\|y |")

    def test_truncation_with_ellipsis(self) -> None:
        out = render_table([{"a": "abcdefghij"}], [Column("a", "A", max_width=6)])
        self.assertEqual(out.splitlines()[2], "| abc... |")

    def test_truncation_keeps_width_at_limit(self) -> None:
        out = render_table([{"a": "a|b|c|d"}], [Column("a", "A", max_width=5)])
        cell = out.splitlines()[2][2:-2]
        self.assertLessEqual(len(cell), 5)
        self.assertTrue(cell.endswith("..."))

    def test_truncation_does_not_split_escape_sequence(self) -> None:
        out = render_table([{"a": "ab|cdef"}], [Column("a", "A", max_width=5)])
        self.assertEqual(out.splitlines()[2], "| ab... |")
        out = render_table([{"a": "a|bcdefgh"}], [Column("a", "A", max_width=4)])
        self.assertEqual(out.splitlines()[2], "| a... |")
        out = render_table([{"a": "a|bcdefgh"}], [Column("a", "A", max_width=6)])
        self.assertEqual(out.splitlines()[2], "| a\\|... |")

    def test_max_width_at_or_below_marker_cuts_without_marker(self) -> None:
        out = render_table([{"a": "abcdef"}], [Column("a", "A", max_width=3)])
        self.assertEqual(out.splitlines()[2], "| abc |")
        out = render_table([{"a": "abcdef"}], [Column("a", "A", max_width=1)])
        self.assertEqual(out.splitlines()[2], "| a   |")

    def test_value_at_exact_limit_is_not_truncated(self) -> None:
        out = render_table([{"a": "abcdef"}], [Column("a", "A", max_width=6)])
        self.assertEqual(out.splitlines()[2], "| abcdef |")

    def test_header_is_truncated_with_max_width(self) -> None:
        out = render_table([], [Column("a", "Long header", max_width=6)])
        self.assertEqual(out.splitlines()[0], "| Lon... |")

    def test_sort_by_orders_rows_stably(self) -> None:
        cols = [Column("name", "Name"), Column("n", "N")]
        records = [
            {"name": "b", "n": "1"},
            {"name": "a", "n": "2"},
            {"name": "b", "n": "0"},
        ]
        lines = render_table(records, cols, sort_by="name").splitlines()[2:]
        self.assertEqual([line.split("|")[2].strip() for line in lines], ["2", "1", "0"])

    def test_sort_by_none_keeps_input_order(self) -> None:
        cols = [Column("name", "Name")]
        lines = render_table([{"name": "z"}, {"name": "a"}], cols).splitlines()[2:]
        self.assertEqual(lines, ["| z    |", "| a    |"])

    def test_output_is_deterministic(self) -> None:
        cols = [Column("a", "A"), Column("b", "B", align="right")]
        records = [{"a": "x", "b": 1}, {"a": "y", "b": 22}]
        self.assertEqual(
            render_table(records, cols, sort_by="a"),
            render_table(records, cols, sort_by="a"),
        )

    def test_records_are_not_mutated(self) -> None:
        record = {"a": "x"}
        render_table([record], [Column("a", "A")])
        self.assertEqual(record, {"a": "x"})

    def test_rejects_empty_columns(self) -> None:
        with self.assertRaises(ValueError):
            render_table([], [])

    def test_rejects_non_sequence_columns(self) -> None:
        with self.assertRaises(TypeError):
            render_table([], "abc")  # type: ignore[arg-type]
        with self.assertRaises(TypeError):
            render_table([], None)  # type: ignore[arg-type]

    def test_rejects_non_column_entries(self) -> None:
        with self.assertRaises(TypeError):
            render_table([], ["a"])  # type: ignore[list-item]

    def test_rejects_duplicate_column_keys(self) -> None:
        with self.assertRaises(ValueError) as ctx:
            render_table([], [Column("a", "A"), Column("a", "B"), Column("b", "C"), Column("b", "D")])
        self.assertIn("a, b", str(ctx.exception))

    def test_rejects_non_mapping_records(self) -> None:
        with self.assertRaises(TypeError):
            render_table([["a", "b"]], [Column("a", "A")])  # type: ignore[list-item]

    def test_rejects_string_as_records(self) -> None:
        with self.assertRaises(TypeError):
            render_table("abc", [Column("a", "A")])  # type: ignore[arg-type]
        with self.assertRaises(TypeError):
            render_table({"a": "x"}, [Column("a", "A")])  # type: ignore[arg-type]

    def test_rejects_missing_keys(self) -> None:
        with self.assertRaises(ValueError) as ctx:
            render_table([{"a": "x"}], [Column("a", "A"), Column("b", "B")])
        self.assertIn("record 0 is missing keys: b", str(ctx.exception))

    def test_rejects_unknown_keys(self) -> None:
        with self.assertRaises(ValueError) as ctx:
            render_table([{"a": "x", "zz": "y"}], [Column("a", "A")])
        self.assertIn("unknown keys: zz", str(ctx.exception))

    def test_rejects_unsupported_value_types(self) -> None:
        with self.assertRaises(TypeError) as ctx:
            render_table([{"a": ["x"]}], [Column("a", "A")])
        self.assertIn("record 0 field 'a'", str(ctx.exception))
        with self.assertRaises(TypeError):
            render_table([{"a": {"x": 1}}], [Column("a", "A")])

    def test_rejects_unknown_sort_key(self) -> None:
        with self.assertRaises(ValueError):
            render_table([], [Column("a", "A")], sort_by="b")


if __name__ == "__main__":
    unittest.main()
