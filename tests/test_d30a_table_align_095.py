import unittest

from repo_ready.d30a_table_align_095 import (
    ALIGNMENTS,
    FORMATS,
    Column,
    TableAlignError,
    escape_cell,
    format_value,
    render_table,
    truncate_text,
)


class TestColumn(unittest.TestCase):
    def test_header_defaults_to_key(self) -> None:
        self.assertEqual(Column("name").header, "name")

    def test_explicit_header_kept(self) -> None:
        self.assertEqual(Column("name", header="Name").header, "Name")

    def test_rejects_empty_key(self) -> None:
        with self.assertRaises(TableAlignError):
            Column("")

    def test_rejects_non_str_key(self) -> None:
        with self.assertRaises(TableAlignError):
            Column(["name"])  # type: ignore[arg-type]

    def test_rejects_non_str_header(self) -> None:
        with self.assertRaises(TableAlignError):
            Column("name", header=3)  # type: ignore[arg-type]

    def test_rejects_unknown_align(self) -> None:
        with self.assertRaises(TableAlignError):
            Column("name", align="justify")

    def test_rejects_unhashable_align_without_type_error(self) -> None:
        with self.assertRaises(TableAlignError):
            Column("name", align=["left"])  # type: ignore[arg-type]

    def test_rejects_zero_max_width(self) -> None:
        with self.assertRaises(TableAlignError):
            Column("name", max_width=0)

    def test_rejects_bool_max_width(self) -> None:
        with self.assertRaises(TableAlignError):
            Column("name", max_width=True)  # type: ignore[arg-type]

    def test_rejects_float_max_width(self) -> None:
        with self.assertRaises(TableAlignError):
            Column("name", max_width=5.0)  # type: ignore[arg-type]

    def test_is_frozen(self) -> None:
        col = Column("name")
        with self.assertRaises(AttributeError):
            col.key = "other"  # type: ignore[misc]

    def test_public_constants(self) -> None:
        self.assertEqual(ALIGNMENTS, ("left", "right", "center"))
        self.assertEqual(FORMATS, ("ascii", "markdown"))


class TestFormatValue(unittest.TestCase):
    def test_none_is_empty(self) -> None:
        self.assertEqual(format_value(None), "")

    def test_bool_is_lowercase_word(self) -> None:
        self.assertEqual(format_value(True), "true")
        self.assertEqual(format_value(False), "false")

    def test_int_and_str(self) -> None:
        self.assertEqual(format_value(-12), "-12")
        self.assertEqual(format_value("x"), "x")
        self.assertEqual(format_value(""), "")

    def test_float_repr(self) -> None:
        self.assertEqual(format_value(1.5), "1.5")

    def test_nan_rejected(self) -> None:
        with self.assertRaises(TableAlignError):
            format_value(float("nan"))

    def test_infinite_float_rejected(self) -> None:
        with self.assertRaises(TableAlignError):
            format_value(float("inf"))

    def test_huge_int_rejected_as_value_error(self) -> None:
        with self.assertRaises(TableAlignError):
            format_value(10 ** 5000)

    def test_list_rejected_with_type_error(self) -> None:
        with self.assertRaises(TypeError):
            format_value([1])

    def test_dict_rejected_with_type_error(self) -> None:
        with self.assertRaises(TypeError):
            format_value({"a": 1})


class TestEscapeAndTruncate(unittest.TestCase):
    def test_newline_tab_cr_escaped(self) -> None:
        self.assertEqual(escape_cell("a\nb\tc\rd"), "a\\nb\\tc\\rd")

    def test_other_control_chars_hex_escaped(self) -> None:
        self.assertEqual(escape_cell("a\x01b\x7f"), "a\\x01b\\x7f")

    def test_pipe_untouched_in_ascii(self) -> None:
        self.assertEqual(escape_cell("a|b\\c"), "a|b\\c")

    def test_pipe_and_backslash_escaped_in_markdown(self) -> None:
        self.assertEqual(escape_cell("a|b\\c", markdown=True), "a\\|b\\\\c")

    def test_escape_rejects_non_str(self) -> None:
        with self.assertRaises(TypeError):
            escape_cell(["a"])  # type: ignore[arg-type]

    def test_escape_rejects_non_bool_markdown(self) -> None:
        with self.assertRaises(TypeError):
            escape_cell("a", markdown=1)  # type: ignore[arg-type]

    def test_truncate_none_width_keeps_text(self) -> None:
        self.assertEqual(truncate_text("abcdef", None), "abcdef")

    def test_truncate_exact_width_unchanged(self) -> None:
        self.assertEqual(truncate_text("abcdef", 6), "abcdef")

    def test_truncate_adds_marker(self) -> None:
        self.assertEqual(truncate_text("abcdefgh", 6), "abc...")

    def test_truncate_width_not_above_marker(self) -> None:
        self.assertEqual(truncate_text("abcdefgh", 2), "ab")

    def test_truncate_width_one(self) -> None:
        self.assertEqual(truncate_text("abc", 1), "a")

    def test_truncate_rejects_zero_width(self) -> None:
        with self.assertRaises(TableAlignError):
            truncate_text("abc", 0)

    def test_truncate_rejects_bool_width(self) -> None:
        with self.assertRaises(TypeError):
            truncate_text("abc", True)  # type: ignore[arg-type]

    def test_truncate_rejects_non_str_text(self) -> None:
        with self.assertRaises(TypeError):
            truncate_text(None, 3)  # type: ignore[arg-type]


class TestRenderAscii(unittest.TestCase):
    def test_basic_ascii_table(self) -> None:
        cols = [Column("name"), Column("count", header="Count", align="right")]
        recs = [{"name": "alpha", "count": 3}, {"name": "b", "count": 120}]
        expected = "\n".join(
            [
                "+-------+-------+",
                "| name  | Count |",
                "+-------+-------+",
                "| alpha |     3 |",
                "| b     |   120 |",
                "+-------+-------+",
            ]
        )
        self.assertEqual(render_table(recs, cols), expected)

    def test_center_alignment(self) -> None:
        cols = [Column("v", align="center")]
        out = render_table([{"v": "ab"}, {"v": "abcde"}], cols)
        self.assertIn("|  ab   |", out)

    def test_center_odd_gap_puts_extra_on_right(self) -> None:
        cols = [Column("v", align="center")]
        out = render_table([{"v": "abcde"}, {"v": "ab"}], cols)
        # gap of 3 spaces: 1 on the left, 2 on the right
        self.assertIn("|  ab   |", out)

    def test_header_only_when_no_records(self) -> None:
        out = render_table([], [Column("a", header="A")])
        self.assertEqual(out, "+---+\n| A |\n+---+\n+---+")

    def test_none_cell_is_blank(self) -> None:
        out = render_table([{"a": None}], [Column("a")])
        self.assertIn("|   |", out)

    def test_bool_cell_rendered(self) -> None:
        out = render_table([{"a": True}], [Column("a")])
        self.assertIn("| true |", out)

    def test_control_chars_escaped_in_output(self) -> None:
        out = render_table([{"a": "x\ny"}], [Column("a")])
        self.assertIn("x\\ny", out)
        self.assertEqual(len(out.split("\n")), 5)

    def test_max_width_truncates_cell(self) -> None:
        out = render_table([{"a": "abcdefghij"}], [Column("a", max_width=6)])
        self.assertIn("| abc... |", out)

    def test_max_width_applies_to_header(self) -> None:
        out = render_table([{"a": "x"}], [Column("a", header="longheader", max_width=5)])
        self.assertIn("| lo... |", out)

    def test_custom_truncate_marker(self) -> None:
        out = render_table(
            [{"a": "abcdefghij"}], [Column("a", max_width=6)], truncate_marker="~"
        )
        self.assertIn("| abcde~ |", out)

    def test_width_measured_after_escaping(self) -> None:
        out = render_table([{"a": "a\nb"}], [Column("a")])
        self.assertIn("| a\\nb |", out)

    def test_multibyte_text_counts_characters(self) -> None:
        out = render_table([{"a": "héllo"}], [Column("a")])
        self.assertIn("| héllo |", out)

    def test_pipe_not_escaped_in_ascii(self) -> None:
        out = render_table([{"a": "x|y"}], [Column("a")])
        self.assertIn("| x|y |", out)

    def test_extra_fields_ignored(self) -> None:
        out = render_table([{"a": "1", "zzz": [1, 2]}], [Column("a")])
        self.assertIn("| 1 |", out)

    def test_no_trailing_newline(self) -> None:
        out = render_table([{"a": "1"}], [Column("a")])
        self.assertFalse(out.endswith("\n"))

    def test_deterministic_output(self) -> None:
        cols = [Column("a"), Column("b", align="right")]
        recs = [{"a": "x", "b": 1}, {"a": "y", "b": 22}]
        self.assertEqual(render_table(recs, cols), render_table(recs, cols))

    def test_generator_records_accepted(self) -> None:
        recs = ({"a": str(i)} for i in range(2))
        out = render_table(recs, [Column("a")])
        self.assertEqual(len(out.split("\n")), 6)


class TestRenderMarkdown(unittest.TestCase):
    def test_markdown_separator_alignments(self) -> None:
        cols = [
            Column("l", align="left"),
            Column("r", align="right"),
            Column("c", align="center"),
        ]
        out = render_table([{"l": "a", "r": "b", "c": "c"}], cols, fmt="markdown")
        lines = out.split("\n")
        self.assertEqual(lines[1], "| :-- | --: | :-: |")

    def test_markdown_pipe_escaped(self) -> None:
        out = render_table([{"a": "x|y"}], [Column("a")], fmt="markdown")
        self.assertIn("| x\\|y |", out)

    def test_markdown_backslash_escaped(self) -> None:
        out = render_table([{"a": "x\\y"}], [Column("a")], fmt="markdown")
        self.assertIn("x\\\\y", out)

    def test_markdown_header_escaped(self) -> None:
        out = render_table([], [Column("a", header="p|q")], fmt="markdown")
        self.assertEqual(out.split("\n")[0], "| p\\|q |")

    def test_markdown_row_count(self) -> None:
        out = render_table(
            [{"a": "1"}, {"a": "2"}], [Column("a")], fmt="markdown"
        )
        self.assertEqual(len(out.split("\n")), 4)

    def test_markdown_min_width_three(self) -> None:
        out = render_table([{"a": "1"}], [Column("a")], fmt="markdown")
        self.assertEqual(out.split("\n")[1], "| :-- |")


class TestSorting(unittest.TestCase):
    def test_input_order_kept_without_sort(self) -> None:
        recs = [{"a": "b"}, {"a": "a"}]
        out = render_table(recs, [Column("a")], fmt="markdown")
        self.assertEqual(out.split("\n")[2:], ["| b   |", "| a   |"])

    def test_sort_by_single_key(self) -> None:
        recs = [{"a": "b"}, {"a": "a"}]
        out = render_table(recs, [Column("a")], sort_by=["a"], fmt="markdown")
        self.assertEqual(out.split("\n")[2:], ["| a   |", "| b   |"])

    def test_sort_by_multiple_keys_stable(self) -> None:
        cols = [Column("g"), Column("n")]
        recs = [
            {"g": "y", "n": "1"},
            {"g": "x", "n": "2"},
            {"g": "x", "n": "1"},
        ]
        out = render_table(recs, cols, sort_by=["g", "n"], fmt="markdown")
        body = out.split("\n")[2:]
        self.assertEqual(body, ["| x   | 1   |", "| x   | 2   |", "| y   | 1   |"])

    def test_sort_is_stable_for_equal_keys(self) -> None:
        cols = [Column("g"), Column("n")]
        recs = [{"g": "x", "n": "2"}, {"g": "x", "n": "1"}]
        out = render_table(recs, cols, sort_by=["g"], fmt="markdown")
        body = out.split("\n")[2:]
        self.assertEqual(body, ["| x   | 2   |", "| x   | 1   |"])

    def test_sort_by_unknown_column_rejected(self) -> None:
        with self.assertRaises(TableAlignError):
            render_table([{"a": "1"}], [Column("a")], sort_by=["zzz"])

    def test_sort_by_str_rejected(self) -> None:
        with self.assertRaises(TableAlignError):
            render_table([{"a": "1"}], [Column("a")], sort_by="a")

    def test_sort_by_non_str_key_rejected(self) -> None:
        with self.assertRaises(TableAlignError):
            render_table([{"a": "1"}], [Column("a")], sort_by=[["a"]])

    def test_empty_sort_by_keeps_order(self) -> None:
        recs = [{"a": "b"}, {"a": "a"}]
        out = render_table(recs, [Column("a")], sort_by=[], fmt="markdown")
        self.assertEqual(out.split("\n")[2:], ["| b   |", "| a   |"])


class TestRenderValidation(unittest.TestCase):
    def test_empty_records_allowed(self) -> None:
        self.assertIn("| a |", render_table([], [Column("a")]))

    def test_empty_columns_rejected(self) -> None:
        with self.assertRaises(TableAlignError):
            render_table([], [])

    def test_columns_as_str_rejected(self) -> None:
        with self.assertRaises(TableAlignError):
            render_table([], "abc")  # type: ignore[arg-type]

    def test_columns_non_column_rejected(self) -> None:
        with self.assertRaises(TableAlignError):
            render_table([], ["a"])  # type: ignore[list-item]

    def test_duplicate_column_keys_rejected(self) -> None:
        with self.assertRaises(TableAlignError):
            render_table([], [Column("a"), Column("a", header="other")])

    def test_records_as_mapping_rejected(self) -> None:
        with self.assertRaises(TableAlignError):
            render_table({"a": 1}, [Column("a")])  # type: ignore[arg-type]

    def test_records_as_str_rejected(self) -> None:
        with self.assertRaises(TableAlignError):
            render_table("abc", [Column("a")])  # type: ignore[arg-type]

    def test_non_mapping_record_rejected(self) -> None:
        with self.assertRaises(TableAlignError):
            render_table([["a", 1]], [Column("a")])  # type: ignore[list-item]

    def test_missing_field_rejected(self) -> None:
        with self.assertRaises(TableAlignError):
            render_table([{"b": 1}], [Column("a")])

    def test_missing_field_in_later_record_rejected(self) -> None:
        with self.assertRaises(TableAlignError):
            render_table([{"a": 1}, {"b": 2}], [Column("a")])

    def test_unsupported_cell_type_rejected(self) -> None:
        with self.assertRaises(TypeError):
            render_table([{"a": [1]}], [Column("a")])

    def test_unsupported_cell_type_in_unused_column_rejected(self) -> None:
        with self.assertRaises(TypeError):
            render_table([{"a": "ok", "b": object()}], [Column("a"), Column("b")])

    def test_nan_cell_rejected(self) -> None:
        with self.assertRaises(TableAlignError):
            render_table([{"a": float("nan")}], [Column("a")])

    def test_infinite_cell_rejected(self) -> None:
        with self.assertRaises(TableAlignError):
            render_table([{"a": float("-inf")}], [Column("a")])

    def test_huge_int_cell_rejected(self) -> None:
        with self.assertRaises(TableAlignError):
            render_table([{"a": 10 ** 5000}], [Column("a")])

    def test_unknown_fmt_rejected(self) -> None:
        with self.assertRaises(TableAlignError):
            render_table([], [Column("a")], fmt="html")

    def test_non_str_fmt_rejected(self) -> None:
        with self.assertRaises(TableAlignError):
            render_table([], [Column("a")], fmt=["ascii"])  # type: ignore[arg-type]

    def test_non_str_marker_rejected(self) -> None:
        with self.assertRaises(TypeError):
            render_table([], [Column("a")], truncate_marker=1)  # type: ignore[arg-type]

    def test_error_is_value_error(self) -> None:
        self.assertTrue(issubclass(TableAlignError, ValueError))


if __name__ == "__main__":
    unittest.main()
