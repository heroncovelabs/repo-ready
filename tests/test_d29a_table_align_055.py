import dataclasses
import unittest

from repo_ready.d29a_table_align_055 import (
    ALIGNMENTS,
    ELLIPSIS,
    FORMATS,
    Column,
    escape_cell,
    render_table,
)

NAME = Column("name", "Name")
COUNT = Column("count", "Count", "right")
NOTE = Column("note", "Note", "center")


class TestColumn(unittest.TestCase):
    def test_defaults(self) -> None:
        col = Column("k", "H")
        self.assertEqual((col.align, col.max_width), ("left", None))

    def test_is_frozen(self) -> None:
        with self.assertRaises(dataclasses.FrozenInstanceError):
            NAME.key = "other"  # type: ignore[misc]

    def test_key_must_be_str(self) -> None:
        with self.assertRaises(TypeError):
            Column(1, "H")  # type: ignore[arg-type]

    def test_key_must_not_be_empty(self) -> None:
        with self.assertRaises(ValueError):
            Column("", "H")

    def test_header_must_be_str(self) -> None:
        with self.assertRaises(TypeError):
            Column("k", None)  # type: ignore[arg-type]

    def test_align_must_be_str(self) -> None:
        with self.assertRaises(TypeError):
            Column("k", "H", ["left"])  # type: ignore[arg-type]

    def test_align_must_be_known(self) -> None:
        with self.assertRaises(ValueError):
            Column("k", "H", "justify")

    def test_max_width_rejects_bool(self) -> None:
        with self.assertRaises(TypeError):
            Column("k", "H", max_width=True)  # type: ignore[arg-type]

    def test_max_width_rejects_float(self) -> None:
        with self.assertRaises(TypeError):
            Column("k", "H", max_width=3.0)  # type: ignore[arg-type]

    def test_max_width_must_be_positive(self) -> None:
        with self.assertRaises(ValueError):
            Column("k", "H", max_width=0)

    def test_max_width_one_is_allowed(self) -> None:
        self.assertEqual(Column("k", "H", max_width=1).max_width, 1)

    def test_constants(self) -> None:
        self.assertEqual(ALIGNMENTS, ("left", "right", "center"))
        self.assertEqual(FORMATS, ("markdown", "ascii"))


class TestMarkdownRender(unittest.TestCase):
    def test_basic_table_with_alignment_markers(self) -> None:
        out = render_table([{"name": "go", "count": 3, "note": "ok"}], [NAME, COUNT, NOTE])
        self.assertEqual(
            out.split("\n"),
            [
                "| Name | Count | Note |",
                "| :--- | ----: | :--: |",
                "| go   |     3 |  ok  |",
            ],
        )

    def test_left_alignment_pads_right(self) -> None:
        out = render_table([{"name": "a"}, {"name": "abcd"}], [NAME])
        self.assertEqual(out.split("\n")[2], "| a    |")

    def test_right_alignment_pads_left(self) -> None:
        out = render_table([{"count": 1}, {"count": 100}], [COUNT])
        self.assertEqual(out.split("\n")[2:], ["|     1 |", "|   100 |"])

    def test_center_puts_extra_space_on_right(self) -> None:
        out = render_table([{"note": "abcd"}, {"note": "x"}], [NOTE])
        self.assertEqual(out.split("\n")[2:], ["| abcd |", "|  x   |"])

    def test_separator_width_meets_markdown_minimum(self) -> None:
        out = render_table([{"name": "a"}], [Column("name", "A", "center")])
        self.assertEqual(out.split("\n")[1], "| :-: |")

    def test_no_trailing_newline(self) -> None:
        self.assertFalse(render_table([{"name": "a"}], [NAME]).endswith("\n"))

    def test_empty_records_render_header_only(self) -> None:
        out = render_table([], [NAME, COUNT])
        self.assertEqual(out.split("\n"), ["| Name | Count |", "| :--- | ----: |"])

    def test_empty_string_value_is_blank_cell(self) -> None:
        out = render_table([{"name": ""}], [NAME])
        self.assertEqual(out.split("\n")[2], "|      |")

    def test_none_value_is_blank_cell(self) -> None:
        out = render_table([{"count": None}], [COUNT])
        self.assertEqual(out.split("\n")[2], "|       |")

    def test_bool_renders_lowercase(self) -> None:
        out = render_table([{"name": True}, {"name": False}], [NAME])
        self.assertEqual(out.split("\n")[2:], ["| true  |", "| false |"])

    def test_int_and_float_render(self) -> None:
        out = render_table([{"count": -7}, {"count": 2.5}], [COUNT])
        self.assertEqual(out.split("\n")[2:], ["|    -7 |", "|   2.5 |"])

    def test_extra_record_keys_are_ignored(self) -> None:
        out = render_table([{"name": "a", "zzz": object()}], [NAME])
        self.assertIn("| a    |", out)

    def test_column_order_follows_columns(self) -> None:
        out = render_table([{"name": "a", "count": 1}], [COUNT, NAME])
        self.assertEqual(out.split("\n")[0], "| Count | Name |")

    def test_header_wider_than_cells(self) -> None:
        out = render_table([{"name": "a"}], [Column("name", "LongHeader")])
        self.assertEqual(out.split("\n")[0], "| LongHeader |")

    def test_pipe_and_backslash_are_escaped(self) -> None:
        out = render_table([{"name": "a|b\\c"}], [NAME])
        self.assertEqual(out.split("\n")[2], "| a\\|b\\\\c |")

    def test_newlines_and_control_chars_become_spaces(self) -> None:
        out = render_table([{"name": "a\nb\rc\td"}], [NAME])
        self.assertEqual(out.split("\n")[2], "| a b c d |")
        self.assertEqual(len(out.split("\n")), 3)

    def test_unicode_is_kept_in_markdown(self) -> None:
        out = render_table([{"name": "héllo"}], [NAME])
        self.assertEqual(out.split("\n")[2], "| héllo |")

    def test_header_is_escaped(self) -> None:
        out = render_table([], [Column("name", "a|b")])
        self.assertEqual(out.split("\n")[0], "| a\\|b |")

    def test_records_may_be_any_iterable(self) -> None:
        out = render_table(iter([{"name": "a"}]), [NAME])
        self.assertEqual(len(out.split("\n")), 3)


class TestAsciiRender(unittest.TestCase):
    def test_basic_ascii_table(self) -> None:
        out = render_table(
            [{"name": "go", "count": 3}], [NAME, COUNT], fmt="ascii"
        )
        self.assertEqual(
            out.split("\n"),
            [
                "+------+-------+",
                "| Name | Count |",
                "+------+-------+",
                "| go   |     3 |",
                "+------+-------+",
            ],
        )

    def test_non_ascii_is_replaced(self) -> None:
        out = render_table([{"name": "é"}], [NAME], fmt="ascii")
        self.assertEqual(out.split("\n")[3], "| ?    |")

    def test_pipe_escaped_in_ascii(self) -> None:
        out = render_table([{"name": "a|b"}], [NAME], fmt="ascii")
        self.assertEqual(out.split("\n")[3], "| a\\|b |")

    def test_empty_records_ascii(self) -> None:
        out = render_table([], [NAME], fmt="ascii")
        self.assertEqual(out.split("\n"), ["+------+", "| Name |", "+------+", "+------+"])

    def test_ascii_all_lines_same_length(self) -> None:
        out = render_table(
            [
                {"name": "a", "count": 10, "note": "xyz"},
                {"name": "long", "count": None, "note": "é|"},
            ],
            [NAME, COUNT, NOTE],
            fmt="ascii",
        )
        self.assertEqual(len({len(line) for line in out.split("\n")}), 1)


class TestTruncation(unittest.TestCase):
    def test_truncates_with_ellipsis(self) -> None:
        col = Column("name", "Name", max_width=6)
        out = render_table([{"name": "abcdefghij"}], [col])
        self.assertEqual(out.split("\n")[2], "| abc... |")

    def test_value_exactly_at_limit_is_not_cut(self) -> None:
        col = Column("name", "Name", max_width=5)
        out = render_table([{"name": "abcde"}], [col])
        self.assertEqual(out.split("\n")[2], "| abcde |")

    def test_max_width_below_ellipsis_cuts_hard(self) -> None:
        col = Column("name", "N", max_width=2)
        out = render_table([{"name": "abcdef"}], [col])
        self.assertEqual(out.split("\n")[2], "| ab  |")

    def test_max_width_equal_ellipsis_length_cuts_hard(self) -> None:
        col = Column("name", "N", max_width=len(ELLIPSIS))
        out = render_table([{"name": "abcdef"}], [col])
        self.assertEqual(out.split("\n")[2], "| abc |")

    def test_max_width_one(self) -> None:
        col = Column("name", "N", max_width=1)
        out = render_table([{"name": "abc"}], [col])
        self.assertEqual(out.split("\n")[2], "| a   |")

    def test_escape_sequence_never_split(self) -> None:
        # "a|bcde" escapes to 7 chars "a\\|bcde".  With max_width 5 only "a"
        # fits before the ellipsis, so the "\\|" pair must be dropped whole.
        col = Column("name", "N", max_width=5)
        out = render_table([{"name": "a|bcde"}], [col])
        self.assertEqual(out.split("\n")[2], "| a... |")
        col = Column("name", "N", max_width=6)
        out = render_table([{"name": "a|bcde"}], [col])
        self.assertEqual(out.split("\n")[2], "| a\\|... |")

    def test_truncated_header(self) -> None:
        col = Column("name", "LongHeading", max_width=5)
        out = render_table([], [col])
        self.assertEqual(out.split("\n")[0], "| Lo... |")

    def test_column_width_follows_truncated_content(self) -> None:
        col = Column("name", "Name", max_width=5)
        out = render_table([{"name": "abcdefgh"}, {"name": "x"}], [col])
        self.assertEqual(
            out.split("\n"),
            ["| Name  |", "| :---- |", "| ab... |", "| x     |"],
        )


class TestEscapeCell(unittest.TestCase):
    def test_markdown_escape(self) -> None:
        self.assertEqual(escape_cell("a|b"), "a\\|b")

    def test_ascii_escape(self) -> None:
        self.assertEqual(escape_cell("é|", fmt="ascii"), "?\\|")

    def test_none_is_empty(self) -> None:
        self.assertEqual(escape_cell(None), "")

    def test_truncation_argument(self) -> None:
        self.assertEqual(escape_cell("abcdef", max_width=4), "a...")

    def test_rejects_unknown_format(self) -> None:
        with self.assertRaises(ValueError):
            escape_cell("a", fmt="html")

    def test_rejects_non_str_format(self) -> None:
        with self.assertRaises(TypeError):
            escape_cell("a", fmt=None)  # type: ignore[arg-type]

    def test_rejects_bad_max_width(self) -> None:
        with self.assertRaises(TypeError):
            escape_cell("a", max_width="3")  # type: ignore[arg-type]
        with self.assertRaises(ValueError):
            escape_cell("a", max_width=0)

    def test_rejects_unsupported_value(self) -> None:
        with self.assertRaises(TypeError):
            escape_cell([1])


class TestSorting(unittest.TestCase):
    RECORDS = [
        {"name": "b", "count": 1},
        {"name": "a", "count": 2},
        {"name": "b", "count": 0},
    ]

    def test_input_order_by_default(self) -> None:
        out = render_table(self.RECORDS, [NAME, COUNT])
        names = [line.split("|")[1].strip() for line in out.split("\n")[2:]]
        self.assertEqual(names, ["b", "a", "b"])

    def test_sort_by_single_column(self) -> None:
        out = render_table(self.RECORDS, [NAME, COUNT], sort_by=["name"])
        counts = [line.split("|")[2].strip() for line in out.split("\n")[2:]]
        self.assertEqual(counts, ["2", "1", "0"])

    def test_sort_is_stable(self) -> None:
        out = render_table(self.RECORDS, [NAME, COUNT], sort_by=("name",))
        rows = [line.split("|") for line in out.split("\n")[2:]]
        self.assertEqual([r[2].strip() for r in rows], ["2", "1", "0"])

    def test_sort_by_multiple_columns(self) -> None:
        out = render_table(self.RECORDS, [NAME, COUNT], sort_by=["name", "count"])
        rows = [line.split("|") for line in out.split("\n")[2:]]
        self.assertEqual([(r[1].strip(), r[2].strip()) for r in rows],
                         [("a", "2"), ("b", "0"), ("b", "1")])

    def test_sort_uses_rendered_text_for_mixed_types(self) -> None:
        records = [{"count": 10}, {"count": "9"}, {"count": None}]
        out = render_table(records, [COUNT], sort_by=["count"])
        values = [line.split("|")[1].strip() for line in out.split("\n")[2:]]
        self.assertEqual(values, ["", "10", "9"])

    def test_sort_by_empty_sequence_keeps_order(self) -> None:
        out = render_table(self.RECORDS, [NAME], sort_by=[])
        names = [line.split("|")[1].strip() for line in out.split("\n")[2:]]
        self.assertEqual(names, ["b", "a", "b"])

    def test_sort_by_unknown_key_rejected(self) -> None:
        with self.assertRaises(ValueError):
            render_table(self.RECORDS, [NAME], sort_by=["count"])

    def test_sort_by_non_str_entry_rejected(self) -> None:
        with self.assertRaises(TypeError):
            render_table(self.RECORDS, [NAME], sort_by=[["name"]])  # type: ignore[list-item]

    def test_sort_by_must_be_sequence(self) -> None:
        with self.assertRaises(TypeError):
            render_table(self.RECORDS, [NAME], sort_by="name")  # type: ignore[arg-type]
        with self.assertRaises(TypeError):
            render_table(self.RECORDS, [NAME], sort_by={"name": 1})  # type: ignore[arg-type]

    def test_sort_by_unhashable_entry_rejected_as_type_error(self) -> None:
        with self.assertRaises(TypeError):
            render_table(self.RECORDS, [NAME], sort_by=[{"a": 1}])  # type: ignore[list-item]


class TestInvalidArguments(unittest.TestCase):
    def test_unknown_fmt(self) -> None:
        with self.assertRaises(ValueError):
            render_table([], [NAME], fmt="html")  # type: ignore[arg-type]

    def test_non_str_fmt(self) -> None:
        with self.assertRaises(TypeError):
            render_table([], [NAME], fmt=1)  # type: ignore[arg-type]

    def test_columns_must_be_sequence(self) -> None:
        with self.assertRaises(TypeError):
            render_table([], NAME)  # type: ignore[arg-type]
        with self.assertRaises(TypeError):
            render_table([], "name")  # type: ignore[arg-type]
        with self.assertRaises(TypeError):
            render_table([], {"name": NAME})  # type: ignore[arg-type]

    def test_columns_must_hold_column_instances(self) -> None:
        with self.assertRaises(TypeError):
            render_table([], [("name", "Name")])  # type: ignore[list-item]

    def test_at_least_one_column(self) -> None:
        with self.assertRaises(ValueError):
            render_table([], [])

    def test_duplicate_column_keys(self) -> None:
        with self.assertRaises(ValueError):
            render_table([], [Column("k", "A"), Column("k", "B")])

    def test_records_must_be_iterable(self) -> None:
        with self.assertRaises(TypeError):
            render_table(None, [NAME])  # type: ignore[arg-type]
        with self.assertRaises(TypeError):
            render_table(5, [NAME])  # type: ignore[arg-type]

    def test_records_must_not_be_str_or_mapping(self) -> None:
        with self.assertRaises(TypeError):
            render_table("abc", [NAME])  # type: ignore[arg-type]
        with self.assertRaises(TypeError):
            render_table({"name": "a"}, [NAME])  # type: ignore[arg-type]

    def test_record_must_be_mapping(self) -> None:
        with self.assertRaises(TypeError):
            render_table(["name"], [NAME])  # type: ignore[list-item]
        with self.assertRaises(TypeError):
            render_table([None], [NAME])  # type: ignore[list-item]

    def test_list_value_rejected(self) -> None:
        with self.assertRaises(TypeError):
            render_table([{"name": ["a", "b"]}], [NAME])

    def test_dict_value_rejected(self) -> None:
        with self.assertRaises(TypeError):
            render_table([{"name": {"a": 1}}], [NAME])

    def test_set_value_rejected(self) -> None:
        with self.assertRaises(TypeError):
            render_table([{"name": {1}}], [NAME])

    def test_bytes_value_rejected(self) -> None:
        with self.assertRaises(TypeError):
            render_table([{"name": b"a"}], [NAME])

    def test_missing_key_rejected(self) -> None:
        with self.assertRaises(ValueError):
            render_table([{"other": "a"}], [NAME])

    def test_missing_key_rejected_even_with_no_other_problems(self) -> None:
        with self.assertRaises(ValueError):
            render_table([{"name": "a"}, {}], [NAME])

    def test_nan_rejected(self) -> None:
        with self.assertRaises(ValueError):
            render_table([{"count": float("nan")}], [COUNT])

    def test_infinity_rejected(self) -> None:
        with self.assertRaises(ValueError):
            render_table([{"count": float("inf")}], [COUNT])

    def test_huge_int_is_value_error_not_overflow(self) -> None:
        big = 10 ** 5000
        with self.assertRaises(ValueError):
            render_table([{"count": big}], [COUNT])

    def test_large_int_within_limit_renders(self) -> None:
        out = render_table([{"count": 10 ** 40}], [COUNT])
        self.assertIn(str(10 ** 40), out)

    def test_error_on_bad_record_after_good_one(self) -> None:
        with self.assertRaises(TypeError):
            render_table([{"name": "a"}, {"name": object()}], [NAME])


class TestDeterminism(unittest.TestCase):
    def test_same_input_same_output(self) -> None:
        records = [
            {"name": "x", "count": 1, "note": "é|"},
            {"name": "y", "count": None, "note": ""},
        ]
        cols = [NAME, COUNT, NOTE]
        self.assertEqual(
            render_table(records, cols), render_table(records, cols)
        )

    def test_input_records_not_mutated(self) -> None:
        records = [{"name": "b", "count": 1}, {"name": "a", "count": 2}]
        snapshot = [dict(r) for r in records]
        render_table(records, [NAME, COUNT], sort_by=["name"])
        self.assertEqual(records, snapshot)


if __name__ == "__main__":
    unittest.main()
