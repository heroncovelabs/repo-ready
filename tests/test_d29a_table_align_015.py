import dataclasses
import unittest

from repo_ready.d29a_table_align_015 import (
    ALIGNMENTS,
    FORMATS,
    Column,
    TableAlignError,
    render_table,
)

NAME = Column("name", "Name")
COUNT = Column("count", "Count", align="right")


class TestHappyPaths(unittest.TestCase):
    def test_ascii_grid_layout(self) -> None:
        out = render_table([NAME, COUNT], [{"name": "alpha", "count": 3}])
        self.assertEqual(
            out.split("\n"),
            [
                "+-------+-------+",
                "| Name  | Count |",
                "+-------+-------+",
                "| alpha |     3 |",
                "+-------+-------+",
            ],
        )

    def test_markdown_layout_with_alignment_row(self) -> None:
        cols = [Column("a", "A", align="left"), Column("b", "B", align="right"),
                Column("c", "C", align="center")]
        out = render_table(cols, [{"a": "x", "b": 1, "c": "y"}], fmt="markdown")
        self.assertEqual(
            out.split("\n"),
            [
                "| A   |   B |  C  |",
                "| --- | --: | :-: |",
                "| x   |   1 |  y  |",
            ],
        )

    def test_header_defaults_to_key(self) -> None:
        out = render_table([Column("version")], [{"version": "3.12"}])
        self.assertEqual(out.split("\n")[1], "| version |")

    def test_center_alignment_pads_extra_space_on_right(self) -> None:
        out = render_table([Column("v", align="center")], [{"v": "ab"}, {"v": "abcde"}])
        self.assertEqual(out.split("\n")[3], "|  ab   |")

    def test_scalar_values_render_as_text(self) -> None:
        cols = [Column("b"), Column("i"), Column("f"), Column("n")]
        out = render_table(cols, [{"b": True, "i": -7, "f": 1.5, "n": None}],
                           fmt="markdown")
        self.assertEqual(out.split("\n")[2], "| true | -7  | 1.5 |     |")

    def test_big_integer_is_rendered_without_float_conversion(self) -> None:
        big = 10 ** 400
        out = render_table([Column("n")], [{"n": big}])
        self.assertIn(str(big), out)

    def test_no_trailing_newline(self) -> None:
        self.assertFalse(render_table([NAME], [{"name": "x"}]).endswith("\n"))

    def test_constants_and_column_are_frozen(self) -> None:
        self.assertEqual(ALIGNMENTS, ("left", "right", "center"))
        self.assertEqual(FORMATS, ("ascii", "markdown"))
        with self.assertRaises(dataclasses.FrozenInstanceError):
            NAME.key = "other"  # type: ignore[misc]


class TestEmptyAndBoundary(unittest.TestCase):
    def test_no_records_gives_header_only(self) -> None:
        out = render_table([NAME], [])
        self.assertEqual(
            out.split("\n"), ["+------+", "| Name |", "+------+", "+------+"]
        )

    def test_empty_string_cell_keeps_column(self) -> None:
        out = render_table([NAME], [{"name": ""}])
        self.assertEqual(out.split("\n")[3], "|      |")

    def test_no_records_markdown(self) -> None:
        out = render_table([NAME], [], fmt="markdown")
        self.assertEqual(out.split("\n"), ["| Name |", "| ---- |"])

    def test_max_width_one_keeps_single_character(self) -> None:
        out = render_table([Column("a", max_width=1)], [{"a": "xyz"}], fmt="markdown")
        self.assertEqual(out.split("\n")[2], "| x   |")

    def test_max_width_at_ellipsis_length_has_no_marker(self) -> None:
        out = render_table([Column("a", max_width=3)], [{"a": "wxyz"}], fmt="markdown")
        self.assertEqual(out.split("\n")[2], "| wxy |")

    def test_max_width_four_adds_marker(self) -> None:
        out = render_table([Column("a", max_width=4)], [{"a": "wxyzw"}], fmt="markdown")
        self.assertEqual(out.split("\n")[2], "| w... |")

    def test_value_exactly_max_width_is_not_truncated(self) -> None:
        out = render_table([Column("a", max_width=4)], [{"a": "abcd"}], fmt="markdown")
        self.assertEqual(out.split("\n")[2], "| abcd |")

    def test_truncation_also_applies_to_header(self) -> None:
        out = render_table([Column("a", "Header", max_width=4)], [{"a": "x"}],
                           fmt="markdown")
        self.assertEqual(out.split("\n")[0], "| H... |")

    def test_widths_follow_widest_cell_and_header(self) -> None:
        out = render_table([Column("a", "A")], [{"a": "short"}, {"a": "much longer"}])
        lines = out.split("\n")
        self.assertEqual(len({len(line) for line in lines}), 1)
        self.assertEqual(len(lines[1]), len("| much longer |"))


class TestEscapingAndNormalisation(unittest.TestCase):
    def test_markdown_escapes_pipe(self) -> None:
        out = render_table([Column("a")], [{"a": "x|y"}], fmt="markdown")
        self.assertEqual(out.split("\n")[2], "| x\\|y |")

    def test_markdown_escapes_backslash(self) -> None:
        out = render_table([Column("a")], [{"a": "x\\y"}], fmt="markdown")
        self.assertEqual(out.split("\n")[2], "| x\\\\y |")

    def test_ascii_does_not_escape_pipe(self) -> None:
        out = render_table([Column("a")], [{"a": "x|y"}])
        self.assertIn("| x|y |", out)

    def test_newline_and_tab_become_spaces(self) -> None:
        out = render_table([Column("a")], [{"a": "one\ntwo\tthree\r"}], fmt="markdown")
        self.assertEqual(out.split("\n")[2], "| one two three  |")

    def test_control_character_becomes_space(self) -> None:
        out = render_table([Column("a")], [{"a": "a\x07b"}], fmt="markdown")
        self.assertEqual(out.split("\n")[2], "| a b |")

    def test_delete_character_becomes_space(self) -> None:
        out = render_table([Column("a")], [{"a": "a\x7fb"}])
        self.assertIn("| a b |", out)

    def test_non_ascii_becomes_question_mark(self) -> None:
        out = render_table([Column("a")], [{"a": "caf\u00e9"}], fmt="markdown")
        self.assertEqual(out.split("\n")[2], "| caf? |")
        out.encode("ascii")

    def test_escape_pair_is_not_split_by_truncation(self) -> None:
        # Budget before the marker is 3: "a", "b" and the escape "\|" (2) would
        # need 4, so the escape is dropped whole rather than split.
        out = render_table([Column("a", max_width=6)], [{"a": "ab|cdef"}],
                           fmt="markdown")
        self.assertEqual(out.split("\n")[2], "| ab... |")

    def test_escaped_width_counts_for_max_width(self) -> None:
        out = render_table([Column("a", max_width=3)], [{"a": "a|b"}], fmt="markdown")
        self.assertEqual(out.split("\n")[2], "| a\\| |")
        self.assertEqual(len(out.split("\n")[2]), len(out.split("\n")[0]))


class TestOrdering(unittest.TestCase):
    RECORDS = [
        {"name": "beta", "count": 2},
        {"name": "alpha", "count": 10},
        {"name": "beta", "count": 1},
    ]

    def test_input_order_kept_without_sort(self) -> None:
        out = render_table([NAME, COUNT], self.RECORDS, fmt="markdown").split("\n")
        self.assertEqual([line.split("|")[1].strip() for line in out[2:]],
                         ["beta", "alpha", "beta"])

    def test_sort_by_single_column_is_stable(self) -> None:
        out = render_table([NAME, COUNT], self.RECORDS, fmt="markdown",
                           sort_by=["name"]).split("\n")
        self.assertEqual([line.split("|")[2].strip() for line in out[2:]],
                         ["10", "2", "1"])

    def test_sort_by_multiple_columns(self) -> None:
        out = render_table([NAME, COUNT], self.RECORDS, fmt="markdown",
                           sort_by=["name", "count"]).split("\n")
        self.assertEqual([line.split("|")[2].strip() for line in out[2:]],
                         ["10", "1", "2"])

    def test_sort_by_empty_sequence_keeps_order(self) -> None:
        out = render_table([NAME, COUNT], self.RECORDS, fmt="markdown", sort_by=[])
        self.assertEqual(out, render_table([NAME, COUNT], self.RECORDS, fmt="markdown"))

    def test_output_is_deterministic(self) -> None:
        first = render_table([NAME, COUNT], self.RECORDS, sort_by=["count"])
        second = render_table([NAME, COUNT], self.RECORDS, sort_by=["count"])
        self.assertEqual(first, second)

    def test_sort_on_none_cell_uses_empty_text(self) -> None:
        out = render_table([NAME], [{"name": "b"}, {"name": None}, {"name": "a"}],
                           fmt="markdown", sort_by=["name"]).split("\n")
        self.assertEqual([line.split("|")[1].strip() for line in out[2:]], ["", "a", "b"])


class TestInvalidColumns(unittest.TestCase):
    def assertInvalid(self, fn):
        with self.assertRaises(TableAlignError):
            fn()

    def test_column_key_must_be_str(self) -> None:
        self.assertInvalid(lambda: Column(1))  # type: ignore[arg-type]

    def test_column_key_must_not_be_empty(self) -> None:
        self.assertInvalid(lambda: Column(""))

    def test_column_header_must_be_str_or_none(self) -> None:
        self.assertInvalid(lambda: Column("a", header=3))  # type: ignore[arg-type]

    def test_column_header_must_not_be_empty(self) -> None:
        self.assertInvalid(lambda: Column("a", header=""))

    def test_column_align_must_be_known(self) -> None:
        self.assertInvalid(lambda: Column("a", align="justify"))

    def test_column_align_must_be_str(self) -> None:
        self.assertInvalid(lambda: Column("a", align=["left"]))  # type: ignore[arg-type]

    def test_max_width_must_be_positive(self) -> None:
        self.assertInvalid(lambda: Column("a", max_width=0))

    def test_max_width_rejects_bool(self) -> None:
        self.assertInvalid(lambda: Column("a", max_width=True))  # type: ignore[arg-type]

    def test_max_width_rejects_float(self) -> None:
        self.assertInvalid(lambda: Column("a", max_width=2.0))  # type: ignore[arg-type]

    def test_columns_must_not_be_empty(self) -> None:
        self.assertInvalid(lambda: render_table([], []))

    def test_columns_must_not_be_a_string(self) -> None:
        self.assertInvalid(lambda: render_table("name", []))

    def test_columns_must_be_column_instances(self) -> None:
        self.assertInvalid(lambda: render_table(["name"], []))

    def test_duplicate_column_key_rejected(self) -> None:
        self.assertInvalid(lambda: render_table([Column("a"), Column("a")], []))

    def test_unknown_format_rejected(self) -> None:
        self.assertInvalid(lambda: render_table([NAME], [], fmt="html"))

    def test_format_must_be_str(self) -> None:
        self.assertInvalid(lambda: render_table([NAME], [], fmt=None))  # type: ignore[arg-type]

    def test_sort_by_unknown_column_rejected(self) -> None:
        self.assertInvalid(lambda: render_table([NAME], [], sort_by=["missing"]))

    def test_sort_by_must_not_be_plain_string(self) -> None:
        self.assertInvalid(lambda: render_table([NAME], [], sort_by="name"))

    def test_sort_by_entries_must_be_str(self) -> None:
        self.assertInvalid(lambda: render_table([NAME], [], sort_by=[1]))  # type: ignore[list-item]


class TestInvalidRecords(unittest.TestCase):
    def assertInvalid(self, records, **kwargs):
        with self.assertRaises(TableAlignError):
            render_table([NAME], records, **kwargs)

    def test_records_must_be_a_sequence(self) -> None:
        self.assertInvalid({"name": "x"})

    def test_records_must_not_be_a_string(self) -> None:
        self.assertInvalid("abc")

    def test_record_must_be_mapping(self) -> None:
        self.assertInvalid([["x"]])

    def test_record_missing_field_rejected(self) -> None:
        self.assertInvalid([{}])

    def test_record_unknown_field_rejected_even_if_unused(self) -> None:
        self.assertInvalid([{"name": "x", "extra": 1}])

    def test_record_field_names_must_be_str(self) -> None:
        self.assertInvalid([{"name": "x", 1: "y"}])

    def test_list_cell_rejected_without_hashing(self) -> None:
        self.assertInvalid([{"name": ["a", ["b"]]}])

    def test_dict_cell_rejected(self) -> None:
        self.assertInvalid([{"name": {"a": 1}}])

    def test_bytes_cell_rejected(self) -> None:
        self.assertInvalid([{"name": b"x"}])

    def test_nan_cell_rejected(self) -> None:
        self.assertInvalid([{"name": float("nan")}])

    def test_infinite_cell_rejected(self) -> None:
        self.assertInvalid([{"name": float("inf")}])

    def test_invalid_record_later_in_list_is_rejected(self) -> None:
        self.assertInvalid([{"name": "ok"}, {"name": object()}])

    def test_invalid_record_with_sort_is_rejected(self) -> None:
        self.assertInvalid([{"name": "b"}, {"name": [1]}], sort_by=["name"])

    def test_error_is_value_error(self) -> None:
        self.assertTrue(issubclass(TableAlignError, ValueError))


if __name__ == "__main__":
    unittest.main()
