import dataclasses
import unittest

from repo_ready.d30b_table_align_015 import ColumnSpec, format_table


class TestColumnSpec(unittest.TestCase):
    def test_defaults(self) -> None:
        spec = ColumnSpec("name")
        self.assertEqual((spec.header, spec.align, spec.max_width), ("name", "left", None))

    def test_is_frozen(self) -> None:
        spec = ColumnSpec("name")
        with self.assertRaises(dataclasses.FrozenInstanceError):
            spec.header = "other"  # type: ignore[misc]

    def test_header_must_be_str(self) -> None:
        with self.assertRaises(TypeError):
            ColumnSpec(5)  # type: ignore[arg-type]

    def test_header_must_not_be_empty(self) -> None:
        with self.assertRaises(ValueError):
            ColumnSpec("")

    def test_align_must_be_str(self) -> None:
        with self.assertRaises(TypeError):
            ColumnSpec("a", align=["left"])  # type: ignore[arg-type]

    def test_align_must_be_known(self) -> None:
        with self.assertRaises(ValueError):
            ColumnSpec("a", align="justify")

    def test_max_width_must_be_int_or_none(self) -> None:
        with self.assertRaises(TypeError):
            ColumnSpec("a", max_width="10")  # type: ignore[arg-type]

    def test_max_width_rejects_bool(self) -> None:
        with self.assertRaises(TypeError):
            ColumnSpec("a", max_width=True)

    def test_max_width_rejects_float(self) -> None:
        with self.assertRaises(TypeError):
            ColumnSpec("a", max_width=3.0)  # type: ignore[arg-type]

    def test_max_width_must_be_positive(self) -> None:
        with self.assertRaises(ValueError):
            ColumnSpec("a", max_width=0)
        with self.assertRaises(ValueError):
            ColumnSpec("a", max_width=-4)


class TestFormatAsciiHappyPath(unittest.TestCase):
    def test_basic_table_with_mapping_and_sequence_records(self) -> None:
        out = format_table(
            ["name", "count"],
            [{"name": "alpha", "count": 3}, ["beta", 12]],
        )
        self.assertEqual(
            out,
            "\n".join(
                [
                    "+-------+-------+",
                    "| name  | count |",
                    "+-------+-------+",
                    "| alpha | 3     |",
                    "| beta  | 12    |",
                    "+-------+-------+",
                ]
            ),
        )

    def test_header_only_table_when_no_records(self) -> None:
        out = format_table(["a", "bb"], [])
        self.assertEqual(out, "+---+----+\n| a | bb |\n+---+----+")

    def test_no_trailing_newline(self) -> None:
        self.assertFalse(format_table(["a"], [["x"]]).endswith("\n"))

    def test_accepts_generator_of_records(self) -> None:
        out = format_table(["a"], (["x"] for _ in range(2)))
        self.assertEqual(out.count("| x |"), 2)

    def test_accepts_tuple_columns_and_tuple_records(self) -> None:
        out = format_table(("a", "b"), (("1", "2"),))
        self.assertIn("| 1 | 2 |", out)

    def test_column_width_follows_widest_cell_or_header(self) -> None:
        out = format_table(["long header"], [["x"]])
        self.assertEqual(out.splitlines()[1], "| long header |")
        self.assertEqual(out.splitlines()[3], "| x           |")

    def test_mixed_value_types_render_deterministically(self) -> None:
        out = format_table(["v"], [[None], [True], [False], [-7], [2.5]])
        cells = [line.split("|")[1].strip() for line in out.splitlines()[3:-1]]
        self.assertEqual(cells, ["", "true", "false", "-7", "2.5"])

    def test_none_is_empty_cell(self) -> None:
        out = format_table(["a", "b"], [[None, "x"]])
        self.assertIn("|   | x |", out)

    def test_huge_int_renders_as_text(self) -> None:
        big = 10**30
        self.assertIn(str(big), format_table(["n"], [[big]]))

    def test_float_is_repr_of_value(self) -> None:
        self.assertIn("| 1e+16 |", format_table(["n"], [[1e16]]))


class TestAlignment(unittest.TestCase):
    def test_right_alignment(self) -> None:
        out = format_table([ColumnSpec("n", align="right")], [[1], [100]])
        self.assertEqual(out.splitlines()[3:4], ["|   1 |"])
        self.assertEqual(out.splitlines()[4:5], ["| 100 |"])

    def test_center_alignment_puts_extra_space_on_right(self) -> None:
        out = format_table([ColumnSpec("c", align="center")], [["ab"], ["abcde"]])
        self.assertEqual(out.splitlines()[3], "|  ab   |")
        self.assertEqual(out.splitlines()[4], "| abcde |")

    def test_left_alignment_is_default(self) -> None:
        out = format_table([ColumnSpec("c")], [["a"], ["abc"]])
        self.assertEqual(out.splitlines()[3], "| a   |")

    def test_alignment_applies_to_header_too(self) -> None:
        out = format_table([ColumnSpec("hdr", align="right")], [["x"]])
        self.assertEqual(out.splitlines()[1], "| hdr |")
        out = format_table([ColumnSpec("h", align="right"), "z"], [["abcd", "y"]])
        self.assertEqual(out.splitlines()[1], "|    h | z |")


class TestMarkdown(unittest.TestCase):
    def test_markdown_table_with_alignment_markers(self) -> None:
        out = format_table(
            [
                "item",
                ColumnSpec("qty", align="right"),
                ColumnSpec("mid", align="center"),
            ],
            [["pen", 2, "x"]],
            style="markdown",
        )
        self.assertEqual(
            out,
            "\n".join(
                [
                    "| item | qty | mid |",
                    "| :--- | --: | :-: |",
                    "| pen  |   2 |  x  |",
                ]
            ),
        )

    def test_markdown_separator_is_at_least_three_wide(self) -> None:
        out = format_table(["a"], [["x"]], style="markdown")
        self.assertEqual(out.splitlines()[1], "| :-- |")

    def test_markdown_header_only(self) -> None:
        out = format_table(["a"], [], style="markdown")
        self.assertEqual(out, "| a |\n| :-- |")

    def test_markdown_center_column_with_width_one(self) -> None:
        out = format_table([ColumnSpec("a", align="center")], [], style="markdown")
        self.assertEqual(out.splitlines()[1], "| :-: |")


class TestEscapingAndControls(unittest.TestCase):
    def test_pipe_is_escaped_in_markdown(self) -> None:
        out = format_table(["a"], [["x|y"]], style="markdown")
        self.assertEqual(out.splitlines()[2], "| x\\|y |")

    def test_pipe_is_escaped_in_ascii(self) -> None:
        out = format_table(["a"], [["x|y"]])
        self.assertIn("| x\\|y |", out)

    def test_backslash_is_escaped(self) -> None:
        out = format_table(["a"], [["C:\\dir"]], style="markdown")
        self.assertEqual(out.splitlines()[2], "| C:\\\\dir |")

    def test_escaped_pipe_counts_as_two_columns_wide(self) -> None:
        out = format_table(["a"], [["|"]])
        self.assertEqual(out.splitlines()[3], "| \\| |")

    def test_newline_and_tab_become_spaces(self) -> None:
        out = format_table(["a"], [["x\ny\tz\r\nw"]])
        self.assertIn("| x y z  w |", out)
        self.assertEqual(len(out.splitlines()), 5)

    def test_other_c0_control_is_rejected(self) -> None:
        with self.assertRaises(ValueError):
            format_table(["a"], [["bad\x00"]])
        with self.assertRaises(ValueError):
            format_table(["a"], [["bell\x07"]])

    def test_del_is_rejected(self) -> None:
        with self.assertRaises(ValueError):
            format_table(["a"], [["x\x7f"]])

    def test_control_in_header_is_rejected(self) -> None:
        with self.assertRaises(ValueError):
            format_table(["a\x01"], [])

    def test_header_pipe_is_escaped(self) -> None:
        out = format_table(["a|b"], [], style="markdown")
        self.assertEqual(out.splitlines()[0], "| a\\|b |")


class TestTruncation(unittest.TestCase):
    def test_long_cell_ends_with_ellipsis(self) -> None:
        out = format_table([ColumnSpec("a", max_width=8)], [["abcdefghijk"]])
        self.assertEqual(out.splitlines()[3], "| abcde... |")

    def test_cell_at_exact_limit_is_not_truncated(self) -> None:
        out = format_table([ColumnSpec("a", max_width=3)], [["abc"]])
        self.assertIn("| abc |", out)

    def test_cell_one_over_limit_is_truncated(self) -> None:
        out = format_table([ColumnSpec("a", max_width=3)], [["abcd"]])
        self.assertIn("| abc |", out)
        self.assertNotIn("abcd", out)

    def test_limit_of_one_hard_cuts_without_ellipsis(self) -> None:
        out = format_table([ColumnSpec("a", max_width=1)], [["xyz"]])
        self.assertIn("| x |", out)

    def test_limit_of_three_hard_cuts_without_ellipsis(self) -> None:
        out = format_table([ColumnSpec("a", max_width=3)], [["wxyz"]])
        self.assertIn("| wxy |", out)

    def test_limit_of_four_keeps_one_char_and_ellipsis(self) -> None:
        out = format_table([ColumnSpec("a", max_width=4)], [["wxyz"]])
        self.assertIn("| wxyz |", out)
        out = format_table([ColumnSpec("a", max_width=4)], [["wxyzq"]])
        self.assertIn("| w... |", out)

    def test_truncated_header(self) -> None:
        out = format_table([ColumnSpec("headline", max_width=4)], [["x"]])
        self.assertEqual(out.splitlines()[1], "| h... |")

    def test_truncation_never_splits_an_escape(self) -> None:
        out = format_table([ColumnSpec("a", max_width=4)], [["ab|cdef"]], style="markdown")
        self.assertEqual(out.splitlines()[2], "| a... |")
        out = format_table([ColumnSpec("a", max_width=7)], [["ab|cdef"]], style="markdown")
        self.assertEqual(out.splitlines()[2], "| ab\\|... |")

    def test_truncation_is_per_column(self) -> None:
        out = format_table(
            [ColumnSpec("a", max_width=2), "b"], [["xxxxx", "yyyyy"]]
        )
        self.assertIn("| xx | yyyyy |", out)

    def test_truncated_cell_width_drives_column_width(self) -> None:
        out = format_table([ColumnSpec("a", max_width=5)], [["abcdefgh"], ["x"]])
        self.assertEqual(out.splitlines()[3], "| ab... |")
        self.assertEqual(out.splitlines()[4], "| x     |")


class TestOrderingAndSorting(unittest.TestCase):
    def test_input_order_kept_by_default(self) -> None:
        out = format_table(["n"], [["b"], ["a"], ["c"]])
        self.assertEqual([line for line in out.splitlines()[3:-1]], ["| b |", "| a |", "| c |"])

    def test_sort_by_column_is_ascending(self) -> None:
        out = format_table(["n", "v"], [["b", 1], ["a", 2], ["c", 3]], sort_by="n")
        self.assertEqual(
            [line.split("|")[1].strip() for line in out.splitlines()[3:-1]],
            ["a", "b", "c"],
        )

    def test_sort_is_stable_for_equal_keys(self) -> None:
        out = format_table(["k", "v"], [["x", 1], ["x", 2], ["a", 3]], sort_by="k")
        self.assertEqual(
            [line.split("|")[2].strip() for line in out.splitlines()[3:-1]],
            ["3", "1", "2"],
        )

    def test_sort_uses_rendered_text_of_non_str_values(self) -> None:
        out = format_table(["n"], [[10], [9], [None]], sort_by="n")
        self.assertEqual(
            [line.split("|")[1].strip() for line in out.splitlines()[3:-1]],
            ["", "10", "9"],
        )

    def test_sort_by_unknown_column_is_rejected(self) -> None:
        with self.assertRaises(ValueError):
            format_table(["a"], [], sort_by="missing")

    def test_sort_by_must_be_str(self) -> None:
        with self.assertRaises(TypeError):
            format_table(["a"], [], sort_by=0)  # type: ignore[arg-type]

    def test_output_is_deterministic(self) -> None:
        args = (["a", "b"], [{"a": "x", "b": 1}, ["y", 2]])
        self.assertEqual(format_table(*args), format_table(*args))


class TestInvalidColumns(unittest.TestCase):
    def test_columns_must_be_sequence(self) -> None:
        with self.assertRaises(TypeError):
            format_table(None, [])  # type: ignore[arg-type]
        with self.assertRaises(TypeError):
            format_table("abc", [])  # type: ignore[arg-type]
        with self.assertRaises(TypeError):
            format_table({"a": 1}, [])  # type: ignore[arg-type]

    def test_empty_columns_rejected(self) -> None:
        with self.assertRaises(ValueError):
            format_table([], [])

    def test_column_must_be_spec_or_str(self) -> None:
        with self.assertRaises(TypeError):
            format_table([5], [])  # type: ignore[list-item]
        with self.assertRaises(TypeError):
            format_table([["a"]], [])  # type: ignore[list-item]

    def test_duplicate_headers_rejected(self) -> None:
        with self.assertRaises(ValueError):
            format_table(["a", "a"], [])

    def test_empty_string_header_rejected(self) -> None:
        with self.assertRaises(ValueError):
            format_table([""], [])


class TestInvalidOptions(unittest.TestCase):
    def test_style_must_be_str(self) -> None:
        with self.assertRaises(TypeError):
            format_table(["a"], [], style=None)  # type: ignore[arg-type]

    def test_unknown_style_rejected(self) -> None:
        with self.assertRaises(ValueError):
            format_table(["a"], [], style="html")

    def test_empty_style_rejected(self) -> None:
        with self.assertRaises(ValueError):
            format_table(["a"], [], style="")

    def test_style_check_is_not_swallowed_by_truthiness(self) -> None:
        with self.assertRaises(TypeError):
            format_table(["a"], [], style=[])  # type: ignore[arg-type]


class TestInvalidRecords(unittest.TestCase):
    def test_records_must_be_iterable_not_text_or_mapping(self) -> None:
        with self.assertRaises(TypeError):
            format_table(["a"], "xyz")  # type: ignore[arg-type]
        with self.assertRaises(TypeError):
            format_table(["a"], b"xyz")  # type: ignore[arg-type]
        with self.assertRaises(TypeError):
            format_table(["a"], {"a": "x"})  # type: ignore[arg-type]
        with self.assertRaises(TypeError):
            format_table(["a"], None)  # type: ignore[arg-type]
        with self.assertRaises(TypeError):
            format_table(["a"], 5)  # type: ignore[arg-type]

    def test_record_of_wrong_type_rejected(self) -> None:
        with self.assertRaises(TypeError):
            format_table(["a"], ["text"])
        with self.assertRaises(TypeError):
            format_table(["a"], [5])  # type: ignore[list-item]
        with self.assertRaises(TypeError):
            format_table(["a"], [None])  # type: ignore[list-item]

    def test_sequence_record_wrong_length_rejected(self) -> None:
        with self.assertRaises(ValueError):
            format_table(["a", "b"], [["x"]])
        with self.assertRaises(ValueError):
            format_table(["a"], [["x", "y"]])
        with self.assertRaises(ValueError):
            format_table(["a"], [[]])

    def test_mapping_missing_key_rejected(self) -> None:
        with self.assertRaises(ValueError):
            format_table(["a", "b"], [{"a": "x"}])

    def test_mapping_unknown_key_rejected(self) -> None:
        with self.assertRaises(ValueError):
            format_table(["a"], [{"a": "x", "extra": "y"}])

    def test_empty_mapping_rejected(self) -> None:
        with self.assertRaises(ValueError):
            format_table(["a"], [{}])

    def test_mapping_non_str_key_rejected(self) -> None:
        with self.assertRaises(TypeError):
            format_table(["a"], [{1: "x"}])  # type: ignore[dict-item]

    def test_unsupported_cell_type_rejected(self) -> None:
        with self.assertRaises(TypeError):
            format_table(["a"], [[["nested"]]])
        with self.assertRaises(TypeError):
            format_table(["a"], [[{"k": 1}]])
        with self.assertRaises(TypeError):
            format_table(["a"], [[b"bytes"]])

    def test_non_finite_float_rejected(self) -> None:
        with self.assertRaises(ValueError):
            format_table(["a"], [[float("nan")]])
        with self.assertRaises(ValueError):
            format_table(["a"], [[float("inf")]])

    def test_invalid_record_later_in_input_is_still_rejected(self) -> None:
        with self.assertRaises(ValueError):
            format_table(["a"], [["ok"], ["x", "y"]])

    def test_invalid_mapping_record_is_rejected_when_sorting(self) -> None:
        with self.assertRaises(ValueError):
            format_table(["a"], [{"a": "x", "b": 1}], sort_by="a")


if __name__ == "__main__":
    unittest.main()
