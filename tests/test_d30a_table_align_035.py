import math
import unittest

from repo_ready.d30a_table_align_035 import (
    ALIGNMENTS,
    escape_markdown,
    format_cell,
    render_ascii_table,
    render_markdown_table,
)


class TestFormatCell(unittest.TestCase):
    def test_none_is_empty(self) -> None:
        self.assertEqual(format_cell(None), "")

    def test_bool_is_lowercase_word_not_int(self) -> None:
        self.assertEqual(format_cell(True), "true")
        self.assertEqual(format_cell(False), "false")

    def test_int_including_huge_value(self) -> None:
        self.assertEqual(format_cell(10**400), "1" + "0" * 400)

    def test_float_uses_repr(self) -> None:
        self.assertEqual(format_cell(1.5), "1.5")
        self.assertEqual(format_cell(-0.0), "-0.0")

    def test_nan_rejected(self) -> None:
        with self.assertRaises(ValueError):
            format_cell(math.nan)

    def test_infinity_rejected(self) -> None:
        with self.assertRaises(ValueError):
            format_cell(math.inf)

    def test_unsupported_type_rejected(self) -> None:
        with self.assertRaises(TypeError):
            format_cell([1])  # type: ignore[arg-type]

    def test_bytes_rejected(self) -> None:
        with self.assertRaises(TypeError):
            format_cell(b"x")  # type: ignore[arg-type]


class TestEscapeMarkdown(unittest.TestCase):
    def test_pipe_escaped(self) -> None:
        self.assertEqual(escape_markdown("a|b"), "a\\|b")

    def test_backslash_escaped_before_pipe(self) -> None:
        self.assertEqual(escape_markdown("a\\|b"), "a\\\\\\|b")

    def test_newlines_and_tabs_become_spaces(self) -> None:
        self.assertEqual(escape_markdown("a\nb\r\tc"), "a b  c")

    def test_other_control_chars_hex_escaped(self) -> None:
        self.assertEqual(escape_markdown("a\x00b\x7f"), "a\\\\x00b\\\\x7f")

    def test_non_str_rejected(self) -> None:
        with self.assertRaises(TypeError):
            escape_markdown(3)  # type: ignore[arg-type]


class TestMarkdownTable(unittest.TestCase):
    def test_basic_layout(self) -> None:
        out = render_markdown_table(["name", "n"], [["a", 1], ["bb", None]])
        self.assertEqual(
            out,
            "| name | n |\n| :--- | :--- |\n| a | 1 |\n| bb |  |\n",
        )

    def test_alignment_markers(self) -> None:
        out = render_markdown_table(
            ["a", "b", "c"], [], align=["left", "right", "center"]
        )
        self.assertEqual(out, "| a | b | c |\n| :--- | ---: | :---: |\n")

    def test_empty_rows_header_only(self) -> None:
        self.assertEqual(render_markdown_table(["x"], []), "| x |\n| :--- |\n")

    def test_pipe_in_cell_does_not_add_column(self) -> None:
        out = render_markdown_table(["x"], [["a|b"]])
        self.assertIn("| a\\|b |", out)

    def test_mapping_rows_follow_header_order(self) -> None:
        out = render_markdown_table(["a", "b"], [{"b": 2, "a": 1}])
        self.assertIn("| 1 | 2 |", out)

    def test_truncation(self) -> None:
        out = render_markdown_table(["h"], [["abcdefgh"]], max_width=6)
        self.assertIn("| abc... |", out)

    def test_truncation_applied_to_headers(self) -> None:
        out = render_markdown_table(["headerlong"], [], max_width=5)
        self.assertEqual(out, "| he... |\n| :--- |\n")

    def test_sort_by_column_is_stable(self) -> None:
        rows = [["b", "1"], ["a", "2"], ["b", "0"], ["a", "3"]]
        out = render_markdown_table(["k", "v"], rows, sort_by=0)
        body = out.splitlines()[2:]
        self.assertEqual(
            body,
            ["| a | 2 |", "| a | 3 |", "| b | 1 |", "| b | 0 |"],
        )

    def test_input_order_kept_without_sort(self) -> None:
        out = render_markdown_table(["k"], [["z"], ["a"]])
        self.assertEqual(out.splitlines()[2:], ["| z |", "| a |"])

    def test_deterministic_output(self) -> None:
        args = (["k", "v"], [["x", 1.25], ["y", True]])
        self.assertEqual(render_markdown_table(*args), render_markdown_table(*args))


class TestAsciiTable(unittest.TestCase):
    def test_basic_layout(self) -> None:
        out = render_ascii_table(["name", "n"], [["a", 1], ["bbb", None]])
        self.assertEqual(
            out,
            "+------+---+\n"
            "| name | n |\n"
            "+------+---+\n"
            "| a    | 1 |\n"
            "| bbb  |   |\n"
            "+------+---+\n",
        )

    def test_right_and_center_alignment(self) -> None:
        out = render_ascii_table(
            ["x", "yyyy"], [["1", "2"]], align=["right", "center"]
        )
        self.assertIn("| 1 |  2   |", out)

    def test_truncation_keeps_width(self) -> None:
        out = render_ascii_table(["h"], [["abcdefghij"]], max_width=5)
        self.assertEqual(out.splitlines()[3], "| ab... |")

    def test_tiny_max_width_hard_cut(self) -> None:
        out = render_ascii_table(["h"], [["abcdef"]], max_width=3)
        self.assertEqual(out.splitlines()[3], "| abc |")

    def test_newline_in_cell_is_visible(self) -> None:
        out = render_ascii_table(["h"], [["a\nb"]])
        self.assertIn("| a b |", out)

    def test_empty_rows(self) -> None:
        out = render_ascii_table(["ab"], [])
        self.assertEqual(out, "+----+\n| ab |\n+----+\n+----+\n")

    def test_sort_by(self) -> None:
        out = render_ascii_table(["k"], [["b"], ["a"]], sort_by=0)
        self.assertLess(out.index("| a"), out.index("| b"))

    def test_deterministic_output(self) -> None:
        args = (["k"], [[1], [2]])
        self.assertEqual(render_ascii_table(*args), render_ascii_table(*args))

    def test_alignment_names_exported(self) -> None:
        self.assertEqual(ALIGNMENTS, ("left", "right", "center"))


class TestHeaderValidation(unittest.TestCase):
    def test_headers_must_not_be_string(self) -> None:
        with self.assertRaises(TypeError):
            render_ascii_table("abc", [])  # type: ignore[arg-type]

    def test_headers_must_not_be_empty(self) -> None:
        with self.assertRaises(ValueError):
            render_markdown_table([], [])

    def test_header_must_be_str(self) -> None:
        with self.assertRaises(TypeError):
            render_markdown_table(["a", 1], [])  # type: ignore[list-item]

    def test_header_must_not_be_empty_string(self) -> None:
        with self.assertRaises(ValueError):
            render_markdown_table(["a", ""], [])

    def test_duplicate_headers_rejected(self) -> None:
        with self.assertRaises(ValueError):
            render_ascii_table(["a", "a"], [])

    def test_headers_must_be_sequence(self) -> None:
        with self.assertRaises(TypeError):
            render_ascii_table({"a": 1}, [])  # type: ignore[arg-type]


class TestRowValidation(unittest.TestCase):
    def test_rows_must_be_sequence(self) -> None:
        with self.assertRaises(TypeError):
            render_ascii_table(["a"], "xyz")  # type: ignore[arg-type]

    def test_row_wrong_length(self) -> None:
        with self.assertRaises(ValueError):
            render_ascii_table(["a", "b"], [[1]])

    def test_row_must_be_sequence_or_mapping(self) -> None:
        with self.assertRaises(TypeError):
            render_ascii_table(["a"], [1])  # type: ignore[list-item]

    def test_string_row_rejected(self) -> None:
        with self.assertRaises(TypeError):
            render_ascii_table(["a"], ["ab"])

    def test_mapping_unknown_key(self) -> None:
        with self.assertRaises(ValueError):
            render_ascii_table(["a"], [{"a": 1, "z": 2}])

    def test_mapping_missing_key(self) -> None:
        with self.assertRaises(ValueError):
            render_ascii_table(["a", "b"], [{"a": 1}])

    def test_mapping_non_str_key(self) -> None:
        with self.assertRaises(TypeError):
            render_ascii_table(["a"], [{1: 1, "a": 2}])

    def test_list_cell_rejected_with_row_content_not_hashed(self) -> None:
        with self.assertRaises(TypeError):
            render_ascii_table(["a"], [[[1, 2]]])

    def test_dict_cell_rejected(self) -> None:
        with self.assertRaises(TypeError):
            render_markdown_table(["a"], [[{"x": 1}]])

    def test_nan_cell_rejected(self) -> None:
        with self.assertRaises(ValueError):
            render_markdown_table(["a"], [[math.nan]])

    def test_infinite_cell_rejected(self) -> None:
        with self.assertRaises(ValueError):
            render_ascii_table(["a"], [[-math.inf]])

    def test_bad_row_index_reported_in_error(self) -> None:
        with self.assertRaisesRegex(ValueError, "row 1"):
            render_ascii_table(["a"], [[1], [1, 2]])


class TestOptionValidation(unittest.TestCase):
    def test_align_wrong_length(self) -> None:
        with self.assertRaises(ValueError):
            render_ascii_table(["a", "b"], [], align=["left"])

    def test_align_unknown_name(self) -> None:
        with self.assertRaises(ValueError):
            render_ascii_table(["a"], [], align=["top"])

    def test_align_non_str_entry(self) -> None:
        with self.assertRaises(ValueError):
            render_ascii_table(["a"], [], align=[1])  # type: ignore[list-item]

    def test_align_must_be_sequence(self) -> None:
        with self.assertRaises(TypeError):
            render_ascii_table(["a"], [], align="left")  # type: ignore[arg-type]

    def test_max_width_zero_rejected(self) -> None:
        with self.assertRaises(ValueError):
            render_ascii_table(["a"], [], max_width=0)

    def test_max_width_negative_rejected(self) -> None:
        with self.assertRaises(ValueError):
            render_markdown_table(["a"], [], max_width=-3)

    def test_max_width_bool_rejected(self) -> None:
        with self.assertRaises(TypeError):
            render_ascii_table(["a"], [], max_width=True)

    def test_max_width_float_rejected(self) -> None:
        with self.assertRaises(TypeError):
            render_ascii_table(["a"], [], max_width=4.0)  # type: ignore[arg-type]

    def test_sort_by_out_of_range(self) -> None:
        with self.assertRaises(ValueError):
            render_ascii_table(["a"], [], sort_by=1)

    def test_sort_by_negative_rejected(self) -> None:
        with self.assertRaises(ValueError):
            render_ascii_table(["a"], [], sort_by=-1)

    def test_sort_by_bool_rejected(self) -> None:
        with self.assertRaises(TypeError):
            render_ascii_table(["a"], [], sort_by=False)

    def test_sort_by_str_rejected(self) -> None:
        with self.assertRaises(TypeError):
            render_ascii_table(["a"], [], sort_by="0")  # type: ignore[arg-type]


if __name__ == "__main__":
    unittest.main()
