import sys
import unittest
from dataclasses import FrozenInstanceError

from repo_ready.d29a_table_align_135 import ALIGNMENTS, FORMATS, Column, render_table

ROWS = [
    {"name": "alpha", "count": 3, "ok": True},
    {"name": "b", "count": 12, "ok": False},
]
COLS = [Column("name"), Column("count", "Count", align="right"), Column("ok")]


class TestMarkdownHappyPath(unittest.TestCase):
    def test_basic_layout(self) -> None:
        out = render_table(ROWS, COLS)
        self.assertEqual(
            out,
            "| name  | Count | ok    |\n"
            "| ----- | ----: | ----- |\n"
            "| alpha |     3 | true  |\n"
            "| b     |    12 | false |",
        )

    def test_center_alignment_marker(self) -> None:
        out = render_table([{"x": "ab"}], [Column("x", align="center")])
        self.assertEqual(out.splitlines()[1], "| :-: |")
        self.assertEqual(out.splitlines()[2], "| ab  |")

    def test_empty_records_still_render_header(self) -> None:
        out = render_table([], COLS)
        self.assertEqual(out.splitlines()[0], "| name | Count | ok  |")
        self.assertEqual(len(out.splitlines()), 2)

    def test_header_defaults_to_key(self) -> None:
        self.assertEqual(render_table([], [Column("abc")]).splitlines()[0], "| abc |")

    def test_accepts_tuple_of_columns_and_generator_records(self) -> None:
        out = render_table((r for r in ROWS), tuple(COLS))
        self.assertEqual(len(out.splitlines()), 4)

    def test_none_renders_empty(self) -> None:
        out = render_table([{"x": None}], [Column("x")])
        self.assertEqual(out.splitlines()[2], "|     |")

    def test_float_uses_repr(self) -> None:
        out = render_table([{"x": 1.5}], [Column("x")])
        self.assertIn("| 1.5 |", out)

    def test_no_trailing_newline(self) -> None:
        self.assertFalse(render_table(ROWS, COLS).endswith("\n"))


class TestMarkdownEscaping(unittest.TestCase):
    def test_pipe_is_escaped(self) -> None:
        out = render_table([{"x": "a|b"}], [Column("x")])
        self.assertIn("a\\|b", out)

    def test_backslash_is_escaped(self) -> None:
        out = render_table([{"x": "a\\b"}], [Column("x")])
        self.assertIn("a\\\\b", out)

    def test_newline_and_tab_become_spaces(self) -> None:
        out = render_table([{"x": "a\nb\tc\rd"}], [Column("x")])
        self.assertEqual(len(out.splitlines()), 3)
        self.assertIn("a b c d", out)

    def test_del_becomes_space(self) -> None:
        out = render_table([{"x": "a" + chr(127) + "b"}], [Column("x")])
        self.assertIn("a b", out)

    def test_non_ascii_kept_in_markdown(self) -> None:
        out = render_table([{"x": "caf\u00e9"}], [Column("x")])
        self.assertIn("caf\u00e9", out)

    def test_header_is_escaped(self) -> None:
        out = render_table([], [Column("x", "a|b")])
        self.assertIn("a\\|b", out.splitlines()[0])


class TestAsciiFormat(unittest.TestCase):
    def test_grid_layout(self) -> None:
        out = render_table(ROWS, COLS, fmt="ascii")
        self.assertEqual(
            out,
            "+-------+-------+-------+\n"
            "| name  | Count | ok    |\n"
            "+-------+-------+-------+\n"
            "| alpha |     3 | true  |\n"
            "| b     |    12 | false |\n"
            "+-------+-------+-------+",
        )

    def test_center_alignment(self) -> None:
        out = render_table([{"x": "ab"}], [Column("x", align="center")], fmt="ascii")
        self.assertEqual(out.splitlines()[3], "| ab |")
        out2 = render_table([{"x": "a"}], [Column("x", "wide!", align="center")], fmt="ascii")
        self.assertEqual(out2.splitlines()[3], "|   a   |")

    def test_output_is_pure_ascii(self) -> None:
        out = render_table([{"x": "caf\u00e9 \U0001F600 \\ \x01"}], [Column("x")], fmt="ascii")
        out.encode("ascii")
        self.assertIn("caf\\u00e9", out)
        self.assertIn("\\U0001f600", out)
        self.assertIn("\\\\", out)
        self.assertIn("\\x01", out)

    def test_control_escapes(self) -> None:
        out = render_table([{"x": "a\nb\rc\td"}], [Column("x")], fmt="ascii")
        self.assertIn("a\\nb\\rc\\td", out)
        self.assertEqual(len(out.splitlines()), 5)

    def test_pipe_not_escaped_in_ascii(self) -> None:
        out = render_table([{"x": "a|b"}], [Column("x")], fmt="ascii")
        self.assertIn("a|b", out)

    def test_del_escaped_as_hex(self) -> None:
        out = render_table([{"x": chr(127)}], [Column("x")], fmt="ascii")
        self.assertIn("\\x7f", out)

    def test_empty_records_grid(self) -> None:
        out = render_table([], [Column("x")], fmt="ascii")
        self.assertEqual(out, "+---+\n| x |\n+---+\n+---+")


class TestTruncation(unittest.TestCase):
    def test_long_value_gets_ellipsis(self) -> None:
        out = render_table([{"x": "abcdefghij"}], [Column("x", max_width=6)])
        self.assertEqual(out.splitlines()[2], "| abc... |")

    def test_value_at_limit_not_truncated(self) -> None:
        out = render_table([{"x": "abcdef"}], [Column("x", max_width=6)])
        self.assertIn("| abcdef |", out)

    def test_width_four_keeps_one_char_and_ellipsis(self) -> None:
        out = render_table([{"x": "abcdef"}], [Column("x", max_width=4)])
        self.assertIn("| a... |", out)

    def test_width_three_cuts_without_ellipsis(self) -> None:
        out = render_table([{"x": "abcdef"}], [Column("x", max_width=3)])
        self.assertIn("| abc |", out)

    def test_width_one_and_two_cut(self) -> None:
        self.assertIn("| a |", render_table([{"x": "abc"}], [Column("x", max_width=1)], fmt="ascii"))
        self.assertIn("| ab |", render_table([{"x": "abc"}], [Column("x", max_width=2)], fmt="ascii"))

    def test_header_is_truncated(self) -> None:
        out = render_table([], [Column("x", "headerlong", max_width=5)])
        self.assertEqual(out.splitlines()[0], "| he... |")

    def test_truncation_never_splits_escape(self) -> None:
        out = render_table([{"x": "\u00e9\u00e9"}], [Column("x", max_width=8)], fmt="ascii")
        # "\u00e9" is 6 chars; budget of 5 holds nothing, so only the ellipsis remains.
        self.assertIn("| ... |", out)
        self.assertNotIn("\\u00\\", out)

    def test_truncation_measured_after_escaping(self) -> None:
        # "a|b|c" escapes to 8 chars; budget 3 holds "\\|" (2 chars) but not a second one.
        out = render_table([{"x": "a|b|c"}], [Column("x", max_width=6)], fmt="markdown")
        self.assertIn("| a\\|... |", out)


class TestSorting(unittest.TestCase):
    def test_default_keeps_input_order(self) -> None:
        rows = [{"x": "b"}, {"x": "a"}]
        self.assertEqual([r.split("|")[1].strip() for r in render_table(rows, [Column("x")]).splitlines()[2:]], ["b", "a"])

    def test_sort_strings(self) -> None:
        rows = [{"x": "b"}, {"x": "a"}]
        out = render_table(rows, [Column("x")], sort_by="x")
        self.assertEqual([l.split("|")[1].strip() for l in out.splitlines()[2:]], ["a", "b"])

    def test_numbers_sort_numerically(self) -> None:
        rows = [{"n": 10}, {"n": 9}, {"n": 2.5}]
        out = render_table(rows, [Column("n")], sort_by="n")
        self.assertEqual([l.split("|")[1].strip() for l in out.splitlines()[2:]], ["2.5", "9", "10"])

    def test_none_first_then_bool_then_number_then_string(self) -> None:
        rows = [{"v": "s"}, {"v": 1}, {"v": True}, {"v": None}]
        out = render_table(rows, [Column("v")], sort_by="v")
        self.assertEqual([l.split("|")[1].strip() for l in out.splitlines()[2:]], ["", "true", "1", "s"])

    def test_sort_is_stable(self) -> None:
        rows = [{"k": 1, "t": "first"}, {"k": 1, "t": "second"}, {"k": 0, "t": "zero"}]
        out = render_table(rows, [Column("k"), Column("t")], sort_by="k")
        self.assertEqual([l.split("|")[2].strip() for l in out.splitlines()[2:]], ["zero", "first", "second"])

    def test_same_input_same_output(self) -> None:
        self.assertEqual(render_table(ROWS, COLS, sort_by="name"), render_table(ROWS, COLS, sort_by="name"))


class TestColumnValidation(unittest.TestCase):
    def test_key_must_be_str(self) -> None:
        with self.assertRaises(TypeError):
            Column(1)  # type: ignore[arg-type]

    def test_key_must_not_be_empty(self) -> None:
        with self.assertRaises(ValueError):
            Column("")

    def test_header_type(self) -> None:
        with self.assertRaises(TypeError):
            Column("x", header=3)  # type: ignore[arg-type]

    def test_align_type(self) -> None:
        with self.assertRaises(TypeError):
            Column("x", align=["left"])  # type: ignore[arg-type]

    def test_align_value(self) -> None:
        with self.assertRaises(ValueError):
            Column("x", align="justify")

    def test_max_width_type_rejects_bool(self) -> None:
        with self.assertRaises(TypeError):
            Column("x", max_width=True)  # type: ignore[arg-type]

    def test_max_width_type_rejects_float(self) -> None:
        with self.assertRaises(TypeError):
            Column("x", max_width=3.0)  # type: ignore[arg-type]

    def test_max_width_minimum(self) -> None:
        with self.assertRaises(ValueError):
            Column("x", max_width=0)

    def test_column_is_frozen(self) -> None:
        col = Column("x")
        with self.assertRaises(FrozenInstanceError):
            col.key = "y"  # type: ignore[misc]

    def test_defaults(self) -> None:
        col = Column("x")
        self.assertEqual((col.header, col.align, col.max_width), (None, "left", None))

    def test_public_constants(self) -> None:
        self.assertEqual(ALIGNMENTS, ("left", "right", "center"))
        self.assertEqual(FORMATS, ("markdown", "ascii"))


class TestRenderValidation(unittest.TestCase):
    def test_columns_must_be_list_or_tuple(self) -> None:
        with self.assertRaises(TypeError):
            render_table([], "x")  # type: ignore[arg-type]

    def test_columns_must_not_be_empty(self) -> None:
        with self.assertRaises(ValueError):
            render_table([], [])

    def test_columns_must_be_column(self) -> None:
        with self.assertRaises(TypeError):
            render_table([], ["x"])  # type: ignore[list-item]

    def test_duplicate_column_keys(self) -> None:
        with self.assertRaises(ValueError):
            render_table([], [Column("x"), Column("x", "other")])

    def test_records_must_be_iterable(self) -> None:
        with self.assertRaises(TypeError):
            render_table(5, [Column("x")])  # type: ignore[arg-type]

    def test_records_must_not_be_string(self) -> None:
        with self.assertRaises(TypeError):
            render_table("abc", [Column("x")])  # type: ignore[arg-type]

    def test_records_must_not_be_mapping(self) -> None:
        with self.assertRaises(TypeError):
            render_table({"x": 1}, [Column("x")])  # type: ignore[arg-type]

    def test_record_must_be_mapping(self) -> None:
        with self.assertRaises(TypeError):
            render_table([["x", 1]], [Column("x")])  # type: ignore[list-item]

    def test_record_key_must_be_str(self) -> None:
        with self.assertRaises(TypeError):
            render_table([{1: "a"}], [Column("x")])  # type: ignore[dict-item]

    def test_record_key_tuple_is_rejected(self) -> None:
        with self.assertRaises(TypeError):
            render_table([{("x",): "a", "x": "b"}], [Column("x")])  # type: ignore[dict-item]

    def test_missing_key(self) -> None:
        with self.assertRaises(ValueError):
            render_table([{}], [Column("x")])

    def test_unknown_key(self) -> None:
        with self.assertRaises(ValueError):
            render_table([{"x": 1, "extra": 2}], [Column("x")])

    def test_unsupported_value_type(self) -> None:
        for bad in ([1], {"a": 1}, object(), b"raw", ("t",)):
            with self.subTest(bad=type(bad).__name__):
                with self.assertRaises(TypeError):
                    render_table([{"x": bad}], [Column("x")])

    def test_nan_and_inf_rejected(self) -> None:
        for bad in (float("nan"), float("inf"), float("-inf")):
            with self.subTest(bad=bad):
                with self.assertRaises(ValueError):
                    render_table([{"x": bad}], [Column("x")])

    def test_huge_int_within_digit_limit_renders(self) -> None:
        out = render_table([{"x": 10 ** 1000}], [Column("x")])
        self.assertIn(str(10 ** 1000), out)

    def test_huge_int_over_digit_limit_is_value_error(self) -> None:
        limit = sys.get_int_max_str_digits()
        if limit == 0:
            self.skipTest("interpreter has no int str-digit limit")
        big = 10 ** limit  # has limit + 1 digits
        with self.assertRaises(ValueError):
            render_table([{"x": big}], [Column("x")])

    def test_fmt_must_be_str(self) -> None:
        with self.assertRaises(TypeError):
            render_table([{"x": 1}], [Column("x")], fmt=1)  # type: ignore[arg-type]

    def test_fmt_type_and_value(self) -> None:
        with self.assertRaises(TypeError):
            render_table([], [Column("x")], fmt=None)  # type: ignore[arg-type]
        with self.assertRaises(ValueError):
            render_table([], [Column("x")], fmt="html")

    def test_sort_by_must_be_column(self) -> None:
        with self.assertRaises(ValueError):
            render_table([], [Column("x")], sort_by="y")

    def test_sort_by_type(self) -> None:
        with self.assertRaises(TypeError):
            render_table([], [Column("x")], sort_by=["x"])  # type: ignore[arg-type]

    def test_error_on_bad_record_later_in_input(self) -> None:
        with self.assertRaises(TypeError):
            render_table([{"x": 1}, {"x": object()}], [Column("x")])


if __name__ == "__main__":
    unittest.main()
