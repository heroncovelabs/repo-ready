import dataclasses
import unittest

from repo_ready.d30a_table_align_045 import (
    ALIGN_CENTER,
    ALIGN_LEFT,
    ALIGN_RIGHT,
    ALIGNMENTS,
    Column,
    ELLIPSIS,
    MIN_COLUMN_WIDTH,
    STYLE_ASCII,
    STYLE_MARKDOWN,
    STYLES,
    render_table,
)


def _cols(*keys: str) -> list[Column]:
    return [Column(k) for k in keys]


class TestColumn(unittest.TestCase):
    def test_defaults(self) -> None:
        col = Column("name")
        self.assertEqual(col.heading, "name")
        self.assertEqual(col.align, ALIGN_LEFT)
        self.assertIsNone(col.max_width)

    def test_header_overrides_heading(self) -> None:
        self.assertEqual(Column("name", "Name").heading, "Name")

    def test_empty_header_is_allowed(self) -> None:
        self.assertEqual(Column("name", "").heading, "")

    def test_is_frozen(self) -> None:
        col = Column("name")
        with self.assertRaises(dataclasses.FrozenInstanceError):
            col.key = "other"  # type: ignore[misc]

    def test_rejects_non_str_key(self) -> None:
        with self.assertRaises(TypeError):
            Column(1)  # type: ignore[arg-type]

    def test_rejects_empty_key(self) -> None:
        with self.assertRaises(ValueError):
            Column("")

    def test_rejects_non_str_header(self) -> None:
        with self.assertRaises(TypeError):
            Column("a", header=3)  # type: ignore[arg-type]

    def test_rejects_non_str_align(self) -> None:
        with self.assertRaises(TypeError):
            Column("a", align=None)  # type: ignore[arg-type]

    def test_rejects_unknown_align(self) -> None:
        with self.assertRaises(ValueError):
            Column("a", align="justify")

    def test_rejects_bool_max_width(self) -> None:
        with self.assertRaises(TypeError):
            Column("a", max_width=True)

    def test_rejects_float_max_width(self) -> None:
        with self.assertRaises(TypeError):
            Column("a", max_width=5.0)  # type: ignore[arg-type]

    def test_rejects_zero_max_width(self) -> None:
        with self.assertRaises(ValueError):
            Column("a", max_width=0)

    def test_accepts_min_max_width(self) -> None:
        self.assertEqual(Column("a", max_width=1).max_width, 1)


class TestConstants(unittest.TestCase):
    def test_alignments_and_styles(self) -> None:
        self.assertEqual(ALIGNMENTS, ("left", "right", "center"))
        self.assertEqual(STYLES, ("ascii", "markdown"))
        self.assertEqual(ELLIPSIS, "...")
        self.assertEqual(MIN_COLUMN_WIDTH, 3)


class TestAsciiHappyPath(unittest.TestCase):
    def test_basic_table(self) -> None:
        out = render_table(
            [Column("name", "Name"), Column("n", "N", ALIGN_RIGHT)],
            [{"name": "alpha", "n": 1}, {"name": "b", "n": 200}],
        )
        self.assertEqual(
            out,
            "+-------+-----+\n"
            "| Name  |   N |\n"
            "+-------+-----+\n"
            "| alpha |   1 |\n"
            "| b     | 200 |\n"
            "+-------+-----+",
        )

    def test_default_style_is_ascii(self) -> None:
        out = render_table(_cols("a"), [{"a": "x"}])
        self.assertTrue(out.startswith("+"))

    def test_center_alignment_extra_space_goes_right(self) -> None:
        out = render_table([Column("a", align=ALIGN_CENTER)], [{"a": "ab"}])
        self.assertIn("| ab  |", out.split("\n")[3])

    def test_center_alignment_even_gap(self) -> None:
        out = render_table(
            [Column("a", align=ALIGN_CENTER)], [{"a": "abcd"}, {"a": "x"}]
        )
        self.assertEqual(out.split("\n")[4], "|  x   |")

    def test_minimum_width_applied(self) -> None:
        out = render_table(_cols("a"), [{"a": "x"}])
        self.assertIn("+-----+", out.split("\n")[0])

    def test_header_only_when_no_rows(self) -> None:
        out = render_table(_cols("a"), [])
        self.assertEqual(out, "+-----+\n| a   |\n+-----+\n+-----+")

    def test_ascii_replaces_non_ascii_with_question_mark(self) -> None:
        out = render_table(_cols("a"), [{"a": "caf\u00e9"}])
        self.assertIn("caf?", out)
        self.assertTrue(out.isascii())

    def test_output_has_no_trailing_newline(self) -> None:
        out = render_table(_cols("a"), [{"a": "x"}])
        self.assertFalse(out.endswith("\n"))


class TestMarkdownHappyPath(unittest.TestCase):
    def test_basic_table_with_alignment_markers(self) -> None:
        out = render_table(
            [
                Column("name", "Name"),
                Column("n", "N", ALIGN_RIGHT),
                Column("c", "C", ALIGN_CENTER),
            ],
            [{"name": "alpha", "n": 1, "c": "x"}],
            style=STYLE_MARKDOWN,
        )
        self.assertEqual(
            out,
            "| Name  |   N |  C  |\n"
            "| :---- | --: | :-: |\n"
            "| alpha |   1 |  x  |",
        )

    def test_markdown_header_only(self) -> None:
        out = render_table(_cols("a"), [], style=STYLE_MARKDOWN)
        self.assertEqual(out, "| a   |\n| :-- |")

    def test_markdown_keeps_non_ascii(self) -> None:
        out = render_table(_cols("a"), [{"a": "caf\u00e9"}], style=STYLE_MARKDOWN)
        self.assertIn("caf\u00e9", out)


class TestEscaping(unittest.TestCase):
    def test_pipe_is_escaped_markdown(self) -> None:
        out = render_table(_cols("a"), [{"a": "x|y"}], style=STYLE_MARKDOWN)
        self.assertIn("x\\|y", out)

    def test_pipe_is_escaped_ascii(self) -> None:
        out = render_table(_cols("a"), [{"a": "x|y"}])
        self.assertIn("x\\|y", out)

    def test_backslash_is_escaped(self) -> None:
        out = render_table(_cols("a"), [{"a": "x\\y"}], style=STYLE_MARKDOWN)
        self.assertIn("x\\\\y", out)

    def test_newline_and_tab_become_spaces(self) -> None:
        out = render_table(_cols("a"), [{"a": "x\ny\tz\r"}])
        self.assertIn("x y z", out)
        self.assertEqual(len(out.split("\n")), 5)

    def test_other_control_chars_become_spaces(self) -> None:
        out = render_table(_cols("a"), [{"a": "a\x00b\x7fc"}])
        self.assertIn("a b c", out)

    def test_header_is_escaped(self) -> None:
        out = render_table([Column("a", "h|1")], [], style=STYLE_MARKDOWN)
        self.assertIn("h\\|1", out)

    def test_escape_sequence_never_split_by_truncation(self) -> None:
        out = render_table(
            [Column("a", max_width=4)], [{"a": "ab|cd"}], style=STYLE_MARKDOWN
        )
        cell = out.split("\n")[2].split("|")[1].strip()
        self.assertEqual(cell, "a...")
        out = render_table(
            [Column("a", max_width=5)], [{"a": "a|bcd"}], style=STYLE_MARKDOWN
        )
        cell = out.split("\n")[2].split("|")[1].strip()
        self.assertEqual(cell, "a...")


class TestValues(unittest.TestCase):
    def _cell(self, value: object) -> str:
        out = render_table(_cols("a"), [{"a": value}], style=STYLE_MARKDOWN)
        return out.split("\n")[2].split("|")[1].strip()

    def test_none_is_empty(self) -> None:
        self.assertEqual(self._cell(None), "")

    def test_bool_is_lowercase_word(self) -> None:
        self.assertEqual(self._cell(True), "true")
        self.assertEqual(self._cell(False), "false")

    def test_int_rendered_plainly(self) -> None:
        self.assertEqual(self._cell(-42), "-42")
        self.assertEqual(self._cell(0), "0")

    def test_float_rendered_with_repr(self) -> None:
        self.assertEqual(self._cell(1.5), "1.5")
        self.assertEqual(self._cell(-0.0), "-0.0")

    def test_large_int_rendered(self) -> None:
        big = 10**30
        self.assertEqual(self._cell(big), str(big))

    def test_rejects_nan(self) -> None:
        with self.assertRaises(ValueError):
            render_table(_cols("a"), [{"a": float("nan")}])

    def test_rejects_infinity(self) -> None:
        with self.assertRaises(ValueError):
            render_table(_cols("a"), [{"a": float("inf")}])

    def test_rejects_list_value(self) -> None:
        with self.assertRaises(TypeError):
            render_table(_cols("a"), [{"a": ["x"]}])

    def test_rejects_dict_value(self) -> None:
        with self.assertRaises(TypeError):
            render_table(_cols("a"), [{"a": {"x": 1}}])

    def test_rejects_bytes_value(self) -> None:
        with self.assertRaises(TypeError):
            render_table(_cols("a"), [{"a": b"x"}])


class TestTruncation(unittest.TestCase):
    def test_truncates_with_ellipsis(self) -> None:
        out = render_table(
            [Column("a", max_width=6)], [{"a": "abcdefgh"}], style=STYLE_MARKDOWN
        )
        self.assertEqual(out.split("\n")[2], "| abc... |")

    def test_no_truncation_at_exact_width(self) -> None:
        out = render_table(
            [Column("a", max_width=6)], [{"a": "abcdef"}], style=STYLE_MARKDOWN
        )
        self.assertIn("abcdef", out)

    def test_width_below_four_hard_cuts(self) -> None:
        out = render_table(
            [Column("a", max_width=3)], [{"a": "abcdef"}], style=STYLE_MARKDOWN
        )
        self.assertEqual(out.split("\n")[2], "| abc |")

    def test_width_one_hard_cuts(self) -> None:
        out = render_table(
            [Column("a", max_width=1)], [{"a": "xyz"}], style=STYLE_MARKDOWN
        )
        self.assertEqual(out.split("\n")[2], "| x   |")

    def test_header_is_truncated(self) -> None:
        out = render_table(
            [Column("a", "LongHeading", max_width=5)], [], style=STYLE_MARKDOWN
        )
        self.assertEqual(out.split("\n")[0], "| Lo... |")

    def test_column_width_respects_truncated_length(self) -> None:
        out = render_table(
            [Column("a", max_width=5)],
            [{"a": "abcdefghij"}, {"a": "z"}],
        )
        self.assertEqual(out.split("\n")[0], "+-------+")

    def test_truncated_cell_is_width_bounded(self) -> None:
        out = render_table(
            [Column("a", max_width=7)], [{"a": "x" * 100}], style=STYLE_MARKDOWN
        )
        self.assertEqual(out.split("\n")[2], "| " + "x" * 4 + "... |")


class TestOrdering(unittest.TestCase):
    ROWS = [{"a": "b", "n": 2}, {"a": "a", "n": 2}, {"a": "c", "n": 1}]
    COLS = [Column("a"), Column("n")]

    def _column_a(self, out: str) -> list[str]:
        return [line.split("|")[1].strip() for line in out.split("\n")[2:]]

    def test_input_order_kept_by_default(self) -> None:
        out = render_table(self.COLS, self.ROWS, style=STYLE_MARKDOWN)
        self.assertEqual(self._column_a(out), ["b", "a", "c"])

    def test_sort_ascending(self) -> None:
        out = render_table(self.COLS, self.ROWS, style=STYLE_MARKDOWN, sort_by="a")
        self.assertEqual([l.split("|")[1].strip() for l in out.split("\n")[2:]], ["a", "b", "c"])

    def test_sort_descending(self) -> None:
        out = render_table(
            self.COLS, self.ROWS, style=STYLE_MARKDOWN, sort_by="a", descending=True
        )
        self.assertEqual([l.split("|")[1].strip() for l in out.split("\n")[2:]], ["c", "b", "a"])

    def test_sort_is_stable_on_ties(self) -> None:
        out = render_table(self.COLS, self.ROWS, style=STYLE_MARKDOWN, sort_by="n")
        self.assertEqual([l.split("|")[1].strip() for l in out.split("\n")[2:]], ["c", "b", "a"])

    def test_sort_is_deterministic(self) -> None:
        first = render_table(self.COLS, self.ROWS, sort_by="a")
        second = render_table(self.COLS, self.ROWS, sort_by="a")
        self.assertEqual(first, second)

    def test_sort_by_mixed_types_uses_rendered_text(self) -> None:
        rows = [{"a": 10, "n": 0}, {"a": None, "n": 0}, {"a": "9", "n": 0}]
        out = render_table(self.COLS, rows, style=STYLE_MARKDOWN, sort_by="a")
        self.assertEqual(
            [l.split("|")[1].strip() for l in out.split("\n")[2:]], ["", "10", "9"]
        )

    def test_sort_does_not_mutate_input(self) -> None:
        rows = [dict(r) for r in self.ROWS]
        render_table(self.COLS, rows, sort_by="a")
        self.assertEqual(rows, self.ROWS)

    def test_rejects_unknown_sort_column(self) -> None:
        with self.assertRaises(ValueError):
            render_table(self.COLS, self.ROWS, sort_by="zzz")

    def test_rejects_non_str_sort_by(self) -> None:
        with self.assertRaises(TypeError):
            render_table(self.COLS, self.ROWS, sort_by=0)  # type: ignore[arg-type]

    def test_rejects_non_bool_descending(self) -> None:
        with self.assertRaises(TypeError):
            render_table(self.COLS, self.ROWS, sort_by="a", descending=1)  # type: ignore[arg-type]


class TestEmptyInputs(unittest.TestCase):
    def test_no_columns_rejected(self) -> None:
        with self.assertRaises(ValueError):
            render_table([], [])

    def test_empty_rows_ok(self) -> None:
        self.assertIn("| a", render_table(_cols("a"), []))

    def test_empty_string_cells_ok(self) -> None:
        out = render_table(_cols("a"), [{"a": ""}])
        self.assertEqual(len(out.split("\n")), 5)


class TestInvalidArguments(unittest.TestCase):
    def test_columns_must_be_sequence(self) -> None:
        with self.assertRaises(TypeError):
            render_table("abc", [])  # type: ignore[arg-type]

    def test_columns_must_not_be_none(self) -> None:
        with self.assertRaises(TypeError):
            render_table(None, [])  # type: ignore[arg-type]

    def test_column_entries_must_be_column(self) -> None:
        with self.assertRaises(TypeError):
            render_table(["a"], [])  # type: ignore[list-item]

    def test_duplicate_column_keys_rejected(self) -> None:
        with self.assertRaises(ValueError):
            render_table([Column("a"), Column("a", "b")], [])

    def test_rows_must_be_sequence(self) -> None:
        with self.assertRaises(TypeError):
            render_table(_cols("a"), {"a": 1})  # type: ignore[arg-type]

    def test_rows_must_not_be_none(self) -> None:
        with self.assertRaises(TypeError):
            render_table(_cols("a"), None)  # type: ignore[arg-type]

    def test_row_must_be_mapping(self) -> None:
        with self.assertRaises(TypeError):
            render_table(_cols("a"), [["x"]])  # type: ignore[list-item]

    def test_row_none_rejected(self) -> None:
        with self.assertRaises(TypeError):
            render_table(_cols("a"), [None])  # type: ignore[list-item]

    def test_row_with_non_str_field_name_rejected(self) -> None:
        with self.assertRaises(TypeError):
            render_table(_cols("a"), [{"a": "x", 1: "y"}])

    def test_row_with_list_key_position_is_not_hashed(self) -> None:
        # A list is not a valid record at all; it must fail as a row, not on hashing.
        with self.assertRaises(TypeError):
            render_table(_cols("a"), [[["a"]]])  # type: ignore[list-item]

    def test_missing_field_rejected(self) -> None:
        with self.assertRaises(ValueError):
            render_table(_cols("a", "b"), [{"a": "x"}])

    def test_extra_field_rejected(self) -> None:
        with self.assertRaises(ValueError):
            render_table(_cols("a"), [{"a": "x", "b": "y"}])

    def test_extra_field_rejected_even_when_value_is_bad(self) -> None:
        with self.assertRaises(ValueError):
            render_table(_cols("a"), [{"a": "x", "b": ["unhashable"]}])

    def test_style_must_be_str(self) -> None:
        with self.assertRaises(TypeError):
            render_table(_cols("a"), [], style=None)  # type: ignore[arg-type]

    def test_style_must_be_known(self) -> None:
        with self.assertRaises(ValueError):
            render_table(_cols("a"), [], style="html")

    def test_error_in_later_row_reported(self) -> None:
        with self.assertRaises(ValueError):
            render_table(_cols("a"), [{"a": "ok"}, {"b": "bad"}])

    def test_bad_cell_type_in_later_row_rejected(self) -> None:
        with self.assertRaises(TypeError):
            render_table(_cols("a"), [{"a": "ok"}, {"a": object()}])

    def test_all_rows_validated_before_output(self) -> None:
        rows = [{"a": "ok"}, {"a": float("nan")}]
        with self.assertRaises(ValueError):
            render_table(_cols("a"), rows)


class TestDeterminism(unittest.TestCase):
    def test_same_input_same_output(self) -> None:
        cols = [Column("a", "A", ALIGN_RIGHT, max_width=6), Column("b")]
        rows = [{"a": "x" * 20, "b": 1.25}, {"a": None, "b": True}]
        first = render_table(cols, rows, style=STYLE_MARKDOWN)
        second = render_table(cols, rows, style=STYLE_MARKDOWN)
        self.assertEqual(first, second)

    def test_ascii_output_is_ascii_only(self) -> None:
        out = render_table(_cols("a"), [{"a": "\u4e2d\u6587"}])
        self.assertTrue(out.isascii())


if __name__ == "__main__":
    unittest.main()
