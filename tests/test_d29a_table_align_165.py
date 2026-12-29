import dataclasses
import unittest

from repo_ready.d29a_table_align_165 import ALIGNMENTS, Column, render_table

COLS = [
    Column("name", "Name"),
    Column("count", "Count", align="right"),
    Column("ok", "OK", align="center"),
]
ROWS = [
    {"name": "alpha", "count": 3, "ok": True},
    {"name": "beta", "count": 12, "ok": False},
]


class TestColumn(unittest.TestCase):
    def test_defaults(self) -> None:
        col = Column("k", "Header")
        self.assertEqual(col.align, "left")
        self.assertIsNone(col.max_width)

    def test_is_frozen(self) -> None:
        col = Column("k", "Header")
        with self.assertRaises(dataclasses.FrozenInstanceError):
            col.key = "other"  # type: ignore[misc]

    def test_rejects_non_str_key(self) -> None:
        with self.assertRaises(TypeError):
            Column(1, "Header")  # type: ignore[arg-type]

    def test_rejects_empty_key(self) -> None:
        with self.assertRaises(ValueError):
            Column("", "Header")

    def test_rejects_non_str_header(self) -> None:
        with self.assertRaises(TypeError):
            Column("k", None)  # type: ignore[arg-type]

    def test_rejects_non_str_align(self) -> None:
        with self.assertRaises(TypeError):
            Column("k", "H", align=["left"])  # type: ignore[arg-type]

    def test_rejects_unknown_align(self) -> None:
        with self.assertRaises(ValueError):
            Column("k", "H", align="justify")

    def test_rejects_bool_max_width(self) -> None:
        with self.assertRaises(TypeError):
            Column("k", "H", max_width=True)  # type: ignore[arg-type]

    def test_rejects_float_max_width(self) -> None:
        with self.assertRaises(TypeError):
            Column("k", "H", max_width=5.0)  # type: ignore[arg-type]

    def test_rejects_zero_max_width(self) -> None:
        with self.assertRaises(ValueError):
            Column("k", "H", max_width=0)

    def test_alignments_constant(self) -> None:
        self.assertEqual(ALIGNMENTS, ("left", "right", "center"))


class TestMarkdownRendering(unittest.TestCase):
    def test_full_table(self) -> None:
        expected = "\n".join(
            [
                "| Name  | Count |  OK   |",
                "| :---- | ----: | :---: |",
                "| alpha |     3 | true  |",
                "| beta  |    12 | false |",
            ]
        )
        self.assertEqual(render_table(ROWS, COLS), expected)

    def test_default_format_is_markdown(self) -> None:
        self.assertEqual(render_table(ROWS, COLS), render_table(ROWS, COLS, fmt="markdown"))

    def test_header_only_for_empty_records(self) -> None:
        expected = "| Name | Count | OK  |\n| :--- | ----: | :-: |"
        self.assertEqual(render_table([], COLS), expected)

    def test_pipe_and_backslash_are_escaped(self) -> None:
        out = render_table([{"name": "a|b\\c", "count": 1, "ok": True}], COLS)
        self.assertIn("a\\|b\\\\c", out)

    def test_newlines_fold_to_spaces(self) -> None:
        out = render_table([{"name": "x\r\ny\rz\nw\tv", "count": 1, "ok": True}], COLS)
        self.assertEqual(len(out.split("\n")), 3)
        self.assertIn("x y z w v", out)

    def test_pipe_in_header_is_escaped(self) -> None:
        out = render_table([], [Column("k", "a|b")])
        self.assertTrue(out.startswith("| a\\|b |"))


class TestAsciiRendering(unittest.TestCase):
    def test_full_table(self) -> None:
        expected = "\n".join(
            [
                "+-------+-------+-------+",
                "| Name  | Count |  OK   |",
                "+-------+-------+-------+",
                "| alpha |     3 | true  |",
                "| beta  |    12 | false |",
                "+-------+-------+-------+",
            ]
        )
        self.assertEqual(render_table(ROWS, COLS, fmt="ascii"), expected)

    def test_non_ascii_becomes_question_mark(self) -> None:
        out = render_table([{"name": "caf\u00e9\x01", "count": 1, "ok": True}], COLS, fmt="ascii")
        self.assertIn("caf?? ", out)
        self.assertNotIn("\x01", out)

    def test_ascii_empty_records(self) -> None:
        out = render_table([], [Column("k", "H")], fmt="ascii")
        self.assertEqual(out, "+-----+\n| H   |\n+-----+\n+-----+")


class TestAlignment(unittest.TestCase):
    def test_left_pads_right(self) -> None:
        out = render_table([{"k": "ab"}], [Column("k", "H", max_width=None)], fmt="ascii")
        self.assertIn("| ab  |", out)

    def test_right_pads_left(self) -> None:
        out = render_table([{"k": "ab"}], [Column("k", "H", align="right")], fmt="ascii")
        self.assertIn("|  ab |", out)

    def test_center_splits_gap_left_biased(self) -> None:
        out = render_table([{"k": "ab"}], [Column("k", "HEAD", align="center")], fmt="ascii")
        self.assertIn("|  ab  |", out)
        out = render_table([{"k": "abc"}], [Column("k", "HEAD", align="center")], fmt="ascii")
        self.assertIn("| abc  |", out)

    def test_markdown_separator_markers(self) -> None:
        cols = [
            Column("a", "A", align="left"),
            Column("b", "B", align="right"),
            Column("c", "C", align="center"),
        ]
        out = render_table([], cols).split("\n")[1]
        self.assertEqual(out, "| :-- | --: | :-: |")

    def test_column_width_is_minimum_three(self) -> None:
        out = render_table([{"k": ""}], [Column("k", "")], fmt="ascii")
        self.assertIn("|     |", out)


class TestTruncation(unittest.TestCase):
    def test_long_text_gets_ellipsis(self) -> None:
        out = render_table([{"k": "abcdefghij"}], [Column("k", "H", max_width=6)], fmt="ascii")
        self.assertIn("| abc... |", out)

    def test_exact_width_not_truncated(self) -> None:
        out = render_table([{"k": "abcdef"}], [Column("k", "H", max_width=6)], fmt="ascii")
        self.assertIn("| abcdef |", out)

    def test_width_at_or_below_ellipsis_hard_cuts(self) -> None:
        out = render_table([{"k": "abcdef"}], [Column("k", "H", max_width=3)], fmt="ascii")
        self.assertIn("| abc |", out)
        out = render_table([{"k": "abcdef"}], [Column("k", "H", max_width=1)], fmt="ascii")
        self.assertIn("| a   |", out)

    def test_truncation_applies_after_escaping(self) -> None:
        out = render_table([{"k": "a|b|c"}], [Column("k", "H", max_width=5)], fmt="markdown")
        self.assertIn("| a... |", out)
        out = render_table([{"k": "a|b|c"}], [Column("k", "H", max_width=6)], fmt="markdown")
        self.assertIn("| a\\|... |", out)


class TestValues(unittest.TestCase):
    def _cell(self, value: object) -> str:
        return render_table([{"k": value}], [Column("k", "H")], fmt="ascii").split("\n")[3]

    def test_none_is_empty(self) -> None:
        self.assertEqual(self._cell(None), "|     |")

    def test_bool_is_lowercase_word(self) -> None:
        self.assertIn("true", self._cell(True))
        self.assertIn("false", self._cell(False))

    def test_int_and_float(self) -> None:
        self.assertIn(" 42 ", self._cell(42))
        self.assertIn(" 1.5 ", self._cell(1.5))

    def test_large_int_renders(self) -> None:
        self.assertIn(str(10**30), self._cell(10**30))

    def test_huge_int_raises_value_error(self) -> None:
        with self.assertRaises(ValueError):
            self._cell(10**5000)

    def test_rejects_non_finite_float(self) -> None:
        for value in (float("nan"), float("inf"), float("-inf")):
            with self.subTest(value=value):
                with self.assertRaises(ValueError):
                    self._cell(value)

    def test_rejects_unsupported_types(self) -> None:
        for value in ([1], {"a": 1}, (1,), object(), b"x"):
            with self.subTest(value=value):
                with self.assertRaises(TypeError):
                    self._cell(value)


class TestRecordsAndOrdering(unittest.TestCase):
    def test_input_order_kept_without_sort(self) -> None:
        out = render_table(ROWS[::-1], COLS, fmt="ascii").split("\n")
        self.assertIn("beta", out[3])

    def test_sort_ascending_by_text(self) -> None:
        out = render_table(ROWS[::-1], COLS, fmt="ascii").split("\n")
        self.assertIn("beta", out[3])
        out = render_table(ROWS, COLS, sort_by="name", fmt="ascii").split("\n")
        self.assertIn("alpha", out[3])
        self.assertIn("beta", out[4])

    def test_sort_descending(self) -> None:
        out = render_table(ROWS, COLS, sort_by="name", descending=True, fmt="ascii").split("\n")
        self.assertIn("beta", out[3])

    def test_sort_is_stable(self) -> None:
        rows = [{"name": "x", "count": i, "ok": True} for i in range(4)]
        out = render_table(rows, COLS, sort_by="name", fmt="ascii").split("\n")
        counts = [line.split("|")[2].strip() for line in out[3:-1]]
        self.assertEqual(counts, ["0", "1", "2", "3"])

    def test_sort_is_deterministic(self) -> None:
        self.assertEqual(
            render_table(ROWS, COLS, sort_by="count"),
            render_table(ROWS, COLS, sort_by="count"),
        )

    def test_extra_keys_ignored(self) -> None:
        rows = [{"name": "a", "count": 1, "ok": True, "extra": object()}]
        plain = [{"name": "a", "count": 1, "ok": True}]
        self.assertEqual(render_table(rows, COLS), render_table(plain, COLS))

    def test_missing_key_raises(self) -> None:
        with self.assertRaises(ValueError):
            render_table([{"name": "a", "count": 1}], COLS)

    def test_non_mapping_record_raises(self) -> None:
        with self.assertRaises(TypeError):
            render_table([["a", 1, True]], COLS)  # type: ignore[list-item]

    def test_records_must_be_sequence(self) -> None:
        with self.assertRaises(TypeError):
            render_table(ROWS[0], COLS)  # type: ignore[arg-type]
        with self.assertRaises(TypeError):
            render_table("abc", COLS)  # type: ignore[arg-type]
        with self.assertRaises(TypeError):
            render_table(None, COLS)  # type: ignore[arg-type]


class TestArgumentValidation(unittest.TestCase):
    def test_columns_required(self) -> None:
        with self.assertRaises(ValueError):
            render_table(ROWS, [])

    def test_columns_must_be_sequence(self) -> None:
        with self.assertRaises(TypeError):
            render_table(ROWS, None)  # type: ignore[arg-type]
        with self.assertRaises(TypeError):
            render_table(ROWS, "name")  # type: ignore[arg-type]

    def test_columns_must_be_column_objects(self) -> None:
        with self.assertRaises(TypeError):
            render_table(ROWS, ["name"])  # type: ignore[list-item]

    def test_duplicate_keys_rejected(self) -> None:
        with self.assertRaises(ValueError):
            render_table([], [Column("k", "A"), Column("k", "B")])

    def test_unknown_format_rejected(self) -> None:
        with self.assertRaises(ValueError):
            render_table(ROWS, COLS, fmt="html")

    def test_format_must_be_str(self) -> None:
        with self.assertRaises(TypeError):
            render_table(ROWS, COLS, fmt=None)  # type: ignore[arg-type]

    def test_sort_by_must_be_column_key(self) -> None:
        with self.assertRaises(ValueError):
            render_table(ROWS, COLS, sort_by="missing")

    def test_sort_by_must_be_str(self) -> None:
        with self.assertRaises(TypeError):
            render_table(ROWS, COLS, sort_by=0)  # type: ignore[arg-type]

    def test_descending_must_be_bool(self) -> None:
        with self.assertRaises(TypeError):
            render_table(ROWS, COLS, descending=1)  # type: ignore[arg-type]


if __name__ == "__main__":
    unittest.main()
