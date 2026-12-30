import unittest

from repo_ready.d30a_table_align_205 import (
    ELLIPSIS,
    MIN_TRUNCATE_WIDTH,
    Align,
    Column,
    TableFormat,
    format_value,
    render_table,
)

RECORDS = [
    {"name": "apple", "qty": 3, "note": "a|b"},
    {"name": "kiwi", "qty": 12, "note": None},
]
COLUMNS = [
    Column("name", header="Name"),
    Column("qty", align=Align.RIGHT),
    Column("note", align=Align.CENTER),
]


class TestFormatValue(unittest.TestCase):
    def test_supported_values(self) -> None:
        cases = [
            (None, ""),
            (True, "true"),
            (False, "false"),
            (0, "0"),
            (-7, "-7"),
            (1.5, "1.5"),
            ("text", "text"),
            ("", ""),
        ]
        for value, expected in cases:
            with self.subTest(value=value):
                self.assertEqual(format_value(value), expected)

    def test_rejects_non_finite_floats(self) -> None:
        for value in (float("nan"), float("inf"), float("-inf")):
            with self.subTest(value=value):
                with self.assertRaises(ValueError):
                    format_value(value)

    def test_rejects_unsupported_types(self) -> None:
        for value in (b"bytes", [1], {"a": 1}, (1,), object()):
            with self.subTest(value=value):
                with self.assertRaises(TypeError):
                    format_value(value)  # type: ignore[arg-type]


class TestColumn(unittest.TestCase):
    def test_title_defaults_to_key(self) -> None:
        self.assertEqual(Column("qty").title, "qty")
        self.assertEqual(Column("qty", header="Quantity").title, "Quantity")

    def test_min_truncate_width_accepted(self) -> None:
        self.assertEqual(Column("a", max_width=MIN_TRUNCATE_WIDTH).max_width, MIN_TRUNCATE_WIDTH)

    def test_invalid_values(self) -> None:
        cases = [
            (dict(key=""), ValueError),
            (dict(key=1), TypeError),
            (dict(key="a", header=""), ValueError),
            (dict(key="a", header=3), TypeError),
            (dict(key="a", align="left"), TypeError),
            (dict(key="a", max_width=MIN_TRUNCATE_WIDTH - 1), ValueError),
            (dict(key="a", max_width=0), ValueError),
            (dict(key="a", max_width=-5), ValueError),
            (dict(key="a", max_width=True), TypeError),
            (dict(key="a", max_width=5.0), TypeError),
            (dict(key="a", max_width="5"), TypeError),
        ]
        for kwargs, error in cases:
            with self.subTest(kwargs=kwargs):
                with self.assertRaises(error):
                    Column(**kwargs)  # type: ignore[arg-type]


class TestRenderAscii(unittest.TestCase):
    def test_aligned_table(self) -> None:
        expected = (
            "+-------+-----+------+\n"
            "| Name  | qty | note |\n"
            "+-------+-----+------+\n"
            "| apple |   3 | a|b  |\n"
            "| kiwi  |  12 |      |\n"
            "+-------+-----+------+\n"
        )
        self.assertEqual(render_table(RECORDS, COLUMNS), expected)

    def test_center_alignment(self) -> None:
        table = render_table([{"c": "x"}], [Column("c", header="wide", align=Align.CENTER)])
        self.assertIn("|  x   |", table)

    def test_empty_records_render_header_only(self) -> None:
        self.assertEqual(render_table([], ["a"]), "+---+\n| a |\n+---+\n")

    def test_inferred_columns_are_sorted(self) -> None:
        table = render_table([{"b": 1, "a": 2}])
        self.assertEqual(table.splitlines()[1], "| a | b |")

    def test_string_columns_shorthand(self) -> None:
        self.assertEqual(render_table(RECORDS, ["qty"]), render_table(RECORDS, [Column("qty")]))

    def test_extra_record_keys_are_ignored(self) -> None:
        table = render_table([{"a": 1, "secret": "hunter2"}], ["a"])
        self.assertNotIn("hunter2", table)

    def test_escapes_control_characters_and_backslash(self) -> None:
        table = render_table([{"t": "a\nb\tc\rd\\e\x00f\x7f"}], ["t"])
        self.assertIn("| a\\nb\\tc\\rd\\\\e\\x00f\\x7f |", table)
        self.assertEqual(len(table.splitlines()), 5)

    def test_pipe_not_escaped_in_ascii(self) -> None:
        self.assertIn("| a|b |", render_table([{"t": "a|b"}], ["t"]))

    def test_deterministic_output(self) -> None:
        self.assertEqual(render_table(RECORDS, COLUMNS), render_table(RECORDS, COLUMNS))


class TestRenderMarkdown(unittest.TestCase):
    def test_aligned_table(self) -> None:
        expected = (
            "| Name  | qty | note |\n"
            "| :---- | --: | :--: |\n"
            "| apple |   3 | a\\|b |\n"
            "| kiwi  |  12 |      |\n"
        )
        self.assertEqual(render_table(RECORDS, COLUMNS, fmt=TableFormat.MARKDOWN), expected)

    def test_minimum_width_fits_alignment_rule(self) -> None:
        table = render_table([{"a": 1}], [Column("a", align=Align.CENTER)], fmt=TableFormat.MARKDOWN)
        self.assertEqual(table, "| a   |\n| :-: |\n|  1  |\n")

    def test_empty_records(self) -> None:
        self.assertEqual(render_table([], ["a"], fmt=TableFormat.MARKDOWN), "| a   |\n| :-- |\n")

    def test_header_is_escaped(self) -> None:
        table = render_table([], [Column("a", header="x|y")], fmt=TableFormat.MARKDOWN)
        self.assertTrue(table.startswith("| x\\|y |\n"))


class TestTruncation(unittest.TestCase):
    def test_exact_width_is_not_truncated(self) -> None:
        table = render_table([{"t": "abcd"}], [Column("t", max_width=4)])
        self.assertIn("| abcd |", table)

    def test_one_over_width_is_truncated(self) -> None:
        table = render_table([{"t": "abcde"}], [Column("t", max_width=4)])
        self.assertIn("| a" + ELLIPSIS + " |", table)

    def test_long_text(self) -> None:
        table = render_table([{"t": "hello world"}], [Column("t", max_width=8)])
        self.assertIn("| hello... |", table)

    def test_header_is_truncated(self) -> None:
        table = render_table([], [Column("t", header="Very long header", max_width=6)])
        self.assertIn("| Ver... |", table)

    def test_never_splits_escape_sequence(self) -> None:
        table = render_table(
            [{"t": "ab|cdef"}], [Column("t", max_width=5)], fmt=TableFormat.MARKDOWN
        )
        self.assertIn("| ab... |", table)
        table = render_table([{"t": "a\nbcdef"}], [Column("t", max_width=6)])
        self.assertIn("| a\\n... |", table)


class TestSorting(unittest.TestCase):
    def test_input_order_kept_by_default(self) -> None:
        rows = [{"k": "b"}, {"k": "a"}]
        lines = render_table(rows, ["k"]).splitlines()
        self.assertEqual(lines[3:5], ["| b |", "| a |"])

    def test_sort_by_mixed_types(self) -> None:
        rows = [{"k": "z"}, {"k": 2}, {"k": None}, {"k": True}, {"k": 1.5}]
        body = render_table(rows, ["k"], sort_by="k").splitlines()[3:-1]
        self.assertEqual(body, ["|      |", "| true |", "| 1.5  |", "| 2    |", "| z    |"])

    def test_sort_is_stable_both_directions(self) -> None:
        rows = [{"k": 1, "id": "a"}, {"k": 0, "id": "b"}, {"k": 1, "id": "c"}]
        ascending = render_table(rows, ["id", "k"], sort_by="k").splitlines()[3:-1]
        self.assertEqual([line[2] for line in ascending], ["b", "a", "c"])
        descending = render_table(rows, ["id", "k"], sort_by="k", descending=True).splitlines()[3:-1]
        self.assertEqual([line[2] for line in descending], ["a", "c", "b"])

    def test_sort_does_not_mutate_input(self) -> None:
        rows = [{"k": 2}, {"k": 1}]
        render_table(rows, ["k"], sort_by="k")
        self.assertEqual(rows, [{"k": 2}, {"k": 1}])


class TestInvalidInput(unittest.TestCase):
    def test_records_must_be_sequence_of_mappings(self) -> None:
        for records in ("ab", b"ab", {"a": 1}, None, 5, iter([{"a": 1}])):
            with self.subTest(records=records):
                with self.assertRaises(TypeError):
                    render_table(records, ["a"])  # type: ignore[arg-type]
        with self.assertRaises(TypeError):
            render_table([{"a": 1}, ["a", 1]], ["a"])  # type: ignore[list-item]

    def test_non_str_record_key(self) -> None:
        with self.assertRaises(TypeError):
            render_table([{1: "x"}])  # type: ignore[dict-item]

    def test_missing_key(self) -> None:
        with self.assertRaisesRegex(ValueError, "record 1 is missing keys: b"):
            render_table([{"a": 1, "b": 2}, {"a": 3}])

    def test_bad_cell_values(self) -> None:
        for value, error in ((float("nan"), ValueError), ([1], TypeError), (b"x", TypeError)):
            with self.subTest(value=value):
                with self.assertRaises(error):
                    render_table([{"a": value}], ["a"])
                with self.assertRaises(error):
                    render_table([{"a": 1}, {"a": value}], ["a"], sort_by="a")

    def test_cannot_infer_columns(self) -> None:
        for records in ([], [{}]):
            with self.subTest(records=records):
                with self.assertRaises(ValueError):
                    render_table(records)

    def test_bad_columns(self) -> None:
        with self.assertRaises(ValueError):
            render_table([], [])
        with self.assertRaises(ValueError):
            render_table([], ["a", Column("a")])
        with self.assertRaises(ValueError):
            render_table([], [""])
        for columns in ("a", [1], [None], {"a": 1}):
            with self.subTest(columns=columns):
                with self.assertRaises(TypeError):
                    render_table([], columns)  # type: ignore[arg-type]

    def test_bad_options(self) -> None:
        with self.assertRaises(TypeError):
            render_table([], ["a"], fmt="ascii")  # type: ignore[arg-type]
        with self.assertRaises(TypeError):
            render_table([], ["a"], descending=1)  # type: ignore[arg-type]
        with self.assertRaises(TypeError):
            render_table([], ["a"], sort_by=1)  # type: ignore[arg-type]
        with self.assertRaises(ValueError):
            render_table([{"a": 1, "b": 2}], ["a"], sort_by="b")


if __name__ == "__main__":
    unittest.main()
