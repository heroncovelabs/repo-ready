import unittest
from dataclasses import FrozenInstanceError

from repo_ready.d30a_table_align_235 import Column, format_table

RECORDS = [{"name": "alpha", "qty": 3}, {"name": "b", "qty": 12}]
COLUMNS = [Column("name", "Name"), Column("qty", "Qty", align="right")]


def column_values(table: str, index: int = 0) -> list[str]:
    """Return the stripped cells of column ``index`` for every body line."""
    return [line.split("|")[index + 1].strip() for line in table.splitlines()[2:]]


class TestMarkdown(unittest.TestCase):
    def test_renders_aligned_table(self) -> None:
        self.assertEqual(
            format_table(RECORDS, COLUMNS),
            "| Name  | Qty |\n"
            "| :---- | --: |\n"
            "| alpha |   3 |\n"
            "| b     |  12 |\n",
        )

    def test_center_alignment(self) -> None:
        table = format_table([{"c": "x"}, {"c": "wide"}], [Column("c", align="center")])
        self.assertEqual(
            table,
            "|  c   |\n"
            "| :--: |\n"
            "|  x   |\n"
            "| wide |\n",
        )

    def test_plain_keys_and_missing_values(self) -> None:
        table = format_table([{"a": "1"}, {"a": None, "b": "2"}], ["a", "b"], missing="-")
        self.assertEqual(
            table,
            "| a   | b   |\n"
            "| :-- | :-- |\n"
            "| 1   | -   |\n"
            "| -   | 2   |\n",
        )

    def test_value_types(self) -> None:
        records = [{"v": True}, {"v": False}, {"v": 0}, {"v": -1.5}, {"v": ""}]
        self.assertEqual(column_values(format_table(records, ["v"])), ["true", "false", "0", "-1.5", ""])

    def test_extra_record_keys_are_ignored(self) -> None:
        table = format_table([{"a": "x", "ignored": "y"}], ["a"])
        self.assertNotIn("y", table)

    def test_escapes_pipes_and_control_characters(self) -> None:
        table = format_table([{"a": "x|y\nz\t\x01"}], [Column("a", header="h|1")])
        self.assertEqual(
            table,
            "| h\\|1          |\n"
            "| :------------ |\n"
            "| x\\|y\\nz\\t\\x01 |\n",
        )


class TestAscii(unittest.TestCase):
    def test_renders_boxed_table(self) -> None:
        self.assertEqual(
            format_table(RECORDS, COLUMNS, style="ascii"),
            "+-------+-----+\n"
            "| Name  | Qty |\n"
            "+-------+-----+\n"
            "| alpha |   3 |\n"
            "| b     |  12 |\n"
            "+-------+-----+\n",
        )

    def test_pipes_are_not_escaped(self) -> None:
        table = format_table([{"a": "x|y\r"}], ["a"], style="ascii")
        self.assertIn("| x|y\\r |", table)

    def test_single_character_columns(self) -> None:
        self.assertEqual(
            format_table([{"a": "1"}], ["a"], style="ascii"),
            "+---+\n| a |\n+---+\n| 1 |\n+---+\n",
        )


class TestEmptyInput(unittest.TestCase):
    def test_no_records_markdown(self) -> None:
        self.assertEqual(format_table([], ["a"]), "| a   |\n| :-- |\n")

    def test_no_records_ascii(self) -> None:
        self.assertEqual(format_table([], ["a"], style="ascii"), "+---+\n| a |\n+---+\n")

    def test_generator_records(self) -> None:
        records = ({"a": str(n)} for n in range(3))
        self.assertEqual(column_values(format_table(records, ["a"])), ["0", "1", "2"])

    def test_empty_header(self) -> None:
        self.assertEqual(format_table([], [Column("a", header="")]), "|     |\n| :-- |\n")


class TestTruncation(unittest.TestCase):
    def test_truncates_with_ellipsis(self) -> None:
        records = [{"t": "abcdefghij"}, {"t": "abcdef"}, {"t": "abcdefg"}]
        table = format_table(records, [Column("t", max_width=6)])
        self.assertEqual(column_values(table), ["abc...", "abcdef", "abc..."])

    def test_narrow_limits_cut_without_ellipsis(self) -> None:
        for width, expected in ((1, "a"), (3, "abc"), (4, "a...")):
            with self.subTest(width=width):
                table = format_table([{"t": "abcdef"}], [Column("t", max_width=width)])
                self.assertEqual(column_values(table), [expected])

    def test_header_is_truncated(self) -> None:
        table = format_table([], [Column("t", header="Long header", max_width=7)], style="ascii")
        self.assertIn("| Long... |", table)

    def test_never_splits_escape_sequences(self) -> None:
        table = format_table([{"t": "ab|cdef"}], [Column("t", max_width=6)])
        self.assertEqual(column_values(table), ["ab..."])
        for line in table.splitlines():
            self.assertLessEqual(len(line), len("| ") + 6 + len(" |"))

    def test_rendered_width_never_exceeds_limit(self) -> None:
        for width in range(1, 10):
            with self.subTest(width=width):
                table = format_table([{"t": "a\nb|c\x02d"}], [Column("t", max_width=width)], style="ascii")
                body = table.splitlines()[3]
                self.assertLessEqual(len(body[2:-2].rstrip()), width)


class TestOrdering(unittest.TestCase):
    def test_preserves_input_order_by_default(self) -> None:
        records = [{"a": "c"}, {"a": "a"}, {"a": "b"}]
        self.assertEqual(column_values(format_table(records, ["a"])), ["c", "a", "b"])

    def test_sort_mixed_types_with_empty_last(self) -> None:
        records = [{"k": "b", "i": "1"}, {"k": 2, "i": "2"}, {"k": None, "i": "3"},
                   {"k": "a", "i": "4"}, {"k": 1.5, "i": "5"}, {"i": "6"}, {"k": "", "i": "7"}]
        table = format_table(records, ["k", "i"], sort_by=["k"], missing="-")
        self.assertEqual(column_values(table, 1), ["5", "2", "4", "1", "3", "6", "7"])

    def test_multi_key_sort_is_stable(self) -> None:
        records = [
            {"g": "b", "n": 1, "id": "w"},
            {"g": "a", "n": 2, "id": "x"},
            {"g": "a", "n": 1, "id": "y"},
            {"g": "a", "n": 1, "id": "z"},
        ]
        table = format_table(records, ["g", "n", "id"], sort_by=["g", "n"])
        self.assertEqual(column_values(table, 2), ["y", "z", "x", "w"])

    def test_deterministic_regardless_of_input_order(self) -> None:
        records = [{"a": "x", "b": 2}, {"a": "y", "b": 1}, {"a": "z", "b": 3}]
        forward = format_table(records, ["a", "b"], sort_by=["b"])
        backward = format_table(records[::-1], ["a", "b"], sort_by=["b"])
        self.assertEqual(forward, backward)
        self.assertEqual(format_table(records, ["a", "b"]), format_table(records, ["a", "b"]))


class TestColumnValidation(unittest.TestCase):
    def test_title_defaults_to_key(self) -> None:
        self.assertEqual(Column("k").title, "k")
        self.assertEqual(Column("k", header="K").title, "K")

    def test_column_is_frozen(self) -> None:
        with self.assertRaises(FrozenInstanceError):
            Column("k").align = "right"  # type: ignore[misc]

    def test_invalid_column_values(self) -> None:
        cases = (
            (ValueError, {"key": ""}),
            (ValueError, {"key": "  "}),
            (ValueError, {"key": 1}),
            (TypeError, {"key": "k", "header": 1}),
            (ValueError, {"key": "k", "align": "middle"}),
            (ValueError, {"key": "k", "align": "Left"}),
            (ValueError, {"key": "k", "max_width": 0}),
            (ValueError, {"key": "k", "max_width": -1}),
            (TypeError, {"key": "k", "max_width": 2.0}),
            (TypeError, {"key": "k", "max_width": True}),
            (TypeError, {"key": "k", "max_width": "5"}),
        )
        for error, kwargs in cases:
            with self.subTest(kwargs=kwargs), self.assertRaises(error):
                Column(**kwargs)  # type: ignore[arg-type]


class TestFormatTableValidation(unittest.TestCase):
    def test_invalid_columns(self) -> None:
        cases = (
            (ValueError, []),
            (TypeError, "a"),
            (TypeError, {"a"}),
            (TypeError, [1]),
            (TypeError, [None]),
            (ValueError, ["a", "a"]),
            (ValueError, [Column("a"), "a"]),
            (ValueError, [""]),
        )
        for error, columns in cases:
            with self.subTest(columns=columns), self.assertRaises(error):
                format_table([], columns)  # type: ignore[arg-type]

    def test_invalid_records(self) -> None:
        cases = (
            (TypeError, "abc"),
            (TypeError, {"a": 1}),
            (TypeError, None),
            (TypeError, 5),
            (TypeError, [["a", 1]]),
            (TypeError, [{"a": 1}, None]),
            (TypeError, [{1: "x"}]),
            (TypeError, [{"a": [1]}]),
            (TypeError, [{"a": b"x"}]),
            (TypeError, [{"a": {"nested": 1}}]),
            (ValueError, [{"a": float("nan")}]),
            (ValueError, [{"a": float("inf")}]),
            (ValueError, [{"a": float("-inf")}]),
        )
        for error, records in cases:
            with self.subTest(records=records), self.assertRaises(error):
                format_table(records, ["a"])  # type: ignore[arg-type]

    def test_malformed_unused_field_is_still_rejected(self) -> None:
        with self.assertRaises(TypeError):
            format_table([{"a": 1, "other": object()}], ["a"])  # type: ignore[dict-item]

    def test_invalid_style(self) -> None:
        for style in ("", "Markdown", "html", None):
            with self.subTest(style=style), self.assertRaises(ValueError):
                format_table([], ["a"], style=style)  # type: ignore[arg-type]

    def test_invalid_missing(self) -> None:
        with self.assertRaises(TypeError):
            format_table([], ["a"], missing=None)  # type: ignore[arg-type]

    def test_invalid_sort_by(self) -> None:
        cases = (
            (TypeError, "a"),
            (TypeError, None),
            (ValueError, ["missing"]),
            (ValueError, [1]),
            (ValueError, ["a", "a"]),
        )
        for error, sort_by in cases:
            with self.subTest(sort_by=sort_by), self.assertRaises(error):
                format_table([], ["a"], sort_by=sort_by)  # type: ignore[arg-type]

    def test_options_are_keyword_only(self) -> None:
        with self.assertRaises(TypeError):
            format_table([], ["a"], "ascii")  # type: ignore[misc]


if __name__ == "__main__":
    unittest.main()
