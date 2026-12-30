import unittest
from collections import OrderedDict

from repo_ready.d30a_table_align_245 import (
    MIN_MAX_WIDTH,
    TRUNCATION_MARKER,
    Alignment,
    Column,
    TableStyle,
    render_table,
)

RECORDS = [
    {"name": "widget", "qty": 3, "price": 2.5},
    {"name": "gear", "qty": 12, "price": 10.0},
]
COLUMNS = [
    Column("name", header="Name"),
    Column("qty", header="Qty", align=Alignment.RIGHT),
    Column("price", align=Alignment.CENTER),
]


class TestAsciiRendering(unittest.TestCase):
    def test_happy_path(self) -> None:
        expected = "\n".join(
            [
                "+--------+-----+-------+",
                "| Name   | Qty | price |",
                "+--------+-----+-------+",
                "| widget |   3 |  2.5  |",
                "| gear   |  12 | 10.0  |",
                "+--------+-----+-------+",
            ]
        )
        self.assertEqual(render_table(RECORDS, COLUMNS), expected)

    def test_empty_records_render_header_only(self) -> None:
        expected = "\n".join(["+------+", "| Name |", "+------+"])
        self.assertEqual(render_table([], [Column("name", header="Name")]), expected)

    def test_center_puts_extra_space_on_right(self) -> None:
        out = render_table([{"k": "ab"}], [Column("k", header="abcde", align=Alignment.CENTER)])
        self.assertEqual(out.splitlines()[3], "|  ab   |")

    def test_pipe_is_literal_in_ascii(self) -> None:
        out = render_table([{"k": "a|b"}], [Column("k")])
        self.assertIn("| a|b |", out)

    def test_deterministic(self) -> None:
        self.assertEqual(render_table(RECORDS, COLUMNS), render_table(RECORDS, COLUMNS))

    def test_no_trailing_newline(self) -> None:
        self.assertFalse(render_table(RECORDS, COLUMNS).endswith("\n"))


class TestMarkdownRendering(unittest.TestCase):
    def test_happy_path(self) -> None:
        expected = "\n".join(
            [
                "| Name   | Qty | price |",
                "| :----- | --: | :---: |",
                "| widget |   3 |  2.5  |",
                "| gear   |  12 | 10.0  |",
            ]
        )
        self.assertEqual(render_table(RECORDS, COLUMNS, style=TableStyle.MARKDOWN), expected)

    def test_minimum_width_is_three(self) -> None:
        out = render_table([{"k": 1}], [Column("k", align=Alignment.CENTER)], style=TableStyle.MARKDOWN)
        self.assertEqual(out, "|  k  |\n| :-: |\n|  1  |")

    def test_empty_records(self) -> None:
        out = render_table([], [Column("k")], style=TableStyle.MARKDOWN)
        self.assertEqual(out, "| k   |\n| :-- |")

    def test_pipe_and_backslash_are_escaped(self) -> None:
        out = render_table([{"k": "a|b\\c"}], [Column("k")], style=TableStyle.MARKDOWN)
        self.assertEqual(out.splitlines()[2], "| a\\|b\\\\c |")


class TestEscaping(unittest.TestCase):
    def cell(self, value: object) -> str:
        return render_table([{"k": value}], [Column("k")]).splitlines()[3][2:-2].rstrip()

    def test_control_characters(self) -> None:
        self.assertEqual(self.cell("a\nb\tc\rd"), "a\\nb\\tc\\rd")
        self.assertEqual(self.cell("x\x00y\x7f"), "x\\x00y\\x7f")

    def test_output_is_single_line_per_row(self) -> None:
        out = render_table([{"k": "line1\nline2"}], [Column("k")])
        self.assertEqual(len(out.splitlines()), 5)

    def test_headers_are_escaped(self) -> None:
        out = render_table([], [Column("k", header="a|b")], style=TableStyle.MARKDOWN)
        self.assertEqual(out.splitlines()[0], "| a\\|b |")

    def test_scalar_formatting(self) -> None:
        self.assertEqual(self.cell(True), "true")
        self.assertEqual(self.cell(False), "false")
        self.assertEqual(self.cell(None), "")
        self.assertEqual(self.cell(-7), "-7")
        self.assertEqual(self.cell(0.1), "0.1")


class TestTruncation(unittest.TestCase):
    def test_truncates_long_values(self) -> None:
        out = render_table([{"k": "abcdefghij"}], [Column("k", max_width=6)])
        self.assertIn("| abc... |", out)

    def test_value_at_boundary_is_kept(self) -> None:
        out = render_table([{"k": "abcdef"}], [Column("k", max_width=6)])
        self.assertIn("| abcdef |", out)

    def test_value_one_over_boundary_is_truncated(self) -> None:
        out = render_table([{"k": "abcdefg"}], [Column("k", max_width=6)])
        self.assertIn("| abc... |", out)

    def test_minimum_max_width(self) -> None:
        out = render_table([{"k": "abcdef"}], [Column("k", max_width=MIN_MAX_WIDTH)])
        self.assertIn("| a" + TRUNCATION_MARKER + " |", out)

    def test_header_is_truncated(self) -> None:
        out = render_table([], [Column("k", header="Very long header", max_width=7)])
        self.assertIn("| Very... |", out)

    def test_escape_sequences_are_not_split(self) -> None:
        out = render_table([{"k": "ab\ncdef"}], [Column("k", max_width=6)])
        # Keeping the two-character "\n" escape would need 7 columns, so it is dropped whole.
        self.assertIn("| ab... |", out)

    def test_truncated_width_never_exceeds_max(self) -> None:
        for text in ["\n" * 10, "a\tb\tc\td", "|||||||", "x" * 50]:
            out = render_table([{"k": text}], [Column("k", max_width=5)], style=TableStyle.MARKDOWN)
            cell = out.splitlines()[2][2:-2]
            self.assertLessEqual(len(cell), 5, text)


class TestOrdering(unittest.TestCase):
    def names(self, out: str) -> list[str]:
        return [line.split("|")[1].strip() for line in out.splitlines()[3:-1]]

    def test_input_order_kept_by_default(self) -> None:
        self.assertEqual(self.names(render_table(RECORDS, COLUMNS)), ["widget", "gear"])

    def test_sort_ascending_and_descending(self) -> None:
        records = [{"name": "b", "qty": 2}, {"name": "a", "qty": 10}, {"name": "c", "qty": 1}]
        cols = [Column("name"), Column("qty")]
        self.assertEqual(self.names(render_table(records, cols, sort_by="qty")), ["c", "b", "a"])
        self.assertEqual(
            self.names(render_table(records, cols, sort_by="qty", descending=True)), ["a", "b", "c"]
        )

    def test_sort_is_stable(self) -> None:
        records = [{"name": "x", "g": 1}, {"name": "y", "g": 0}, {"name": "z", "g": 1}]
        cols = [Column("name"), Column("g")]
        self.assertEqual(self.names(render_table(records, cols, sort_by="g")), ["y", "x", "z"])
        self.assertEqual(
            self.names(render_table(records, cols, sort_by="g", descending=True)), ["x", "z", "y"]
        )

    def test_sort_mixed_types(self) -> None:
        records = [{"name": "s", "v": "text"}, {"name": "n", "v": None}, {"name": "i", "v": 5}]
        cols = [Column("name"), Column("v")]
        self.assertEqual(self.names(render_table(records, cols, sort_by="v")), ["n", "i", "s"])

    def test_extra_keys_ignored_and_mapping_order_irrelevant(self) -> None:
        record = OrderedDict([("qty", 1), ("extra", object()), ("name", "a")])
        out = render_table([record], [Column("name"), Column("qty")])
        self.assertIn("| a    | 1   |", out)

    def test_missing_placeholder(self) -> None:
        out = render_table([{"name": "a"}], [Column("name"), Column("qty")], missing="-")
        self.assertIn("| a    | -   |", out)


class TestColumnValidation(unittest.TestCase):
    def test_invalid_key(self) -> None:
        for key in ["", None, 3]:
            with self.assertRaises(ValueError):
                Column(key)  # type: ignore[arg-type]

    def test_invalid_header(self) -> None:
        for header in ["", 5]:
            with self.assertRaises(ValueError):
                Column("k", header=header)  # type: ignore[arg-type]

    def test_invalid_align(self) -> None:
        with self.assertRaises(TypeError):
            Column("k", align="left")  # type: ignore[arg-type]

    def test_invalid_max_width(self) -> None:
        for width in [0, -1, MIN_MAX_WIDTH - 1]:
            with self.assertRaises(ValueError):
                Column("k", max_width=width)
        for width in [True, 5.0, "5"]:
            with self.assertRaises(TypeError):
                Column("k", max_width=width)  # type: ignore[arg-type]


class TestRenderValidation(unittest.TestCase):
    def test_no_columns(self) -> None:
        with self.assertRaises(ValueError):
            render_table([], [])

    def test_columns_wrong_type(self) -> None:
        with self.assertRaises(TypeError):
            render_table([], "name")  # type: ignore[arg-type]
        with self.assertRaises(TypeError):
            render_table([], ["name"])  # type: ignore[list-item]

    def test_duplicate_columns(self) -> None:
        with self.assertRaises(ValueError):
            render_table([], [Column("k"), Column("k", header="Other")])

    def test_records_wrong_type(self) -> None:
        for records in ["abc", None, {"k": 1}, (r for r in [])]:
            with self.assertRaises(TypeError):
                render_table(records, [Column("k")])  # type: ignore[arg-type]

    def test_malformed_record(self) -> None:
        for record in [["k", 1], "k", None, 1]:
            with self.assertRaises(TypeError):
                render_table([{"k": 1}, record], [Column("k")])  # type: ignore[list-item]

    def test_non_string_record_key(self) -> None:
        with self.assertRaises(TypeError):
            render_table([{"k": 1, 2: "x"}], [Column("k")])  # type: ignore[dict-item]

    def test_missing_field_is_error_by_default(self) -> None:
        with self.assertRaisesRegex(ValueError, "record 1 is missing field 'k'"):
            render_table([{"k": 1}, {}], [Column("k")])

    def test_unsupported_values(self) -> None:
        for value in [b"x", [1], {"a": 1}, object()]:
            with self.assertRaises(TypeError):
                render_table([{"k": value}], [Column("k")])

    def test_non_finite_floats(self) -> None:
        for value in [float("nan"), float("inf"), float("-inf")]:
            with self.assertRaises(ValueError):
                render_table([{"k": value}], [Column("k")])

    def test_invalid_options(self) -> None:
        with self.assertRaises(TypeError):
            render_table([], [Column("k")], style="ascii")  # type: ignore[arg-type]
        with self.assertRaises(TypeError):
            render_table([], [Column("k")], descending=1)  # type: ignore[arg-type]
        with self.assertRaises(TypeError):
            render_table([], [Column("k")], missing=0)  # type: ignore[arg-type]
        for sort_by in [1, ["k"]]:
            with self.assertRaises(TypeError):
                render_table([], [Column("k")], sort_by=sort_by)  # type: ignore[arg-type]
        with self.assertRaises(ValueError):
            render_table([], [Column("k")], sort_by="nope")


if __name__ == "__main__":
    unittest.main()
