import unittest
from dataclasses import FrozenInstanceError

from repo_ready.d30a_table_align_135 import Column, format_table

RECORDS = [
    {"name": "beta", "qty": 12, "note": "ok"},
    {"name": "alpha", "qty": 3, "note": None},
]


class TestColumn(unittest.TestCase):
    def test_defaults_and_title(self) -> None:
        col = Column("qty")
        self.assertEqual(col.title, "qty")
        self.assertEqual(col.align, "left")
        self.assertIsNone(col.max_width)
        self.assertEqual(Column("qty", header="Quantity").title, "Quantity")
        self.assertEqual(Column("qty", header="").title, "")

    def test_is_frozen(self) -> None:
        with self.assertRaises(FrozenInstanceError):
            Column("qty").key = "other"  # type: ignore[misc]

    def test_rejects_bad_key(self) -> None:
        for key in ("", "   ", None, 3):
            with self.subTest(key=key), self.assertRaises(ValueError):
                Column(key)  # type: ignore[arg-type]

    def test_rejects_bad_header(self) -> None:
        with self.assertRaises(TypeError):
            Column("a", header=5)  # type: ignore[arg-type]

    def test_rejects_bad_align(self) -> None:
        for align in ("LEFT", "middle", "", None):
            with self.subTest(align=align), self.assertRaises(ValueError):
                Column("a", align=align)  # type: ignore[arg-type]

    def test_rejects_bad_max_width(self) -> None:
        for width in (0, -1):
            with self.subTest(width=width), self.assertRaises(ValueError):
                Column("a", max_width=width)
        for width in (True, 2.0, "3"):
            with self.subTest(width=width), self.assertRaises(TypeError):
                Column("a", max_width=width)  # type: ignore[arg-type]

    def test_max_width_one_is_allowed(self) -> None:
        self.assertEqual(Column("a", max_width=1).max_width, 1)


class TestMarkdown(unittest.TestCase):
    def test_happy_path_with_alignment(self) -> None:
        columns = [
            Column("name", header="Name"),
            Column("qty", header="Qty", align="right"),
            Column("note", header="Note", align="center"),
        ]
        self.assertEqual(
            format_table(RECORDS, columns),
            "| Name  | Qty | Note |\n"
            "| :---- | --: | :--: |\n"
            "| beta  |  12 |  ok  |\n"
            "| alpha |   3 |      |",
        )

    def test_bare_keys_and_extra_record_keys(self) -> None:
        records = [{"a": "x", "ignored": object()}]
        self.assertEqual(format_table(records, ["a"]), "| a   |\n| :-- |\n| x   |")

    def test_empty_records_render_header_only(self) -> None:
        self.assertEqual(
            format_table([], [Column("id", align="right")]),
            "|  id |\n| --: |",
        )

    def test_escapes_pipes_backslashes_and_controls(self) -> None:
        records = [{"v": "a|b\\c\nd\te"}]
        self.assertEqual(
            format_table(records, ["v"]).splitlines()[2],
            "| a\\|b\\\\c d e |",
        )

    def test_replaces_c1_controls_and_unicode_line_breaks(self) -> None:
        records = [{"v": "a\x85b\N{LINE SEPARATOR}c\N{PARAGRAPH SEPARATOR}d\x7fe"}]
        out = format_table(records, ["v"])
        self.assertEqual(len(out.splitlines()), 3)
        self.assertEqual(out.splitlines()[2], "| a b c d e |")

    def test_header_is_escaped(self) -> None:
        out = format_table([], [Column("k", header="x|y")])
        self.assertEqual(out.splitlines()[0], "| x\\|y |")

    def test_value_rendering(self) -> None:
        records = [{"a": True, "b": False, "c": 1.5, "d": -7, "e": None}]
        self.assertEqual(
            format_table(records, ["a", "b", "c", "d", "e"]).splitlines()[2],
            "| true | false | 1.5 | -7  |     |",
        )

    def test_center_puts_extra_space_right(self) -> None:
        out = format_table([{"c": "ab"}], [Column("c", header="abcde", align="center")])
        self.assertEqual(out.splitlines()[2], "|  ab   |")

    def test_output_has_no_trailing_newline(self) -> None:
        self.assertFalse(format_table(RECORDS, ["name"]).endswith("\n"))


class TestAscii(unittest.TestCase):
    def test_happy_path(self) -> None:
        columns = [Column("name"), Column("qty", align="right")]
        self.assertEqual(
            format_table(RECORDS, columns, style="ascii"),
            "+-------+-----+\n"
            "| name  | qty |\n"
            "+-------+-----+\n"
            "| beta  |  12 |\n"
            "| alpha |   3 |\n"
            "+-------+-----+",
        )

    def test_empty_records(self) -> None:
        self.assertEqual(
            format_table([], ["x"], style="ascii"),
            "+---+\n| x |\n+---+",
        )

    def test_does_not_escape_pipes(self) -> None:
        out = format_table([{"v": "a|b\\"}], ["v"], style="ascii")
        self.assertIn("| a|b\\ |", out)

    def test_minimum_width_one(self) -> None:
        out = format_table([{"v": ""}], [Column("v", header="")], style="ascii")
        self.assertEqual(out, "+---+\n|   |\n+---+\n|   |\n+---+")


class TestTruncation(unittest.TestCase):
    def test_truncates_with_ellipsis(self) -> None:
        out = format_table([{"v": "abcdefgh"}], [Column("v", max_width=6)], style="ascii")
        self.assertIn("| abc... |", out)

    def test_exact_width_is_not_truncated(self) -> None:
        out = format_table([{"v": "abcdef"}], [Column("v", max_width=6)], style="ascii")
        self.assertIn("| abcdef |", out)

    def test_narrow_width_hard_cuts(self) -> None:
        for width, expected in ((1, "a"), (3, "abc"), (4, "a...")):
            with self.subTest(width=width):
                out = format_table(
                    [{"v": "abcdefgh"}], [Column("v", header="", max_width=width)], style="ascii"
                )
                self.assertEqual(out.splitlines()[3], f"| {expected} |")

    def test_header_is_truncated(self) -> None:
        out = format_table([], [Column("v", header="Very long", max_width=5)], style="ascii")
        self.assertEqual(out.splitlines()[1], "| Ve... |")

    def test_truncation_happens_before_escaping(self) -> None:
        out = format_table([{"v": "||||"}], [Column("v", max_width=2)])
        self.assertEqual(out.splitlines()[2], "| \\|\\| |")


class TestSorting(unittest.TestCase):
    def test_keeps_input_order_by_default(self) -> None:
        out = format_table(RECORDS, ["name"], style="ascii")
        self.assertLess(out.index("beta"), out.index("alpha"))

    def test_sort_ascending_and_descending(self) -> None:
        asc = format_table(RECORDS, ["name"], sort_by=["name"], style="ascii")
        self.assertLess(asc.index("alpha"), asc.index("beta"))
        desc = format_table(
            RECORDS, ["name"], sort_by=["name"], descending=True, style="ascii"
        )
        self.assertLess(desc.index("beta"), desc.index("alpha"))

    def test_multi_key_sort_is_stable_and_mixed_types(self) -> None:
        records = [
            {"g": "b", "v": "s1"},
            {"g": 2, "v": "n2"},
            {"g": None, "v": "z"},
            {"g": 1, "v": "n1"},
            {"g": "b", "v": "s0"},
        ]
        out = format_table(records, ["g", "v"], sort_by=["g"], style="ascii")
        order = [line.split("|")[2].strip() for line in out.splitlines()[3:-1]]
        self.assertEqual(order, ["z", "n1", "n2", "s1", "s0"])
        out = format_table(records, ["g", "v"], sort_by=["g", "v"], style="ascii")
        order = [line.split("|")[2].strip() for line in out.splitlines()[3:-1]]
        self.assertEqual(order, ["z", "n1", "n2", "s0", "s1"])

    def test_does_not_mutate_input(self) -> None:
        records = list(RECORDS)
        format_table(records, ["name"], sort_by=["name"])
        self.assertEqual(records, RECORDS)

    def test_accepts_generator(self) -> None:
        out = format_table((r for r in RECORDS), ["name"], sort_by=["name"])
        self.assertIn("alpha", out)

    def test_deterministic(self) -> None:
        first = format_table(RECORDS, ["name", "qty"], sort_by=["qty"])
        self.assertEqual(first, format_table(RECORDS, ["name", "qty"], sort_by=["qty"]))


class TestInvalidInput(unittest.TestCase):
    def test_bad_style(self) -> None:
        for style in ("html", "", "Markdown"):
            with self.subTest(style=style), self.assertRaises(ValueError):
                format_table([], ["a"], style=style)

    def test_bad_descending(self) -> None:
        with self.assertRaises(TypeError):
            format_table([], ["a"], descending=1)  # type: ignore[arg-type]

    def test_bad_columns(self) -> None:
        with self.assertRaises(ValueError):
            format_table([], [])
        for columns in ("a", None, {"a": 1}, [1], [Column("a"), None]):
            with self.subTest(columns=columns), self.assertRaises(TypeError):
                format_table([], columns)  # type: ignore[arg-type]
        with self.assertRaises(ValueError):
            format_table([], [""])

    def test_duplicate_columns(self) -> None:
        with self.assertRaises(ValueError):
            format_table([], ["a", Column("a", header="A")])

    def test_bad_sort_by(self) -> None:
        for sort_by in ("a", None, 3):
            with self.subTest(sort_by=sort_by), self.assertRaises(TypeError):
                format_table([], ["a"], sort_by=sort_by)  # type: ignore[arg-type]
        with self.assertRaises(TypeError):
            format_table([], ["a"], sort_by=[1])  # type: ignore[list-item]
        with self.assertRaises(ValueError):
            format_table([], ["a"], sort_by=["b"])
        with self.assertRaises(ValueError):
            format_table([], ["a"], sort_by=["a", "a"])

    def test_bad_records_container(self) -> None:
        for records in ("ab", b"ab", {"a": 1}, None, 5):
            with self.subTest(records=records), self.assertRaises(TypeError):
                format_table(records, ["a"])  # type: ignore[arg-type]

    def test_record_not_mapping(self) -> None:
        for record in (["a"], "a", None, ("a", 1)):
            with self.subTest(record=record), self.assertRaises(TypeError):
                format_table([{"a": 1}, record], ["a"])  # type: ignore[list-item]

    def test_record_missing_column(self) -> None:
        with self.assertRaisesRegex(ValueError, "record 1 is missing column 'b'"):
            format_table([{"a": 1, "b": 2}, {"a": 3}], ["a", "b"])

    def test_unsupported_value_types(self) -> None:
        for value in ([1], {"x": 1}, (1,), b"x", object(), 1j):
            with self.subTest(value=value), self.assertRaises(TypeError):
                format_table([{"a": value}], ["a"])

    def test_non_finite_floats(self) -> None:
        for value in (float("nan"), float("inf"), float("-inf")):
            with self.subTest(value=value), self.assertRaises(ValueError):
                format_table([{"a": value}], ["a"])


if __name__ == "__main__":
    unittest.main()
