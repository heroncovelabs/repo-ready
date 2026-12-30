import dataclasses
import unittest

from repo_ready.d30b_table_align_235 import (
    ELLIPSIS,
    Column,
    escape_cell,
    render_table,
    truncate_text,
)

RECORDS = [
    {"name": "alpha", "count": 3},
    {"name": "be", "count": 12},
]


class ColumnTests(unittest.TestCase):
    def test_defaults(self):
        column = Column("name")
        self.assertEqual(column.header, "name")
        self.assertEqual(column.align, "left")
        self.assertIsNone(column.max_width)

    def test_title_overrides_header(self):
        self.assertEqual(Column("name", title="Name").header, "Name")

    def test_is_frozen(self):
        with self.assertRaises(dataclasses.FrozenInstanceError):
            Column("name").align = "right"  # type: ignore[misc]

    def test_rejects_empty_or_non_string_key(self):
        for key in ("", None, 3):
            with self.subTest(key=key), self.assertRaises(ValueError):
                Column(key)  # type: ignore[arg-type]

    def test_rejects_non_string_title(self):
        with self.assertRaises(TypeError):
            Column("name", title=5)  # type: ignore[arg-type]

    def test_rejects_unknown_alignment(self):
        with self.assertRaises(ValueError):
            Column("name", align="justify")

    def test_rejects_bad_max_width(self):
        with self.assertRaises(TypeError):
            Column("name", max_width="10")  # type: ignore[arg-type]
        with self.assertRaises(TypeError):
            Column("name", max_width=True)
        with self.assertRaises(ValueError):
            Column("name", max_width=0)
        with self.assertRaises(ValueError):
            Column("name", max_width=-4)

    def test_accepts_boundary_max_width(self):
        self.assertEqual(Column("name", max_width=1).max_width, 1)


class TruncateTests(unittest.TestCase):
    def test_none_width_keeps_text(self):
        self.assertEqual(truncate_text("abcdef", None), "abcdef")

    def test_short_text_untouched(self):
        self.assertEqual(truncate_text("abc", 3), "abc")
        self.assertEqual(truncate_text("abc", 10), "abc")

    def test_long_text_gets_ellipsis(self):
        self.assertEqual(truncate_text("abcdefgh", 6), "abc" + ELLIPSIS)

    def test_tiny_width_cuts_without_ellipsis(self):
        self.assertEqual(truncate_text("abcdefgh", 1), "a")
        self.assertEqual(truncate_text("abcdefgh", 3), "abc")

    def test_empty_text(self):
        self.assertEqual(truncate_text("", 2), "")


class EscapeTests(unittest.TestCase):
    def test_none_is_empty(self):
        self.assertEqual(escape_cell(None), "")

    def test_non_string_values_use_str(self):
        self.assertEqual(escape_cell(12), "12")
        self.assertEqual(escape_cell(True), "True")

    def test_control_characters_escaped(self):
        self.assertEqual(escape_cell("a\nb\rc\td"), "a\\nb\\rc\\td")

    def test_pipe_escaped_only_in_markdown(self):
        self.assertEqual(escape_cell("a|b", "markdown"), "a\\|b")
        self.assertEqual(escape_cell("a|b", "ascii"), "a|b")

    def test_unknown_style_rejected(self):
        with self.assertRaises(ValueError):
            escape_cell("x", "html")


class RenderAsciiTests(unittest.TestCase):
    def test_basic_layout(self):
        table = render_table(RECORDS, ["name", "count"])
        self.assertEqual(
            table,
            "\n".join(
                [
                    "+-------+-------+",
                    "| name  | count |",
                    "+-------+-------+",
                    "| alpha | 3     |",
                    "| be    | 12    |",
                    "+-------+-------+",
                ]
            ),
        )

    def test_right_and_center_alignment(self):
        table = render_table(
            [{"v": "ab"}],
            [Column("v", title="value", align="right")],
        )
        lines = table.split("\n")
        self.assertEqual(lines[3], "|    ab |")

        centered = render_table([{"v": "ab"}], [Column("v", title="value", align="center")])
        self.assertEqual(centered.split("\n")[3], "|   ab  |")

    def test_title_used_as_header(self):
        table = render_table(RECORDS, [Column("name", title="Name")])
        self.assertIn("| Name  |", table)

    def test_max_width_truncates_cells_and_header(self):
        table = render_table(
            [{"text": "abcdefghij"}],
            [Column("text", max_width=6)],
        )
        self.assertEqual(
            table.split("\n"),
            [
                "+--------+",
                "| text   |",
                "+--------+",
                "| abc... |",
                "+--------+",
            ],
        )

    def test_none_cell_renders_empty(self):
        table = render_table([{"a": None}], ["a"])
        self.assertEqual(table.split("\n")[3], "|   |")

    def test_string_keys_are_accepted(self):
        self.assertEqual(
            render_table(RECORDS, ["name"]),
            render_table(RECORDS, [Column("name")]),
        )

    def test_extra_record_keys_ignored(self):
        records = [{"name": "x", "secret": "hidden"}]
        self.assertNotIn("hidden", render_table(records, ["name"]))

    def test_no_records_renders_header_only(self):
        table = render_table([], ["name"])
        self.assertEqual(table.split("\n"), ["+------+", "| name |", "+------+", "+------+"])

    def test_default_style_is_ascii(self):
        self.assertEqual(render_table(RECORDS, ["name"]), render_table(RECORDS, ["name"], style="ascii"))

    def test_control_characters_stay_on_one_line(self):
        table = render_table([{"a": "x\ny"}], ["a"])
        self.assertIn("x\\ny", table)
        self.assertEqual(len(table.split("\n")), 5)


class RenderMarkdownTests(unittest.TestCase):
    def test_basic_layout(self):
        table = render_table(RECORDS, ["name", "count"], style="markdown")
        self.assertEqual(
            table.split("\n"),
            [
                "| name  | count |",
                "| :---- | :---- |",
                "| alpha | 3     |",
                "| be    | 12    |",
            ],
        )

    def test_alignment_markers(self):
        table = render_table(
            [{"a": "x", "b": "y", "c": "z"}],
            [
                Column("a", align="left", title="A"),
                Column("b", align="right", title="B"),
                Column("c", align="center", title="C"),
            ],
            style="markdown",
        )
        separator = table.split("\n")[1]
        self.assertEqual(separator, "| :-- | --: | :-: |")

    def test_minimum_separator_width(self):
        table = render_table([{"a": "x"}], ["a"], style="markdown")
        self.assertEqual(table.split("\n")[1], "| :-- |")

    def test_pipes_escaped(self):
        table = render_table([{"a": "x|y"}], ["a"], style="markdown")
        self.assertIn("x\\|y", table)

    def test_no_records_renders_header_and_separator(self):
        self.assertEqual(
            render_table([], ["name"], style="markdown"),
            "| name |\n| :--- |",
        )


class SortingTests(unittest.TestCase):
    def test_sort_by_column_is_stable(self):
        records = [
            {"k": "b", "i": 1},
            {"k": "a", "i": 2},
            {"k": "b", "i": 3},
            {"k": "a", "i": 4},
        ]
        table = render_table(records, ["k", "i"], style="markdown", sort_by="k")
        rows = [line.split("|")[1:-1] for line in table.split("\n")[2:]]
        self.assertEqual([row[1].strip() for row in rows], ["2", "4", "1", "3"])

    def test_sort_is_deterministic_across_calls(self):
        records = [{"k": "z"}, {"k": None}, {"k": "m"}]
        first = render_table(records, ["k"], sort_by="k")
        second = render_table(list(reversed(records)), ["k"], sort_by="k")
        self.assertEqual(first, second)

    def test_no_sort_keeps_input_order(self):
        records = [{"k": "z"}, {"k": "a"}]
        lines = render_table(records, ["k"], style="markdown").split("\n")
        self.assertIn("z", lines[2])
        self.assertIn("a", lines[3])

    def test_sort_by_unknown_column_rejected(self):
        with self.assertRaises(ValueError):
            render_table(RECORDS, ["name"], sort_by="count")


class ValidationTests(unittest.TestCase):
    def test_unknown_style_rejected(self):
        with self.assertRaises(ValueError):
            render_table(RECORDS, ["name"], style="html")

    def test_empty_columns_rejected(self):
        with self.assertRaises(ValueError):
            render_table(RECORDS, [])

    def test_duplicate_columns_rejected(self):
        with self.assertRaises(ValueError) as ctx:
            render_table(RECORDS, ["name", Column("name")])
        self.assertIn("duplicate", str(ctx.exception))

    def test_columns_must_be_sequence(self):
        with self.assertRaises(TypeError):
            render_table(RECORDS, "name")
        with self.assertRaises(TypeError):
            render_table(RECORDS, None)  # type: ignore[arg-type]

    def test_column_items_must_be_column_or_str(self):
        with self.assertRaises(TypeError):
            render_table(RECORDS, [3])  # type: ignore[list-item]

    def test_records_must_be_iterable_not_mapping_or_string(self):
        with self.assertRaises(TypeError):
            render_table("abc", ["name"])  # type: ignore[arg-type]
        with self.assertRaises(TypeError):
            render_table({"name": "x"}, ["name"])  # type: ignore[arg-type]
        with self.assertRaises(TypeError):
            render_table(None, ["name"])  # type: ignore[arg-type]

    def test_record_must_be_mapping(self):
        with self.assertRaises(TypeError) as ctx:
            render_table([{"name": "x"}, ["x"]], ["name"])  # type: ignore[list-item]
        self.assertIn("record 1", str(ctx.exception))

    def test_missing_column_in_record_rejected(self):
        with self.assertRaises(ValueError) as ctx:
            render_table([{"name": "x"}, {"other": 1}], ["name"])
        self.assertIn("record 1", str(ctx.exception))
        self.assertIn("'name'", str(ctx.exception))


if __name__ == "__main__":
    unittest.main()
