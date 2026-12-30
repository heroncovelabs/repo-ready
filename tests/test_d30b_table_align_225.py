from __future__ import annotations

import pytest

from repo_ready.d30b_table_align_225 import (
    TRUNCATION_MARKER,
    Column,
    format_table,
    render_cell,
    truncate,
)

RECORDS = [
    {"name": "alpha", "count": 3},
    {"name": "be", "count": 12},
]


def test_ascii_table_infers_columns_in_key_order():
    assert format_table(RECORDS) == "\n".join(
        [
            "+-------+-------+",
            "| name  | count |",
            "+-------+-------+",
            "| alpha | 3     |",
            "| be    | 12    |",
            "+-------+-------+",
        ]
    )


def test_markdown_table_with_alignments():
    columns = [Column("name", "Name"), Column("count", "N", align="right")]
    assert format_table(RECORDS, columns, style="markdown") == "\n".join(
        [
            "| Name  |   N |",
            "| :---- | --: |",
            "| alpha |   3 |",
            "| be    |  12 |",
        ]
    )


def test_center_alignment():
    columns = [Column("name", align="center")]
    assert format_table([{"name": "ab"}], columns, style="markdown") == "\n".join(
        ["| name |", "| :--: |", "|  ab  |"]
    )
    assert format_table([{"name": "a"}, {"name": "abcde"}], columns).splitlines()[3] == "|   a   |"


def test_explicit_columns_ignore_extra_keys_and_set_order():
    records = [{"a": 1, "b": 2, "c": 3}]
    assert format_table(records, [Column("c"), Column("a")], style="markdown") == "\n".join(
        ["| c   | a   |", "| :-- | :-- |", "| 3   | 1   |"]
    )


def test_cell_rendering():
    assert render_cell(None) == ""
    assert render_cell(True) == "true"
    assert render_cell(False) == "false"
    assert render_cell(0) == "0"
    assert render_cell(-7) == "-7"
    assert render_cell(1.5) == "1.5"
    assert render_cell("x y") == "x y"


@pytest.mark.parametrize("value", [float("nan"), float("inf"), float("-inf")])
def test_non_finite_floats_rejected(value):
    with pytest.raises(ValueError, match="finite"):
        render_cell(value)


@pytest.mark.parametrize("value", [b"x", [1], {"a": 1}, (1,), object()])
def test_unsupported_cell_types_rejected(value):
    with pytest.raises(ValueError, match="unsupported"):
        render_cell(value)


@pytest.mark.parametrize("text", ["a\nb", "tab\there", "\x00", "end\n", "\x7f", "\ud800"])
def test_control_characters_rejected(text):
    with pytest.raises(ValueError, match="control"):
        format_table([{"a": text}])
    with pytest.raises(ValueError, match="control"):
        Column("a", header=text)
    with pytest.raises(ValueError, match="control"):
        format_table([{text: 1}])


@pytest.mark.parametrize("width", [0, -1, True, 2.0, "3"])
def test_truncate_rejects_invalid_widths(width):
    with pytest.raises(ValueError, match="width"):
        truncate("abc", width)


def test_truncate_boundaries():
    assert truncate("abcdef", None) == "abcdef"
    assert truncate("abcdef", 6) == "abcdef"
    assert truncate("abcdef", 5) == "ab" + TRUNCATION_MARKER
    assert truncate("abcdef", 4) == "a" + TRUNCATION_MARKER
    assert truncate("abcdef", 3) == "abc"
    assert truncate("abcdef", 1) == "a"
    assert truncate("", 1) == ""


def test_max_width_truncates_cells_and_headers():
    columns = [Column("description", max_width=6)]
    table = format_table([{"description": "a long value"}, {"description": "short"}], columns)
    assert table.splitlines() == [
        "+--------+",
        "| des... |",
        "+--------+",
        "| a l... |",
        "| short  |",
        "+--------+",
    ]


def test_markdown_escapes_pipes_and_backslashes():
    table = format_table([{"a": "x|y", "b": "c:\\d"}], style="markdown")
    assert table.splitlines()[2] == "| x\\|y | c:\\\\d |"


def test_ascii_does_not_escape():
    assert "| x|y |" in format_table([{"a": "x|y"}])


def test_truncation_happens_before_escaping():
    table = format_table([{"a": "|||||"}], [Column("a", max_width=2)], style="markdown")
    assert table.splitlines()[2] == "| \\|\\| |"


def test_none_and_empty_strings_render_empty():
    table = format_table([{"a": None}, {"a": ""}], style="markdown")
    assert table.splitlines()[2:] == ["|     |", "|     |"]


def test_empty_inputs():
    assert format_table([]) == ""
    assert format_table((), style="markdown") == ""
    assert format_table([], [Column("a", "Alpha")]) == "\n".join(
        ["+-------+", "| Alpha |", "+-------+"]
    )
    assert format_table([], [Column("a")], style="markdown") == "| a   |\n| :-- |"


def test_sort_by_numbers_is_stable_with_none_last():
    records = [
        {"k": "a", "v": 2},
        {"k": "b", "v": None},
        {"k": "c", "v": 1.5},
        {"k": "d", "v": 2},
    ]
    table = format_table(records, style="markdown", sort_by="v")
    assert [line.split("|")[1].strip() for line in table.splitlines()[2:]] == ["c", "a", "d", "b"]


def test_sort_by_strings():
    records = [{"k": "b"}, {"k": "a"}, {"k": "c"}]
    table = format_table(records, sort_by="k")
    assert [line[2] for line in table.splitlines()[3:6]] == ["a", "b", "c"]


def test_sort_does_not_mutate_input():
    records = [{"k": 2}, {"k": 1}]
    format_table(records, sort_by="k")
    assert records == [{"k": 2}, {"k": 1}]


def test_sort_rejects_mixed_kinds_and_unknown_keys():
    with pytest.raises(ValueError, match="mix"):
        format_table([{"k": 1}, {"k": "a"}], sort_by="k")
    with pytest.raises(ValueError, match="mix"):
        format_table([{"k": 1}, {"k": True}], sort_by="k")
    with pytest.raises(ValueError, match="not a column"):
        format_table([{"k": 1}], sort_by="missing")
    with pytest.raises(ValueError, match="not a column"):
        format_table([{"k": 1, "x": 2}], [Column("k")], sort_by="x")


def test_output_is_deterministic():
    columns = [Column("name", align="center", max_width=4), Column("count", align="right")]
    first = format_table(RECORDS, columns, style="markdown", sort_by="count")
    assert all(
        format_table(RECORDS, columns, style="markdown", sort_by="count") == first
        for _ in range(5)
    )
    assert not first.endswith("\n")


@pytest.mark.parametrize("records", ["abc", b"abc", None, 3, {"a": 1}])
def test_records_must_be_a_sequence(records):
    with pytest.raises(ValueError, match="sequence"):
        format_table(records)


@pytest.mark.parametrize("record", [None, "a", ["a", 1], 5])
def test_records_must_be_mappings(record):
    with pytest.raises(ValueError, match="record 1 is not a mapping"):
        format_table([{"a": 1}, record])


@pytest.mark.parametrize("key", [1, "", None])
def test_record_keys_must_be_non_empty_strings(key):
    with pytest.raises(ValueError, match="key"):
        format_table([{key: 1}])


def test_inferred_columns_require_matching_keys():
    with pytest.raises(ValueError, match="record 1 keys differ"):
        format_table([{"a": 1}, {"b": 1}])
    with pytest.raises(ValueError, match="record 1 keys differ"):
        format_table([{"a": 1}, {"a": 1, "b": 2}])
    with pytest.raises(ValueError, match="no keys"):
        format_table([{}])


def test_explicit_columns_require_keys_in_every_record():
    with pytest.raises(ValueError, match="record 1 is missing column\\(s\\): b"):
        format_table([{"a": 1, "b": 2}, {"a": 1}], [Column("a"), Column("b")])


def test_invalid_columns_argument():
    with pytest.raises(ValueError, match="must not be empty"):
        format_table([{"a": 1}], [])
    with pytest.raises(ValueError, match="duplicate"):
        format_table([{"a": 1}], [Column("a"), Column("a", "A")])
    with pytest.raises(ValueError, match="only Column"):
        format_table([{"a": 1}], ["a"])
    with pytest.raises(ValueError, match="sequence of Column"):
        format_table([{"a": 1}], "a")


@pytest.mark.parametrize("style", ["html", "", "ASCII", None])
def test_invalid_style(style):
    with pytest.raises(ValueError, match="style"):
        format_table(RECORDS, style=style)


@pytest.mark.parametrize(
    ("kwargs", "message"),
    [
        ({"key": ""}, "key"),
        ({"key": 3}, "key"),
        ({"key": "a", "header": 3}, "header"),
        ({"key": "a", "align": "justify"}, "align"),
        ({"key": "a", "align": "LEFT"}, "align"),
        ({"key": "a", "max_width": 0}, "at least 1"),
        ({"key": "a", "max_width": -1}, "at least 1"),
        ({"key": "a", "max_width": True}, "integer"),
        ({"key": "a", "max_width": 2.0}, "integer"),
        ({"key": "a", "max_width": "5"}, "integer"),
    ],
)
def test_invalid_column_definitions(kwargs, message):
    with pytest.raises(ValueError, match=message):
        Column(**kwargs)


def test_column_title_and_minimum_width():
    assert Column("a").title == "a"
    assert Column("a", "").title == ""
    assert Column("a", max_width=1).max_width == 1
    assert format_table([{"a": "xyz"}], [Column("a", "", max_width=1)]).splitlines() == [
        "+---+",
        "|   |",
        "+---+",
        "| x |",
        "+---+",
    ]
