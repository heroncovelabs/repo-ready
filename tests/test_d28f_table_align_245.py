from __future__ import annotations

import pytest

from repo_ready.d28f_table_align_245 import ELLIPSIS, Column, format_table

RECORDS = [
    {"name": "alpha", "qty": 3, "ok": True},
    {"name": "beta", "qty": 120, "ok": False},
]


def test_ascii_table_with_inferred_columns():
    assert format_table(RECORDS) == "\n".join(
        [
            "+-------+-----+-------+",
            "| name  | qty | ok    |",
            "+-------+-----+-------+",
            "| alpha | 3   | true  |",
            "| beta  | 120 | false |",
            "+-------+-----+-------+",
        ]
    )


def test_markdown_table_with_alignment():
    columns = [Column("name", header="Name"), Column("qty", align="right"), Column("ok", align="center")]
    assert format_table(RECORDS, columns, style="markdown") == "\n".join(
        [
            "| Name  | qty |  ok   |",
            "| :---- | --: | :---: |",
            "| alpha |   3 | true  |",
            "| beta  | 120 | false |",
        ]
    )


def test_center_puts_extra_space_on_the_right():
    table = format_table([{"k": "ab"}], [Column("k", header="wide", align="center")])
    assert "| ab   |" not in table
    assert "|  ab  |" in table
    table = format_table([{"k": "a"}], [Column("k", header="wide", align="center")])
    assert "|  a   |" in table


def test_columns_select_and_order_keys():
    table = format_table(RECORDS, ["qty", "name"], style="markdown")
    assert table.splitlines()[0] == "| qty | name  |"
    assert "ok" not in table


def test_inferred_columns_use_first_seen_order():
    records = [{"b": 1}, {"a": 2, "b": 3}, {"c": 4}]
    assert format_table(records, style="markdown").splitlines()[0] == "| b   | a   | c   |"


def test_missing_keys_and_none_use_placeholder():
    records = [{"a": 1, "b": None}, {"a": 2}]
    table = format_table(records, missing="-")
    assert table.splitlines()[3] == "| 1 | - |"
    assert table.splitlines()[4] == "| 2 | - |"


def test_float_and_string_values_render_with_str():
    table = format_table([{"x": 1.5, "y": "s"}], style="markdown")
    assert table.splitlines()[2] == "| 1.5 | s   |"


def test_output_is_deterministic():
    assert format_table(RECORDS, style="markdown") == format_table(RECORDS, style="markdown")


def test_empty_records_and_no_columns_returns_empty_string():
    assert format_table([]) == ""
    assert format_table([], style="markdown") == ""


def test_empty_records_with_columns_renders_header_only():
    assert format_table([], ["a"]) == "+---+\n| a |\n+---+"
    assert format_table([], ["a"], style="markdown") == "| a   |\n| :-- |"


def test_records_without_keys_render_blank_rows():
    assert format_table([{}], ["a"]) == "+---+\n| a |\n+---+\n|   |\n+---+"


def test_truncation_adds_ellipsis():
    table = format_table([{"t": "abcdefghij"}], [Column("t", max_width=6)])
    assert "| abc... |" in table


def test_truncation_at_exact_width_keeps_text():
    table = format_table([{"t": "abcdef"}], [Column("t", max_width=6)])
    assert "| abcdef |" in table


def test_truncation_narrower_than_ellipsis_hard_cuts():
    table = format_table([{"t": "abcdef"}], [Column("t", max_width=1)])
    assert table.splitlines()[3] == "| a |"
    table = format_table([{"t": "abcdef"}], [Column("t", max_width=len(ELLIPSIS))])
    assert table.splitlines()[3] == "| abc |"


def test_truncation_applies_to_header():
    table = format_table([{"t": "x"}], [Column("t", header="long header", max_width=7)])
    assert table.splitlines()[1] == "| long... |"


def test_control_characters_are_escaped():
    table = format_table([{"t": "a\nb\tc\rd\x00e\x7f"}])
    assert table.splitlines()[3] == "| a\\nb\\tc\\rd\\x00e\\x7f |"
    assert len(table.splitlines()) == 5


def test_pipe_is_escaped_only_in_markdown():
    assert "| a\\|b |" in format_table([{"t": "a|b"}], style="markdown")
    assert "| a|b |" in format_table([{"t": "a|b"}])


def test_truncation_never_splits_an_escape():
    table = format_table([{"t": "ab|cdef"}], [Column("t", max_width=6)], style="markdown")
    assert table.splitlines()[2] == "| ab... |"


@pytest.mark.parametrize(
    ("kwargs", "error"),
    [
        ({"key": ""}, ValueError),
        ({"key": 1}, ValueError),
        ({"key": "a", "header": 2}, TypeError),
        ({"key": "a", "align": "justify"}, ValueError),
        ({"key": "a", "max_width": 0}, ValueError),
        ({"key": "a", "max_width": True}, TypeError),
        ({"key": "a", "max_width": 2.0}, TypeError),
    ],
)
def test_invalid_column(kwargs, error):
    with pytest.raises(error):
        Column(**kwargs)


@pytest.mark.parametrize("records", ["abc", None, {"a": 1}, 5])
def test_records_must_be_a_sequence(records):
    with pytest.raises(TypeError, match="records must be a sequence"):
        format_table(records)


def test_record_must_be_a_mapping():
    with pytest.raises(TypeError, match="record 1 must be a mapping"):
        format_table([{"a": 1}, ["a", 1]])


def test_record_keys_must_be_strings():
    with pytest.raises(TypeError, match="non-string key"):
        format_table([{1: "a"}])


def test_unsupported_value_type():
    with pytest.raises(TypeError, match="unsupported cell value type: list"):
        format_table([{"a": [1]}])


def test_invalid_style():
    with pytest.raises(ValueError, match="style must be one of"):
        format_table(RECORDS, style="html")


def test_missing_must_be_string():
    with pytest.raises(TypeError, match="missing must be a string"):
        format_table(RECORDS, missing=None)


def test_empty_columns_rejected():
    with pytest.raises(ValueError, match="columns must not be empty"):
        format_table(RECORDS, [])


@pytest.mark.parametrize("columns", ["name", 3])
def test_columns_must_be_a_sequence(columns):
    with pytest.raises(TypeError, match="columns must be a sequence"):
        format_table(RECORDS, columns)


def test_column_entries_must_be_column_or_str():
    with pytest.raises(TypeError, match="columns entries must be Column or str"):
        format_table(RECORDS, [Column("name"), 3])


def test_duplicate_column_keys_rejected():
    with pytest.raises(ValueError, match="duplicate column keys: name"):
        format_table(RECORDS, ["name", Column("name", header="again")])
