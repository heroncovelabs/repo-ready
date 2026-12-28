from __future__ import annotations

import pytest

from repo_ready.d28f_table_align_045 import (
    ELLIPSIS,
    Column,
    escape_cell,
    format_table,
    truncate_cell,
)

RECORDS = [
    {"id": 1, "name": "alice", "score": 9.5},
    {"id": 22, "name": "bob", "score": None},
]


def test_ascii_table_with_explicit_columns():
    columns = [Column("id", align="right"), Column("name", header="Name"), Column("score", align="center")]
    assert format_table(RECORDS, columns) == "\n".join(
        [
            "+----+-------+-------+",
            "| id | Name  | score |",
            "+----+-------+-------+",
            "|  1 | alice |  9.5  |",
            "| 22 | bob   |       |",
            "+----+-------+-------+",
        ]
    )


def test_markdown_table_with_alignment_delimiters():
    columns = [Column("id", align="right"), Column("name"), Column("score", align="center")]
    assert format_table(RECORDS, columns, style="markdown") == "\n".join(
        [
            "|  id | name  | score |",
            "| --: | :---- | :---: |",
            "|   1 | alice |  9.5  |",
            "|  22 | bob   |       |",
        ]
    )


def test_inferred_columns_are_sorted_union_of_keys():
    records = [{"b": 1, "a": 2}, {"a": 3, "b": 4}]
    assert format_table(records).splitlines()[1] == "| a | b |"


def test_output_is_independent_of_key_insertion_order():
    first = [{"x": 1, "y": "q"}]
    second = [{"y": "q", "x": 1}]
    assert format_table(first) == format_table(second)
    assert format_table(first, style="markdown") == format_table(second, style="markdown")


def test_rows_keep_input_order():
    records = [{"k": "z"}, {"k": "a"}, {"k": "m"}]
    lines = format_table(records).splitlines()
    assert lines[3:6] == ["| z |", "| a |", "| m |"]


def test_extra_record_keys_are_ignored_with_explicit_columns():
    table = format_table([{"a": 1, "secret": "hunter2"}], [Column("a")])
    assert "hunter2" not in table


def test_bool_and_none_rendering():
    table = format_table([{"flag": True, "other": None}, {"flag": False, "other": "x"}])
    assert table.splitlines()[3:5] == ["| true  |       |", "| false | x     |"]


def test_center_puts_odd_padding_on_the_right():
    table = format_table([{"k": "ab"}], [Column("k", header="wide", align="center")])
    assert table.splitlines()[3] == "|  ab  |"
    table = format_table([{"k": "a"}], [Column("k", header="wide", align="center")])
    assert table.splitlines()[3] == "|  a   |"


def test_empty_records_and_no_columns_renders_empty_string():
    assert format_table([]) == ""
    assert format_table([{}]) == ""
    assert format_table([], []) == ""
    assert format_table((), style="markdown") == ""


def test_empty_records_with_columns_renders_header_only():
    assert format_table([], [Column("id")]) == "+----+\n| id |\n+----+"
    assert format_table([], [Column("id")], style="markdown") == "| id  |\n| :-- |"


def test_markdown_minimum_width_fits_center_delimiter():
    table = format_table([{"k": ""}], [Column("k", align="center")], style="markdown")
    assert table.splitlines() == ["|  k  |", "| :-: |", "|     |"]


def test_ascii_minimum_width_is_one():
    assert format_table([{"k": ""}]).splitlines()[3] == "|   |"


def test_truncation_with_ellipsis():
    columns = [Column("name", max_width=6)]
    table = format_table([{"name": "abcdefghij"}, {"name": "abcdef"}], columns)
    assert table.splitlines()[3:5] == ["| abc... |", "| abcdef |"]


def test_truncation_applies_to_headers():
    columns = [Column("k", header="header text", max_width=5)]
    assert format_table([{"k": 1}], columns).splitlines()[1] == "| he... |"


def test_truncation_boundaries():
    assert truncate_cell("abcd", 4) == "abcd"
    assert truncate_cell("abcde", 4) == "a..."
    assert truncate_cell("abcde", len(ELLIPSIS)) == "abc"
    assert truncate_cell("abcde", 1) == "a"
    assert truncate_cell("", 1) == ""
    assert truncate_cell("abcde", None) == "abcde"


def test_truncation_never_splits_escape_sequences():
    assert truncate_cell("a|bcdef", 5, style="markdown") == "a..."
    assert truncate_cell("ab\ncdef", 6) == "ab..."
    assert truncate_cell("a\nbcdef", 5) == "a..."
    assert truncate_cell("\\\\", 1) == ""


def test_escape_cell_markdown_and_ascii():
    assert escape_cell("a|b", style="markdown") == "a\\|b"
    assert escape_cell("a|b") == "a|b"
    assert escape_cell("x\\y") == "x\\\\y"
    assert escape_cell("1\t2\r\n3") == "1\\t2\\r\\n3"
    assert escape_cell("héllo") == "héllo"


def test_markdown_pipes_do_not_break_columns():
    table = format_table([{"a": "x|y", "b": "z"}], style="markdown")
    assert table.splitlines()[2] == "| x\\|y | z   |"


def test_multiline_values_stay_on_one_line():
    table = format_table([{"a": "line1\nline2"}])
    assert len(table.splitlines()) == 5
    assert "line1\\nline2" in table


@pytest.mark.parametrize("text", ["\x00", "a\x07b", "\x1b[31m", "\x7f"])
def test_control_characters_are_rejected(text):
    with pytest.raises(ValueError, match="control character"):
        escape_cell(text)
    with pytest.raises(ValueError, match="control character"):
        format_table([{"a": text}])


def test_unknown_style_is_rejected():
    with pytest.raises(ValueError, match="style"):
        format_table([], style="html")
    with pytest.raises(ValueError, match="style"):
        escape_cell("a", style="rst")
    with pytest.raises(ValueError, match="style"):
        truncate_cell("a", 3, style="csv")


@pytest.mark.parametrize("records", [None, "abc", {"a": 1}, iter([{"a": 1}])])
def test_records_must_be_list_or_tuple(records):
    with pytest.raises(TypeError, match="records"):
        format_table(records)


@pytest.mark.parametrize("record", [1, "a", ["a", 1], None])
def test_malformed_record_is_rejected(record):
    with pytest.raises(TypeError, match="record 1 must be a mapping"):
        format_table([{"a": 1}, record])


def test_missing_field_is_rejected():
    with pytest.raises(ValueError, match="record 1 is missing field 'b'"):
        format_table([{"a": 1, "b": 2}, {"a": 3}], [Column("a"), Column("b")])


def test_missing_field_in_inferred_columns_is_rejected():
    with pytest.raises(ValueError, match="record 0 is missing field 'b'"):
        format_table([{"a": 1}, {"b": 2}])


@pytest.mark.parametrize("value", [[1], {"x": 1}, b"raw", object()])
def test_unsupported_value_type_is_rejected(value):
    with pytest.raises(TypeError, match="record 0 field 'a' has unsupported type"):
        format_table([{"a": value}])


def test_non_string_record_key_is_rejected():
    with pytest.raises(TypeError, match="record keys"):
        format_table([{1: "a"}])


def test_columns_must_be_column_instances():
    with pytest.raises(TypeError, match="Column instances"):
        format_table([{"a": 1}], ["a"])
    with pytest.raises(TypeError, match="columns must be a list or tuple"):
        format_table([{"a": 1}], Column("a"))


def test_duplicate_column_keys_are_rejected():
    with pytest.raises(ValueError, match="duplicate column key 'a'"):
        format_table([{"a": 1}], [Column("a"), Column("a", header="again")])


@pytest.mark.parametrize("key", ["", None, 3])
def test_column_key_must_be_non_empty_string(key):
    with pytest.raises(ValueError, match="column key"):
        Column(key)


def test_column_header_must_be_string():
    with pytest.raises(TypeError, match="header"):
        Column("a", header=5)


def test_column_align_must_be_known():
    with pytest.raises(ValueError, match="align"):
        Column("a", align="justify")


@pytest.mark.parametrize("max_width", [0, -1])
def test_column_max_width_must_be_positive(max_width):
    with pytest.raises(ValueError, match="max_width"):
        Column("a", max_width=max_width)


@pytest.mark.parametrize("max_width", [True, 2.0, "3"])
def test_column_max_width_must_be_int(max_width):
    with pytest.raises(TypeError, match="max_width"):
        Column("a", max_width=max_width)
    with pytest.raises(TypeError, match="max_width"):
        truncate_cell("abc", max_width)


def test_non_string_text_is_rejected():
    with pytest.raises(TypeError, match="text"):
        escape_cell(1)
    with pytest.raises(TypeError, match="text"):
        truncate_cell(None, 3)


def test_column_title_defaults_to_key():
    assert Column("a").title == "a"
    assert Column("a", header="").title == ""
    assert Column("a", header="A").title == "A"


def test_rendering_is_repeatable():
    columns = [Column("name", max_width=4), Column("id", align="right")]
    assert format_table(RECORDS, columns, style="markdown") == format_table(list(RECORDS), tuple(columns), style="markdown")
