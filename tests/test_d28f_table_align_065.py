from __future__ import annotations

import pytest

from repo_ready.d28f_table_align_065 import Column, render_table

RECORDS = [
    {"name": "beta", "qty": 12, "note": "ok"},
    {"name": "alpha", "qty": 3, "note": None},
]


def test_ascii_table_with_alignment() -> None:
    columns = [Column("name"), Column("qty", header="Qty", align="right"), Column("note", align="center")]
    assert render_table(RECORDS, columns) == (
        "+-------+-----+------+\n"
        "| name  | Qty | note |\n"
        "+-------+-----+------+\n"
        "| beta  |  12 |  ok  |\n"
        "| alpha |   3 |      |\n"
        "+-------+-----+------+\n"
    )


def test_markdown_table_with_delimiters() -> None:
    columns = [Column("name"), Column("qty", align="right"), Column("note", align="center")]
    assert render_table(RECORDS, columns, fmt="markdown") == (
        "| name  | qty | note |\n"
        "| :---- | --: | :--: |\n"
        "| beta  |  12 |  ok  |\n"
        "| alpha |   3 |      |\n"
    )


def test_string_columns_and_extra_keys_ignored() -> None:
    assert render_table([{"a": 1, "zzz": "ignored"}], ["a"]) == "+---+\n| a |\n+---+\n| 1 |\n+---+\n"


def test_markdown_minimum_width_is_three() -> None:
    assert render_table([{"a": 1}], ["a"], fmt="markdown") == "| a   |\n| :-- |\n| 1   |\n"


def test_empty_records_render_header_only() -> None:
    assert render_table([], ["id"]) == "+----+\n| id |\n+----+\n"
    assert render_table([], ["id"], fmt="markdown") == "| id  |\n| :-- |\n"


def test_value_types_render_with_str() -> None:
    out = render_table([{"v": True}, {"v": 1.5}, {"v": -7}, {"v": ""}], ["v"], fmt="markdown")
    assert out.splitlines()[2:] == ["| True |", "| 1.5  |", "| -7   |", "|      |"]


def test_truncation_with_ellipsis() -> None:
    columns = [Column("text", max_width=6)]
    out = render_table([{"text": "abcdefghij"}, {"text": "abcdef"}], columns)
    assert out.splitlines()[3:5] == ["| abc... |", "| abcdef |"]


def test_truncation_shorter_than_ellipsis_cuts_hard() -> None:
    out = render_table([{"text": "abcdef"}], [Column("text", header="t", max_width=2)])
    assert out.splitlines()[3] == "| ab |"


def test_header_is_truncated_too() -> None:
    out = render_table([], [Column("k", header="long header", max_width=5)])
    assert out.splitlines()[1] == "| lo... |"


def test_max_width_one_boundary() -> None:
    out = render_table([{"k": "xyz"}], [Column("k", max_width=1)])
    assert out.splitlines()[3] == "| x |"


def test_markdown_escapes_pipe_and_backslash() -> None:
    out = render_table([{"k": "a|b\\c"}], ["k"], fmt="markdown")
    assert out.splitlines()[2] == "| a\\|b\\\\c |"


def test_ascii_does_not_escape_pipe() -> None:
    out = render_table([{"k": "a|b"}], ["k"])
    assert out.splitlines()[3] == "| a|b |"


def test_line_breaks_and_tabs_collapse_to_spaces() -> None:
    out = render_table([{"k": "a\r\nb\nc\td"}], ["k"])
    assert out.splitlines()[3] == "| a b c d |"


def test_sort_by_is_stable_and_groups_types() -> None:
    records = [
        {"k": "b", "i": 1},
        {"k": None, "i": 2},
        {"k": 10, "i": 3},
        {"k": "a", "i": 4},
        {"k": 2, "i": 5},
        {"k": "a", "i": 6},
    ]
    out = render_table(records, ["k", "i"], fmt="markdown", sort_by="k")
    order = [line.split("|")[2].strip() for line in out.splitlines()[2:]]
    assert order == ["5", "3", "4", "6", "1", "2"]


def test_sort_does_not_mutate_input() -> None:
    records = [{"k": 2}, {"k": 1}]
    render_table(records, ["k"], sort_by="k")
    assert records == [{"k": 2}, {"k": 1}]


def test_output_is_deterministic() -> None:
    columns = [Column("name"), Column("qty", align="right")]
    assert render_table(RECORDS, columns) == render_table(list(RECORDS), tuple(columns))


@pytest.mark.parametrize(
    "kwargs, error",
    [
        ({"key": ""}, ValueError),
        ({"key": 5}, ValueError),
        ({"key": "k", "header": 3}, TypeError),
        ({"key": "k", "align": "justify"}, ValueError),
        ({"key": "k", "max_width": 0}, ValueError),
        ({"key": "k", "max_width": True}, TypeError),
        ({"key": "k", "max_width": 2.0}, TypeError),
    ],
)
def test_column_validation(kwargs: dict, error: type[Exception]) -> None:
    with pytest.raises(error):
        Column(**kwargs)


def test_invalid_columns() -> None:
    with pytest.raises(ValueError, match="at least one column"):
        render_table([], [])
    with pytest.raises(TypeError):
        render_table([], "abc")
    with pytest.raises(TypeError):
        render_table([], [1])
    with pytest.raises(ValueError, match="duplicate"):
        render_table([], ["a", Column("a")])


def test_invalid_records() -> None:
    with pytest.raises(TypeError):
        render_table({"a": 1}, ["a"])
    with pytest.raises(TypeError, match="record 1 must be a mapping"):
        render_table([{"a": 1}, ["a"]], ["a"])
    with pytest.raises(ValueError, match="record 0 is missing keys: b"):
        render_table([{"a": 1}], ["a", "b"])


def test_invalid_cell_values() -> None:
    with pytest.raises(TypeError, match="unsupported type list"):
        render_table([{"a": [1]}], ["a"])
    with pytest.raises(ValueError, match="control characters"):
        render_table([{"a": "x\x00y"}], ["a"])
    with pytest.raises(ValueError, match="control characters"):
        render_table([], [Column("a", header="\x1b[0m")])


def test_invalid_format_and_sort_key() -> None:
    with pytest.raises(ValueError, match="fmt"):
        render_table([], ["a"], fmt="html")
    with pytest.raises(ValueError, match="sort_by"):
        render_table([], ["a"], sort_by="b")
    with pytest.raises(TypeError):
        render_table([{"a": {}}], ["a"], sort_by="a")
