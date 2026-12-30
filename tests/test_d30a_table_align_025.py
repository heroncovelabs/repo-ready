"""Tests for the d30a-025 table_align utility."""

from __future__ import annotations

import math
from types import MappingProxyType

import pytest

from repo_ready.d30a_table_align_025 import ELLIPSIS, MIN_MAX_WIDTH, Column, format_table

RECORDS = [
    {"name": "alpha", "qty": 3, "price": 1.5},
    {"name": "beta", "qty": 12, "price": None},
]
LINE_SEPARATOR = chr(0x2028)


# --- happy paths -------------------------------------------------------------


def test_ascii_table_with_default_columns_sorted_by_key() -> None:
    assert format_table(RECORDS) == "\n".join(
        [
            "+-------+-------+-----+",
            "| name  | price | qty |",
            "+-------+-------+-----+",
            "| alpha | 1.5   | 3   |",
            "| beta  |       | 12  |",
            "+-------+-------+-----+",
        ]
    )


def test_ascii_table_with_explicit_columns_and_alignment() -> None:
    columns = [Column("name", "Name"), Column("qty", "Qty", align="right")]
    records = [{"name": "alpha", "qty": 3}, {"name": "beta", "qty": 12}]
    assert format_table(records, columns) == "\n".join(
        [
            "+-------+-----+",
            "| Name  | Qty |",
            "+-------+-----+",
            "| alpha |   3 |",
            "| beta  |  12 |",
            "+-------+-----+",
        ]
    )


def test_markdown_table_rules_reflect_alignment() -> None:
    columns = [
        Column("name", align="left"),
        Column("qty", align="right"),
        Column("tag", align="center"),
    ]
    records = [{"name": "a", "qty": 1, "tag": "x"}]
    assert format_table(records, columns, style="markdown") == "\n".join(
        [
            "| name | qty | tag |",
            "| :--- | --: | :-: |",
            "| a    |   1 |  x  |",
        ]
    )


def test_center_puts_extra_padding_on_the_right() -> None:
    table = format_table([{"k": "ab"}], [Column("k", "header", align="center")])
    assert "|   ab   |" in table.splitlines()


def test_string_shorthand_for_columns() -> None:
    assert format_table([{"b": 1, "a": 2}], ["b", "a"]).splitlines()[1] == "| b | a |"


def test_value_rendering_for_supported_types() -> None:
    records = [{"v": True}, {"v": False}, {"v": None}, {"v": -7}, {"v": 0.1}, {"v": "s"}]
    lines = format_table(records, style="markdown").splitlines()[2:]
    assert lines == ["| true  |", "| false |", "|       |", "| -7    |", "| 0.1   |", "| s     |"]


def test_missing_field_renders_empty_cell() -> None:
    table = format_table([{"a": "x"}, {"b": "y"}])
    assert table.splitlines()[3:5] == ["| x |   |", "|   | y |"]


def test_accepts_tuples_and_any_mapping() -> None:
    records = (MappingProxyType({"a": 1}),)
    assert format_table(records) == format_table([{"a": 1}])


def test_output_is_deterministic_and_has_no_trailing_newline() -> None:
    first = format_table(RECORDS, style="markdown")
    assert first == format_table([dict(r) for r in RECORDS], style="markdown")
    assert not first.endswith("\n")


# --- sorting -----------------------------------------------------------------


def test_rows_keep_input_order_by_default() -> None:
    records = [{"n": 2}, {"n": 1}, {"n": 3}]
    assert [line.strip("| ") for line in format_table(records).splitlines()[3:6]] == ["2", "1", "3"]


def test_sort_by_is_stable_and_puts_none_first() -> None:
    records = [
        {"n": 2, "id": "a"},
        {"n": None, "id": "b"},
        {"n": 1, "id": "c"},
        {"n": 2, "id": "d"},
    ]
    lines = format_table(records, ["id", "n"], sort_by="n", style="markdown").splitlines()[2:]
    assert [line.split("|")[1].strip() for line in lines] == ["b", "c", "a", "d"]


def test_sort_by_descending() -> None:
    records = [{"s": "b"}, {"s": "c"}, {"s": "a"}]
    lines = format_table(records, sort_by="s", descending=True, style="markdown").splitlines()[2:]
    assert lines == ["| c   |", "| b   |", "| a   |"]


def test_sort_by_rejects_mixed_numbers_and_strings() -> None:
    with pytest.raises(ValueError, match="mixes numbers and strings"):
        format_table([{"v": 1}, {"v": "x"}], sort_by="v")


def test_sort_by_unknown_column() -> None:
    with pytest.raises(ValueError, match="not a column key"):
        format_table([{"v": 1}], sort_by="w")


def test_sort_by_must_be_a_string() -> None:
    with pytest.raises(TypeError, match="sort_by must be a string"):
        format_table([{"v": 1}], sort_by=["v"])  # type: ignore[arg-type]


# --- truncation --------------------------------------------------------------


def test_truncation_appends_ellipsis_within_max_width() -> None:
    table = format_table([{"t": "abcdefghij"}], [Column("t", max_width=6)])
    assert "| abc... |" in table.splitlines()


def test_value_exactly_at_max_width_is_not_truncated() -> None:
    table = format_table([{"t": "abcdef"}], [Column("t", max_width=6)])
    assert "| abcdef |" in table.splitlines()


def test_header_is_truncated_too() -> None:
    table = format_table([{"t": "x"}], [Column("t", "a long header", max_width=MIN_MAX_WIDTH)])
    assert table.splitlines()[1] == "| a" + ELLIPSIS + " |"


def test_truncation_never_splits_an_escape_sequence() -> None:
    table = format_table([{"t": "ab\ncdefgh"}], [Column("t", max_width=5)])
    # "ab" + "\\n" would need 4 + 3 columns, so the escape is dropped whole.
    assert "| ab... |" in table.splitlines()


# --- escaping ----------------------------------------------------------------


def test_control_characters_and_backslashes_are_escaped() -> None:
    table = format_table([{"t": "a\nb\tc\r\\\x07\x7f" + LINE_SEPARATOR}])
    assert table.splitlines()[3] == "| a\\nb\\tc\\r\\\\\\x07\\x7f\\u2028 |"
    assert len(table.splitlines()) == 5


def test_pipe_is_escaped_only_in_markdown() -> None:
    assert format_table([{"t": "a|b"}], style="markdown").splitlines()[2] == "| a\\|b |"
    assert format_table([{"t": "a|b"}]).splitlines()[3] == "| a|b |"


def test_headers_are_escaped() -> None:
    table = format_table([{"k": 1}], [Column("k", "x|\ny")], style="markdown")
    assert table.splitlines()[0] == "| x\\|\\ny |"


# --- empty inputs and boundaries ---------------------------------------------


def test_empty_records_with_columns_renders_header_only() -> None:
    assert format_table([], ["a"], style="markdown") == "| a   |\n| :-- |"
    assert format_table([], ["a"]) == "+---+\n| a |\n+---+\n+---+"


def test_empty_records_without_columns_is_rejected() -> None:
    with pytest.raises(ValueError, match="at least one column"):
        format_table([])


def test_records_without_keys_and_no_columns_is_rejected() -> None:
    with pytest.raises(ValueError, match="at least one column"):
        format_table([{}, {}])


def test_empty_columns_is_rejected() -> None:
    with pytest.raises(ValueError, match="at least one column"):
        format_table([{"a": 1}], [])


def test_empty_strings_render_minimum_width() -> None:
    assert format_table([{"a": ""}], [Column("a", "")]) == "+---+\n|   |\n+---+\n|   |\n+---+"


def test_min_max_width_boundary() -> None:
    assert Column("a", max_width=MIN_MAX_WIDTH).max_width == MIN_MAX_WIDTH
    with pytest.raises(ValueError, match="at least"):
        Column("a", max_width=MIN_MAX_WIDTH - 1)


# --- invalid input -----------------------------------------------------------


@pytest.mark.parametrize("bad", [0, -1, 3])
def test_column_rejects_small_max_width(bad: int) -> None:
    with pytest.raises(ValueError):
        Column("a", max_width=bad)


@pytest.mark.parametrize("bad", [True, 5.0, "5"])
def test_column_rejects_non_integer_max_width(bad: object) -> None:
    with pytest.raises(TypeError):
        Column("a", max_width=bad)  # type: ignore[arg-type]


@pytest.mark.parametrize("bad", ["", None, 3])
def test_column_rejects_bad_key(bad: object) -> None:
    with pytest.raises(ValueError, match="non-empty string"):
        Column(bad)  # type: ignore[arg-type]


@pytest.mark.parametrize("bad", ["Left", "middle", "", None])
def test_column_rejects_bad_alignment(bad: object) -> None:
    with pytest.raises(ValueError, match="align"):
        Column("a", align=bad)  # type: ignore[arg-type]


def test_column_rejects_non_string_header() -> None:
    with pytest.raises(TypeError, match="header"):
        Column("a", header=1)  # type: ignore[arg-type]


@pytest.mark.parametrize("bad", ["html", "ASCII", "", None])
def test_rejects_unknown_style(bad: object) -> None:
    with pytest.raises(ValueError, match="style"):
        format_table([{"a": 1}], style=bad)  # type: ignore[arg-type]


@pytest.mark.parametrize("bad", [None, "abc", {"a": 1}, iter([{"a": 1}])])
def test_rejects_records_that_are_not_a_list_or_tuple(bad: object) -> None:
    with pytest.raises(TypeError, match="list or tuple"):
        format_table(bad)  # type: ignore[arg-type]


@pytest.mark.parametrize("bad", [["a", 1], [("a", 1)], [None]])
def test_rejects_non_mapping_records(bad: list[object]) -> None:
    with pytest.raises(TypeError, match="must be a mapping"):
        format_table(bad)  # type: ignore[arg-type]


@pytest.mark.parametrize("bad", [{1: "x"}, {"": "x"}, {None: "x"}])
def test_rejects_bad_record_keys(bad: dict[object, object]) -> None:
    with pytest.raises(ValueError, match="key"):
        format_table([bad])  # type: ignore[list-item]


@pytest.mark.parametrize("bad", [[1], b"x", {"a": 1}, object()])
def test_rejects_unsupported_cell_values(bad: object) -> None:
    with pytest.raises(TypeError, match="unsupported type"):
        format_table([{"a": bad}])


@pytest.mark.parametrize("bad", [math.nan, math.inf, -math.inf])
def test_rejects_non_finite_floats(bad: float) -> None:
    with pytest.raises(ValueError, match="finite"):
        format_table([{"a": bad}])


def test_rejects_fields_without_a_column() -> None:
    with pytest.raises(ValueError, match="without a column: b, c"):
        format_table([{"a": 1, "c": 2, "b": 3}], ["a"])


def test_rejects_duplicate_columns() -> None:
    with pytest.raises(ValueError, match="duplicate"):
        format_table([{"a": 1}], ["a", Column("a")])


@pytest.mark.parametrize("bad", ["a", [1], [None]])
def test_rejects_bad_columns(bad: object) -> None:
    with pytest.raises(TypeError, match="columns"):
        format_table([{"a": 1}], bad)  # type: ignore[arg-type]


def test_rejects_non_bool_descending() -> None:
    with pytest.raises(TypeError, match="descending"):
        format_table([{"a": 1}], descending=1)  # type: ignore[arg-type]
