"""Deterministic unit tests for repo_ready.d29a_table_align_215."""

from __future__ import annotations

import dataclasses

import pytest

from repo_ready.d29a_table_align_215 import (
    ALIGNMENTS,
    DEFAULT_ELLIPSIS,
    Column,
    escape_cell,
    format_table,
    truncate_text,
)


# --- Column -----------------------------------------------------------------


def test_column_defaults_and_title() -> None:
    col = Column("name")
    assert col.header is None
    assert col.align == "left"
    assert col.max_width is None
    assert col.title == "name"
    assert Column("name", header="Name").title == "Name"


def test_column_is_frozen() -> None:
    col = Column("name")
    with pytest.raises(dataclasses.FrozenInstanceError):
        col.key = "other"  # type: ignore[misc]


@pytest.mark.parametrize("key", ["", None, 3])
def test_column_rejects_bad_key(key: object) -> None:
    with pytest.raises(ValueError):
        Column(key)  # type: ignore[arg-type]


def test_column_rejects_non_string_header() -> None:
    with pytest.raises(TypeError):
        Column("a", header=1)  # type: ignore[arg-type]


def test_column_accepts_empty_header() -> None:
    assert Column("a", header="").title == ""


@pytest.mark.parametrize("align", ["", "LEFT", "justify", None])
def test_column_rejects_unknown_alignment(align: object) -> None:
    with pytest.raises(ValueError):
        Column("a", align=align)  # type: ignore[arg-type]


def test_alignments_constant() -> None:
    assert ALIGNMENTS == ("left", "right", "center")


@pytest.mark.parametrize("width", [1.5, "3", True])
def test_column_rejects_non_int_max_width(width: object) -> None:
    with pytest.raises(TypeError):
        Column("a", max_width=width)  # type: ignore[arg-type]


@pytest.mark.parametrize("width", [0, -1])
def test_column_rejects_non_positive_max_width(width: int) -> None:
    with pytest.raises(ValueError):
        Column("a", max_width=width)


def test_column_accepts_max_width_one() -> None:
    assert Column("a", max_width=1).max_width == 1


# --- escape_cell -----------------------------------------------------------


def test_escape_cell_escapes_pipe_and_backslash() -> None:
    assert escape_cell("a|b") == "a\\|b"
    assert escape_cell("a\\b") == "a\\\\b"
    assert escape_cell("\\|") == "\\\\\\|"


def test_escape_cell_flattens_line_breaks() -> None:
    assert escape_cell("a\nb") == "a b"
    assert escape_cell("a\r\nb") == "a b"
    assert escape_cell("a\rb") == "a b"


def test_escape_cell_plain_and_empty() -> None:
    assert escape_cell("") == ""
    assert escape_cell("plain text") == "plain text"


def test_escape_cell_rejects_non_string() -> None:
    with pytest.raises(TypeError):
        escape_cell(1)  # type: ignore[arg-type]


# --- truncate_text ---------------------------------------------------------


def test_truncate_text_keeps_short_text() -> None:
    assert truncate_text("abc", 3) == "abc"
    assert truncate_text("abc", 10) == "abc"


def test_truncate_text_adds_ellipsis() -> None:
    assert truncate_text("abcdefgh", 6) == "abc..."
    assert DEFAULT_ELLIPSIS == "..."


def test_truncate_text_ellipsis_boundaries() -> None:
    assert truncate_text("abcdef", 4) == "a..."
    assert truncate_text("abcdef", 3) == "abc"  # ellipsis would not fit
    assert truncate_text("abcdef", 2) == "ab"  # too narrow: plain cut
    assert truncate_text("abcdef", 1) == "a"


def test_truncate_text_custom_ellipsis() -> None:
    assert truncate_text("abcdefgh", 5, ellipsis="~") == "abcd~"
    assert truncate_text("abcdefgh", 5, ellipsis="") == "abcde"


def test_truncate_text_empty_text() -> None:
    assert truncate_text("", 1) == ""


@pytest.mark.parametrize("bad", [0, -2, True, 1.0])
def test_truncate_text_rejects_bad_width(bad: object) -> None:
    with pytest.raises((TypeError, ValueError)):
        truncate_text("abc", bad)  # type: ignore[arg-type]


def test_truncate_text_rejects_none_width() -> None:
    with pytest.raises(TypeError):
        truncate_text("abc", None)  # type: ignore[arg-type]


def test_truncate_text_rejects_non_string_inputs() -> None:
    with pytest.raises(TypeError):
        truncate_text(1, 3)  # type: ignore[arg-type]
    with pytest.raises(TypeError):
        truncate_text("abc", 3, ellipsis=None)  # type: ignore[arg-type]


# --- format_table: happy paths ---------------------------------------------


def test_format_table_basic_layout() -> None:
    rows = [{"name": "alpha", "count": 3}, {"name": "b", "count": 120}]
    out = format_table(rows, [Column("name"), Column("count", align="right")])
    assert out.splitlines() == [
        "| name  | count |",
        "| :---- | ----: |",
        "| alpha |     3 |",
        "| b     |   120 |",
    ]


def test_format_table_center_alignment() -> None:
    rows = [{"v": "ab"}, {"v": "abcdef"}]
    out = format_table(rows, [Column("v", align="center")])
    assert out.splitlines() == [
        "|   v    |",
        "| :----: |",
        "|   ab   |",
        "| abcdef |",
    ]


def test_format_table_center_odd_gap_puts_extra_space_right() -> None:
    # width 4 for "ab" under header "xxxx": gap 2 -> 1 space each side
    out = format_table([{"v": "ab"}], [Column("v", align="center", header="xxxx")])
    assert out.splitlines()[2] == "|  ab  |"
    # width 6, gap 4 for "ab" -> 2 spaces each side (even gap)
    out2 = format_table([{"v": "ab"}], [Column("v", align="center", header="xxxxxx")])
    assert out2.splitlines()[2] == "|   ab   |"
    # width 5, gap 3 for "ab" -> 1 space left, 2 right (extra goes right)
    out3 = format_table([{"v": "ab"}], [Column("v", align="center", header="xxxxx")])
    assert out3.splitlines()[2] == "|  ab   |"


def test_format_table_header_override_and_default() -> None:
    out = format_table([{"a": "1"}], [Column("a", header="Alpha")])
    assert out.splitlines()[0] == "| Alpha |"


def test_format_table_minimum_column_width() -> None:
    out = format_table([{"a": "x"}], [Column("a")])
    assert out.splitlines() == ["| a   |", "| :-- |", "| x   |"]


def test_format_table_right_and_center_separators() -> None:
    out = format_table([{"a": "x"}], [Column("a", align="right")])
    assert out.splitlines()[1] == "| --: |"
    out = format_table([{"a": "x"}], [Column("a", align="center")])
    assert out.splitlines()[1] == "| :-: |"


def test_format_table_value_types() -> None:
    rows = [{"s": "t", "i": 7, "f": 1.5, "b": True, "n": None}]
    cols = [Column("s"), Column("i"), Column("f"), Column("b"), Column("n")]
    out = format_table(rows, cols)
    assert out.splitlines()[2] == "| t   | 7   | 1.5 | true |     |"


def test_format_table_none_is_empty_cell() -> None:
    out = format_table([{"a": None}], [Column("a", header="h")])
    assert out.splitlines()[2] == "|     |"


def test_format_table_truncates_cells_and_headers() -> None:
    rows = [{"a": "abcdefghij"}]
    out = format_table(rows, [Column("a", header="header", max_width=6)])
    assert out.splitlines() == [
        "| header |",
        "| :----- |",
        "| abc... |",
    ]


def test_format_table_custom_ellipsis() -> None:
    rows = [{"a": "abcdefghij"}]
    out = format_table(rows, [Column("a", max_width=5)], ellipsis="~")
    assert out.splitlines()[2] == "| abcd~ |"


def test_format_table_escapes_cells() -> None:
    rows = [{"a": "x|y", "b": "line1\nline2", "c": "back\\slash"}]
    cols = [Column("a"), Column("b"), Column("c")]
    out = format_table(rows, cols)
    assert out.splitlines()[2] == "| x\\|y | line1 line2 | back\\\\slash |"


def test_format_table_escapes_headers() -> None:
    out = format_table([{"a": "1"}], [Column("a", header="a|b")])
    assert out.splitlines()[0] == "| a\\|b |"


def test_format_table_sort_by_is_stable_and_none_last() -> None:
    rows = [
        {"k": "b", "id": 1},
        {"k": None, "id": 2},
        {"k": "a", "id": 3},
        {"k": "b", "id": 4},
        {"k": "", "id": 5},
    ]
    out = format_table(rows, [Column("k"), Column("id")], sort_by="k")
    ids = [line.split("|")[2].strip() for line in out.splitlines()[2:]]
    # "" (empty string) and None both render empty; None is placed last.
    assert ids == ["5", "3", "1", "4", "2"]


def test_format_table_sort_by_does_not_mutate_input() -> None:
    rows = [{"k": "b"}, {"k": "a"}]
    format_table(rows, [Column("k")], sort_by="k")
    assert rows == [{"k": "b"}, {"k": "a"}]


def test_format_table_preserves_input_order_without_sort() -> None:
    rows = [{"k": "b"}, {"k": "a"}]
    out = format_table(rows, [Column("k")])
    assert out.splitlines()[2:] == ["| b   |", "| a   |"]


def test_format_table_ignores_extra_keys() -> None:
    out = format_table([{"a": "1", "zzz": "ignored"}], [Column("a")])
    assert "ignored" not in out


def test_format_table_is_deterministic() -> None:
    rows = [{"a": "x", "b": 2}, {"a": "yy", "b": None}]
    cols = [Column("a"), Column("b", align="right")]
    assert format_table(rows, cols) == format_table(list(rows), tuple(cols))


def test_format_table_has_no_trailing_newline() -> None:
    out = format_table([{"a": "x"}], [Column("a")])
    assert not out.endswith("\n")


# --- format_table: empty and boundary inputs --------------------------------


def test_format_table_no_records_renders_header_only() -> None:
    out = format_table([], [Column("a", header="Alpha"), Column("b")])
    assert out.splitlines() == [
        "| Alpha | b   |",
        "| :---- | :-- |",
    ]


def test_format_table_empty_string_cells_keep_minimum_width() -> None:
    out = format_table([{"a": ""}], [Column("a")])
    assert out.splitlines()[2] == "|     |"


def test_format_table_accepts_tuple_of_records_and_columns() -> None:
    out = format_table(({"a": "1"},), (Column("a"),))
    assert out.splitlines()[2] == "| 1   |"


def test_format_table_max_width_one() -> None:
    out = format_table([{"a": "abc"}], [Column("a", max_width=1)])
    assert out.splitlines()[2] == "| a   |"


# --- format_table: invalid input --------------------------------------------


def test_format_table_rejects_string_records() -> None:
    with pytest.raises(TypeError):
        format_table("abc", [Column("a")])  # type: ignore[arg-type]


def test_format_table_rejects_mapping_as_records() -> None:
    with pytest.raises(TypeError):
        format_table({"a": 1}, [Column("a")])  # type: ignore[arg-type]


def test_format_table_rejects_non_sequence_records() -> None:
    with pytest.raises(TypeError):
        format_table(iter([{"a": 1}]), [Column("a")])  # type: ignore[arg-type]


@pytest.mark.parametrize("record", [["a"], "a", None, 5])
def test_format_table_rejects_malformed_record(record: object) -> None:
    with pytest.raises(TypeError):
        format_table([record], [Column("a")])  # type: ignore[list-item]


def test_format_table_reports_record_index_for_malformed_record() -> None:
    with pytest.raises(TypeError, match="record 1"):
        format_table([{"a": 1}, 2], [Column("a")])  # type: ignore[list-item]


def test_format_table_rejects_missing_key() -> None:
    with pytest.raises(ValueError, match="missing key 'b'"):
        format_table([{"a": 1}], [Column("a"), Column("b")])


@pytest.mark.parametrize("value", [[1], {"x": 1}, object(), (1,)])
def test_format_table_rejects_unsupported_value_type(value: object) -> None:
    with pytest.raises(TypeError):
        format_table([{"a": value}], [Column("a")])


def test_format_table_rejects_empty_columns() -> None:
    with pytest.raises(ValueError):
        format_table([{"a": 1}], [])


def test_format_table_rejects_string_columns() -> None:
    with pytest.raises(TypeError):
        format_table([{"a": 1}], "a")  # type: ignore[arg-type]


def test_format_table_rejects_non_column_entries() -> None:
    with pytest.raises(TypeError):
        format_table([{"a": 1}], ["a"])  # type: ignore[list-item]


def test_format_table_rejects_duplicate_column_keys() -> None:
    with pytest.raises(ValueError, match="unique"):
        format_table([{"a": 1}], [Column("a"), Column("a", header="again")])


def test_format_table_rejects_unknown_sort_key() -> None:
    with pytest.raises(ValueError, match="sort_by"):
        format_table([{"a": 1}], [Column("a")], sort_by="zzz")


def test_format_table_rejects_non_string_ellipsis() -> None:
    with pytest.raises(TypeError):
        format_table([{"a": 1}], [Column("a")], ellipsis=None)  # type: ignore[arg-type]
