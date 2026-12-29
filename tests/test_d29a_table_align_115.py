"""Deterministic unit tests for repo_ready.d29a_table_align_115."""

from __future__ import annotations

import pytest

from repo_ready.d29a_table_align_115 import (
    ALIGNMENTS,
    ELLIPSIS,
    Column,
    escape_cell,
    format_table,
    truncate_cell,
)


# --- Column -----------------------------------------------------------------


def test_column_defaults_header_to_key() -> None:
    column = Column("name")
    assert column.header == "name"
    assert column.align == "left"
    assert column.max_width is None


def test_column_keeps_explicit_header() -> None:
    assert Column("name", header="Name").header == "Name"


@pytest.mark.parametrize("align", ALIGNMENTS)
def test_column_accepts_every_alignment(align: str) -> None:
    assert Column("a", align=align).align == align


def test_column_rejects_non_string_key() -> None:
    with pytest.raises(TypeError):
        Column(1)  # type: ignore[arg-type]


def test_column_rejects_empty_key() -> None:
    with pytest.raises(ValueError):
        Column("")


def test_column_rejects_non_string_header() -> None:
    with pytest.raises(TypeError):
        Column("a", header=3)  # type: ignore[arg-type]


def test_column_rejects_non_string_align() -> None:
    with pytest.raises(TypeError):
        Column("a", align=None)  # type: ignore[arg-type]


def test_column_rejects_unknown_align() -> None:
    with pytest.raises(ValueError):
        Column("a", align="justify")


@pytest.mark.parametrize("width", [0, -1])
def test_column_rejects_non_positive_max_width(width: int) -> None:
    with pytest.raises(ValueError):
        Column("a", max_width=width)


@pytest.mark.parametrize("width", [True, 2.5, "5"])
def test_column_rejects_non_int_max_width(width: object) -> None:
    with pytest.raises(TypeError):
        Column("a", max_width=width)  # type: ignore[arg-type]


# --- escape_cell -------------------------------------------------------------


def test_escape_cell_escapes_pipe_and_backslash() -> None:
    assert escape_cell("a|b") == "a\\|b"
    assert escape_cell("a\\b") == "a\\\\b"
    assert escape_cell("\\|") == "\\\\\\|"


def test_escape_cell_flattens_control_whitespace() -> None:
    assert escape_cell("a\nb\r\nc\td\fe\vf") == "a b  c d e f"


def test_escape_cell_renders_none_as_empty() -> None:
    assert escape_cell(None) == ""


def test_escape_cell_renders_scalars() -> None:
    assert escape_cell(3) == "3"
    assert escape_cell(1.5) == "1.5"
    assert escape_cell(True) == "True"
    assert escape_cell("") == ""


def test_escape_cell_rejects_unsupported_types() -> None:
    with pytest.raises(TypeError):
        escape_cell(["x"])
    with pytest.raises(TypeError):
        escape_cell({"x": 1})


# --- truncate_cell -----------------------------------------------------------


def test_truncate_cell_keeps_short_text() -> None:
    assert truncate_cell("abc", 3) == "abc"
    assert truncate_cell("abc", 10) == "abc"


def test_truncate_cell_adds_ellipsis() -> None:
    assert truncate_cell("abcdefgh", 6) == "abc" + ELLIPSIS
    assert truncate_cell("abcdefgh", 4) == "a" + ELLIPSIS


def test_truncate_cell_small_limits_cut_without_ellipsis() -> None:
    assert truncate_cell("abcdefgh", 1) == "a"
    assert truncate_cell("abcdefgh", 3) == "abc"


def test_truncate_cell_empty_text() -> None:
    assert truncate_cell("", 1) == ""


def test_truncate_cell_rejects_bad_input() -> None:
    with pytest.raises(TypeError):
        truncate_cell(3, 5)  # type: ignore[arg-type]
    with pytest.raises(ValueError):
        truncate_cell("abc", 0)
    with pytest.raises(TypeError):
        truncate_cell("abc", None)  # type: ignore[arg-type]


# --- format_table: happy paths ----------------------------------------------


def test_format_table_basic_layout() -> None:
    columns = [Column("name", header="Name"), Column("count", header="Count", align="right")]
    records = [{"name": "alpha", "count": 3}, {"name": "b", "count": 120}]
    expected = "\n".join(
        [
            "| Name  | Count |",
            "| :---- | ----: |",
            "| alpha |     3 |",
            "| b     |   120 |",
        ]
    )
    assert format_table(records, columns) == expected


def test_format_table_center_alignment_and_separator() -> None:
    columns = [Column("x", align="center")]
    output = format_table([{"x": "ab"}], columns)
    assert output.splitlines() == [
        "|  x  |",
        "| :-: |",
        "|  ab |",
    ]


def test_format_table_min_width_three_for_separator() -> None:
    output = format_table([{"a": ""}], [Column("a")])
    assert output.splitlines()[1] == "| :-- |"


def test_format_table_header_widens_column() -> None:
    output = format_table([{"a": "x"}], [Column("a", header="Long header")])
    assert output.splitlines()[0] == "| Long header |"
    assert output.splitlines()[2] == "| x           |"


def test_format_table_none_value_is_blank() -> None:
    output = format_table([{"a": None}], [Column("a")])
    assert output.splitlines()[2] == "|     |"


def test_format_table_truncates_cells_and_headers() -> None:
    columns = [Column("a", header="Header text", max_width=6)]
    output = format_table([{"a": "abcdefghij"}], columns)
    assert output.splitlines() == [
        "| Hea... |",
        "| :----- |",
        "| abc... |",
    ]


def test_format_table_escapes_cells_and_headers() -> None:
    columns = [Column("a", header="x|y")]
    output = format_table([{"a": "p|q\nr"}], columns)
    assert output.splitlines() == [
        "| x\\|y   |",
        "| :----- |",
        "| p\\|q r |",
    ]


def test_format_table_preserves_input_order_by_default() -> None:
    columns = [Column("k")]
    records = [{"k": "b"}, {"k": "a"}, {"k": "c"}]
    body = format_table(records, columns).splitlines()[2:]
    assert body == ["| b   |", "| a   |", "| c   |"]


def test_format_table_sorts_by_keys_stably() -> None:
    columns = [Column("g"), Column("n")]
    records = [
        {"g": "b", "n": "1"},
        {"g": "a", "n": "2"},
        {"g": "b", "n": "0"},
        {"g": "a", "n": "1"},
    ]
    output = format_table(records, columns, sort_by=["g"])
    assert output.splitlines()[2:] == [
        "| a   | 2   |",
        "| a   | 1   |",
        "| b   | 1   |",
        "| b   | 0   |",
    ]


def test_format_table_sort_is_deterministic_across_calls() -> None:
    columns = [Column("a"), Column("b")]
    records = [{"a": str(i % 3), "b": str(i)} for i in range(9)]
    first = format_table(records, columns, sort_by=("a", "b"))
    second = format_table(list(reversed(records)), columns, sort_by=("a", "b"))
    assert first == second


def test_format_table_accepts_generator_of_records() -> None:
    columns = [Column("a")]
    output = format_table(({"a": i} for i in range(2)), columns)
    assert output.splitlines()[2:] == ["| 0   |", "| 1   |"]


def test_format_table_accepts_tuple_columns() -> None:
    output = format_table([{"a": 1}], (Column("a"),))
    assert output.splitlines()[2] == "| 1   |"


# --- format_table: empty and boundary inputs --------------------------------


def test_format_table_no_records_renders_header_only() -> None:
    output = format_table([], [Column("a", header="A"), Column("b", header="B")])
    assert output == "| A   | B   |\n| :-- | :-- |"


def test_format_table_empty_record_mapping_with_empty_string_keys() -> None:
    output = format_table([{"a": ""}], [Column("a")])
    assert output.splitlines()[2] == "|     |"


def test_format_table_has_no_trailing_newline() -> None:
    assert not format_table([{"a": 1}], [Column("a")]).endswith("\n")


def test_format_table_max_width_one_boundary() -> None:
    output = format_table([{"a": "xyz"}], [Column("a", max_width=1)])
    assert output.splitlines()[2] == "| x   |"


# --- format_table: validation errors ----------------------------------------


def test_format_table_rejects_empty_columns() -> None:
    with pytest.raises(ValueError):
        format_table([], [])


def test_format_table_rejects_non_sequence_columns() -> None:
    with pytest.raises(TypeError):
        format_table([], "abc")  # type: ignore[arg-type]
    with pytest.raises(TypeError):
        format_table([], None)  # type: ignore[arg-type]


def test_format_table_rejects_non_column_entries() -> None:
    with pytest.raises(TypeError):
        format_table([], ["a"])  # type: ignore[list-item]


def test_format_table_rejects_duplicate_keys() -> None:
    with pytest.raises(ValueError):
        format_table([], [Column("a"), Column("a", header="again")])


def test_format_table_rejects_non_mapping_record() -> None:
    with pytest.raises(TypeError):
        format_table([["a"]], [Column("a")])  # type: ignore[list-item]


def test_format_table_rejects_missing_key_with_index() -> None:
    with pytest.raises(ValueError, match="record 1 is missing key 'a'"):
        format_table([{"a": 1}, {"b": 2}], [Column("a")])


def test_format_table_rejects_unsupported_value_type() -> None:
    with pytest.raises(TypeError):
        format_table([{"a": [1]}], [Column("a")])


def test_format_table_rejects_unknown_sort_key() -> None:
    with pytest.raises(ValueError):
        format_table([{"a": 1}], [Column("a")], sort_by=["zzz"])


def test_format_table_rejects_string_sort_by() -> None:
    with pytest.raises(TypeError):
        format_table([{"a": 1}], [Column("a")], sort_by="a")  # type: ignore[arg-type]


def test_format_table_rejects_non_iterable_records() -> None:
    with pytest.raises(TypeError):
        format_table(42, [Column("a")])  # type: ignore[arg-type]
