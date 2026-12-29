"""Unit tests for repo_ready.d29a_table_align_245."""

from __future__ import annotations

import pytest

from repo_ready.d29a_table_align_245 import (
    ALIGNMENTS,
    ELLIPSIS,
    Column,
    escape_cell,
    normalize_cell,
    render_table,
    truncate,
)


# --- Column -----------------------------------------------------------------


def test_column_defaults() -> None:
    column = Column("Name", "name")
    assert column.align == "left"
    assert column.max_width is None


@pytest.mark.parametrize("align", ALIGNMENTS)
def test_column_accepts_each_alignment(align: str) -> None:
    assert Column("H", "k", align=align).align == align


def test_column_rejects_unknown_alignment() -> None:
    with pytest.raises(ValueError, match="align must be one of"):
        Column("H", "k", align="justify")


def test_column_rejects_non_str_header_and_key() -> None:
    with pytest.raises(TypeError):
        Column(1, "k")  # type: ignore[arg-type]
    with pytest.raises(TypeError):
        Column("H", None)  # type: ignore[arg-type]


def test_column_rejects_empty_key() -> None:
    with pytest.raises(ValueError, match="key must not be empty"):
        Column("H", "")


@pytest.mark.parametrize("bad", [0, -1])
def test_column_rejects_non_positive_max_width(bad: int) -> None:
    with pytest.raises(ValueError):
        Column("H", "k", max_width=bad)


@pytest.mark.parametrize("bad", [True, 2.5, "10"])
def test_column_rejects_non_int_max_width(bad: object) -> None:
    with pytest.raises(TypeError):
        Column("H", "k", max_width=bad)  # type: ignore[arg-type]


def test_column_is_frozen() -> None:
    column = Column("H", "k")
    with pytest.raises(AttributeError):
        column.header = "other"  # type: ignore[misc]


# --- truncate ---------------------------------------------------------------


def test_truncate_returns_short_text_unchanged() -> None:
    assert truncate("abc", 3) == "abc"
    assert truncate("abc", 10) == "abc"


def test_truncate_adds_ellipsis() -> None:
    assert truncate("abcdefgh", 6) == "abc" + ELLIPSIS
    assert truncate("abcdefgh", 4) == "a" + ELLIPSIS


def test_truncate_small_width_cuts_without_ellipsis() -> None:
    assert truncate("abcdefgh", 3) == "abc"
    assert truncate("abcdefgh", 1) == "a"


def test_truncate_empty_text() -> None:
    assert truncate("", 1) == ""


def test_truncate_rejects_bad_width() -> None:
    with pytest.raises(ValueError):
        truncate("abc", 0)
    with pytest.raises(ValueError):
        truncate("abc", -2)
    with pytest.raises(TypeError):
        truncate("abc", True)
    with pytest.raises(TypeError):
        truncate("abc", 2.0)  # type: ignore[arg-type]


def test_truncate_rejects_non_str_text() -> None:
    with pytest.raises(TypeError):
        truncate(123, 5)  # type: ignore[arg-type]


# --- escape_cell ------------------------------------------------------------


def test_escape_cell_escapes_pipe_and_backslash() -> None:
    assert escape_cell("a|b") == "a\\|b"
    assert escape_cell("a\\b") == "a\\\\b"
    assert escape_cell("a\\|b") == "a\\\\\\|b"


def test_escape_cell_plain_text_unchanged() -> None:
    assert escape_cell("plain text") == "plain text"
    assert escape_cell("") == ""


def test_escape_cell_rejects_non_str() -> None:
    with pytest.raises(TypeError):
        escape_cell(None)  # type: ignore[arg-type]


# --- normalize_cell ---------------------------------------------------------


@pytest.mark.parametrize(
    ("value", "expected"),
    [
        (None, ""),
        ("text", "text"),
        (0, "0"),
        (-3, "-3"),
        (1.5, "1.5"),
        (True, "True"),
        (False, "False"),
    ],
)
def test_normalize_cell_converts_supported_types(value: object, expected: str) -> None:
    assert normalize_cell(value) == expected


def test_normalize_cell_flattens_line_breaks_and_tabs() -> None:
    assert normalize_cell("a\nb") == "a b"
    assert normalize_cell("a\r\nb") == "a b"
    assert normalize_cell("a\rb") == "a b"
    assert normalize_cell("a\tb") == "a b"


@pytest.mark.parametrize("bad", ["a\x00b", "a\x1bb", "a\x7fb"])
def test_normalize_cell_rejects_control_characters(bad: str) -> None:
    with pytest.raises(ValueError, match="control character"):
        normalize_cell(bad)


@pytest.mark.parametrize("bad", [[1], {"a": 1}, object(), b"bytes"])
def test_normalize_cell_rejects_unsupported_types(bad: object) -> None:
    with pytest.raises(TypeError, match="unsupported cell value type"):
        normalize_cell(bad)


# --- render_table: happy paths ----------------------------------------------


def test_render_basic_table() -> None:
    rows = [{"name": "alpha", "score": 90}, {"name": "beta", "score": 7}]
    columns = [Column("Name", "name"), Column("Score", "score", align="right")]
    expected = "\n".join(
        [
            "| Name  | Score |",
            "| :---- | ----: |",
            "| alpha |    90 |",
            "| beta  |     7 |",
        ]
    )
    assert render_table(rows, columns) == expected


def test_render_center_alignment() -> None:
    rows = [{"k": "abc"}]
    columns = [Column("Key", "k", align="center")]
    assert render_table(rows, columns) == "\n".join(
        ["| Key |", "| :-: |", "| abc |"]
    )


def test_render_header_only_when_no_rows() -> None:
    columns = [Column("Name", "name"), Column("Id", "id")]
    assert render_table([], columns) == "\n".join(
        ["| Name | Id  |", "| :--- | :-- |"]
    )


def test_render_preserves_row_order() -> None:
    rows = [{"k": "z"}, {"k": "a"}, {"k": "m"}]
    out = render_table(rows, [Column("K", "k")]).splitlines()
    assert [line.strip("| ") for line in out[2:]] == ["z", "a", "m"]


def test_render_is_deterministic() -> None:
    rows = [{"a": 1, "b": "x|y"}, {"a": None, "b": "tab\there"}]
    columns = [Column("A", "a", align="right"), Column("B", "b", max_width=6)]
    assert render_table(rows, columns) == render_table(rows, columns)


def test_render_ignores_extra_record_keys() -> None:
    rows = [{"k": "v", "extra": "ignored"}]
    assert render_table(rows, [Column("K", "k")]) == "\n".join(
        ["| K   |", "| :-- |", "| v   |"]
    )


def test_render_none_value_becomes_empty_cell() -> None:
    rows = [{"k": None}]
    assert render_table(rows, [Column("K", "k")]).splitlines()[2] == "|     |"


def test_render_has_no_trailing_newline() -> None:
    out = render_table([{"k": "v"}], [Column("K", "k")])
    assert not out.endswith("\n")


def test_render_accepts_tuples() -> None:
    rows = ({"k": "v"},)
    columns = (Column("K", "k"),)
    assert render_table(rows, columns).splitlines()[2] == "| v   |"


def test_render_minimum_column_width_is_three() -> None:
    out = render_table([{"k": "a"}], [Column("K", "k")]).splitlines()
    assert out[1] == "| :-- |"


def test_render_escapes_pipes_and_backslashes_in_cells_and_headers() -> None:
    rows = [{"k": "a|b\\c"}]
    columns = [Column("x|y", "k")]
    lines = render_table(rows, columns).splitlines()
    # Escaped value "a\|b\\c" is 7 characters wide, so the header is padded to 7.
    assert lines[0] == "| " + "x\\|y".ljust(7) + " |"
    assert lines[2] == "| a\\|b\\\\c |"


def test_render_truncates_cells_to_max_width() -> None:
    rows = [{"k": "abcdefghij"}]
    lines = render_table(rows, [Column("K", "k", max_width=6)]).splitlines()
    assert lines[2] == "| abc... |"


def test_render_truncates_header_to_max_width() -> None:
    lines = render_table([{"k": "v"}], [Column("LongHeader", "k", max_width=4)])
    assert lines.splitlines()[0] == "| L... |"


def test_render_flattens_newlines_in_cells() -> None:
    lines = render_table([{"k": "a\nb"}], [Column("K", "k")]).splitlines()
    assert lines[2] == "| a b |"


def test_render_multiple_columns_padded_to_widest_value() -> None:
    rows = [{"a": "x", "b": "long value"}, {"a": "yyyy", "b": "s"}]
    columns = [Column("A", "a"), Column("B", "b", align="right")]
    lines = render_table(rows, columns).splitlines()
    widths = {len(line) for line in lines}
    assert len(widths) == 1
    assert lines[2] == f"| {'x'.ljust(4)} | {'long value'.rjust(10)} |"
    assert lines[3] == f"| {'yyyy'.ljust(4)} | {'s'.rjust(10)} |"


# --- render_table: errors ---------------------------------------------------


def test_render_rejects_empty_columns() -> None:
    with pytest.raises(ValueError, match="at least one column"):
        render_table([{"k": "v"}], [])


def test_render_rejects_duplicate_keys() -> None:
    with pytest.raises(ValueError, match="duplicate column key"):
        render_table([], [Column("A", "k"), Column("B", "k")])


def test_render_rejects_non_column_entries() -> None:
    with pytest.raises(TypeError, match="Column"):
        render_table([], ["k"])  # type: ignore[list-item]


def test_render_rejects_string_rows_and_columns() -> None:
    with pytest.raises(TypeError):
        render_table("abc", [Column("K", "k")])  # type: ignore[arg-type]
    with pytest.raises(TypeError):
        render_table([], "abc")  # type: ignore[arg-type]


def test_render_rejects_non_sequence_rows() -> None:
    with pytest.raises(TypeError):
        render_table({"k": "v"}, [Column("K", "k")])  # type: ignore[arg-type]


def test_render_rejects_non_mapping_row() -> None:
    with pytest.raises(TypeError, match="row 1 must be a mapping"):
        render_table([{"k": "v"}, ["v"]], [Column("K", "k")])  # type: ignore[list-item]


def test_render_rejects_missing_key() -> None:
    with pytest.raises(ValueError, match="row 0 is missing key 'k'"):
        render_table([{"other": "v"}], [Column("K", "k")])


def test_render_rejects_unsupported_value_type() -> None:
    with pytest.raises(TypeError):
        render_table([{"k": ["list"]}], [Column("K", "k")])


def test_render_rejects_control_characters_in_values() -> None:
    with pytest.raises(ValueError):
        render_table([{"k": "bad\x01"}], [Column("K", "k")])
