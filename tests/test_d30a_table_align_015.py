"""Deterministic unit tests for repo_ready.d30a_table_align_015."""

from __future__ import annotations

import pytest

from repo_ready.d30a_table_align_015 import (
    ALIGNMENTS,
    Column,
    escape_cell,
    format_cell,
    render_markdown_table,
)


# --- Column validation ---------------------------------------------------


def test_column_defaults() -> None:
    column = Column("name")
    assert column.header is None
    assert column.align == "left"
    assert column.max_width is None
    assert column.title == "name"


def test_column_header_overrides_title() -> None:
    assert Column("name", header="Name").title == "Name"


@pytest.mark.parametrize("align", ALIGNMENTS)
def test_column_accepts_every_alignment(align: str) -> None:
    assert Column("k", align=align).align == align


def test_column_rejects_non_string_key() -> None:
    with pytest.raises(TypeError):
        Column(1)  # type: ignore[arg-type]


def test_column_rejects_empty_key() -> None:
    with pytest.raises(ValueError):
        Column("")


def test_column_rejects_non_string_header() -> None:
    with pytest.raises(TypeError):
        Column("k", header=3)  # type: ignore[arg-type]


def test_column_rejects_empty_header() -> None:
    with pytest.raises(ValueError):
        Column("k", header="")


def test_column_rejects_non_string_align() -> None:
    with pytest.raises(TypeError):
        Column("k", align=None)  # type: ignore[arg-type]


def test_column_rejects_unknown_align() -> None:
    with pytest.raises(ValueError, match="align"):
        Column("k", align="justify")


@pytest.mark.parametrize("width", [0, -1])
def test_column_rejects_non_positive_max_width(width: int) -> None:
    with pytest.raises(ValueError):
        Column("k", max_width=width)


@pytest.mark.parametrize("width", [True, 2.0, "5"])
def test_column_rejects_non_int_max_width(width: object) -> None:
    with pytest.raises(TypeError):
        Column("k", max_width=width)  # type: ignore[arg-type]


def test_column_is_frozen() -> None:
    column = Column("k")
    with pytest.raises(AttributeError):
        column.align = "right"  # type: ignore[misc]


# --- escape_cell / format_cell ------------------------------------------


def test_escape_cell_escapes_pipes_and_backslashes() -> None:
    assert escape_cell("a|b") == "a\\|b"
    assert escape_cell("a\\b") == "a\\\\b"
    assert escape_cell("\\|") == "\\\\\\|"


def test_escape_cell_flattens_line_breaks_and_tabs() -> None:
    assert escape_cell("a\r\nb") == "a b"
    assert escape_cell("a\rb") == "a b"
    assert escape_cell("a\nb") == "a b"
    assert escape_cell("a\tb") == "a b"


def test_escape_cell_plain_text_unchanged() -> None:
    assert escape_cell("plain text") == "plain text"
    assert escape_cell("") == ""


def test_escape_cell_rejects_non_string() -> None:
    with pytest.raises(TypeError):
        escape_cell(5)  # type: ignore[arg-type]


@pytest.mark.parametrize(
    ("value", "expected"),
    [
        (None, ""),
        (True, "true"),
        (False, "false"),
        (0, "0"),
        (-7, "-7"),
        (1.5, "1.5"),
        ("text", "text"),
    ],
)
def test_format_cell_supported_values(value: object, expected: str) -> None:
    assert format_cell(value) == expected


@pytest.mark.parametrize("value", [[1], {"a": 1}, (1,), object()])
def test_format_cell_rejects_unsupported_values(value: object) -> None:
    with pytest.raises(TypeError, match="unsupported cell value type"):
        format_cell(value)


# --- render_markdown_table: happy paths ----------------------------------


def test_render_basic_table_default_alignment() -> None:
    records = [{"name": "alpha", "count": 1}, {"name": "b", "count": 20}]
    result = render_markdown_table(
        records, [Column("name", header="Name"), Column("count", header="Count")]
    )
    assert result == "\n".join(
        [
            "| Name  | Count |",
            "| :---- | :---- |",
            "| alpha | 1     |",
            "| b     | 20    |",
        ]
    )


def test_render_right_and_center_alignment() -> None:
    records = [{"n": "x", "v": "1"}]
    result = render_markdown_table(
        records,
        [Column("n", align="right"), Column("v", align="center")],
    )
    lines = result.split("\n")
    assert lines[1] == "| --: | :-: |"
    assert lines[2] == "|   x |  1  |"


def test_render_right_aligns_values() -> None:
    records = [{"v": 5}, {"v": 12345}]
    result = render_markdown_table(records, [Column("v", align="right")])
    assert result.split("\n")[2:] == ["|     5 |", "| 12345 |"]


def test_render_center_aligns_values() -> None:
    records = [{"v": "ab"}, {"v": "abcdef"}]
    result = render_markdown_table(records, [Column("v", align="center")])
    body = result.split("\n")[2:]
    assert body == ["|   ab   |", "| abcdef |"]


def test_header_uses_column_alignment() -> None:
    result = render_markdown_table(
        [{"v": "x"}], [Column("v", header="H", align="right")]
    )
    assert result.split("\n")[0] == "|   H |"
    assert result.split("\n")[1] == "| --: |"


def test_header_defaults_to_key() -> None:
    result = render_markdown_table([{"name": "a"}], [Column("name")])
    assert result.split("\n")[0].startswith("| name")


def test_render_has_no_trailing_newline() -> None:
    result = render_markdown_table([{"a": "1"}], [Column("a")])
    assert not result.endswith("\n")


def test_render_is_deterministic() -> None:
    records = [{"a": "z"}, {"a": "y"}]
    columns = [Column("a")]
    assert render_markdown_table(records, columns) == render_markdown_table(
        records, columns
    )


def test_render_sort_by_orders_rows_stably() -> None:
    records = [
        {"name": "b", "tag": "1"},
        {"name": "a", "tag": "2"},
        {"name": "b", "tag": "3"},
        {"name": "a", "tag": "4"},
    ]
    result = render_markdown_table(
        records, [Column("name"), Column("tag")], sort_by="name"
    )
    body = result.split("\n")[2:]
    assert [line.split("|")[2].strip() for line in body] == ["2", "4", "1", "3"]


def test_render_without_sort_keeps_input_order() -> None:
    records = [{"a": "z"}, {"a": "a"}]
    result = render_markdown_table(records, [Column("a")])
    assert result.split("\n")[2:] == ["| z   |", "| a   |"]


def test_render_sort_by_numeric_text_is_lexical() -> None:
    records = [{"n": 10}, {"n": 9}]
    result = render_markdown_table(records, [Column("n")], sort_by="n")
    assert result.split("\n")[2:] == ["| 10  |", "| 9   |"]


def test_render_accepts_generator_of_records() -> None:
    records = ({"a": str(i)} for i in range(2))
    result = render_markdown_table(records, [Column("a")])
    assert result.split("\n")[2:] == ["| 0   |", "| 1   |"]


def test_render_accepts_tuple_of_columns() -> None:
    result = render_markdown_table([{"a": "x"}], (Column("a"),))
    assert "| a   |" in result


# --- truncation ----------------------------------------------------------


def test_truncation_adds_ellipsis() -> None:
    records = [{"d": "abcdefghij"}]
    result = render_markdown_table(records, [Column("d", max_width=6)])
    assert result.split("\n")[2] == "| abc... |"


def test_truncation_exact_width_untouched() -> None:
    records = [{"d": "abcdef"}]
    result = render_markdown_table(records, [Column("d", max_width=6)])
    assert result.split("\n")[2] == "| abcdef |"


def test_truncation_applies_to_header() -> None:
    result = render_markdown_table(
        [{"d": "x"}], [Column("d", header="LongHeader", max_width=5)]
    )
    assert result.split("\n")[0] == "| Lo... |"


@pytest.mark.parametrize(
    ("width", "expected"),
    [(1, "a"), (2, "ab"), (3, "abc"), (4, "a..."), (5, "ab..."), (6, "abc...")],
)
def test_truncation_boundary_widths(width: int, expected: str) -> None:
    records = [{"d": "abcdefgh"}]
    result = render_markdown_table(records, [Column("d", max_width=width)])
    body = result.split("\n")[2]
    assert body == f"| {expected.ljust(max(3, width))} |"


def test_truncation_happens_before_escaping() -> None:
    records = [{"d": "a|b|c|d"}]
    result = render_markdown_table(records, [Column("d", max_width=5)])
    assert result.split("\n")[2] == "| a\\|... |"


def test_multiline_value_stays_on_one_row() -> None:
    records = [{"d": "line1\nline2"}]
    result = render_markdown_table(records, [Column("d")])
    assert len(result.split("\n")) == 3
    assert result.split("\n")[2] == "| line1 line2 |"


def test_pipe_in_value_is_escaped_in_table() -> None:
    result = render_markdown_table([{"d": "a|b"}], [Column("d")])
    assert result.split("\n")[2] == "| a\\|b |"


# --- empty and boundary inputs ------------------------------------------


def test_no_records_renders_header_and_separator_only() -> None:
    result = render_markdown_table([], [Column("name"), Column("n")])
    assert result == "| name | n   |\n| :--- | :-- |"


def test_empty_string_values_render_blank_cells() -> None:
    result = render_markdown_table([{"a": ""}, {"a": None}], [Column("a")])
    assert result.split("\n")[2:] == ["|     |", "|     |"]


def test_minimum_column_width_is_three() -> None:
    result = render_markdown_table([{"a": "x"}], [Column("a")])
    assert result.split("\n")[1] == "| :-- |"


def test_wide_value_widens_column() -> None:
    result = render_markdown_table([{"a": "x" * 10}], [Column("a")])
    assert result.split("\n")[1] == "| :--------- |"


def test_record_with_extra_keys_is_ignored() -> None:
    result = render_markdown_table([{"a": "1", "zzz": "2"}], [Column("a")])
    assert result.split("\n")[2] == "| 1   |"


def test_bool_and_numeric_cells() -> None:
    records = [{"ok": True, "n": 0.5}]
    result = render_markdown_table(records, [Column("ok"), Column("n")])
    assert result.split("\n")[2] == "| true | 0.5 |"


# --- invalid inputs -------------------------------------------------------


def test_no_columns_rejected() -> None:
    with pytest.raises(ValueError, match="at least one column"):
        render_markdown_table([], [])


@pytest.mark.parametrize("columns", ["name", b"name", None, 5])
def test_columns_must_be_sequence(columns: object) -> None:
    with pytest.raises(TypeError):
        render_markdown_table([], columns)  # type: ignore[arg-type]


def test_columns_must_be_column_objects() -> None:
    with pytest.raises(TypeError, match="Column objects"):
        render_markdown_table([], ["name"])  # type: ignore[list-item]


def test_duplicate_titles_rejected() -> None:
    with pytest.raises(ValueError, match="unique"):
        render_markdown_table(
            [], [Column("a", header="X"), Column("b", header="X")]
        )


def test_duplicate_key_and_header_collide() -> None:
    with pytest.raises(ValueError, match="unique"):
        render_markdown_table([], [Column("a"), Column("b", header="a")])


def test_records_must_be_mappings() -> None:
    with pytest.raises(TypeError, match="record 1 must be a mapping"):
        render_markdown_table([{"a": "1"}, ["1"]], [Column("a")])  # type: ignore[list-item]


def test_missing_column_key_rejected() -> None:
    with pytest.raises(ValueError, match="record 0 is missing column 'b'"):
        render_markdown_table([{"a": "1"}], [Column("a"), Column("b")])


def test_unsupported_cell_value_rejected() -> None:
    with pytest.raises(TypeError, match="unsupported cell value type"):
        render_markdown_table([{"a": [1]}], [Column("a")])


def test_sort_by_unknown_key_rejected() -> None:
    with pytest.raises(ValueError, match="not a column key"):
        render_markdown_table([], [Column("a")], sort_by="b")


def test_sort_by_non_string_rejected() -> None:
    with pytest.raises(TypeError):
        render_markdown_table([], [Column("a")], sort_by=0)  # type: ignore[arg-type]


def test_sort_by_none_is_accepted() -> None:
    result = render_markdown_table([{"a": "1"}], [Column("a")], sort_by=None)
    assert result.split("\n")[2] == "| 1   |"
