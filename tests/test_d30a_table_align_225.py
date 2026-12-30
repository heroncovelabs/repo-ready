"""Tests for the deterministic table formatter (variant d30a-225)."""

from __future__ import annotations

import pytest

from repo_ready.d30a_table_align_225 import (
    ELLIPSIS,
    MIN_MAX_WIDTH,
    Column,
    escape_cell,
    format_value,
    render_ascii,
    render_markdown,
)

COLUMNS = [Column("name", "Name"), Column("qty", "Qty", align="right")]
RECORDS = [{"name": "apple", "qty": 3}, {"name": "kiwi", "qty": 12}]


def test_render_ascii_happy_path() -> None:
    assert render_ascii(RECORDS, COLUMNS) == (
        "+-------+-----+\n"
        "| Name  | Qty |\n"
        "+-------+-----+\n"
        "| apple |   3 |\n"
        "| kiwi  |  12 |\n"
        "+-------+-----+\n"
    )


def test_render_markdown_happy_path() -> None:
    assert render_markdown(RECORDS, COLUMNS) == (
        "| Name  | Qty |\n"
        "| :---- | --: |\n"
        "| apple |   3 |\n"
        "| kiwi  |  12 |\n"
    )


def test_center_alignment_puts_extra_space_on_the_right() -> None:
    columns = [Column("v", "Value", align="center")]
    assert render_ascii([{"v": "ab"}], columns) == (
        "+-------+\n"
        "| Value |\n"
        "+-------+\n"
        "|  ab   |\n"
        "+-------+\n"
    )
    assert render_markdown([{"v": "ab"}], columns).splitlines()[1] == "| :---: |"


def test_header_defaults_to_key() -> None:
    assert Column("id").title == "id"
    assert render_markdown([], [Column("id")]) == "| id  |\n| :-- |\n"


def test_empty_records_render_header_only() -> None:
    assert render_ascii([], COLUMNS) == "+------+-----+\n| Name | Qty |\n+------+-----+\n"
    assert render_markdown((), COLUMNS) == "| Name | Qty |\n| :--- | --: |\n"


def test_empty_string_cells_keep_minimum_width() -> None:
    assert render_ascii([{"x": ""}], [Column("x")]) == "+---+\n| x |\n+---+\n|   |\n+---+\n"


def test_format_value_types() -> None:
    assert format_value(None) == ""
    assert format_value(True) == "true"
    assert format_value(False) == "false"
    assert format_value(-7) == "-7"
    assert format_value(1.5) == "1.5"
    assert format_value(0.1) == "0.1"
    assert format_value("text") == "text"


@pytest.mark.parametrize("value", [float("nan"), float("inf"), float("-inf")])
def test_format_value_rejects_non_finite(value: float) -> None:
    with pytest.raises(ValueError):
        format_value(value)


@pytest.mark.parametrize("value", [b"x", [1], {"a": 1}, (1,), object()])
def test_format_value_rejects_unsupported_types(value: object) -> None:
    with pytest.raises(TypeError):
        format_value(value)  # type: ignore[arg-type]


def test_escape_control_characters_and_backslash() -> None:
    assert escape_cell("a\nb\tc\rd\\e", "ascii") == "a\\nb\\tc\\rd\\\\e"
    assert escape_cell("\x00\x1b\x7f", "markdown") == "\\x00\\x1b\\x7f"


def test_escape_pipe_only_in_markdown() -> None:
    assert escape_cell("a|b", "markdown") == "a\\|b"
    assert escape_cell("a|b", "ascii") == "a|b"


def test_escape_non_printable_unicode_in_markdown() -> None:
    assert escape_cell(chr(0x2028), "markdown") == "\\u2028"


def test_escape_non_ascii_only_in_ascii() -> None:
    assert escape_cell("caf\xe9 ☃ \U0001f600", "ascii") == "caf\\xe9 \\u2603 \\U0001f600"
    assert escape_cell("caf\xe9", "markdown") == "caf\xe9"


def test_ascii_output_is_pure_ascii_and_single_line_cells() -> None:
    table = render_ascii([{"t": "line1\nline2 \xfc"}], [Column("t")])
    assert table.isascii()
    assert len(table.splitlines()) == 5


def test_markdown_escapes_pipes_in_cells_and_headers() -> None:
    table = render_markdown([{"k": "x|y"}], [Column("k", "a|b")])
    assert table == "| a\\|b |\n| :--- |\n| x\\|y |\n"


def test_truncation_at_boundaries() -> None:
    assert escape_cell("abcd", "ascii", 4) == "abcd"
    assert escape_cell("abcde", "ascii", 4) == "a" + ELLIPSIS
    assert escape_cell("abcdefghij", "ascii", 8) == "abcde" + ELLIPSIS


def test_truncation_never_splits_an_escape() -> None:
    assert escape_cell("a\nbcdefg", "ascii", 5) == "a" + ELLIPSIS
    assert escape_cell("ab|cdefg", "markdown", 6) == "ab" + ELLIPSIS


def test_column_max_width_truncates_cells_and_header() -> None:
    columns = [Column("d", "Description", max_width=6)]
    assert render_ascii([{"d": "a very long text"}, {"d": "short"}], columns) == (
        "+--------+\n"
        "| Des... |\n"
        "+--------+\n"
        "| a v... |\n"
        "| short  |\n"
        "+--------+\n"
    )


def test_sort_by_is_stable_and_orders_mixed_types() -> None:
    records = [
        {"k": "b", "n": 1},
        {"k": 2, "n": 2},
        {"k": None, "n": 3},
        {"k": True, "n": 4},
        {"k": 1.5, "n": 5},
        {"k": "b", "n": 6},
        {"k": "a", "n": 7},
    ]
    columns = [Column("k"), Column("n")]
    table = render_markdown(records, columns, sort_by=["k"])
    order = [line.split("|")[2].strip() for line in table.splitlines()[2:]]
    assert order == ["3", "4", "5", "2", "7", "1", "6"]


def test_sort_by_multiple_keys() -> None:
    records = [{"a": 1, "b": "y"}, {"a": 0, "b": "z"}, {"a": 1, "b": "x"}]
    table = render_ascii(records, [Column("a"), Column("b")], sort_by=("a", "b"))
    assert [line[-3] for line in table.splitlines()[3:-1]] == ["z", "x", "y"]


def test_input_order_is_kept_and_input_not_mutated() -> None:
    records = [{"n": 2}, {"n": 1}]
    table = render_ascii(records, [Column("n")], sort_by=["n"])
    assert records == [{"n": 2}, {"n": 1}]
    assert "| 1 |\n| 2 |" in table
    assert "| 2 |\n| 1 |" in render_ascii(records, [Column("n")])


def test_output_is_deterministic() -> None:
    assert render_ascii(RECORDS, COLUMNS) == render_ascii(list(RECORDS), list(COLUMNS))
    reordered = [{"qty": 3, "name": "apple"}, {"qty": 12, "name": "kiwi"}]
    assert render_markdown(reordered, COLUMNS) == render_markdown(RECORDS, COLUMNS)


@pytest.mark.parametrize(
    ("kwargs", "error"),
    [
        ({"key": ""}, ValueError),
        ({"key": 1}, TypeError),
        ({"key": "k", "header": ""}, ValueError),
        ({"key": "k", "header": 3}, TypeError),
        ({"key": "k", "align": "middle"}, ValueError),
        ({"key": "k", "align": "LEFT"}, ValueError),
        ({"key": "k", "align": None}, ValueError),
        ({"key": "k", "max_width": MIN_MAX_WIDTH - 1}, ValueError),
        ({"key": "k", "max_width": 0}, ValueError),
        ({"key": "k", "max_width": -5}, ValueError),
        ({"key": "k", "max_width": True}, TypeError),
        ({"key": "k", "max_width": 5.0}, TypeError),
        ({"key": "k", "max_width": "5"}, TypeError),
    ],
)
def test_column_validation(kwargs: dict, error: type[Exception]) -> None:
    with pytest.raises(error):
        Column(**kwargs)


def test_column_accepts_minimum_max_width() -> None:
    assert Column("k", max_width=MIN_MAX_WIDTH).max_width == MIN_MAX_WIDTH


@pytest.mark.parametrize(
    ("columns", "error"),
    [
        ([], ValueError),
        ("name", TypeError),
        (None, TypeError),
        ({Column("a")}, TypeError),
        (["a"], TypeError),
        ([Column("a"), Column("a", "Other")], ValueError),
    ],
)
def test_columns_validation(columns: object, error: type[Exception]) -> None:
    with pytest.raises(error):
        render_ascii([], columns)  # type: ignore[arg-type]


@pytest.mark.parametrize(
    ("records", "error"),
    [
        (None, TypeError),
        ("abc", TypeError),
        ({"a": 1}, TypeError),
        (iter([{"a": 1}]), TypeError),
        ([["a", 1]], TypeError),
        ([None], TypeError),
        ([{"a": 1, 2: 3}], TypeError),
        ([{"a": 1, "b": 2}], ValueError),
        ([{}], ValueError),
        ([{"a": 1}, {"b": 1}], ValueError),
        ([{"a": object()}], TypeError),
        ([{"a": [1, 2]}], TypeError),
        ([{"a": float("nan")}], ValueError),
    ],
)
def test_records_validation(records: object, error: type[Exception]) -> None:
    with pytest.raises(error):
        render_ascii(records, [Column("a")])  # type: ignore[arg-type]
    with pytest.raises(error):
        render_markdown(records, [Column("a")])  # type: ignore[arg-type]


@pytest.mark.parametrize(
    ("sort_by", "error"),
    [
        ("a", TypeError),
        (None, TypeError),
        ([1], TypeError),
        (["missing"], ValueError),
        (["a", "a"], ValueError),
        ([""], ValueError),
    ],
)
def test_sort_by_validation(sort_by: object, error: type[Exception]) -> None:
    with pytest.raises(error):
        render_ascii([{"a": 1}], [Column("a")], sort_by=sort_by)  # type: ignore[arg-type]


@pytest.mark.parametrize(
    ("args", "error"),
    [
        ((1, "ascii"), TypeError),
        (("x", "html"), ValueError),
        (("x", "ASCII"), ValueError),
        (("x", "ascii", MIN_MAX_WIDTH - 1), ValueError),
        (("x", "ascii", True), TypeError),
        (("x", "ascii", 4.0), TypeError),
    ],
)
def test_escape_cell_validation(args: tuple, error: type[Exception]) -> None:
    with pytest.raises(error):
        escape_cell(*args)
