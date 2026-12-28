from __future__ import annotations

import pytest

from repo_ready.d28f_table_align_145 import (
    ELLIPSIS,
    Column,
    escape_cell,
    format_value,
    render_table,
    truncate_cell,
)

RECORDS = [
    {"name": "alpha", "count": 3, "ok": True},
    {"name": "beta", "count": 12, "ok": False},
]


def test_ascii_table_with_explicit_columns() -> None:
    columns = [Column("name", "Name"), Column("count", "Count", align="right")]
    assert render_table(RECORDS, columns) == "\n".join(
        [
            "+-------+-------+",
            "| Name  | Count |",
            "+-------+-------+",
            "| alpha |     3 |",
            "| beta  |    12 |",
            "+-------+-------+",
        ]
    )


def test_markdown_table_alignment_rules() -> None:
    columns = [
        Column("name"),
        Column("count", align="right"),
        Column("ok", align="center"),
    ]
    assert render_table(RECORDS, columns, style="markdown") == "\n".join(
        [
            "| name  | count |  ok   |",
            "| :---- | ----: | :---: |",
            "| alpha |     3 | true  |",
            "| beta  |    12 | false |",
        ]
    )


def test_inferred_columns_are_sorted_by_key() -> None:
    table = render_table([{"b": 1, "a": 2}, {"a": 3, "b": 4}])
    assert table.splitlines()[1] == "| a | b |"
    assert table.splitlines()[3] == "| 2 | 1 |"


def test_rows_keep_input_order_and_output_is_deterministic() -> None:
    records = [{"k": "z"}, {"k": "a"}, {"k": "m"}]
    first = render_table(records, ["k"])
    assert first == render_table(records, ["k"])
    assert [line[2] for line in first.splitlines()[3:6]] == ["z", "a", "m"]


def test_string_columns_and_extra_keys_are_ignored() -> None:
    assert render_table([{"a": 1, "extra": 2}], ["a"]) == "+---+\n| a |\n+---+\n| 1 |\n+---+"


def test_empty_records_render_header_only() -> None:
    assert render_table([], [Column("id")]) == "+----+\n| id |\n+----+"
    assert render_table([], ["x"], style="markdown") == "| x   |\n| :-- |"


def test_center_padding_puts_extra_space_on_the_right() -> None:
    table = render_table([{"c": "ab"}], [Column("c", "wide", align="center")])
    assert table.splitlines()[3] == "|  ab  |"
    table = render_table([{"c": "a"}], [Column("c", "wide", align="center")])
    assert table.splitlines()[3] == "|  a   |"


def test_truncation_applies_to_header_and_cells() -> None:
    columns = [Column("text", "Description", max_width=6)]
    table = render_table([{"text": "abcdefghij"}, {"text": "short"}], columns)
    assert table.splitlines()[1:5] == [
        "| Des... |",
        "+--------+",
        "| abc... |",
        "| short  |",
    ]


def test_truncate_boundaries() -> None:
    assert truncate_cell("abcd", 4) == "abcd"
    assert truncate_cell("abcde", 4) == "a..."
    assert truncate_cell("abcde", 3) == "abc"
    assert truncate_cell("abcde", 1) == "a"
    assert truncate_cell("abc", None) == "abc"
    assert truncate_cell("", 1) == ""


@pytest.mark.parametrize("max_width", [0, -1])
def test_truncate_rejects_non_positive_width(max_width: int) -> None:
    with pytest.raises(ValueError, match="at least 1"):
        truncate_cell("abc", max_width)


def test_truncation_never_splits_escape_sequences() -> None:
    assert truncate_cell("a|bcdef", 5, "markdown") == "a" + ELLIPSIS
    assert truncate_cell("a|bcdef", 6, "markdown") == "a\\|" + ELLIPSIS
    assert truncate_cell("a\nb", 2) == "a"


def test_escaping_control_characters_and_pipes() -> None:
    assert escape_cell("a\nb\tc\rd\x00e\x7f") == "a\\nb\\tc\\rd\\x00e\\x7f"
    assert escape_cell("a|b") == "a|b"
    assert escape_cell("a|b", "markdown") == "a\\|b"
    table = render_table([{"v": "x|y\nz"}], ["v"], style="markdown")
    assert table.splitlines()[2] == "| x\\|y\\nz |"


@pytest.mark.parametrize(
    ("value", "expected"),
    [
        (None, ""),
        (True, "true"),
        (False, "false"),
        (0, "0"),
        (-7, "-7"),
        (1.5, "1.5"),
        (0.1, "0.1"),
        ("text", "text"),
    ],
)
def test_format_value(value: object, expected: str) -> None:
    assert format_value(value) == expected


@pytest.mark.parametrize("value", [float("nan"), float("inf"), float("-inf")])
def test_format_value_rejects_non_finite_floats(value: float) -> None:
    with pytest.raises(ValueError, match="finite"):
        format_value(value)


@pytest.mark.parametrize("value", [b"bytes", [1], {"a": 1}, object()])
def test_format_value_rejects_unsupported_types(value: object) -> None:
    with pytest.raises(TypeError, match="unsupported"):
        format_value(value)


@pytest.mark.parametrize(
    ("kwargs", "error"),
    [
        ({"key": ""}, ValueError),
        ({"key": 5}, ValueError),
        ({"key": "a", "header": 3}, TypeError),
        ({"key": "a", "align": "justify"}, ValueError),
        ({"key": "a", "max_width": 0}, ValueError),
        ({"key": "a", "max_width": True}, TypeError),
        ({"key": "a", "max_width": 2.5}, TypeError),
    ],
)
def test_column_validation(kwargs: dict[str, object], error: type[Exception]) -> None:
    with pytest.raises(error):
        Column(**kwargs)  # type: ignore[arg-type]


def test_column_title_defaults_to_key() -> None:
    assert Column("id").title == "id"
    assert Column("id", "ID").title == "ID"


def test_invalid_style_is_rejected() -> None:
    with pytest.raises(ValueError, match="unknown style"):
        render_table(RECORDS, style="html")  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="unknown style"):
        escape_cell("x", "rst")  # type: ignore[arg-type]


@pytest.mark.parametrize("records", ["abc", b"abc", None, 42, {"a": 1}])
def test_records_must_be_a_sequence(records: object) -> None:
    with pytest.raises(TypeError, match="records must be"):
        render_table(records, ["a"])  # type: ignore[arg-type]


def test_malformed_records_are_rejected() -> None:
    with pytest.raises(TypeError, match="record 1 is not a mapping"):
        render_table([{"a": 1}, ["a", 1]], ["a"])  # type: ignore[list-item]
    with pytest.raises(TypeError, match="non-string key"):
        render_table([{1: "x"}], ["a"])  # type: ignore[dict-item]
    with pytest.raises(ValueError, match="record 1 is missing key 'b'"):
        render_table([{"a": 1, "b": 2}, {"a": 3}], ["a", "b"])
    with pytest.raises(TypeError, match="record 0, column 'a': unsupported"):
        render_table([{"a": [1]}], ["a"])
    with pytest.raises(ValueError, match="record 0, column 'a':.*finite"):
        render_table([{"a": float("nan")}], ["a"])


def test_inferred_columns_require_matching_keys() -> None:
    with pytest.raises(ValueError, match="record 1 has different keys"):
        render_table([{"a": 1}, {"a": 2, "b": 3}])


def test_column_errors() -> None:
    with pytest.raises(ValueError, match="columns are required"):
        render_table([])
    with pytest.raises(ValueError, match="at least one column"):
        render_table([{"a": 1}], [])
    with pytest.raises(ValueError, match="at least one column"):
        render_table([{}])
    with pytest.raises(ValueError, match="duplicate column key 'a'"):
        render_table([{"a": 1}], ["a", Column("a", "again")])
    with pytest.raises(TypeError, match="columns must be"):
        render_table([{"a": 1}], "a")
    with pytest.raises(TypeError, match="columns must be"):
        render_table([{"a": 1}], [3])  # type: ignore[list-item]
