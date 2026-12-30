"""Tests for the d30b-085 table_align utility."""

from __future__ import annotations

from collections import OrderedDict

import pytest

from repo_ready.d30b_table_align_085 import TRUNCATION_MARKER, Column, format_table

RECORDS = [
    {"name": "alpha", "count": 3, "ok": True},
    {"name": "be", "count": 1200, "ok": False},
]


def test_ascii_table_with_alignment() -> None:
    columns = [Column("name"), Column("count", header="Count", align="right"), Column("ok", align="center")]
    assert format_table(RECORDS, columns) == "\n".join(
        [
            "+-------+-------+-------+",
            "| name  | Count |  ok   |",
            "+-------+-------+-------+",
            "| alpha |     3 | true  |",
            "| be    |  1200 | false |",
            "+-------+-------+-------+",
        ]
    )


def test_markdown_table_with_alignment_rules() -> None:
    columns = [Column("name"), Column("count", align="right"), Column("ok", align="center")]
    assert format_table(RECORDS, columns, style="markdown") == "\n".join(
        [
            "| name  | count |  ok   |",
            "| :---- | ----: | :---: |",
            "| alpha |     3 | true  |",
            "| be    |  1200 | false |",
        ]
    )


def test_markdown_minimum_width_is_three() -> None:
    assert format_table([{"a": "x"}], style="markdown") == "| a   |\n| :-- |\n| x   |"


def test_columns_default_to_sorted_union_of_keys() -> None:
    records = [OrderedDict([("b", 1), ("a", 2)]), {"a": 3, "b": 4}]
    assert format_table(records) == "\n".join(
        ["+---+---+", "| a | b |", "+---+---+", "| 2 | 1 |", "| 3 | 4 |", "+---+---+"]
    )


def test_string_columns_are_shorthand_and_select_subset() -> None:
    assert format_table(RECORDS, ["count"]) == format_table(RECORDS, [Column("count")])
    assert "alpha" not in format_table(RECORDS, ["count"])


def test_row_order_is_preserved() -> None:
    reversed_output = format_table(list(reversed(RECORDS)), ["name"])
    assert reversed_output.splitlines()[3:5] == ["| be    |", "| alpha |"]


def test_output_is_deterministic() -> None:
    assert format_table(RECORDS) == format_table([dict(r) for r in RECORDS])


def test_value_rendering() -> None:
    record = {"n": None, "f": 1.5, "neg": -0.0, "i": -7, "b": False}
    output = format_table([record], ["n", "f", "neg", "i", "b"])
    assert output.splitlines()[3] == "|   | 1.5 | -0.0 | -7 | false |"


def test_empty_records_and_no_columns_gives_empty_string() -> None:
    assert format_table([]) == ""
    assert format_table((), style="markdown") == ""


def test_empty_records_with_columns_renders_header_only() -> None:
    assert format_table([], ["id"]) == "+----+\n| id |\n+----+"
    assert format_table([], ["id"], style="markdown") == "| id  |\n| :-- |"


def test_empty_string_cells_and_header() -> None:
    assert format_table([{"k": ""}], [Column("k", header="")]) == "+---+\n|   |\n+---+\n|   |\n+---+"


def test_center_puts_extra_space_on_the_right() -> None:
    output = format_table([{"k": "ab"}, {"k": "abcde"}], [Column("k", align="center")])
    assert output.splitlines()[3] == "|  ab   |"


def test_truncation_with_marker() -> None:
    output = format_table([{"k": "abcdefgh"}], [Column("k", max_width=4)])
    assert output.splitlines()[3] == f"| abc{TRUNCATION_MARKER} |"


def test_truncation_boundaries() -> None:
    exact = format_table([{"k": "abcd"}], [Column("k", max_width=4)])
    assert exact.splitlines()[3] == "| abcd |"
    one = format_table([{"k": "abcd"}], [Column("k", max_width=1)])
    assert one.splitlines()[1:4] == ["| k |", "+---+", f"| {TRUNCATION_MARKER} |"]


def test_truncation_applies_to_header() -> None:
    output = format_table([{"k": "x"}], [Column("k", header="Header", max_width=3)])
    assert output.splitlines()[1] == f"| He{TRUNCATION_MARKER} |"


def test_ascii_escaping() -> None:
    output = format_table([{"k": "a|b\\c\nd\te\rf"}], ["k"])
    assert output.splitlines()[3] == "| a|b\\\\c\\nd\\te\\rf |"


def test_markdown_escapes_pipe() -> None:
    output = format_table([{"k": "a|b"}], ["k"], style="markdown")
    assert output.splitlines()[2] == "| a\\|b |"


def test_truncation_never_splits_escape_sequence() -> None:
    output = format_table([{"k": "a|bcdef"}], [Column("k", max_width=3)], style="markdown")
    assert output.splitlines()[2] == f"| a{TRUNCATION_MARKER}  |"


def test_unicode_widths_count_code_points() -> None:
    output = format_table([{"k": "café"}], ["k"])
    assert output.splitlines()[3] == "| café |"


@pytest.mark.parametrize("value", [float("nan"), float("inf"), float("-inf")])
def test_non_finite_floats_rejected(value: float) -> None:
    with pytest.raises(ValueError, match="non-finite"):
        format_table([{"k": value}])


@pytest.mark.parametrize("value", [b"x", [1], {"a": 1}, object(), 1j])
def test_unsupported_value_types_rejected(value: object) -> None:
    with pytest.raises(TypeError, match="unsupported value type"):
        format_table([{"k": value}])


@pytest.mark.parametrize(
    "text", ["\x00", "a\x1bb", "\x7f", "\x85", "a\N{LINE SEPARATOR}b", "\N{PARAGRAPH SEPARATOR}"]
)
def test_control_characters_rejected(text: str) -> None:
    with pytest.raises(ValueError, match="control character"):
        format_table([{"k": text}])


def test_control_characters_in_header_rejected() -> None:
    with pytest.raises(ValueError, match="control character"):
        format_table([], [Column("k", header="a\x00")])


def test_missing_key_rejected() -> None:
    with pytest.raises(ValueError, match="record 1 is missing key 'b'"):
        format_table([{"a": 1, "b": 2}, {"a": 3}])


@pytest.mark.parametrize("records", ["abc", b"abc", None, 5, {"a": 1}])
def test_records_must_be_sequence(records: object) -> None:
    with pytest.raises(TypeError, match="records must be a sequence"):
        format_table(records)  # type: ignore[arg-type]


def test_record_must_be_mapping() -> None:
    with pytest.raises(TypeError, match="record 1 must be a mapping"):
        format_table([{"a": 1}, [("a", 1)]])  # type: ignore[list-item]


def test_record_keys_must_be_str() -> None:
    with pytest.raises(TypeError, match="non-str key"):
        format_table([{1: "x"}])  # type: ignore[dict-item]


@pytest.mark.parametrize("style", ["html", "", "ASCII", "markdown\n"])
def test_unknown_style_rejected(style: str) -> None:
    with pytest.raises(ValueError, match="style must be one of"):
        format_table(RECORDS, style=style)


def test_style_must_be_str() -> None:
    with pytest.raises(TypeError):
        format_table(RECORDS, style=1)  # type: ignore[arg-type]


def test_empty_columns_rejected() -> None:
    with pytest.raises(ValueError, match="columns must not be empty"):
        format_table(RECORDS, [])


@pytest.mark.parametrize("columns", ["name", 3])
def test_columns_must_be_sequence(columns: object) -> None:
    with pytest.raises(TypeError, match="columns must be a sequence"):
        format_table(RECORDS, columns)  # type: ignore[arg-type]


def test_column_entry_type_rejected() -> None:
    with pytest.raises(TypeError, match="column must be a Column or str"):
        format_table(RECORDS, [1])  # type: ignore[list-item]


def test_duplicate_columns_rejected() -> None:
    with pytest.raises(ValueError, match="duplicate column key 'name'"):
        format_table(RECORDS, ["name", Column("name", header="N")])


@pytest.mark.parametrize(
    ("kwargs", "error"),
    [
        ({"key": ""}, ValueError),
        ({"key": 1}, TypeError),
        ({"key": "k", "header": 1}, TypeError),
        ({"key": "k", "align": "middle"}, ValueError),
        ({"key": "k", "align": "Left"}, ValueError),
        ({"key": "k", "align": None}, TypeError),
        ({"key": "k", "max_width": 0}, ValueError),
        ({"key": "k", "max_width": -1}, ValueError),
        ({"key": "k", "max_width": True}, TypeError),
        ({"key": "k", "max_width": 2.0}, TypeError),
        ({"key": "k", "max_width": "3"}, TypeError),
    ],
)
def test_invalid_column_rejected(kwargs: dict[str, object], error: type[Exception]) -> None:
    with pytest.raises(error):
        Column(**kwargs)  # type: ignore[arg-type]


def test_column_title_defaults_to_key() -> None:
    assert Column("k").title == "k"
    assert Column("k", header="Key").title == "Key"
