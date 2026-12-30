from __future__ import annotations

import pytest

from repo_ready.d30a_table_align_105 import (
    ELLIPSIS,
    MIN_MAX_WIDTH,
    Align,
    Column,
    TableStyle,
    format_cell,
    render_table,
)

RECORDS = [
    {"name": "alpha", "qty": 3, "ok": True},
    {"name": "be", "qty": 120, "ok": False},
]
LINE_SEPARATOR = chr(0x2028)
PARAGRAPH_SEPARATOR = chr(0x2029)


def test_ascii_table_with_alignment() -> None:
    columns = [Column("name"), Column("qty", align=Align.RIGHT), Column("ok", align=Align.CENTER)]
    assert render_table(RECORDS, columns) == "\n".join(
        [
            "+-------+-----+-------+",
            "| name  | qty |  ok   |",
            "+-------+-----+-------+",
            "| alpha |   3 | true  |",
            "| be    | 120 | false |",
            "+-------+-----+-------+",
        ]
    )


def test_markdown_table_with_alignment_rule() -> None:
    columns = [
        Column("name", header="Name"),
        Column("qty", align=Align.RIGHT),
        Column("ok", align=Align.CENTER),
    ]
    assert render_table(RECORDS, columns, style=TableStyle.MARKDOWN) == "\n".join(
        [
            "| Name  | qty |  ok   |",
            "| :---- | --: | :---: |",
            "| alpha |   3 | true  |",
            "| be    | 120 | false |",
        ]
    )


def test_markdown_minimum_width_is_three() -> None:
    table = render_table([{"a": 1}], [Column("a", align=Align.CENTER)], style=TableStyle.MARKDOWN)
    assert table == "|  a  |\n| :-: |\n|  1  |"


def test_inferred_columns_are_sorted() -> None:
    records = [{"b": 1, "a": 2}, {"a": 3, "b": 4}]
    assert render_table(records).splitlines()[1] == "| a | b |"


def test_string_column_shorthand() -> None:
    assert render_table(RECORDS, ["qty"]) == render_table(RECORDS, [Column("qty")])


def test_extra_keys_are_ignored() -> None:
    assert "alpha" not in render_table(RECORDS, ["qty"])


def test_empty_records_render_header_only() -> None:
    assert render_table([], ["name"]) == "+------+\n| name |\n+------+\n+------+"
    assert render_table((), ["x"], style=TableStyle.MARKDOWN) == "| x   |\n| :-- |"


def test_output_is_deterministic() -> None:
    columns = [Column("qty", align=Align.RIGHT), "name"]
    assert render_table(RECORDS, columns) == render_table(list(RECORDS), columns)
    assert not render_table(RECORDS, columns).endswith("\n")


def test_sort_by_is_stable_and_typed() -> None:
    records = [
        {"k": "b", "v": 10},
        {"k": "a", "v": 9},
        {"k": "c", "v": None},
        {"k": "d", "v": 9},
        {"k": "e", "v": "x"},
    ]
    body = render_table(records, ["k", "v"], sort_by="v").splitlines()[3:-1]
    assert [row.split("|")[1].strip() for row in body] == ["c", "a", "d", "b", "e"]
    body = render_table(records, ["k", "v"], sort_by="v", descending=True).splitlines()[3:-1]
    assert [row.split("|")[1].strip() for row in body] == ["e", "b", "a", "d", "c"]


def test_truncation_at_boundary() -> None:
    column = Column("t", max_width=MIN_MAX_WIDTH)
    assert render_table([{"t": "abcd"}], [column]).splitlines()[3] == "| abcd |"
    assert render_table([{"t": "abcde"}], [column]).splitlines()[3] == "| a" + ELLIPSIS + " |"


def test_truncation_applies_to_header() -> None:
    table = render_table([{"k": 1}], [Column("k", header="long header", max_width=6)])
    assert table.splitlines()[1] == "| lon... |"


def test_truncation_never_splits_escape_sequence() -> None:
    column = Column("t", max_width=5)
    table = render_table([{"t": "a|bcdef"}], [column], style=TableStyle.MARKDOWN)
    # Keeping "a\|" would need six characters, so the escaped pipe is dropped whole.
    assert table.splitlines()[2] == "| a... |"


def test_markdown_escapes_pipes_and_backslashes() -> None:
    table = render_table([{"t": "a|b\\c"}], ["t"], style=TableStyle.MARKDOWN)
    assert table.splitlines()[2] == "| a\\|b\\\\c |"


def test_ascii_keeps_pipes_and_backslashes() -> None:
    assert render_table([{"t": "a|b\\c"}], ["t"]).splitlines()[3] == "| a|b\\c |"


def test_whitespace_controls_are_escaped() -> None:
    table = render_table([{"t": "a\nb\tc\rd"}], ["t"])
    assert table.splitlines()[3] == "| a\\nb\\tc\\rd |"


@pytest.mark.parametrize(
    "text", ["a\x00b", "\x1b[0m", "x\x7f", "\x85", "x" + LINE_SEPARATOR + "y", PARAGRAPH_SEPARATOR]
)
def test_other_control_and_separator_characters_are_rejected(text: str) -> None:
    with pytest.raises(ValueError, match="disallowed character"):
        render_table([{"t": text}], ["t"])
    with pytest.raises(ValueError, match="disallowed character"):
        render_table([{"t": 1}], [Column("t", header=text)])


@pytest.mark.parametrize(
    ("value", "expected"),
    [(None, ""), (True, "true"), (False, "false"), (0, "0"), (-7, "-7"), (1.5, "1.5"), ("s", "s")],
)
def test_format_cell(value: object, expected: str) -> None:
    assert format_cell(value) == expected  # type: ignore[arg-type]


@pytest.mark.parametrize("value", [float("nan"), float("inf"), float("-inf")])
def test_format_cell_rejects_non_finite(value: float) -> None:
    with pytest.raises(ValueError):
        format_cell(value)


@pytest.mark.parametrize("value", [b"x", [1], {"a": 1}, object()])
def test_format_cell_rejects_unsupported_types(value: object) -> None:
    with pytest.raises(TypeError):
        format_cell(value)  # type: ignore[arg-type]


@pytest.mark.parametrize(
    ("kwargs", "error"),
    [
        ({"key": ""}, ValueError),
        ({"key": 1}, TypeError),
        ({"key": "k", "header": 2}, TypeError),
        ({"key": "k", "align": "left"}, TypeError),
        ({"key": "k", "max_width": MIN_MAX_WIDTH - 1}, ValueError),
        ({"key": "k", "max_width": 0}, ValueError),
        ({"key": "k", "max_width": -5}, ValueError),
        ({"key": "k", "max_width": True}, TypeError),
        ({"key": "k", "max_width": 5.0}, TypeError),
    ],
)
def test_column_validation(kwargs: dict[str, object], error: type[Exception]) -> None:
    with pytest.raises(error):
        Column(**kwargs)  # type: ignore[arg-type]


def test_column_title_defaults_to_key() -> None:
    assert Column("k").title == "k"
    assert Column("k", header="").title == ""


@pytest.mark.parametrize("records", ["abc", b"abc", {"a": 1}, None, 5])
def test_records_must_be_sequence(records: object) -> None:
    with pytest.raises(TypeError):
        render_table(records, ["a"])  # type: ignore[arg-type]


@pytest.mark.parametrize("record", [["a", 1], "a", None, 3])
def test_records_must_be_mappings(record: object) -> None:
    with pytest.raises(TypeError, match="record 1"):
        render_table([{"a": 1}, record], ["a"])  # type: ignore[list-item]


def test_record_keys_must_be_strings() -> None:
    with pytest.raises(TypeError, match="non-str key"):
        render_table([{1: "x"}], ["a"])  # type: ignore[dict-item]


def test_missing_key_is_rejected() -> None:
    with pytest.raises(ValueError, match="record 1 is missing keys: b"):
        render_table([{"a": 1, "b": 2}, {"a": 3}], ["a", "b"])
    with pytest.raises(ValueError, match="missing keys"):
        render_table([{"a": 1}, {"b": 2}])


def test_unsupported_cell_value_is_rejected() -> None:
    with pytest.raises(TypeError, match="unsupported"):
        render_table([{"a": [1]}], ["a"])  # type: ignore[dict-item]


@pytest.mark.parametrize(
    ("columns", "error"),
    [
        ([], ValueError),
        (["a", "a"], ValueError),
        ([Column("a"), "a"], ValueError),
        ("a", TypeError),
        ([1], TypeError),
        ({"a"}, TypeError),
    ],
)
def test_invalid_columns(columns: object, error: type[Exception]) -> None:
    with pytest.raises(error):
        render_table([{"a": 1}], columns)  # type: ignore[arg-type]


def test_columns_required_without_records() -> None:
    with pytest.raises(ValueError, match="columns are required"):
        render_table([])


def test_invalid_options() -> None:
    with pytest.raises(TypeError, match="style"):
        render_table(RECORDS, ["qty"], style="markdown")  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="sort_by"):
        render_table(RECORDS, ["qty"], sort_by="name")
    with pytest.raises(TypeError, match="descending"):
        render_table(RECORDS, ["qty"], descending=1)  # type: ignore[arg-type]
