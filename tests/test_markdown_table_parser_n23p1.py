"""Tests for the GFM pipe table parser."""

from __future__ import annotations

import dataclasses

import pytest

from repo_ready.markdown_table_parser_n23p1 import (
    MarkdownTable,
    MarkdownTableError,
    parse_markdown_table,
)


def test_basic_table_with_all_alignments() -> None:
    text = "| Name | Qty | Price | Note |\n| :--- | ---: | :---: | ---- |\n| apple | 3 | 1.5 | fresh |\n| pear | 10 | 2 | |"
    table = parse_markdown_table(text)
    assert isinstance(table, MarkdownTable)
    assert table.headers == ("Name", "Qty", "Price", "Note")
    assert table.alignments == ("left", "right", "center", None)
    assert table.rows == (
        {"Name": "apple", "Qty": "3", "Price": "1.5", "Note": "fresh"},
        {"Name": "pear", "Qty": "10", "Price": "2", "Note": ""},
    )


def test_optional_outer_pipes() -> None:
    table = parse_markdown_table("a | b\n--- | :---:\n1 | 2")
    assert table.headers == ("a", "b")
    assert table.alignments == (None, "center")
    assert table.rows == ({"a": "1", "b": "2"},)


def test_header_only_table_has_no_rows() -> None:
    table = parse_markdown_table("| a | b |\n|---|---|")
    assert table.headers == ("a", "b")
    assert table.rows == ()


def test_alignment_row_defaults_to_none() -> None:
    table = parse_markdown_table("| a |\n| - |\n| x |")
    assert table.alignments == (None,)


@pytest.mark.parametrize(
    "delimiter, expected",
    [
        ("---", None),
        (":--", "left"),
        ("--:", "right"),
        (":-:", "center"),
        (":-------------:", "center"),
        ("  :---  ", "left"),
    ],
)
def test_alignment_markers(delimiter: str, expected: str | None) -> None:
    table = parse_markdown_table(f"| h |\n|{delimiter}|")
    assert table.alignments == (expected,)


def test_body_row_with_missing_cells_is_padded() -> None:
    table = parse_markdown_table("| a | b | c |\n|---|---|---|\n| 1 |")
    assert table.rows == ({"a": "1", "b": "", "c": ""},)


def test_body_row_with_extra_cells_is_truncated() -> None:
    table = parse_markdown_table("| a | b |\n|---|---|\n| 1 | 2 | 3 | 4 |")
    assert table.rows == ({"a": "1", "b": "2"},)


def test_escaped_pipe_is_literal_content() -> None:
    table = parse_markdown_table("| expr | out |\n|---|---|\n| a \\| b | \\| |")
    assert table.rows == ({"expr": "a | b", "out": "|"},)


def test_escaped_pipe_at_end_of_row_is_not_a_delimiter() -> None:
    table = parse_markdown_table("| a | b |\n|---|---|\n| x | y \\|")
    assert table.rows == ({"a": "x", "b": "y |"},)


def test_cells_are_stripped_and_empty_cells_kept() -> None:
    table = parse_markdown_table("|  a  |   |\n|:-|-|\n|   x   |    |")
    assert table.headers == ("a", "")
    assert table.rows == ({"a": "x", "": ""},)


def test_crlf_and_surrounding_blank_lines_are_accepted() -> None:
    text = "\n\r\n| a | b |\r\n| --- | --- |\r\n| 1 | 2 |\r\n\r\n"
    table = parse_markdown_table(text)
    assert table.headers == ("a", "b")
    assert table.rows == ({"a": "1", "b": "2"},)


def test_blank_line_ends_table_and_trailing_content_is_rejected() -> None:
    with pytest.raises(MarkdownTableError, match="after the table ended"):
        parse_markdown_table("| a |\n|---|\n| 1 |\n\n| 2 |")


def test_blank_line_after_table_is_allowed() -> None:
    table = parse_markdown_table("| a |\n|---|\n| 1 |\n\n")
    assert table.rows == ({"a": "1"},)


def test_parsing_is_deterministic() -> None:
    text = "| a | b |\n|:-|-:|\n| 1 | 2 |"
    assert parse_markdown_table(text) == parse_markdown_table(text)


def test_result_is_frozen() -> None:
    table = parse_markdown_table("| a |\n|---|\n| 1 |")
    with pytest.raises(dataclasses.FrozenInstanceError):
        table.headers = ("b",)  # type: ignore[misc]


@pytest.mark.parametrize("bad", [None, 1, b"| a |\n|---|", ["| a |"]])
def test_non_string_input_raises_type_error(bad: object) -> None:
    with pytest.raises(TypeError, match="text must be str"):
        parse_markdown_table(bad)  # type: ignore[arg-type]


@pytest.mark.parametrize("text", ["", "   \n\n  ", "| a | b |", "a"])
def test_missing_header_or_alignment_row_is_rejected(text: str) -> None:
    with pytest.raises(MarkdownTableError, match="needs a header row"):
        parse_markdown_table(text)


def test_alignment_row_without_pipe_is_rejected() -> None:
    # Without a pipe this would be a setext heading, not a table.
    with pytest.raises(MarkdownTableError, match="must contain a pipe"):
        parse_markdown_table("a\n---")


def test_blank_line_between_header_and_alignment_is_rejected() -> None:
    with pytest.raises(MarkdownTableError, match="must contain a pipe"):
        parse_markdown_table("| a |\n\n|---|")


@pytest.mark.parametrize(
    "delimiter",
    ["| --- |", "| --- | --- | --- |", "| --- | --- | --- | --- |"],
)
def test_alignment_cell_count_mismatch_is_rejected(delimiter: str) -> None:
    with pytest.raises(MarkdownTableError, match="alignment row has"):
        parse_markdown_table(f"| a | b |\n{delimiter}")


@pytest.mark.parametrize("cell", ["x", "-:-", ":", "::", "--a", "=== ", ":-x"])
def test_invalid_alignment_cell_is_rejected(cell: str) -> None:
    with pytest.raises(MarkdownTableError, match="invalid alignment cell"):
        parse_markdown_table(f"| a |\n| {cell} |")


def test_duplicate_headers_are_rejected() -> None:
    with pytest.raises(MarkdownTableError, match="duplicate header names"):
        parse_markdown_table("| a | a |\n|---|---|\n| 1 | 2 |")


def test_duplicate_empty_headers_are_rejected() -> None:
    with pytest.raises(MarkdownTableError, match="duplicate header names"):
        parse_markdown_table("| | |\n|---|---|")


def test_error_is_a_value_error() -> None:
    assert issubclass(MarkdownTableError, ValueError)
