from __future__ import annotations

import pytest

from repo_ready.markdown_table_parser_c23p1 import (
    ALIGN_CENTER,
    ALIGN_LEFT,
    ALIGN_RIGHT,
    MarkdownTable,
    MarkdownTableError,
    parse_markdown_table,
)


def test_basic_table_with_all_alignments() -> None:
    text = "| a | b | c | d |\n| :-- | :-: | --: | --- |\n| 1 | 2 | 3 | 4 |"
    table = parse_markdown_table(text)
    assert isinstance(table, MarkdownTable)
    assert table.headers == ("a", "b", "c", "d")
    assert table.alignments == (ALIGN_LEFT, ALIGN_CENTER, ALIGN_RIGHT, None)
    assert table.rows == ({"a": "1", "b": "2", "c": "3", "d": "4"},)


def test_outer_pipes_are_optional() -> None:
    table = parse_markdown_table("name | value\n--- | ---:\nx | 1\ny | 2")
    assert table.headers == ("name", "value")
    assert table.alignments == (None, ALIGN_RIGHT)
    assert table.rows == (
        {"name": "x", "value": "1"},
        {"name": "y", "value": "2"},
    )


def test_cells_are_stripped() -> None:
    table = parse_markdown_table("|  a  |  b |\n|:-|-:|\n|   x   |  y  |")
    assert table.headers == ("a", "b")
    assert table.rows == ({"a": "x", "b": "y"},)


def test_header_only_table_has_no_rows() -> None:
    table = parse_markdown_table("| a | b |\n| - | - |")
    assert table.headers == ("a", "b")
    assert table.rows == ()


def test_leading_blank_lines_are_ignored() -> None:
    table = parse_markdown_table("\n\n| a |\n| - |\n| 1 |\n")
    assert table.headers == ("a",)
    assert table.rows == ({"a": "1"},)


def test_body_ends_at_blank_line() -> None:
    table = parse_markdown_table("| a |\n|---|\n| 1 |\n\n")
    assert table.rows == ({"a": "1"},)


def test_escaped_pipe_is_literal_in_cell() -> None:
    table = parse_markdown_table("| expr | out |\n| --- | --- |\n| a \\| b | 1 |")
    assert table.rows == ({"expr": "a | b", "out": "1"},)


def test_escaped_pipe_at_end_is_not_outer_pipe() -> None:
    table = parse_markdown_table("| a | b |\n| --- | --- |\n| x | y \\|")
    assert table.rows == ({"a": "x", "b": "y |"},)


def test_short_row_is_padded_with_empty_strings() -> None:
    table = parse_markdown_table("| a | b | c |\n| - | - | - |\n| 1 |")
    assert table.rows == ({"a": "1", "b": "", "c": ""},)


def test_long_row_extra_cells_are_dropped() -> None:
    table = parse_markdown_table("| a | b |\n| - | - |\n| 1 | 2 | 3 | 4 |")
    assert table.rows == ({"a": "1", "b": "2"},)


def test_empty_cells_are_kept() -> None:
    table = parse_markdown_table("| a | b |\n| - | - |\n|  | 2 |")
    assert table.rows == ({"a": "", "b": "2"},)


def test_empty_header_cell_is_allowed_once() -> None:
    table = parse_markdown_table("| | b |\n| - | - |\n| 1 | 2 |")
    assert table.headers == ("", "b")
    assert table.rows == ({"": "1", "b": "2"},)


def test_single_column_requires_pipe_in_delimiter() -> None:
    table = parse_markdown_table("| a |\n|---|\n| 1 |")
    assert table.headers == ("a",)
    with pytest.raises(MarkdownTableError, match="pipe"):
        parse_markdown_table("a\n---")


def test_crlf_line_endings_are_accepted() -> None:
    table = parse_markdown_table("| a | b |\r\n| :- | -: |\r\n| 1 | 2 |\r\n")
    assert table.alignments == (ALIGN_LEFT, ALIGN_RIGHT)
    assert table.rows == ({"a": "1", "b": "2"},)


def test_result_is_deterministic_and_frozen() -> None:
    text = "| a |\n| - |\n| 1 |"
    first = parse_markdown_table(text)
    second = parse_markdown_table(text)
    assert first == second
    with pytest.raises(AttributeError):
        first.headers = ("z",)  # type: ignore[misc]


def test_rows_are_independent_dicts() -> None:
    table = parse_markdown_table("| a |\n| - |\n| 1 |\n| 2 |")
    assert table.rows[0] is not table.rows[1]
    assert [row["a"] for row in table.rows] == ["1", "2"]


@pytest.mark.parametrize("value", [None, b"| a |\n| - |", 3, ["| a |"]])
def test_non_string_input_raises_type_error(value: object) -> None:
    with pytest.raises(TypeError):
        parse_markdown_table(value)  # type: ignore[arg-type]


@pytest.mark.parametrize("text", ["", "   ", "\n\n\t\n"])
def test_empty_input_raises(text: str) -> None:
    with pytest.raises(MarkdownTableError, match="empty"):
        parse_markdown_table(text)


def test_header_without_delimiter_raises() -> None:
    with pytest.raises(MarkdownTableError, match="header row and a delimiter"):
        parse_markdown_table("| a | b |")


def test_delimiter_cell_count_mismatch_raises() -> None:
    with pytest.raises(MarkdownTableError, match="delimiter row has 3 cells"):
        parse_markdown_table("| a | b |\n| - | - | - |")


@pytest.mark.parametrize("bad", ["x", "--x", "::", ":-x", "- -"])
def test_invalid_delimiter_cell_raises(bad: str) -> None:
    with pytest.raises(MarkdownTableError, match="invalid delimiter cell"):
        parse_markdown_table(f"| a |\n| {bad} |")


def test_duplicate_headers_raise() -> None:
    with pytest.raises(MarkdownTableError, match="duplicate header"):
        parse_markdown_table("| a | a |\n| - | - |")


def test_duplicate_empty_headers_raise() -> None:
    with pytest.raises(MarkdownTableError, match="duplicate header"):
        parse_markdown_table("| | |\n| - | - |")


def test_content_after_blank_line_raises() -> None:
    with pytest.raises(MarkdownTableError, match="unexpected content"):
        parse_markdown_table("| a |\n| - |\n| 1 |\n\nstray text")


def test_whitespace_only_row_after_blank_is_fine() -> None:
    table = parse_markdown_table("| a |\n| - |\n| 1 |\n\n   \n")
    assert table.rows == ({"a": "1"},)


def test_error_is_value_error_subclass() -> None:
    assert issubclass(MarkdownTableError, ValueError)
