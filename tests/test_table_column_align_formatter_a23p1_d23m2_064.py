import pytest

from repo_ready.table_column_align_formatter_a23p1_d23m2_064 import format_table

ROWS = [["apple", 3], ["kiwi", 12]]


def test_ascii_basic_auto_alignment() -> None:
    expected = "\n".join(
        [
            "+-------+-----+",
            "| name  | qty |",
            "+-------+-----+",
            "| apple |   3 |",
            "| kiwi  |  12 |",
            "+-------+-----+",
        ]
    )
    assert format_table(["name", "qty"], ROWS) == expected


def test_markdown_basic_auto_alignment() -> None:
    expected = "\n".join(
        [
            "| name  | qty |",
            "| :---- | --: |",
            "| apple |   3 |",
            "| kiwi  |  12 |",
        ]
    )
    assert format_table(["name", "qty"], ROWS, output_format="markdown") == expected


def test_explicit_alignment_overrides_auto() -> None:
    expected = "\n".join(
        [
            "+-------+-----+",
            "|  name | qty |",
            "+-------+-----+",
            "| apple | 3   |",
            "|  kiwi | 12  |",
            "+-------+-----+",
        ]
    )
    result = format_table(["name", "qty"], ROWS, alignments=["right", "left"])
    assert result == expected


def test_explicit_left_on_numeric_column() -> None:
    result = format_table(["n"], [[1], [22]], alignments=["left"], output_format="markdown")
    assert result == "\n".join(["| n   |", "| :-- |", "| 1   |", "| 22  |"])


def test_markdown_minimum_width_three() -> None:
    result = format_table(["a"], [["x"]], output_format="markdown")
    assert result == "| a   |\n| :-- |\n| x   |"


def test_ascii_empty_rows_renders_header_only() -> None:
    result = format_table(["a"], [])
    assert result == "\n".join(["+-----+", "| a   |", "+-----+", "+-----+"])


def test_markdown_empty_rows() -> None:
    result = format_table(["ab", "c"], [], output_format="markdown")
    assert result == "\n".join(["| ab  | c   |", "| :-- | :-- |"])


def test_tuple_rows_and_float_cells() -> None:
    result = format_table(("v",), ((1.5,), (-2e3,)), output_format="markdown")
    assert result == "\n".join(
        ["|       v |", "| ------: |", "|     1.5 |", "| -2000.0 |"]
    )


def test_numeric_strings_are_right_aligned_and_blank_cells_ignored() -> None:
    result = format_table(["x"], [[" 4 "], [""], ["-1.25e2"]], output_format="markdown")
    assert result.splitlines()[1] == "| ------: |"


def test_column_with_only_blanks_is_left_aligned() -> None:
    result = format_table(["x"], [[""], [""]], output_format="markdown")
    assert result.splitlines()[1] == "| :-- |"


def test_text_mixed_with_numbers_is_left_aligned() -> None:
    result = format_table(["x"], [["12"], ["abc"]], output_format="markdown")
    assert result.splitlines()[1] == "| :-- |"


def test_non_numeric_text_like_nan_is_left_aligned() -> None:
    result = format_table(["x"], [["nan"]], output_format="markdown")
    assert result.splitlines()[1] == "| :-- |"


def test_markdown_escapes_pipe_characters() -> None:
    result = format_table(["a|b"], [["x|y"]], output_format="markdown")
    assert result == "| a\\|b |\n| :--- |\n| x\\|y |"


def test_ascii_does_not_escape_pipes() -> None:
    result = format_table(["h"], [["x|y"]])
    assert result.splitlines()[3] == "| x|y |"


def test_output_is_deterministic_and_has_no_trailing_newline() -> None:
    first = format_table(["name", "qty"], ROWS)
    second = format_table(["name", "qty"], ROWS)
    assert first == second
    assert not first.endswith("\n")


def test_rejects_unknown_output_format() -> None:
    with pytest.raises(ValueError, match="output_format"):
        format_table(["a"], [], output_format="html")


def test_rejects_empty_headers() -> None:
    with pytest.raises(ValueError, match="must not be empty"):
        format_table([], [])


def test_rejects_string_headers_argument() -> None:
    with pytest.raises(TypeError):
        format_table("abc", [])  # type: ignore[arg-type]


def test_rejects_non_string_header() -> None:
    with pytest.raises(TypeError, match="header 1"):
        format_table(["a", 2], [])  # type: ignore[list-item]


def test_rejects_newline_in_header() -> None:
    with pytest.raises(ValueError, match="header 0"):
        format_table(["a\nb"], [])


def test_rejects_ragged_row() -> None:
    with pytest.raises(ValueError, match="row 1 has 1 cells, expected 2"):
        format_table(["a", "b"], [["x", "y"], ["z"]])


def test_rejects_string_as_row() -> None:
    with pytest.raises(TypeError, match="row 0"):
        format_table(["a"], ["xy"])  # type: ignore[list-item]


def test_rejects_none_cell() -> None:
    with pytest.raises(TypeError, match=r"cell \(0,0\)"):
        format_table(["a"], [[None]])  # type: ignore[list-item]


def test_rejects_bool_cell() -> None:
    with pytest.raises(TypeError, match=r"cell \(0,1\)"):
        format_table(["a", "b"], [["x", True]])


def test_rejects_newline_in_cell() -> None:
    with pytest.raises(ValueError, match=r"cell \(0,0\)"):
        format_table(["a"], [["x\ry"]])


def test_rejects_alignment_length_mismatch() -> None:
    with pytest.raises(ValueError, match="alignments has 1 entries, expected 2"):
        format_table(["a", "b"], [], alignments=["left"])


def test_rejects_invalid_alignment_value() -> None:
    with pytest.raises(ValueError, match="alignment 0"):
        format_table(["a"], [], alignments=["center"])


def test_rejects_string_alignments_argument() -> None:
    with pytest.raises(TypeError):
        format_table(["a"], [], alignments="left")  # type: ignore[arg-type]
