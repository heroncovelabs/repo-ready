import math

import pytest

from repo_ready.d29a_table_align_045 import (
    ALIGNMENTS,
    ELLIPSIS,
    FORMATS,
    Column,
    format_cell,
    render_table,
)

COLS = [Column("name", "Name"), Column("score", "Score", align="right")]


def test_column_defaults():
    col = Column("k", "Title")
    assert col.align == "left"
    assert col.max_width is None


def test_constants():
    assert ALIGNMENTS == ("left", "right", "center")
    assert FORMATS == ("ascii", "markdown")
    assert ELLIPSIS == "..."


def test_ascii_happy_path():
    out = render_table(COLS, [{"name": "alpha", "score": 94}, {"name": "b", "score": 7}])
    assert out == "\n".join([
        "+-------+-------+",
        "| Name  | Score |",
        "+-------+-------+",
        "| alpha |    94 |",
        "| b     |     7 |",
        "+-------+-------+",
    ])


def test_markdown_happy_path():
    out = render_table(COLS, [{"name": "alpha", "score": 94}], fmt="markdown")
    assert out == "\n".join([
        "| Name  | Score |",
        "| :---- | ----: |",
        "| alpha |    94 |",
    ])


def test_empty_records_render_header_only():
    out = render_table(COLS, [])
    assert out.splitlines() == [
        "+------+-------+",
        "| Name | Score |",
        "+------+-------+",
        "+------+-------+",
    ]


def test_markdown_minimum_delimiter_width():
    out = render_table([Column("a", "x")], [{"a": ""}], fmt="markdown")
    assert out.splitlines()[1] == "| :-- |"


def test_center_alignment():
    cols = [Column("v", "V", align="center")]
    out = render_table(cols, [{"v": "ab"}, {"v": "abcde"}])
    assert out.splitlines()[3] == "|  ab   |"


def test_right_alignment_pads_left():
    cols = [Column("v", "Value", align="right")]
    out = render_table(cols, [{"v": 5}])
    assert out.splitlines()[3] == "|     5 |"


def test_none_bool_and_float_cells():
    cols = [Column("a", "A"), Column("b", "B"), Column("c", "C")]
    out = render_table(cols, [{"a": None, "b": True, "c": 0.5}])
    assert "| true" in out and "| 0.5" in out


def test_format_cell_direct():
    assert format_cell(None) == ""
    assert format_cell(False) == "false"
    assert format_cell(12) == "12"
    assert format_cell(1.25) == "1.25"
    assert format_cell("x") == "x"


def test_truncation_adds_ellipsis():
    assert format_cell("abcdefgh", max_width=6) == "abc..."


def test_truncation_boundary_exact_length_untouched():
    assert format_cell("abcdef", max_width=6) == "abcdef"


def test_truncation_tiny_width_hard_cut():
    assert format_cell("abcdef", max_width=3) == "abc"
    assert format_cell("abcdef", max_width=1) == "a"


def test_truncation_applies_to_header_and_cells():
    cols = [Column("k", "LongTitle", max_width=5)]
    out = render_table(cols, [{"k": "abcdefghij"}])
    assert "Lo..." in out
    assert "ab..." in out


def test_ascii_replaces_non_ascii():
    assert format_cell("café", fmt="ascii") == "caf?"


def test_markdown_keeps_unicode():
    assert format_cell("café", fmt="markdown") == "café"


def test_markdown_escapes_pipe_and_backslash():
    assert format_cell("a|b\\c", fmt="markdown") == "a\\|b\\\\c"


def test_ascii_does_not_escape_pipe():
    assert format_cell("a|b", fmt="ascii") == "a|b"


def test_control_characters_become_spaces():
    assert format_cell("a\nb\tc\rd\x7f") == "a b c d "


def test_truncation_before_escape_keeps_escaping_valid():
    # Truncating raw text first means a cut can never leave a dangling backslash.
    out = format_cell("ab\\\\cdef", max_width=5, fmt="markdown")
    assert out == "ab..."
    assert format_cell("a|b|c|d", max_width=4, fmt="markdown") == "a..."


def test_sort_by_orders_rows_stably():
    recs = [
        {"name": "b", "score": 1},
        {"name": "a", "score": 2},
        {"name": "c", "score": 1},
    ]
    out = render_table(COLS, recs, sort_by="score").splitlines()
    names = [line.split("|")[1].strip() for line in out[3:-1]]
    assert names == ["b", "c", "a"]


def test_sort_by_text_of_rendered_cells():
    recs = [{"name": "x", "score": 10}, {"name": "y", "score": 9}]
    out = render_table(COLS, recs, sort_by="name")
    assert out == render_table(COLS, list(reversed(recs)), sort_by="name")


def test_input_order_kept_without_sort():
    recs = [{"name": "z", "score": 1}, {"name": "a", "score": 2}]
    out = render_table(COLS, recs).splitlines()
    assert out[3].startswith("| z")
    assert out[4].startswith("| a")


def test_deterministic_output():
    recs = [{"name": "q", "score": 3}]
    assert render_table(COLS, recs) == render_table(COLS, recs)


def test_input_records_not_mutated():
    rec = {"name": "a", "score": 1}
    render_table(COLS, [rec], sort_by="name")
    assert rec == {"name": "a", "score": 1}


def test_tuple_inputs_accepted():
    out = render_table(tuple(COLS), ({"name": "a", "score": 1},))
    assert "| a" in out


def test_large_int_formats():
    out = format_cell(10**50)
    assert out == str(10**50)


def test_huge_int_raises_value_error():
    with pytest.raises(ValueError):
        format_cell(10**5000)


# ---- invalid input -------------------------------------------------------

def test_column_rejects_non_str_key():
    with pytest.raises(TypeError):
        Column(1, "t")


def test_column_rejects_empty_key():
    with pytest.raises(ValueError):
        Column("", "t")


def test_column_rejects_non_str_title():
    with pytest.raises(TypeError):
        Column("k", None)


def test_column_rejects_bad_align_type():
    with pytest.raises(TypeError):
        Column("k", "t", align=1)


def test_column_rejects_unknown_align():
    with pytest.raises(ValueError):
        Column("k", "t", align="justify")


@pytest.mark.parametrize("width", [0, -1])
def test_column_rejects_non_positive_width(width):
    with pytest.raises(ValueError):
        Column("k", "t", max_width=width)


@pytest.mark.parametrize("width", [True, 2.0, "3"])
def test_column_rejects_non_int_width(width):
    with pytest.raises(TypeError):
        Column("k", "t", max_width=width)


def test_render_rejects_non_list_columns():
    with pytest.raises(TypeError):
        render_table(COLS[0], [])


def test_render_rejects_empty_columns():
    with pytest.raises(ValueError):
        render_table([], [])


def test_render_rejects_non_column_entry():
    with pytest.raises(TypeError):
        render_table([("name", "Name")], [])


def test_render_rejects_duplicate_column_keys():
    with pytest.raises(ValueError):
        render_table([Column("a", "A"), Column("a", "B")], [])


def test_render_rejects_non_sequence_records():
    with pytest.raises(TypeError):
        render_table(COLS, {"name": "a", "score": 1})


def test_render_rejects_string_records():
    with pytest.raises(TypeError):
        render_table(COLS, "abc")


def test_render_rejects_non_mapping_record():
    with pytest.raises(TypeError):
        render_table(COLS, [["a", 1]])


def test_render_rejects_non_str_record_key():
    with pytest.raises(TypeError):
        render_table([Column("a", "A")], [{1: "x", "a": "y"}])


def test_render_rejects_missing_key():
    with pytest.raises(ValueError, match="missing"):
        render_table(COLS, [{"name": "a"}])


def test_render_rejects_unknown_key_even_with_all_columns_present():
    with pytest.raises(ValueError, match="unknown"):
        render_table(COLS, [{"name": "a", "score": 1, "extra": 2}])


def test_render_rejects_list_cell_value():
    with pytest.raises(TypeError):
        render_table(COLS, [{"name": ["a"], "score": 1}])


def test_render_rejects_set_cell_value():
    with pytest.raises(TypeError):
        render_table(COLS, [{"name": "a", "score": {1}}])


def test_render_rejects_nan_and_inf():
    for bad in (math.nan, math.inf, -math.inf):
        with pytest.raises(ValueError):
            render_table(COLS, [{"name": "a", "score": bad}])


def test_render_rejects_unknown_format():
    with pytest.raises(ValueError):
        render_table(COLS, [], fmt="html")


def test_render_rejects_non_str_format():
    with pytest.raises(TypeError):
        render_table(COLS, [], fmt=None)


def test_render_rejects_unknown_sort_key():
    with pytest.raises(ValueError):
        render_table(COLS, [], sort_by="missing")


def test_render_rejects_non_str_sort_key():
    with pytest.raises(TypeError):
        render_table(COLS, [], sort_by=0)


def test_format_cell_rejects_unsupported_type():
    with pytest.raises(TypeError):
        format_cell(object())


def test_format_cell_rejects_bad_max_width():
    with pytest.raises(ValueError):
        format_cell("a", max_width=0)
    with pytest.raises(TypeError):
        format_cell("a", max_width=True)
