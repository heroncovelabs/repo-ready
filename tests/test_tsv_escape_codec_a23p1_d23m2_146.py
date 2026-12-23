import pytest

from repo_ready.tsv_escape_codec_a23p1_d23m2_146 import (
    TsvEscapeError,
    decode_row,
    encode_row,
    escape_field,
    unescape_field,
)


# escape_field

def test_escape_plain_text_unchanged() -> None:
    assert escape_field("hello world") == "hello world"


def test_escape_empty_string() -> None:
    assert escape_field("") == ""


def test_escape_tab() -> None:
    assert escape_field("a\tb") == "a\\tb"


def test_escape_newline() -> None:
    assert escape_field("a\nb") == "a\\nb"


def test_escape_backslash() -> None:
    assert escape_field("a\\b") == "a\\\\b"


def test_escape_backslash_before_t_is_not_a_tab() -> None:
    # literal backslash followed by letter t must not become a tab on decode
    assert escape_field("\\t") == "\\\\t"


def test_escape_all_specials_together() -> None:
    assert escape_field("\\\t\n") == "\\\\\\t\\n"


def test_escape_rejects_non_string() -> None:
    with pytest.raises(TypeError):
        escape_field(None)  # type: ignore[arg-type]
    with pytest.raises(TypeError):
        escape_field(3)  # type: ignore[arg-type]


# unescape_field

def test_unescape_plain_text_unchanged() -> None:
    assert unescape_field("abc") == "abc"


def test_unescape_empty_string() -> None:
    assert unescape_field("") == ""


def test_unescape_tab_escape() -> None:
    assert unescape_field("a\\tb") == "a\tb"


def test_unescape_newline_escape() -> None:
    assert unescape_field("a\\nb") == "a\nb"


def test_unescape_backslash_escape() -> None:
    assert unescape_field("a\\\\b") == "a\\b"


def test_unescape_double_backslash_then_t() -> None:
    # "\\\\t" in the encoded form is backslash followed by literal t
    assert unescape_field("\\\\t") == "\\t"


def test_unescape_trailing_backslash_is_error() -> None:
    with pytest.raises(TsvEscapeError):
        unescape_field("abc\\")


def test_unescape_unknown_escape_is_error() -> None:
    with pytest.raises(TsvEscapeError):
        unescape_field("a\\qb")


def test_unescape_raw_tab_is_error() -> None:
    with pytest.raises(TsvEscapeError):
        unescape_field("a\tb")


def test_unescape_raw_newline_is_error() -> None:
    with pytest.raises(TsvEscapeError):
        unescape_field("a\nb")


def test_unescape_rejects_non_string() -> None:
    with pytest.raises(TypeError):
        unescape_field(b"abc")  # type: ignore[arg-type]


def test_field_round_trip_specials() -> None:
    original = "x\\y\tz\nw\\"
    assert unescape_field(escape_field(original)) == original


# encode_row

def test_encode_row_simple() -> None:
    assert encode_row(["a", "b", "c"]) == "a\tb\tc"


def test_encode_row_preserves_empty_fields() -> None:
    assert encode_row(["a", "", "b"]) == "a\t\tb"


def test_encode_row_leading_and_trailing_empty_fields() -> None:
    assert encode_row(["", "a", ""]) == "\ta\t"


def test_encode_row_single_empty_field() -> None:
    assert encode_row([""]) == ""


def test_encode_row_escapes_each_field() -> None:
    assert encode_row(["x\ty", "p\\q", "m\nn"]) == "x\\ty\tp\\\\q\tm\\nn"


def test_encode_row_rejects_empty_sequence() -> None:
    with pytest.raises(TsvEscapeError):
        encode_row([])


def test_encode_row_rejects_string_argument() -> None:
    with pytest.raises(TypeError):
        encode_row("abc")  # type: ignore[arg-type]


def test_encode_row_rejects_non_string_field() -> None:
    with pytest.raises(TypeError):
        encode_row(["a", 1])  # type: ignore[list-item]


# decode_row

def test_decode_simple_row() -> None:
    assert decode_row("a\tb\tc") == ["a", "b", "c"]


def test_decode_empty_line_is_single_empty_field() -> None:
    assert decode_row("") == [""]


def test_decode_preserves_empty_middle_field() -> None:
    assert decode_row("a\t\tb") == ["a", "", "b"]


def test_decode_preserves_empty_edge_fields() -> None:
    assert decode_row("\ta\t") == ["", "a", ""]


def test_decode_tabs_only_gives_empty_fields() -> None:
    assert decode_row("\t\t") == ["", "", ""]


def test_decode_unescapes_fields() -> None:
    assert decode_row("x\\ty\tp\\\\q\tm\\nn") == ["x\ty", "p\\q", "m\nn"]


def test_decode_rejects_raw_newline() -> None:
    with pytest.raises(TsvEscapeError):
        decode_row("a\nb")


def test_decode_rejects_bad_escape_in_field() -> None:
    with pytest.raises(TsvEscapeError):
        decode_row("ok\tbad\\x")


def test_decode_rejects_trailing_backslash_in_field() -> None:
    with pytest.raises(TsvEscapeError):
        decode_row("a\\\tb")


def test_decode_rejects_non_string() -> None:
    with pytest.raises(TypeError):
        decode_row(None)  # type: ignore[arg-type]


# round trips

@pytest.mark.parametrize(
    "fields",
    [
        ["a"],
        [""],
        ["", ""],
        ["a", "", "b"],
        ["\t", "\n", "\\"],
        ["\\t", "\\n", "\\\\"],
        ["tab\there", "", "new\nline", "back\\slash"],
    ],
)
def test_row_round_trip(fields: list[str]) -> None:
    assert decode_row(encode_row(fields)) == fields


def test_encoded_row_has_expected_field_count() -> None:
    row = encode_row(["a", "", "", "d"])
    assert row.count("\t") == 3
    assert len(decode_row(row)) == 4
