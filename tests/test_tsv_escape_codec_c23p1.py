import pytest

from repo_ready.tsv_escape_codec_c23p1 import (
    decode_field,
    decode_row,
    encode_field,
    encode_row,
)


# --- encode_field -----------------------------------------------------------

@pytest.mark.parametrize(
    ("raw", "expected"),
    [
        ("", ""),
        ("plain", "plain"),
        ("a\tb", "a\\tb"),
        ("a\nb", "a\\nb"),
        ("a\rb", "a\\rb"),
        ("a\\b", "a\\\\b"),
        ("\\t", "\\\\t"),
        ("\\\t\n\r", "\\\\\\t\\n\\r"),
        ("unicode é ✓", "unicode é ✓"),
    ],
)
def test_encode_field_escapes(raw: str, expected: str) -> None:
    assert encode_field(raw) == expected


def test_encode_field_output_has_no_raw_control_characters() -> None:
    encoded = encode_field("x\ty\nz\r\\w")
    assert "\t" not in encoded
    assert "\n" not in encoded
    assert "\r" not in encoded


def test_encode_field_is_deterministic() -> None:
    assert encode_field("a\tb\\c") == encode_field("a\tb\\c")


@pytest.mark.parametrize("value", [None, 1, b"bytes", ["a"]])
def test_encode_field_rejects_non_str(value: object) -> None:
    with pytest.raises(TypeError, match="value must be str"):
        encode_field(value)  # type: ignore[arg-type]


def test_encode_field_accepts_str_subclass() -> None:
    class Text(str):
        pass

    assert encode_field(Text("a\tb")) == "a\\tb"


# --- decode_field -----------------------------------------------------------

@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("", ""),
        ("plain", "plain"),
        ("a\\tb", "a\tb"),
        ("a\\nb", "a\nb"),
        ("a\\rb", "a\rb"),
        ("a\\\\b", "a\\b"),
        ("\\\\t", "\\t"),
        ("\\\\\\t\\n\\r", "\\\t\n\r"),
        ("unicode é ✓", "unicode é ✓"),
    ],
)
def test_decode_field_unescapes(text: str, expected: str) -> None:
    assert decode_field(text) == expected


def test_decode_field_dangling_backslash_raises() -> None:
    with pytest.raises(ValueError, match="dangling backslash at index 3"):
        decode_field("abc\\")


def test_decode_field_unknown_escape_raises() -> None:
    with pytest.raises(ValueError, match="unknown escape sequence '\\\\x' at index 1"):
        decode_field("a\\xb")


def test_decode_field_rejects_digit_escape() -> None:
    # "\\0" is not a supported escape, so it must not be silently kept.
    with pytest.raises(ValueError, match="unknown escape sequence"):
        decode_field("\\0")


@pytest.mark.parametrize("text", ["a\tb", "a\nb", "a\rb", "\t"])
def test_decode_field_rejects_raw_control_characters(text: str) -> None:
    with pytest.raises(ValueError, match="raw control character"):
        decode_field(text)


@pytest.mark.parametrize("value", [None, 1, b"bytes"])
def test_decode_field_rejects_non_str(value: object) -> None:
    with pytest.raises(TypeError, match="text must be str"):
        decode_field(value)  # type: ignore[arg-type]


@pytest.mark.parametrize(
    "raw",
    ["", "a", "\t", "\n", "\r", "\\", "\\\\", "x\ty\nz\r\\w", "\\t literal", "é\t\\"],
)
def test_field_round_trip(raw: str) -> None:
    assert decode_field(encode_field(raw)) == raw


# --- encode_row -------------------------------------------------------------

def test_encode_row_joins_with_tab() -> None:
    assert encode_row(["a", "b", "c"]) == "a\tb\tc"


def test_encode_row_preserves_empty_fields() -> None:
    assert encode_row(["a", "", "b"]) == "a\t\tb"
    assert encode_row(["", "x", ""]) == "\tx\t"
    assert encode_row(["", ""]) == "\t"


def test_encode_row_single_empty_field() -> None:
    assert encode_row([""]) == ""


def test_encode_row_empty_sequence() -> None:
    assert encode_row([]) == ""


def test_encode_row_escapes_each_field() -> None:
    assert encode_row(["a\tb", "c\nd", "e\\f"]) == "a\\tb\tc\\nd\te\\\\f"


def test_encode_row_accepts_tuple() -> None:
    assert encode_row(("x", "y")) == "x\ty"


def test_encode_row_rejects_str_as_fields() -> None:
    with pytest.raises(TypeError, match="fields must be a sequence of str"):
        encode_row("abc")


def test_encode_row_rejects_non_str_field() -> None:
    with pytest.raises(TypeError, match=r"fields\[1\] must be str, not int"):
        encode_row(["a", 1])  # type: ignore[list-item]


def test_encode_row_rejects_none_field() -> None:
    with pytest.raises(TypeError, match=r"fields\[0\] must be str, not NoneType"):
        encode_row([None])  # type: ignore[list-item]


def test_encode_row_rejects_none_sequence() -> None:
    with pytest.raises(TypeError):
        encode_row(None)  # type: ignore[arg-type]


# --- decode_row -------------------------------------------------------------

def test_decode_row_splits_on_tab() -> None:
    assert decode_row("a\tb\tc") == ["a", "b", "c"]


def test_decode_row_preserves_empty_fields() -> None:
    assert decode_row("a\t\tb") == ["a", "", "b"]
    assert decode_row("\tx\t") == ["", "x", ""]
    assert decode_row("\t") == ["", ""]


def test_decode_row_empty_line_is_single_empty_field() -> None:
    assert decode_row("") == [""]


def test_decode_row_unescapes_fields() -> None:
    assert decode_row("a\\tb\tc\\nd\te\\\\f") == ["a\tb", "c\nd", "e\\f"]


def test_decode_row_escaped_backslash_before_tab() -> None:
    # The trailing "\\\\" is an escaped backslash; the raw TAB still separates fields.
    assert decode_row("a\\\\\tb") == ["a\\", "b"]


def test_decode_row_rejects_raw_newline() -> None:
    with pytest.raises(ValueError, match="raw control character"):
        decode_row("a\nb")


def test_decode_row_rejects_trailing_newline() -> None:
    with pytest.raises(ValueError, match="raw control character"):
        decode_row("a\tb\n")


def test_decode_row_rejects_raw_carriage_return() -> None:
    with pytest.raises(ValueError, match="raw control character"):
        decode_row("a\rb")


def test_decode_row_propagates_bad_escape_with_field_content() -> None:
    with pytest.raises(ValueError, match="dangling backslash"):
        decode_row("ok\tbad\\")


def test_decode_row_rejects_non_str() -> None:
    with pytest.raises(TypeError, match="line must be str"):
        decode_row(None)  # type: ignore[arg-type]
    with pytest.raises(TypeError, match="line must be str"):
        decode_row(["a", "b"])  # type: ignore[arg-type]


# --- row round trip ---------------------------------------------------------

@pytest.mark.parametrize(
    "fields",
    [
        [""],
        ["a"],
        ["a", "b"],
        ["", ""],
        ["", "x", ""],
        ["a\tb", "c\nd", "e\rf", "g\\h"],
        ["\\t", "\\n", "\\\\"],
        ["", "\t", "\n", "\\", ""],
    ],
)
def test_row_round_trip_preserves_fields(fields: list[str]) -> None:
    line = encode_row(fields)
    assert "\n" not in line and "\r" not in line
    assert decode_row(line) == fields


def test_row_round_trip_preserves_field_count_with_empty_fields() -> None:
    fields = ["", "", ""]
    assert len(decode_row(encode_row(fields))) == 3
