from __future__ import annotations

import enum
import math

import pytest

from repo_ready.logfmt_line_codec import (
    KEY_PATTERN,
    LogfmtError,
    decode_logfmt_line,
    encode_logfmt_line,
)


class _Color(enum.IntEnum):
    RED = 3


class _Name(str):
    pass


# ---------------------------------------------------------------- encoding


def test_encode_empty_mapping_is_empty_string() -> None:
    assert encode_logfmt_line({}) == ""


def test_encode_bare_values_keep_insertion_order() -> None:
    assert encode_logfmt_line({"level": "info", "msg": "ok", "code": 7}) == "level=info msg=ok code=7"


def test_encode_bool_and_numbers() -> None:
    fields = {"ok": True, "off": False, "n": -12, "ratio": 0.5, "big": 1e20}
    assert encode_logfmt_line(fields) == "ok=true off=false n=-12 ratio=0.5 big=1e+20"


def test_encode_int_subclass_uses_plain_decimal() -> None:
    assert encode_logfmt_line({"c": _Color.RED}) == "c=3"


def test_encode_str_subclass() -> None:
    assert encode_logfmt_line({"name": _Name("alice")}) == "name=alice"


def test_encode_quotes_values_with_spaces_and_equals() -> None:
    assert encode_logfmt_line({"msg": "hello world", "q": "a=b"}) == 'msg="hello world" q="a=b"'


def test_encode_empty_string_is_quoted() -> None:
    assert encode_logfmt_line({"k": ""}) == 'k=""'


def test_encode_escapes_quote_backslash_and_control_chars() -> None:
    value = 'say "hi"\\\n\r\t'
    assert encode_logfmt_line({"m": value}) == 'm="say \\"hi\\"\\\\\\n\\r\\t"'


def test_encode_escapes_other_control_characters_as_unicode() -> None:
    assert encode_logfmt_line({"m": "a\x00b\x7f"}) == 'm="a\\u0000b\\u007f"'


def test_encode_keeps_printable_unicode_raw() -> None:
    assert encode_logfmt_line({"city": "Zürich 東京"}) == 'city="Zürich 東京"'


def test_encode_non_bmp_non_printable_uses_long_escape() -> None:
    # U+E0001 LANGUAGE TAG is format character (not printable).
    assert encode_logfmt_line({"m": "\U000e0001"}) == 'm="\\U000e0001"'


def test_encode_is_deterministic() -> None:
    fields = {"b": "x y", "a": 1}
    assert encode_logfmt_line(fields) == encode_logfmt_line(dict(fields))


def test_encode_accepts_any_mapping() -> None:
    from types import MappingProxyType

    assert encode_logfmt_line(MappingProxyType({"a": "1"})) == "a=1"


@pytest.mark.parametrize("key", ["a", "_x", "http.method", "req-id", "A1_b.c-d"])
def test_encode_accepts_valid_keys(key: str) -> None:
    assert encode_logfmt_line({key: "v"}) == f"{key}=v"


@pytest.mark.parametrize(
    "key",
    ["", "1abc", ".a", "-a", "a b", "a=b", 'a"b', "a\\b", "a\nb", "naïve", "a/b"],
)
def test_encode_rejects_invalid_keys(key: str) -> None:
    with pytest.raises(LogfmtError, match="invalid logfmt key"):
        encode_logfmt_line({key: "v"})


def test_encode_rejects_non_string_key() -> None:
    with pytest.raises(TypeError, match="keys must be str"):
        encode_logfmt_line({1: "v"})  # type: ignore[dict-item]


@pytest.mark.parametrize("value", [None, [1], {"a": 1}, object(), b"bytes"])
def test_encode_rejects_unsupported_value_types(value: object) -> None:
    with pytest.raises(TypeError, match="unsupported logfmt value type"):
        encode_logfmt_line({"k": value})


@pytest.mark.parametrize("value", [math.nan, math.inf, -math.inf])
def test_encode_rejects_non_finite_floats(value: float) -> None:
    with pytest.raises(LogfmtError, match="non-finite"):
        encode_logfmt_line({"k": value})


def test_encode_rejects_lone_surrogate() -> None:
    with pytest.raises(LogfmtError, match="lone surrogate"):
        encode_logfmt_line({"k": "\ud800"})


def test_encode_rejects_non_mapping() -> None:
    with pytest.raises(TypeError, match="must be a mapping"):
        encode_logfmt_line([("a", "1")])  # type: ignore[arg-type]


# ---------------------------------------------------------------- decoding


def test_decode_empty_and_blank_lines() -> None:
    assert decode_logfmt_line("") == {}
    assert decode_logfmt_line("   ") == {}


def test_decode_bare_values() -> None:
    assert decode_logfmt_line("level=info msg=ok") == {"level": "info", "msg": "ok"}


def test_decode_preserves_order() -> None:
    assert list(decode_logfmt_line("z=1 a=2 m=3")) == ["z", "a", "m"]


def test_decode_quoted_values_with_escapes() -> None:
    line = 'msg="say \\"hi\\"\\\\ \\n\\r\\t" other=x'
    assert decode_logfmt_line(line) == {"msg": 'say "hi"\\ \n\r\t', "other": "x"}


def test_decode_unicode_escapes() -> None:
    assert decode_logfmt_line('a="\\u0041\\u00e9" b="\\U0001F600"') == {
        "a": "Aé",
        "b": "\U0001f600",
    }


def test_decode_unicode_escape_hex_case_insensitive() -> None:
    assert decode_logfmt_line('a="\\u00E9\\u00e9"') == {"a": "éé"}


def test_decode_empty_quoted_value() -> None:
    assert decode_logfmt_line('k=""') == {"k": ""}


def test_decode_empty_bare_value() -> None:
    assert decode_logfmt_line("k= j=1") == {"k": "", "j": "1"}


def test_decode_allows_equals_inside_bare_value() -> None:
    assert decode_logfmt_line("url=a=b") == {"url": "a=b"}


def test_decode_allows_raw_printable_unicode() -> None:
    assert decode_logfmt_line('city="Zürich 東京"') == {"city": "Zürich 東京"}


def test_decode_multiple_spaces_and_surrounding_spaces() -> None:
    assert decode_logfmt_line("   a=1    b=2   ") == {"a": "1", "b": "2"}


def test_decode_returns_plain_str_keys() -> None:
    result = decode_logfmt_line("a.b-c_d=1")
    assert all(type(k) is str for k in result)


@pytest.mark.parametrize("line", ["a=1 b", "flag", "a=1 flag"])
def test_decode_rejects_bare_key_without_equals(line: str) -> None:
    with pytest.raises(LogfmtError, match="missing '='"):
        decode_logfmt_line(line)


@pytest.mark.parametrize("line", ["=x", "1a=x", "-a=x", "a+b=x", "a\"b=x", "naïve=1", "a/b=1"])
def test_decode_rejects_invalid_keys(line: str) -> None:
    with pytest.raises(LogfmtError, match="invalid logfmt key"):
        decode_logfmt_line(line)


def test_decode_rejects_duplicate_keys() -> None:
    with pytest.raises(LogfmtError, match="duplicate logfmt key: 'a'"):
        decode_logfmt_line("a=1 b=2 a=3")


@pytest.mark.parametrize(
    "line",
    ['k="abc', 'k="', 'k="a\\"', 'k="a\\'],
)
def test_decode_rejects_unterminated_quotes(line: str) -> None:
    with pytest.raises(LogfmtError):
        decode_logfmt_line(line)


@pytest.mark.parametrize("line", ['k="a\\q"', 'k="\\x41"', 'k="\\/"'])
def test_decode_rejects_unknown_escapes(line: str) -> None:
    with pytest.raises(LogfmtError, match="unknown escape"):
        decode_logfmt_line(line)


@pytest.mark.parametrize(
    "line",
    ['k="\\u12"', 'k="\\u12G4"', 'k="\\U0000000"', 'k="\\u"', 'k="\\U"'],
)
def test_decode_rejects_malformed_unicode_escapes(line: str) -> None:
    with pytest.raises(LogfmtError, match="invalid \\\\[uU] escape"):
        decode_logfmt_line(line)


@pytest.mark.parametrize("line", ['k="\\uD800"', 'k="\\udfff"', 'k="\\U00110000"'])
def test_decode_rejects_invalid_code_points(line: str) -> None:
    with pytest.raises(LogfmtError, match="invalid code point"):
        decode_logfmt_line(line)


@pytest.mark.parametrize("line", ['k="a"b=1', 'k="a"x', 'a="1"  "b"=2'])
def test_decode_rejects_text_directly_after_quoted_value(line: str) -> None:
    with pytest.raises(LogfmtError):
        decode_logfmt_line(line)


@pytest.mark.parametrize("line", ['k=a"b', 'k=a\\b', 'k=a"'])
def test_decode_rejects_quote_or_backslash_in_bare_value(line: str) -> None:
    with pytest.raises(LogfmtError, match="invalid character"):
        decode_logfmt_line(line)


@pytest.mark.parametrize("line", ["k=a\tb", "k=a\x00b", "k=a\nb", "k=a\x7fb"])
def test_decode_rejects_control_characters_in_bare_value(line: str) -> None:
    with pytest.raises(LogfmtError, match="invalid character"):
        decode_logfmt_line(line)


@pytest.mark.parametrize("line", ['k="a\tb"', 'k="a\nb"', 'k="a\x00b"', 'k="a\u2028b"'])
def test_decode_rejects_raw_non_printable_in_quotes(line: str) -> None:
    with pytest.raises(LogfmtError, match="raw non-printable"):
        decode_logfmt_line(line)


@pytest.mark.parametrize("line", ["a=1\tb=2", "a=1\nb=2", "a=1\u00a0b=2"])
def test_decode_rejects_non_space_separators(line: str) -> None:
    with pytest.raises(LogfmtError):
        decode_logfmt_line(line)


def test_decode_rejects_non_str() -> None:
    with pytest.raises(TypeError, match="line must be str"):
        decode_logfmt_line(b"a=1")  # type: ignore[arg-type]


def test_key_pattern_is_exported() -> None:
    assert KEY_PATTERN == r"[A-Za-z_][A-Za-z0-9_.\-]*"


# ---------------------------------------------------------------- round trips


@pytest.mark.parametrize(
    "fields",
    [
        {},
        {"a": "1"},
        {"msg": "hello world", "path": "/tmp/x y", "empty": ""},
        {"q": 'he said "no"', "bs": "C:\\temp\\new", "nl": "line1\nline2"},
        {"ctl": "\x00\x01\x1f\x7f", "tab": "a\tb", "cr": "\r"},
        {"uni": "naïve 東京 😀", "u2028": "a\u2028b"},
        {"big": "\U000e0001x"},
        {"n": 42, "neg": -1, "f": 3.25, "t": True, "f2": False},
    ],
)
def test_round_trip_is_lossless(fields: dict[str, object]) -> None:
    line = encode_logfmt_line(fields)
    decoded = decode_logfmt_line(line)
    expected = {k: _as_text(v) for k, v in fields.items()}
    assert decoded == expected
    assert encode_logfmt_line(decoded) == line


def _as_text(value: object) -> str:
    if isinstance(value, bool):
        return "true" if value else "false"
    return str(value)


def test_encoded_line_is_single_line() -> None:
    line = encode_logfmt_line({"a": "x\ny", "b": "\r\n"})
    assert "\n" not in line and "\r" not in line
