"""Tests for the unverified JWT header/payload inspector."""

from __future__ import annotations

import base64
import json

import pytest

from repo_ready.jwt_header_payload_inspector_c23p1 import (
    JWTInspection,
    JWTSegmentError,
    decode_segment,
    inspect_token,
)


def b64u(data: bytes) -> str:
    return base64.urlsafe_b64encode(data).rstrip(b"=").decode("ascii")


def seg(obj: object) -> str:
    return b64u(json.dumps(obj, separators=(",", ":")).encode("utf-8"))


HEADER = {"alg": "HS256", "typ": "JWT"}
PAYLOAD = {"sub": "1234567890", "name": "John Doe", "iat": 1516239022}
SIG = "SflKxwRJSMeKKF2QT4fwpMeJf36POk6yJV_adQssw5c"


def make_token(header: object = HEADER, payload: object = PAYLOAD, sig: str = SIG) -> str:
    return f"{seg(header)}.{seg(payload)}.{sig}"


# --- happy paths -----------------------------------------------------------


def test_inspect_token_decodes_header_and_payload() -> None:
    result = inspect_token(make_token())
    assert isinstance(result, JWTInspection)
    assert result.header == HEADER
    assert result.payload == PAYLOAD


def test_inspect_token_is_deterministic() -> None:
    token = make_token()
    assert inspect_token(token) == inspect_token(token)


def test_inspect_token_accepts_empty_signature() -> None:
    token = make_token(sig="")
    assert token.endswith(".")
    assert inspect_token(token).payload == PAYLOAD


def test_inspect_token_does_not_verify_signature() -> None:
    token = make_token(sig="not-a-real-signature-at-all")
    assert inspect_token(token).header == HEADER


def test_inspect_token_empty_object_segments() -> None:
    result = inspect_token(make_token(header={}, payload={}))
    assert result == JWTInspection(header={}, payload={})


def test_inspect_token_utf8_content() -> None:
    payload = {"name": "Zoë 日本語", "emoji": "🔐"}
    assert inspect_token(make_token(payload=payload)).payload == payload


def test_inspect_token_nested_values_preserved() -> None:
    payload = {"aud": ["a", "b"], "ctx": {"roles": [1, 2.5, None, True]}}
    assert inspect_token(make_token(payload=payload)).payload == payload


def test_inspection_is_frozen() -> None:
    result = inspect_token(make_token())
    with pytest.raises(AttributeError):
        result.header = {}  # type: ignore[misc]


def test_decode_segment_happy_path() -> None:
    assert decode_segment(seg({"a": 1}), name="x") == {"a": 1}


def test_decode_segment_default_name_in_message() -> None:
    with pytest.raises(JWTSegmentError, match="segment is empty"):
        decode_segment("")


def test_decode_segment_handles_all_lengths_mod_4() -> None:
    # Vary the JSON size so the encoded length covers mod 0, 2 and 3.
    for n in range(0, 10):
        obj = {"k": "x" * n}
        assert decode_segment(seg(obj)) == obj


def test_url_safe_characters_are_accepted() -> None:
    # Find a deterministic object whose encoding uses the URL-safe '-' or '_'.
    for n in range(200):
        obj = {"k": "~?>" * (n % 7) + str(n)}
        encoded = seg(obj)
        if "-" in encoded or "_" in encoded:
            assert decode_segment(encoded) == obj
            return
    pytest.fail("no candidate produced a URL-safe character")


# --- token shape errors ----------------------------------------------------


@pytest.mark.parametrize("token", ["", "abc", "a.b", "a.b.c.d", "...."])
def test_wrong_segment_count_rejected(token: str) -> None:
    with pytest.raises(JWTSegmentError, match="3 dot-separated segments"):
        inspect_token(token)


def test_token_with_only_two_dots_but_empty_header_rejected() -> None:
    token = f"..{seg(PAYLOAD)}"
    with pytest.raises(JWTSegmentError, match="header is empty"):
        inspect_token(token)


def test_empty_payload_rejected() -> None:
    token = f"{seg(HEADER)}..{SIG}"
    with pytest.raises(JWTSegmentError, match="payload is empty"):
        inspect_token(token)


@pytest.mark.parametrize("bad", [None, 123, b"a.b.c", ["a"], {"a": 1}])
def test_non_string_token_rejected(bad: object) -> None:
    with pytest.raises(JWTSegmentError, match="token must be a str"):
        inspect_token(bad)  # type: ignore[arg-type]


def test_signature_with_invalid_characters_rejected() -> None:
    with pytest.raises(JWTSegmentError, match="signature contains"):
        inspect_token(f"{seg(HEADER)}.{seg(PAYLOAD)}.abc=")


def test_signature_with_plus_rejected() -> None:
    with pytest.raises(JWTSegmentError, match="signature contains"):
        inspect_token(f"{seg(HEADER)}.{seg(PAYLOAD)}.ab+c")


def test_signature_with_whitespace_rejected() -> None:
    with pytest.raises(JWTSegmentError, match="signature contains"):
        inspect_token(f"{seg(HEADER)}.{seg(PAYLOAD)}.ab c")


# --- strict base64url errors ----------------------------------------------


def test_padding_rejected() -> None:
    padded = base64.urlsafe_b64encode(json.dumps({"a": 1}).encode()).decode()
    assert padded.endswith("=")
    with pytest.raises(JWTSegmentError, match="outside strict base64url"):
        decode_segment(padded, name="header")


@pytest.mark.parametrize("ch", ["+", "/", " ", "\n", "*", "é", "."])
def test_non_base64url_characters_rejected(ch: str) -> None:
    good = seg({"a": "bbbbbbbb"})
    bad = good[:4] + ch + good[4:]
    with pytest.raises(JWTSegmentError, match="outside strict base64url"):
        decode_segment(bad)


def test_trailing_newline_rejected() -> None:
    with pytest.raises(JWTSegmentError, match="outside strict base64url"):
        decode_segment(seg({"a": 1}) + "\n")


def test_length_one_mod_4_rejected() -> None:
    with pytest.raises(JWTSegmentError, match="invalid base64url length"):
        decode_segment("A" * 5)


def test_non_canonical_trailing_bits_rejected() -> None:
    # 'QQ' decodes to b'A' canonically; 'QR' decodes to the same byte but
    # carries non-zero unused trailing bits and must be rejected.
    assert decode_segment(b64u(b"{}")) == {}
    with pytest.raises(JWTSegmentError, match="not canonical base64url"):
        decode_segment("QR")


def test_invalid_utf8_rejected() -> None:
    raw = b"\xff\xfe\xfd"
    with pytest.raises(JWTSegmentError, match="not valid UTF-8"):
        decode_segment(b64u(raw))


# --- JSON errors -----------------------------------------------------------


def test_invalid_json_rejected() -> None:
    with pytest.raises(JWTSegmentError, match="not valid JSON"):
        decode_segment(b64u(b"{not json"))


@pytest.mark.parametrize("payload", [b"[1,2]", b'"str"', b"42", b"null", b"true"])
def test_non_object_json_rejected(payload: bytes) -> None:
    with pytest.raises(JWTSegmentError, match="must decode to a JSON object"):
        decode_segment(b64u(payload))


@pytest.mark.parametrize("const", [b"NaN", b"Infinity", b"-Infinity"])
def test_nonstandard_constants_rejected(const: bytes) -> None:
    raw = b'{"a":' + const + b"}"
    with pytest.raises(JWTSegmentError, match="JSON constant"):
        decode_segment(b64u(raw))


def test_duplicate_member_names_rejected() -> None:
    raw = b'{"alg":"HS256","alg":"none"}'
    with pytest.raises(JWTSegmentError, match="duplicate JSON member name 'alg'"):
        decode_segment(b64u(raw))


def test_duplicate_nested_member_names_rejected() -> None:
    raw = b'{"a":{"b":1,"b":2}}'
    with pytest.raises(JWTSegmentError, match="duplicate JSON member name 'b'"):
        decode_segment(b64u(raw))


def test_deeply_nested_json_rejected() -> None:
    depth = 100_000
    raw = (b"[" * depth) + (b"]" * depth)
    with pytest.raises(JWTSegmentError):
        decode_segment(b64u(b'{"a":' + raw + b"}"))


def test_whitespace_only_json_rejected_as_invalid() -> None:
    with pytest.raises(JWTSegmentError, match="not valid JSON"):
        decode_segment(b64u(b"   "))


def test_utf8_bom_rejected() -> None:
    raw = b"\xef\xbb\xbf" + b'{"a":1}'
    with pytest.raises(JWTSegmentError, match="not valid JSON"):
        decode_segment(b64u(raw))


# --- type errors for decode_segment ---------------------------------------


@pytest.mark.parametrize("bad", [None, 1, b"e30", ["e30"]])
def test_decode_segment_non_string_rejected(bad: object) -> None:
    with pytest.raises(JWTSegmentError, match="must be a str"):
        decode_segment(bad)  # type: ignore[arg-type]


def test_error_is_value_error_subclass() -> None:
    assert issubclass(JWTSegmentError, ValueError)
    with pytest.raises(ValueError):
        inspect_token("bad")


def test_error_message_names_header_for_bad_header() -> None:
    token = f"!!!.{seg(PAYLOAD)}.{SIG}"
    with pytest.raises(JWTSegmentError, match="^header "):
        inspect_token(token)


def test_error_message_names_payload_for_bad_payload() -> None:
    token = f"{seg(HEADER)}.!!!.{SIG}"
    with pytest.raises(JWTSegmentError, match="^payload "):
        inspect_token(token)
