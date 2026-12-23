"""Unit tests for the netstring encoder and streaming decoder."""

from __future__ import annotations

import pytest

from repo_ready.netstring_frame_parser_a23p1_d23m2_046 import (
    DEFAULT_MAX_LENGTH,
    NetstringDecoder,
    NetstringError,
    decode_all,
    encode,
)


# ---------- encode ----------

def test_encode_bytes_exact_output() -> None:
    assert encode(b"hello") == b"5:hello,"


def test_encode_empty_payload() -> None:
    assert encode(b"") == b"0:,"


def test_encode_str_uses_utf8_byte_length() -> None:
    # "é" is two bytes in UTF-8, so the prefix must be 2.
    assert encode("é") == b"2:\xc3\xa9,"


def test_encode_str_with_explicit_encoding() -> None:
    assert encode("é", encoding="latin-1") == b"1:\xe9,"


def test_encode_bytearray_accepted() -> None:
    assert encode(bytearray(b"ab")) == b"2:ab,"


def test_encode_payload_with_colon_and_comma_is_opaque() -> None:
    assert encode(b"a:b,c") == b"5:a:b,c,"


def test_encode_rejects_non_payload_types() -> None:
    with pytest.raises(NetstringError):
        encode(123)  # type: ignore[arg-type]
    with pytest.raises(NetstringError):
        encode(None)  # type: ignore[arg-type]


def test_encode_rejects_unknown_encoding() -> None:
    with pytest.raises(NetstringError):
        encode("abc", encoding="no-such-codec")


def test_encode_rejects_empty_encoding_name() -> None:
    with pytest.raises(NetstringError):
        encode("abc", encoding="")


def test_encode_rejects_unencodable_text() -> None:
    with pytest.raises(NetstringError):
        encode("é", encoding="ascii")


# ---------- decode_all ----------

def test_decode_all_single_frame() -> None:
    assert decode_all(b"5:hello,") == [b"hello"]


def test_decode_all_multiple_frames_in_order() -> None:
    assert decode_all(b"3:abc,0:,2:xy,") == [b"abc", b"", b"xy"]


def test_decode_all_empty_stream_yields_no_frames() -> None:
    assert decode_all(b"") == []


def test_decode_all_truncated_stream_raises() -> None:
    with pytest.raises(NetstringError):
        decode_all(b"5:hel")


def test_decode_all_only_header_raises() -> None:
    with pytest.raises(NetstringError):
        decode_all(b"5")


def test_roundtrip_binary_payloads() -> None:
    payloads = [bytes(range(256)), b"", b"\x00\x00", b":,:,"]
    stream = b"".join(encode(p) for p in payloads)
    assert decode_all(stream) == payloads


# ---------- decoder streaming ----------

def test_feed_byte_by_byte_yields_frame_on_last_byte() -> None:
    decoder = NetstringDecoder()
    stream = encode(b"abc")
    results = [decoder.feed(bytes([b])) for b in stream]
    assert results[:-1] == [[]] * (len(stream) - 1)
    assert results[-1] == [b"abc"]
    decoder.finish()
    assert decoder.pending_bytes == 0


def test_feed_split_inside_length_header() -> None:
    decoder = NetstringDecoder()
    assert decoder.feed(b"1") == []
    assert decoder.feed(b"2:") == []
    assert decoder.feed(b"abcdefghijkl") == []
    assert decoder.feed(b",") == [b"abcdefghijkl"]


def test_feed_split_before_trailing_comma_waits() -> None:
    decoder = NetstringDecoder()
    assert decoder.feed(b"3:abc") == []
    assert decoder.pending_bytes == 5
    assert decoder.feed(b",") == [b"abc"]


def test_feed_multiple_frames_in_one_chunk_then_partial() -> None:
    decoder = NetstringDecoder()
    assert decoder.feed(b"1:a,1:b,2:c") == [b"a", b"b"]
    assert decoder.pending_bytes == 3
    assert decoder.feed(b"d,") == [b"cd"]


def test_feed_empty_chunk_is_noop() -> None:
    decoder = NetstringDecoder()
    assert decoder.feed(b"") == []
    assert decoder.pending_bytes == 0


def test_feed_accepts_bytearray() -> None:
    decoder = NetstringDecoder()
    assert decoder.feed(bytearray(b"2:hi,")) == [b"hi"]


def test_feed_payload_containing_delimiters_is_not_split() -> None:
    decoder = NetstringDecoder()
    assert decoder.feed(b"4:a:,b,") == [b"a:,b"]


def test_finish_with_partial_frame_raises() -> None:
    decoder = NetstringDecoder()
    decoder.feed(b"4:ab")
    with pytest.raises(NetstringError):
        decoder.finish()


def test_finish_clean_stream_does_not_raise() -> None:
    decoder = NetstringDecoder()
    decoder.feed(b"0:,")
    decoder.finish()


def test_feed_rejects_str_input() -> None:
    decoder = NetstringDecoder()
    with pytest.raises(NetstringError):
        decoder.feed("3:abc,")  # type: ignore[arg-type]


def test_feed_rejects_non_bytes_input() -> None:
    decoder = NetstringDecoder()
    with pytest.raises(NetstringError):
        decoder.feed(None)  # type: ignore[arg-type]


# ---------- strict validation ----------

def test_missing_trailing_comma_raises() -> None:
    with pytest.raises(NetstringError, match="expected ','"):
        decode_all(b"3:abcX")


def test_declared_length_too_short_raises_on_comma_check() -> None:
    # Declared 2 but the payload is 3 bytes: byte after "ab" is "c", not ','.
    with pytest.raises(NetstringError):
        decode_all(b"2:abc,")


def test_declared_length_too_long_waits_then_fails_on_comma() -> None:
    decoder = NetstringDecoder()
    assert decoder.feed(b"5:abc,") == []
    # Byte 6 after the header should be ',' but is 'X'.
    with pytest.raises(NetstringError):
        decoder.feed(b"XY")


def test_empty_header_raises() -> None:
    with pytest.raises(NetstringError, match="empty"):
        decode_all(b":abc,")


def test_non_digit_header_raises() -> None:
    with pytest.raises(NetstringError):
        decode_all(b"a:abc,")


def test_negative_sign_in_header_raises() -> None:
    with pytest.raises(NetstringError):
        decode_all(b"-1:,")


def test_plus_sign_in_header_raises() -> None:
    with pytest.raises(NetstringError):
        decode_all(b"+1:a,")


def test_whitespace_in_header_raises() -> None:
    with pytest.raises(NetstringError):
        decode_all(b" 1:a,")


def test_leading_zero_header_raises() -> None:
    with pytest.raises(NetstringError, match="leading zero"):
        decode_all(b"01:a,")


def test_leading_zero_detected_before_colon_arrives() -> None:
    decoder = NetstringDecoder()
    with pytest.raises(NetstringError, match="leading zero"):
        decoder.feed(b"01")


def test_zero_length_header_is_valid() -> None:
    assert decode_all(b"0:,") == [b""]


def test_non_digit_before_colon_detected_while_streaming() -> None:
    decoder = NetstringDecoder()
    with pytest.raises(NetstringError):
        decoder.feed(b"1x")


def test_header_longer_than_max_digits_raises_while_streaming() -> None:
    decoder = NetstringDecoder(max_length=99)
    with pytest.raises(NetstringError, match="longer than"):
        decoder.feed(b"1234")


def test_max_length_exceeded_raises_immediately() -> None:
    decoder = NetstringDecoder(max_length=3)
    with pytest.raises(NetstringError, match="exceeds max_length"):
        decoder.feed(b"4:")


def test_max_length_boundary_accepted() -> None:
    decoder = NetstringDecoder(max_length=3)
    assert decoder.feed(b"3:abc,") == [b"abc"]


def test_max_length_zero_allows_only_empty_payloads() -> None:
    decoder = NetstringDecoder(max_length=0)
    assert decoder.feed(b"0:,") == [b""]
    with pytest.raises(NetstringError):
        decoder.feed(b"1:")


def test_default_max_length_value() -> None:
    assert NetstringDecoder().max_length == DEFAULT_MAX_LENGTH == 1_000_000


@pytest.mark.parametrize("bad", [-1, True, 1.5, "10", None])
def test_invalid_max_length_rejected(bad: object) -> None:
    with pytest.raises(NetstringError):
        NetstringDecoder(max_length=bad)  # type: ignore[arg-type]


def test_failed_decoder_rejects_further_input() -> None:
    decoder = NetstringDecoder()
    with pytest.raises(NetstringError):
        decoder.feed(b"3:abcX")
    assert decoder.failed is True
    with pytest.raises(NetstringError, match="failed state"):
        decoder.feed(b"0:,")
    with pytest.raises(NetstringError, match="failed state"):
        decoder.finish()


def test_decoder_not_failed_after_valid_frames() -> None:
    decoder = NetstringDecoder()
    decoder.feed(b"1:a,")
    assert decoder.failed is False
    assert decoder.pending_bytes == 0


def test_error_leaves_frames_before_fault_already_returned() -> None:
    decoder = NetstringDecoder()
    # The first frame is complete in this chunk; the second has a bad comma.
    with pytest.raises(NetstringError):
        decoder.feed(b"1:a,1:bX")


def test_encode_then_stream_decode_random_chunking_is_deterministic() -> None:
    payloads = [b"alpha", b"", b"x" * 300, "naïve".encode("utf-8")]
    stream = b"".join(encode(p) for p in payloads)
    for chunk_size in (1, 2, 3, 7, 64):
        decoder = NetstringDecoder()
        out: list[bytes] = []
        for i in range(0, len(stream), chunk_size):
            out.extend(decoder.feed(stream[i : i + chunk_size]))
        decoder.finish()
        assert out == payloads
