import pytest

from repo_ready.netstring_frame_parser_n23p1 import (
    NetstringDecoder,
    NetstringError,
    decode_netstring,
    decode_netstrings,
    encode_netstring,
    encode_netstrings,
)


# --- encoding -----------------------------------------------------------------


@pytest.mark.parametrize(
    ("payload", "expected"),
    [
        (b"", b"0:,"),
        (b"hello world!", b"12:hello world!,"),
        (b"a,b:c", b"5:a,b:c,"),
        (b"\x00\xff", b"2:\x00\xff,"),
    ],
)
def test_encode_netstring(payload: bytes, expected: bytes) -> None:
    assert encode_netstring(payload) == expected


def test_encode_uses_byte_length_not_character_count() -> None:
    payload = "héllo".encode("utf-8")
    assert encode_netstring(payload) == b"6:" + payload + b","


def test_encode_accepts_bytearray_and_memoryview() -> None:
    assert encode_netstring(bytearray(b"ab")) == b"2:ab,"
    assert encode_netstring(memoryview(b"ab")) == b"2:ab,"


@pytest.mark.parametrize("bad", ["text", 12, None, [1, 2]])
def test_encode_rejects_non_bytes(bad: object) -> None:
    with pytest.raises(TypeError):
        encode_netstring(bad)  # type: ignore[arg-type]


def test_encode_netstrings_concatenates_in_order() -> None:
    assert encode_netstrings([b"a", b"", b"bc"]) == b"1:a,0:,2:bc,"
    assert encode_netstrings([]) == b""


# --- one-shot decoding --------------------------------------------------------


def test_decode_netstring_round_trip() -> None:
    for payload in [b"", b"x", b"hello world!", bytes(range(256)), b"9:nested,"]:
        assert decode_netstring(encode_netstring(payload)) == payload


def test_decode_netstrings_multiple_and_empty() -> None:
    assert decode_netstrings(b"1:a,0:,2:bc,") == [b"a", b"", b"bc"]
    assert decode_netstrings(b"") == []


@pytest.mark.parametrize("data", [b"", b"1:a,1:b,"])
def test_decode_netstring_requires_exactly_one(data: bytes) -> None:
    with pytest.raises(NetstringError, match="exactly one"):
        decode_netstring(data)


@pytest.mark.parametrize(
    ("data", "message"),
    [
        (b":,", "empty"),
        (b"01:a,", "leading zero"),
        (b"00:,", "leading zero"),
        (b"-1:a,", "invalid byte"),
        (b"+1:a,", "invalid byte"),
        (b" 1:a,", "invalid byte"),
        (b"1 :a,", "invalid byte"),
        (b"1x:a,", "invalid byte"),
        (b"3:abc;", "not followed by ','"),
        (b"2:abc,", "not followed by ','"),
        (b"3:abc", "incomplete"),
        (b"4:abc,", "incomplete"),
        (b"3:ab", "incomplete"),
        (b"12", "incomplete"),
        (b"1:a,2", "incomplete"),
        (b"1" * 21 + b":", "too long"),
    ],
)
def test_decode_rejects_malformed(data: bytes, message: str) -> None:
    with pytest.raises(NetstringError, match=message):
        decode_netstrings(data)


def test_decode_rejects_non_ascii_digits() -> None:
    with pytest.raises(NetstringError, match="invalid byte"):
        decode_netstrings("١:a,".encode("utf-8"))


def test_decode_rejects_non_bytes() -> None:
    with pytest.raises(TypeError):
        decode_netstrings("1:a,")  # type: ignore[arg-type]


def test_netstring_error_is_value_error() -> None:
    assert issubclass(NetstringError, ValueError)


# --- max_length ---------------------------------------------------------------


def test_max_length_allows_boundary() -> None:
    assert decode_netstring(b"3:abc,", max_length=3) == b"abc"
    assert decode_netstring(b"0:,", max_length=0) == b""


def test_max_length_rejects_oversized_frame_from_header_alone() -> None:
    decoder = NetstringDecoder(max_length=3)
    with pytest.raises(NetstringError, match="exceeds max_length"):
        decoder.feed(b"4:")


def test_max_length_bounds_length_prefix_digits() -> None:
    decoder = NetstringDecoder(max_length=99)
    with pytest.raises(NetstringError, match="too long"):
        decoder.feed(b"100")


@pytest.mark.parametrize(
    ("value", "error"),
    [(-1, ValueError), (True, TypeError), (1.5, TypeError), ("3", TypeError)],
)
def test_invalid_max_length(value: object, error: type) -> None:
    with pytest.raises(error):
        NetstringDecoder(max_length=value)  # type: ignore[arg-type]


# --- incremental decoding -----------------------------------------------------


def test_feed_byte_by_byte() -> None:
    stream = encode_netstrings([b"hello", b"", b"a,b:c", b"x" * 12])
    decoder = NetstringDecoder()
    frames = []
    for i in range(len(stream)):
        frames.extend(decoder.feed(stream[i : i + 1]))
    decoder.close()
    assert frames == [b"hello", b"", b"a,b:c", b"x" * 12]


def test_feed_all_split_points_are_equivalent() -> None:
    payloads = [b"ab", b"", b"0123456789", b"\x00,:"]
    stream = encode_netstrings(payloads)
    for split in range(len(stream) + 1):
        decoder = NetstringDecoder()
        frames = decoder.feed(stream[:split]) + decoder.feed(stream[split:])
        decoder.close()
        assert frames == payloads, split


def test_feed_returns_multiple_frames_per_chunk_and_keeps_remainder() -> None:
    decoder = NetstringDecoder()
    assert decoder.feed(b"1:a,1:b,3:c") == [b"a", b"b"]
    assert not decoder.at_boundary
    assert decoder.buffered == 1
    assert decoder.feed(b"de,") == [b"cde"]
    assert decoder.at_boundary
    assert decoder.buffered == 0


def test_feed_empty_chunk_is_noop() -> None:
    decoder = NetstringDecoder()
    assert decoder.feed(b"") == []
    assert decoder.at_boundary
    decoder.close()


def test_pending_header_tracks_state() -> None:
    decoder = NetstringDecoder()
    assert decoder.feed(b"5:") == []
    assert not decoder.at_boundary
    assert decoder.buffered == 0
    with pytest.raises(NetstringError, match="incomplete"):
        decoder.close()


def test_invalid_prefix_detected_before_colon_arrives() -> None:
    decoder = NetstringDecoder()
    with pytest.raises(NetstringError, match="invalid byte"):
        decoder.feed(b"1a")


def test_leading_zero_detected_before_colon_arrives() -> None:
    decoder = NetstringDecoder()
    assert decoder.feed(b"0") == []
    with pytest.raises(NetstringError, match="leading zero"):
        decoder.feed(b"7")


def test_missing_comma_detected_incrementally() -> None:
    decoder = NetstringDecoder()
    assert decoder.feed(b"3:abc") == []
    with pytest.raises(NetstringError, match="not followed by ','"):
        decoder.feed(b"d")


def test_decoder_is_poisoned_after_error() -> None:
    decoder = NetstringDecoder()
    with pytest.raises(NetstringError):
        decoder.feed(b"x")
    with pytest.raises(NetstringError, match="failed state"):
        decoder.feed(b"1:a,")
    with pytest.raises(NetstringError, match="failed state"):
        decoder.close()


def test_feed_rejects_non_bytes_without_poisoning() -> None:
    decoder = NetstringDecoder()
    with pytest.raises(TypeError):
        decoder.feed("1:a,")  # type: ignore[arg-type]
    assert decoder.feed(b"1:a,") == [b"a"]
