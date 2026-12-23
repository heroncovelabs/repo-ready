import pytest

from repo_ready.netstring_frame_parser_a23p1 import (
    NetstringDecoder,
    NetstringError,
    decode_netstring,
    decode_netstrings,
    encode_netstring,
    encode_netstrings,
)


# --- encoding ---------------------------------------------------------------


@pytest.mark.parametrize(
    "payload, expected",
    [
        (b"", b"0:,"),
        (b"hello world!", b"12:hello world!,"),
        (b"a,b:c", b"5:a,b:c,"),
        (bytearray(b"xy"), b"2:xy,"),
        (memoryview(b"xyz"), b"3:xyz,"),
    ],
)
def test_encode_netstring(payload, expected):
    assert encode_netstring(payload) == expected


def test_encode_uses_byte_length_not_character_count():
    payload = "héllo".encode("utf-8")
    assert encode_netstring(payload) == b"6:" + payload + b","


def test_encode_netstrings_concatenates_in_order():
    assert encode_netstrings([b"a", b"", b"bc"]) == b"1:a,0:,2:bc,"
    assert encode_netstrings([]) == b""


@pytest.mark.parametrize("bad", ["text", 5, None, [b"a"]])
def test_encode_rejects_non_bytes(bad):
    with pytest.raises(TypeError):
        encode_netstring(bad)


# --- single-frame decoding -------------------------------------------------


@pytest.mark.parametrize(
    "payload",
    [b"", b"x", b"hello world!", b"1:a,", bytes(range(256)), b"\x00" * 1000],
)
def test_round_trip(payload):
    assert decode_netstring(encode_netstring(payload)) == payload


def test_decode_accepts_bytearray():
    assert decode_netstring(bytearray(b"3:abc,")) == b"abc"


@pytest.mark.parametrize(
    "data, message",
    [
        (b"", "truncated"),
        (b"3", "truncated"),
        (b"3:ab", "truncated"),
        (b"3:abc", "truncated"),
        (b"3:abc,x", "trailing data"),
        (b"3:abc,3:abc,", "trailing data"),
        (b":abc,", "missing length"),
        (b"03:abc,", "leading zero"),
        (b"00:,", "leading zero"),
        (b"-1:,", "unexpected byte"),
        (b"+3:abc,", "unexpected byte"),
        (b" 3:abc,", "unexpected byte"),
        (b"3 :abc,", "unexpected byte"),
        (b"3;abc,", "unexpected byte"),
        (b"3:abcd,", "expected ','"),
        (b"3:ab,x", "expected ','"),
        (b"3:abc;", "expected ','"),
        (b"1" * 21 + b":", "too long"),
    ],
)
def test_decode_netstring_rejects_invalid(data, message):
    with pytest.raises(NetstringError, match=message):
        decode_netstring(data)


def test_decode_netstring_enforces_max_length():
    assert decode_netstring(b"3:abc,", max_length=3) == b"abc"
    with pytest.raises(NetstringError, match="exceeds max_length"):
        decode_netstring(b"4:abcd,", max_length=3)
    with pytest.raises(NetstringError, match="too long"):
        decode_netstring(b"1000:", max_length=3)


def test_decode_rejects_non_bytes():
    with pytest.raises(TypeError):
        decode_netstring("3:abc,")


def test_netstring_error_is_value_error():
    assert issubclass(NetstringError, ValueError)


# --- multi-frame decoding --------------------------------------------------


def test_decode_netstrings_multiple_frames():
    assert decode_netstrings(b"1:a,0:,2:bc,") == [b"a", b"", b"bc"]
    assert decode_netstrings(b"") == []


def test_decode_netstrings_rejects_truncated_tail():
    with pytest.raises(NetstringError, match="truncated"):
        decode_netstrings(b"1:a,2:b")


def test_decode_netstrings_reports_stream_offset():
    with pytest.raises(NetstringError, match=r"at offset 4"):
        decode_netstrings(b"1:a,x")


# --- streaming decoder -----------------------------------------------------


def test_decoder_byte_by_byte():
    payloads = [b"hello", b"", b"a,b:c", bytes(range(20))]
    stream = encode_netstrings(payloads)
    decoder = NetstringDecoder()
    out = []
    for i in range(len(stream)):
        out.extend(decoder.feed(stream[i:i + 1]))
    decoder.close()
    assert out == payloads


@pytest.mark.parametrize("split", range(0, 18))
def test_decoder_every_split_point(split):
    stream = b"5:hello,6:world!,"
    decoder = NetstringDecoder()
    out = decoder.feed(stream[:split]) + decoder.feed(stream[split:])
    assert out == [b"hello", b"world!"]
    decoder.close()


def test_decoder_returns_frames_per_chunk_and_tracks_buffer():
    decoder = NetstringDecoder()
    assert decoder.feed(b"2:ab,3:c") == [b"ab"]
    assert decoder.buffered == 3
    assert decoder.feed(b"de,") == [b"cde"]
    assert decoder.buffered == 0
    assert decoder.feed(b"") == []
    decoder.close()


def test_decoder_close_with_partial_frame_raises():
    decoder = NetstringDecoder()
    decoder.feed(b"5:abc")
    with pytest.raises(NetstringError, match="truncated"):
        decoder.close()


def test_decoder_rejects_feed_after_close():
    decoder = NetstringDecoder()
    decoder.close()
    with pytest.raises(NetstringError, match="closed"):
        decoder.feed(b"0:,")


def test_decoder_fails_early_on_bad_header():
    decoder = NetstringDecoder()
    with pytest.raises(NetstringError, match="unexpected byte"):
        decoder.feed(b"x")


def test_decoder_fails_early_on_leading_zero_before_colon():
    decoder = NetstringDecoder()
    assert decoder.feed(b"0") == []
    with pytest.raises(NetstringError, match="leading zero"):
        decoder.feed(b"1")


def test_decoder_fails_early_on_oversized_length():
    decoder = NetstringDecoder(max_length=10)
    assert decoder.feed(b"1") == []
    with pytest.raises(NetstringError, match="exceeds max_length"):
        decoder.feed(b"1")


def test_decoder_fails_on_missing_comma_before_rest_arrives():
    decoder = NetstringDecoder()
    assert decoder.feed(b"3:abc") == []
    with pytest.raises(NetstringError, match="expected ','"):
        decoder.feed(b"X more bytes")


def test_decoder_stays_failed_after_error():
    decoder = NetstringDecoder()
    with pytest.raises(NetstringError):
        decoder.feed(b"1:a,bad")
    assert decoder.buffered == 0
    with pytest.raises(NetstringError, match="failed state"):
        decoder.feed(b"0:,")
    with pytest.raises(NetstringError, match="failed state"):
        decoder.close()


def test_decoder_error_offset_accounts_for_previous_chunks():
    decoder = NetstringDecoder()
    assert decoder.feed(b"1:a,2:") == [b"a"]
    with pytest.raises(NetstringError, match=r"expected ',' at offset 8"):
        decoder.feed(b"bcX")


def test_decoder_max_length_zero_allows_only_empty_payloads():
    decoder = NetstringDecoder(max_length=0)
    assert decoder.feed(b"0:,0:,") == [b"", b""]
    with pytest.raises(NetstringError):
        decoder.feed(b"1:a,")


@pytest.mark.parametrize("bad", [-1, True, 1.5, "10"])
def test_decoder_rejects_invalid_max_length(bad):
    with pytest.raises((TypeError, ValueError)):
        NetstringDecoder(max_length=bad)


def test_decoder_feed_rejects_non_bytes():
    decoder = NetstringDecoder()
    with pytest.raises(TypeError):
        decoder.feed("0:,")


def test_decoding_is_deterministic():
    stream = encode_netstrings([b"one", b"two", b"three"])
    assert decode_netstrings(stream) == decode_netstrings(stream)
    assert decode_netstrings(stream) == [b"one", b"two", b"three"]
