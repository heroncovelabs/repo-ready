import unittest

from repo_ready.netstring_frame_parser_m23p1 import (
    MAX_LENGTH_DIGITS,
    NetstringDecoder,
    NetstringError,
    decode_netstrings,
    encode_netstring,
)


class TestEncode(unittest.TestCase):
    def test_known_frames(self) -> None:
        self.assertEqual(encode_netstring(b""), b"0:,")
        self.assertEqual(encode_netstring(b"hello"), b"5:hello,")
        self.assertEqual(encode_netstring(b"a,b:c"), b"5:a,b:c,")

    def test_accepts_bytearray_and_memoryview(self) -> None:
        self.assertEqual(encode_netstring(bytearray(b"hi")), b"2:hi,")
        self.assertEqual(encode_netstring(memoryview(b"hi")), b"2:hi,")

    def test_length_counts_bytes_not_characters(self) -> None:
        payload = "é".encode("utf-8")  # two bytes
        self.assertEqual(encode_netstring(payload), b"2:\xc3\xa9,")

    def test_binary_payload_with_nul_and_newline(self) -> None:
        self.assertEqual(encode_netstring(b"\x00\n\xff"), b"3:\x00\n\xff,")

    def test_long_payload_length_prefix(self) -> None:
        frame = encode_netstring(b"x" * 1000)
        self.assertEqual(frame[:5], b"1000:")
        self.assertEqual(frame[-1:], b",")
        self.assertEqual(len(frame), 4 + 1 + 1000 + 1)

    def test_rejects_non_bytes(self) -> None:
        for value in ("text", 12, None, ["a"]):
            with self.assertRaises(TypeError):
                encode_netstring(value)  # type: ignore[arg-type]

    def test_deterministic(self) -> None:
        self.assertEqual(encode_netstring(b"abc"), encode_netstring(b"abc"))


class TestDecodeNetstrings(unittest.TestCase):
    def test_single_and_multiple_frames(self) -> None:
        self.assertEqual(decode_netstrings(b"5:hello,"), (b"hello",))
        self.assertEqual(
            decode_netstrings(b"3:one,0:,3:two,"), (b"one", b"", b"two")
        )

    def test_empty_input_yields_no_frames(self) -> None:
        self.assertEqual(decode_netstrings(b""), ())

    def test_round_trip(self) -> None:
        payloads = [b"", b"x", b"a,b:c", bytes(range(256)), b"\n\r\t"]
        stream = b"".join(encode_netstring(p) for p in payloads)
        self.assertEqual(decode_netstrings(stream), tuple(payloads))

    def test_zero_length_prefix_is_allowed(self) -> None:
        self.assertEqual(decode_netstrings(b"0:,"), (b"",))

    def test_multi_digit_length_without_leading_zero(self) -> None:
        payload = b"a" * 12
        self.assertEqual(decode_netstrings(b"12:" + payload + b","), (payload,))

    def test_accepts_bytearray_and_memoryview(self) -> None:
        self.assertEqual(decode_netstrings(bytearray(b"2:hi,")), (b"hi",))
        self.assertEqual(decode_netstrings(memoryview(b"2:hi,")), (b"hi",))

    def test_rejects_non_bytes(self) -> None:
        with self.assertRaises(TypeError):
            decode_netstrings("5:hello,")  # type: ignore[arg-type]

    def test_wrong_trailing_comma_is_rejected(self) -> None:
        with self.assertRaises(NetstringError):
            decode_netstrings(b"5:hello;")
        with self.assertRaises(NetstringError):
            decode_netstrings(b"5:helloX")

    def test_payload_too_short_for_declared_length(self) -> None:
        # Declares 5 bytes but the comma arrives after 3 bytes of payload.
        with self.assertRaises(NetstringError):
            decode_netstrings(b"5:hel,")

    def test_payload_longer_than_declared_length(self) -> None:
        with self.assertRaises(NetstringError):
            decode_netstrings(b"3:hello,")

    def test_truncated_stream_is_rejected_by_finish(self) -> None:
        for text in (b"5:hel", b"5:", b"5", b"12"):
            with self.assertRaises(NetstringError):
                decode_netstrings(text)

    def test_leading_zero_is_rejected(self) -> None:
        for text in (b"01:a,", b"00:,", b"007:abcdefg,"):
            with self.assertRaises(NetstringError):
                decode_netstrings(text)

    def test_sign_and_whitespace_are_rejected(self) -> None:
        for text in (b"+1:a,", b"-1:a,", b" 1:a,", b"1 :a,"):
            with self.assertRaises(NetstringError):
                decode_netstrings(text)

    def test_missing_colon_is_rejected(self) -> None:
        with self.assertRaises(NetstringError):
            decode_netstrings(b"5-hello,")

    def test_non_digit_start_is_rejected(self) -> None:
        with self.assertRaises(NetstringError):
            decode_netstrings(b"x:a,")

    def test_length_prefix_over_limit_is_rejected(self) -> None:
        too_long = b"1" * (MAX_LENGTH_DIGITS + 1) + b":"
        with self.assertRaises(NetstringError):
            decode_netstrings(too_long)

    def test_max_length_digits_boundary(self) -> None:
        # Ten digits is allowed in the prefix; the stream simply stays
        # incomplete because the declared payload is not present.
        decoder = NetstringDecoder()
        self.assertEqual(decoder.feed(b"9" * MAX_LENGTH_DIGITS + b":"), [])
        with self.assertRaises(NetstringError):
            decoder.finish()


class TestNetstringDecoderStreaming(unittest.TestCase):
    def test_byte_by_byte_feeding(self) -> None:
        decoder = NetstringDecoder()
        frames: list[bytes] = []
        for byte in b"5:hello,3:abc,":
            frames.extend(decoder.feed(bytes([byte])))
        decoder.finish()
        self.assertEqual(frames, [b"hello", b"abc"])

    def test_frame_split_across_chunks(self) -> None:
        decoder = NetstringDecoder()
        self.assertEqual(decoder.feed(b"5:he"), [])
        self.assertEqual(decoder.buffered, 4)
        self.assertEqual(decoder.feed(b"llo"), [])
        self.assertEqual(decoder.feed(b","), [b"hello"])
        self.assertEqual(decoder.buffered, 0)
        decoder.finish()

    def test_several_frames_in_one_chunk(self) -> None:
        decoder = NetstringDecoder()
        self.assertEqual(decoder.feed(b"1:a,1:b,1:c,"), [b"a", b"b", b"c"])

    def test_partial_frame_after_complete_frames(self) -> None:
        decoder = NetstringDecoder()
        self.assertEqual(decoder.feed(b"1:a,2:b"), [b"a"])
        self.assertEqual(decoder.buffered, 3)
        self.assertEqual(decoder.feed(b"c,"), [b"bc"])

    def test_empty_chunks_are_harmless(self) -> None:
        decoder = NetstringDecoder()
        self.assertEqual(decoder.feed(b""), [])
        self.assertEqual(decoder.feed(b"0:,"), [b""])
        self.assertEqual(decoder.feed(b""), [])
        decoder.finish()

    def test_finish_on_fresh_decoder_is_ok(self) -> None:
        NetstringDecoder().finish()

    def test_finish_reports_pending_bytes(self) -> None:
        decoder = NetstringDecoder()
        decoder.feed(b"4:ab")
        with self.assertRaisesRegex(NetstringError, "4 byte"):
            decoder.finish()

    def test_error_is_sticky(self) -> None:
        decoder = NetstringDecoder()
        with self.assertRaises(NetstringError):
            decoder.feed(b"x")
        with self.assertRaises(NetstringError):
            decoder.feed(b"1:a,")
        with self.assertRaises(NetstringError):
            decoder.finish()

    def test_error_mid_chunk_after_valid_frame(self) -> None:
        decoder = NetstringDecoder()
        with self.assertRaises(NetstringError):
            decoder.feed(b"1:a,1:bX")

    def test_feed_rejects_non_bytes(self) -> None:
        decoder = NetstringDecoder()
        with self.assertRaises(TypeError):
            decoder.feed("1:a,")  # type: ignore[arg-type]
        self.assertEqual(decoder.feed(b"1:a,"), [b"a"])

    def test_decoder_is_deterministic_across_chunkings(self) -> None:
        stream = encode_netstring(b"alpha") + encode_netstring(b"") + encode_netstring(b"z\x00")
        expected = (b"alpha", b"", b"z\x00")
        for size in range(1, len(stream) + 1):
            decoder = NetstringDecoder()
            frames: list[bytes] = []
            for start in range(0, len(stream), size):
                frames.extend(decoder.feed(stream[start : start + size]))
            decoder.finish()
            self.assertEqual(tuple(frames), expected, f"chunk size {size}")


if __name__ == "__main__":
    unittest.main()
