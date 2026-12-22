import unittest

from repo_ready.netstring_frame_parser import (
    NetstringDecoder,
    NetstringError,
    decode_netstring,
    decode_netstrings,
    encode_netstring,
    encode_netstrings,
)


class TestEncode(unittest.TestCase):
    def test_encodes_djb_example(self) -> None:
        self.assertEqual(encode_netstring(b"hello world!"), b"12:hello world!,")

    def test_encodes_empty_payload(self) -> None:
        self.assertEqual(encode_netstring(b""), b"0:,")

    def test_length_counts_bytes_not_characters(self) -> None:
        payload = "héllo".encode("utf-8")
        self.assertEqual(encode_netstring(payload), b"6:" + payload + b",")

    def test_payload_may_contain_delimiters_and_binary(self) -> None:
        payload = b"1:,\x00\xff:"
        self.assertEqual(encode_netstring(payload), b"6:1:,\x00\xff:,")

    def test_accepts_bytearray_and_memoryview(self) -> None:
        self.assertEqual(encode_netstring(bytearray(b"ab")), b"2:ab,")
        self.assertEqual(encode_netstring(memoryview(b"ab")), b"2:ab,")

    def test_rejects_str_payload(self) -> None:
        with self.assertRaises(TypeError):
            encode_netstring("text")  # type: ignore[arg-type]

    def test_encodes_sequence_in_order(self) -> None:
        self.assertEqual(encode_netstrings([b"a", b"", b"bc"]), b"1:a,0:,2:bc,")
        self.assertEqual(encode_netstrings([]), b"")


class TestDecodeWhole(unittest.TestCase):
    def test_decodes_single_frame(self) -> None:
        self.assertEqual(decode_netstring(b"12:hello world!,"), b"hello world!")

    def test_decodes_empty_frame(self) -> None:
        self.assertEqual(decode_netstring(b"0:,"), b"")

    def test_decodes_multiple_frames(self) -> None:
        self.assertEqual(decode_netstrings(b"1:a,0:,2:bc,"), [b"a", b"", b"bc"])

    def test_empty_stream_has_no_frames(self) -> None:
        self.assertEqual(decode_netstrings(b""), [])

    def test_round_trip(self) -> None:
        payloads = [b"", b"x", b"3:abc,", bytes(range(256)), b"z" * 1000]
        self.assertEqual(decode_netstrings(encode_netstrings(payloads)), payloads)

    def test_single_decode_rejects_zero_or_many_frames(self) -> None:
        with self.assertRaisesRegex(NetstringError, "found 0"):
            decode_netstring(b"")
        with self.assertRaisesRegex(NetstringError, "found 2"):
            decode_netstring(b"1:a,1:b,")

    def test_rejects_truncated_payload(self) -> None:
        with self.assertRaisesRegex(NetstringError, "truncated"):
            decode_netstrings(b"5:abc")

    def test_rejects_missing_trailing_comma_at_end(self) -> None:
        with self.assertRaisesRegex(NetstringError, "truncated"):
            decode_netstrings(b"3:abc")

    def test_rejects_wrong_terminator(self) -> None:
        with self.assertRaisesRegex(NetstringError, "expected ','"):
            decode_netstrings(b"3:abc;")

    def test_rejects_payload_longer_than_declared(self) -> None:
        with self.assertRaisesRegex(NetstringError, "expected ','"):
            decode_netstrings(b"2:abc,")

    def test_rejects_truncated_length_prefix(self) -> None:
        with self.assertRaisesRegex(NetstringError, "truncated"):
            decode_netstrings(b"12")

    def test_rejects_empty_length_prefix(self) -> None:
        with self.assertRaisesRegex(NetstringError, "empty length"):
            decode_netstrings(b":abc,")

    def test_rejects_leading_zero(self) -> None:
        with self.assertRaisesRegex(NetstringError, "leading zero"):
            decode_netstrings(b"03:abc,")
        with self.assertRaisesRegex(NetstringError, "leading zero"):
            decode_netstrings(b"00:,")

    def test_rejects_non_digit_length_bytes(self) -> None:
        for bad in (b"-1:,", b"+1:a,", b" 1:a,", b"1 :a,", b"1a:a,", b"\xd9\xa1:a,"):
            with self.subTest(bad=bad):
                with self.assertRaisesRegex(NetstringError, "invalid byte"):
                    decode_netstrings(bad)

    def test_rejects_overlong_length_prefix(self) -> None:
        with self.assertRaisesRegex(NetstringError, "longer than 20 digits"):
            decode_netstrings(b"1" * 21)

    def test_error_after_valid_frames(self) -> None:
        with self.assertRaisesRegex(NetstringError, "expected ','"):
            decode_netstrings(b"1:a,1:bX")

    def test_rejects_str_input(self) -> None:
        with self.assertRaises(TypeError):
            decode_netstrings("1:a,")  # type: ignore[arg-type]


class TestMaxLength(unittest.TestCase):
    def test_allows_payload_at_limit(self) -> None:
        self.assertEqual(decode_netstring(b"3:abc,", max_length=3), b"abc")

    def test_rejects_payload_over_limit(self) -> None:
        with self.assertRaisesRegex(NetstringError, "exceeds max_length 3"):
            decode_netstring(b"4:abcd,", max_length=3)

    def test_rejects_before_payload_arrives(self) -> None:
        decoder = NetstringDecoder(max_length=99)
        with self.assertRaisesRegex(NetstringError, "exceeds max_length"):
            decoder.feed(b"100")

    def test_zero_limit_allows_only_empty(self) -> None:
        self.assertEqual(decode_netstrings(b"0:,0:,", max_length=0), [b"", b""])
        with self.assertRaises(NetstringError):
            decode_netstrings(b"1:a,", max_length=0)

    def test_invalid_limit(self) -> None:
        with self.assertRaises(ValueError):
            NetstringDecoder(max_length=-1)
        with self.assertRaises(TypeError):
            NetstringDecoder(max_length=1.5)  # type: ignore[arg-type]
        with self.assertRaises(TypeError):
            NetstringDecoder(max_length=True)


class TestStreamingDecoder(unittest.TestCase):
    def test_byte_at_a_time(self) -> None:
        stream = encode_netstrings([b"hello", b"", b"a,b:c"])
        decoder = NetstringDecoder()
        frames: list[bytes] = []
        for index in range(len(stream)):
            frames.extend(decoder.feed(stream[index : index + 1]))
        decoder.finish()
        self.assertEqual(frames, [b"hello", b"", b"a,b:c"])

    def test_every_split_point_yields_same_frames(self) -> None:
        payloads = [b"abc", b"", b"12:xyz,", b"\x00"]
        stream = encode_netstrings(payloads)
        for split in range(len(stream) + 1):
            with self.subTest(split=split):
                decoder = NetstringDecoder()
                frames = decoder.feed(stream[:split]) + decoder.feed(stream[split:])
                decoder.finish()
                self.assertEqual(frames, payloads)

    def test_frames_emitted_as_soon_as_complete(self) -> None:
        decoder = NetstringDecoder()
        self.assertEqual(decoder.feed(b"3:ab"), [])
        self.assertFalse(decoder.at_boundary)
        self.assertEqual(decoder.feed(b"c"), [])
        self.assertEqual(decoder.feed(b",2:"), [b"abc"])
        self.assertEqual(decoder.feed(b"de,1:f,"), [b"de", b"f"])
        self.assertTrue(decoder.at_boundary)
        self.assertEqual(decoder.buffered, 0)

    def test_buffered_tracks_pending_bytes(self) -> None:
        decoder = NetstringDecoder()
        decoder.feed(b"10")
        self.assertEqual(decoder.buffered, 2)
        decoder.feed(b":abcd")
        self.assertEqual(decoder.buffered, 4)

    def test_empty_feed_is_noop(self) -> None:
        decoder = NetstringDecoder()
        self.assertEqual(decoder.feed(b""), [])
        self.assertTrue(decoder.at_boundary)
        decoder.finish()

    def test_invalid_prefix_detected_early(self) -> None:
        decoder = NetstringDecoder()
        with self.assertRaisesRegex(NetstringError, "invalid byte"):
            decoder.feed(b"1x")

    def test_bad_terminator_detected_across_chunks(self) -> None:
        decoder = NetstringDecoder()
        self.assertEqual(decoder.feed(b"2:ab"), [])
        with self.assertRaisesRegex(NetstringError, r"got b'!'"):
            decoder.feed(b"!")

    def test_finish_rejects_partial_frame(self) -> None:
        decoder = NetstringDecoder()
        decoder.feed(b"1:a,2:b")
        with self.assertRaisesRegex(NetstringError, r"truncated netstring: 1 byte"):
            decoder.finish()

    def test_decoder_unusable_after_error(self) -> None:
        decoder = NetstringDecoder()
        with self.assertRaises(NetstringError):
            decoder.feed(b"x")
        with self.assertRaisesRegex(NetstringError, "failed earlier"):
            decoder.feed(b"1:a,")
        with self.assertRaisesRegex(NetstringError, "failed earlier"):
            decoder.finish()

    def test_feed_rejects_str(self) -> None:
        decoder = NetstringDecoder()
        with self.assertRaises(TypeError):
            decoder.feed("1:a,")  # type: ignore[arg-type]
        self.assertEqual(decoder.feed(b"1:a,"), [b"a"])

    def test_netstring_error_is_value_error(self) -> None:
        self.assertTrue(issubclass(NetstringError, ValueError))


if __name__ == "__main__":
    unittest.main()
