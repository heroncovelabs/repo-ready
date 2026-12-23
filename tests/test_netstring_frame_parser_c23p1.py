import unittest

from repo_ready.netstring_frame_parser_c23p1 import (
    NetstringDecoder,
    NetstringError,
    decode_netstring,
    decode_stream,
    encode_many,
    encode_netstring,
)


class TestEncode(unittest.TestCase):
    def test_basic(self) -> None:
        self.assertEqual(encode_netstring(b"hello"), b"5:hello,")

    def test_empty(self) -> None:
        self.assertEqual(encode_netstring(b""), b"0:,")

    def test_binary_with_comma_and_colon(self) -> None:
        self.assertEqual(encode_netstring(b",:\x00"), b"3:,:\x00,")

    def test_bytearray(self) -> None:
        self.assertEqual(encode_netstring(bytearray(b"ab")), b"2:ab,")

    def test_many(self) -> None:
        self.assertEqual(encode_many([b"a", b""]), b"1:a,0:,")

    def test_errors(self) -> None:
        with self.assertRaises(NetstringError):
            encode_netstring("text")  # type: ignore[arg-type]
        with self.assertRaises(NetstringError):
            encode_netstring(b"abc", max_length=2)
        with self.assertRaises(NetstringError):
            encode_netstring(b"abc", max_length=-1)


class TestDecode(unittest.TestCase):
    def test_roundtrip(self) -> None:
        items = [b"", b"x", b"a,b:c", bytes(range(256))]
        self.assertEqual(decode_stream(encode_many(items)), items)

    def test_single(self) -> None:
        self.assertEqual(decode_netstring(b"3:abc,"), b"abc")

    def test_single_requires_exactly_one(self) -> None:
        with self.assertRaises(NetstringError):
            decode_netstring(b"1:a,1:b,")
        with self.assertRaises(NetstringError):
            decode_netstring(b"")

    def test_byte_at_a_time(self) -> None:
        dec = NetstringDecoder()
        data = b"3:abc,0:,1:x,"
        out: list[bytes] = []
        for b in data:
            out.extend(dec.feed(bytes([b])))
        dec.finish()
        self.assertEqual(out, [b"abc", b"", b"x"])

    def test_partial_pending(self) -> None:
        dec = NetstringDecoder()
        self.assertEqual(dec.feed(b"5:he"), [])
        self.assertGreater(dec.pending, 0)
        self.assertEqual(dec.feed(b"llo,"), [b"hello"])
        self.assertEqual(dec.pending, 0)
        dec.finish()

    def test_bad_comma(self) -> None:
        for data in (b"3:abcd", b"3:abc;", b"0:x"):
            with self.assertRaises(NetstringError):
                decode_stream(data)

    def test_length_too_short_and_long(self) -> None:
        with self.assertRaises(NetstringError):
            decode_stream(b"2:abc,")
        with self.assertRaises(NetstringError):
            decode_stream(b"4:abc,")

    def test_bad_headers(self) -> None:
        for data in (b":,", b"a:x,", b"-1:,", b"+1:a,", b"01:a,", b"00:,", b"1 :a,", b"1;a,"):
            with self.assertRaises(NetstringError, msg=repr(data)):
                decode_stream(data)

    def test_leading_zero_detected_early(self) -> None:
        with self.assertRaises(NetstringError):
            NetstringDecoder().feed(b"00")

    def test_truncated(self) -> None:
        for data in (b"3", b"3:", b"3:ab", b"3:abc"):
            with self.assertRaises(NetstringError, msg=repr(data)):
                decode_stream(data)

    def test_max_length(self) -> None:
        self.assertEqual(decode_stream(b"3:abc,", max_length=3), [b"abc"])
        with self.assertRaises(NetstringError):
            decode_stream(b"4:abcd,", max_length=3)
        with self.assertRaises(NetstringError):
            NetstringDecoder(max_length=9).feed(b"12345")  # too many digits early
        with self.assertRaises(NetstringError):
            NetstringDecoder(max_length=True)  # type: ignore[arg-type]

    def test_error_is_sticky(self) -> None:
        dec = NetstringDecoder()
        with self.assertRaises(NetstringError):
            dec.feed(b"x")
        with self.assertRaises(NetstringError):
            dec.feed(b"1:a,")
        with self.assertRaises(NetstringError):
            dec.finish()

    def test_non_bytes_chunk(self) -> None:
        with self.assertRaises(NetstringError):
            NetstringDecoder().feed("1:a,")  # type: ignore[arg-type]

    def test_empty_feed_and_finish(self) -> None:
        dec = NetstringDecoder()
        self.assertEqual(dec.feed(b""), [])
        dec.finish()


if __name__ == "__main__":
    unittest.main()
