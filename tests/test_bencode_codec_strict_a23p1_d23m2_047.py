import sys
import unittest

from repo_ready.bencode_codec_strict_a23p1_d23m2_047 import (
    BencodeError,
    decode,
    encode,
)

CANONICAL = [
    (0, b"i0e"),
    (42, b"i42e"),
    (-42, b"i-42e"),
    (2**100, b"i1267650600228229401496703205376e"),
    (b"", b"0:"),
    (b"spam", b"4:spam"),
    (b"\x00\xffe:", b"4:\x00\xffe:"),
    (b"a" * 10, b"10:" + b"a" * 10),
    ([], b"le"),
    ([1, b"a", [], {}], b"li1e1:aledee"),
    ({}, b"de"),
    ({b"": 0}, b"d0:i0ee"),
    ({b"a": [1, 2], b"b": {b"c": b"d"}}, b"d1:ali1ei2ee1:bd1:c1:dee"),
]


class TestRoundTrip(unittest.TestCase):
    def test_canonical_vectors(self) -> None:
        for value, encoded in CANONICAL:
            with self.subTest(encoded=encoded):
                self.assertEqual(encode(value), encoded)
                self.assertEqual(decode(encoded), value)

    def test_bytes_like_variants(self) -> None:
        self.assertEqual(encode(bytearray(b"ab")), b"2:ab")
        self.assertEqual(encode((1, 2)), b"li1ei2ee")
        for data in (bytearray(b"2:ab"), memoryview(b"2:ab")):
            result = decode(data)
            self.assertEqual(result, b"ab")
            self.assertIs(type(result), bytes)


class TestEncode(unittest.TestCase):
    def test_keys_sorted_by_raw_bytes(self) -> None:
        value = {b"b": 1, b"\xff": 2, b"aa": 3, b"a": 4, b"B": 5}
        self.assertEqual(
            encode(value), b"d1:Bi5e1:ai4e2:aai3e1:bi1e1:\xffi2ee"
        )

    def test_shared_container_is_not_a_cycle(self) -> None:
        shared = [1]
        self.assertEqual(encode([shared, shared]), b"lli1eeli1eee")

    def test_unsupported_values(self) -> None:
        for value in (True, False, None, 1.5, "text", {1}, object()):
            with self.subTest(value=value):
                with self.assertRaises(BencodeError):
                    encode(value)
                with self.assertRaises(BencodeError):
                    encode([value])

    def test_non_bytes_keys(self) -> None:
        for value in ({"a": 1}, {1: 1}, {b"a": 1, "b": 2}):
            with self.subTest(value=value):
                with self.assertRaises(BencodeError):
                    encode(value)

    def test_cycles_rejected(self) -> None:
        looped_list: list = []
        looped_list.append(looped_list)
        looped_dict: dict = {}
        looped_dict[b"self"] = [looped_dict]
        for value in (looped_list, looped_dict):
            with self.assertRaises(BencodeError):
                encode(value)


class TestDecodeRejects(unittest.TestCase):
    def assert_rejected(self, *inputs: bytes) -> None:
        for data in inputs:
            with self.subTest(data=data):
                with self.assertRaises(BencodeError):
                    decode(data)

    def test_non_canonical_integers(self) -> None:
        self.assert_rejected(b"i-0e", b"i00e", b"i03e", b"i-03e", b"i+1e")

    def test_malformed_integers(self) -> None:
        self.assert_rejected(
            b"ie", b"i-e", b"i", b"i1", b"i--1e", b"i 1e", b"i1 e", b"i1_0e", b"i1.0e"
        )

    def test_bad_strings(self) -> None:
        self.assert_rejected(
            b"00:", b"01:a", b"1", b"1:", b"5:spam", b"-1:a", b"1a", b"99999999999:a"
        )

    def test_unsorted_and_duplicate_keys(self) -> None:
        self.assert_rejected(
            b"d1:bi1e1:ai2ee",
            b"d1:ai1e1:ai2ee",
            b"d2:aai1e1:ai2ee",
            b"d0:i1e0:i2ee",
            b"ld1:bi1e1:ai2eee",
        )

    def test_bad_dictionaries(self) -> None:
        self.assert_rejected(
            b"di1ei2ee", b"dlei1ee", b"ddei1ee", b"d1:ae", b"d1:a", b"d", b"d1:ai1e"
        )

    def test_truncated_trailing_and_unknown(self) -> None:
        self.assert_rejected(
            b"", b"l", b"li1e", b"e", b"x", b" i1e", b"i1ei2e", b"lee", b"dee", b"0:\n"
        )

    def test_non_bytes_input(self) -> None:
        for data in ("i1e", 3, None, [105, 49, 101]):
            with self.subTest(data=data):
                with self.assertRaises(BencodeError):
                    decode(data)  # type: ignore[arg-type]

    def test_error_is_value_error_with_offset(self) -> None:
        with self.assertRaisesRegex(ValueError, "offset 3"):
            decode(b"i1ex")


class TestLimits(unittest.TestCase):
    def test_deep_nesting_does_not_recurse(self) -> None:
        depth = sys.getrecursionlimit() * 5
        data = b"l" * depth + b"e" * depth
        self.assertEqual(encode(decode(data)), data)
        with self.assertRaises(BencodeError):
            decode(b"l" * depth)

    def test_integer_beyond_conversion_limit(self) -> None:
        previous = sys.get_int_max_str_digits()
        sys.set_int_max_str_digits(640)
        try:
            with self.assertRaises(BencodeError):
                decode(b"i" + b"1" * 641 + b"e")
            with self.assertRaises(BencodeError):
                decode(b"1" * 641 + b":")
            with self.assertRaises(BencodeError):
                encode(10**640)
        finally:
            sys.set_int_max_str_digits(previous)


if __name__ == "__main__":
    unittest.main()
