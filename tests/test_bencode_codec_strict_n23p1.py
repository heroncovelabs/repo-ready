import unittest

from repo_ready.bencode_codec_strict_n23p1 import (
    DEFAULT_MAX_DEPTH,
    BencodeDecodeError,
    BencodeEncodeError,
    BencodeError,
    decode,
    encode,
)


class EncodeTestCase(unittest.TestCase):
    def test_integers(self) -> None:
        self.assertEqual(encode(0), b"i0e")
        self.assertEqual(encode(42), b"i42e")
        self.assertEqual(encode(-7), b"i-7e")
        self.assertEqual(encode(2**80), b"i%de" % 2**80)

    def test_byte_strings(self) -> None:
        self.assertEqual(encode(b""), b"0:")
        self.assertEqual(encode(b"spam"), b"4:spam")
        self.assertEqual(encode(bytearray(b"\x00\xff")), b"2:\x00\xff")

    def test_lists_and_tuples(self) -> None:
        self.assertEqual(encode([]), b"le")
        self.assertEqual(encode([b"spam", 1, [b"x"]]), b"l4:spami1el1:xee")
        self.assertEqual(encode((1, 2)), b"li1ei2ee")

    def test_dict_keys_are_sorted_by_raw_bytes(self) -> None:
        value = {b"zeta": 1, b"Alpha": 2, b"a": 3, b"\xff": 4, b"ab": 5}
        self.assertEqual(encode(value), b"d5:Alphai2e1:ai3e2:abi5e4:zetai1e1:\xffi4ee")

    def test_dict_output_is_independent_of_insertion_order(self) -> None:
        first = {b"b": 1, b"a": [b"x"], b"c": {b"y": 0}}
        second = {b"c": {b"y": 0}, b"a": [b"x"], b"b": 1}
        self.assertEqual(encode(first), encode(second))
        self.assertEqual(encode(first), b"d1:al1:xe1:bi1e1:cd1:yi0eee")

    def test_empty_dict(self) -> None:
        self.assertEqual(encode({}), b"de")

    def test_shared_non_cyclic_reference_is_allowed(self) -> None:
        shared = [1]
        self.assertEqual(encode([shared, shared]), b"lli1eeli1eee")

    def test_rejects_unsupported_types(self) -> None:
        for value in (True, False, "text", 1.5, None, {1, 2}, object()):
            with self.subTest(value=value), self.assertRaises(TypeError):
                encode(value)

    def test_rejects_non_bytes_dict_keys(self) -> None:
        for value in ({"a": 1}, {1: 1}, {b"a": 1, "b": 2}):
            with self.subTest(value=value), self.assertRaises(TypeError):
                encode(value)

    def test_rejects_unsupported_nested_value(self) -> None:
        with self.assertRaises(TypeError):
            encode([1, {b"k": "v"}])

    def test_rejects_cycles(self) -> None:
        looped: list = []
        looped.append(looped)
        with self.assertRaisesRegex(BencodeEncodeError, "cyclic"):
            encode(looped)
        mapping: dict = {}
        mapping[b"self"] = mapping
        with self.assertRaisesRegex(BencodeEncodeError, "cyclic"):
            encode(mapping)

    def test_max_depth(self) -> None:
        self.assertEqual(encode([[]], max_depth=2), b"llee")
        with self.assertRaisesRegex(BencodeEncodeError, "max_depth"):
            encode([[]], max_depth=1)
        self.assertEqual(encode(5, max_depth=0), b"i5e")
        with self.assertRaises(BencodeEncodeError):
            encode([], max_depth=0)

    def test_deep_nesting_beyond_default_limit(self) -> None:
        value: list = []
        for _ in range(DEFAULT_MAX_DEPTH):
            value = [value]
        with self.assertRaises(BencodeEncodeError):
            encode(value)

    def test_invalid_max_depth(self) -> None:
        with self.assertRaises(ValueError):
            encode(1, max_depth=-1)
        with self.assertRaises(TypeError):
            encode(1, max_depth=True)


class DecodeTestCase(unittest.TestCase):
    def test_integers(self) -> None:
        self.assertEqual(decode(b"i0e"), 0)
        self.assertEqual(decode(b"i42e"), 42)
        self.assertEqual(decode(b"i-7e"), -7)
        self.assertEqual(decode(b"i%de" % -(2**80)), -(2**80))

    def test_byte_strings(self) -> None:
        self.assertEqual(decode(b"0:"), b"")
        self.assertEqual(decode(b"4:spam"), b"spam")
        self.assertEqual(decode(b"3:e:i"), b"e:i")
        self.assertIsInstance(decode(bytearray(b"1:a")), bytes)

    def test_containers(self) -> None:
        self.assertEqual(decode(b"le"), [])
        self.assertEqual(decode(b"de"), {})
        self.assertEqual(decode(b"l4:spami1eli-1eee"), [b"spam", 1, [-1]])
        self.assertEqual(
            decode(b"d3:bar4:spam3:fooi42e4:listl1:aee"),
            {b"bar": b"spam", b"foo": 42, b"list": [b"a"]},
        )

    def test_round_trip(self) -> None:
        values = [
            0,
            -1,
            b"",
            b"\x00\x01\xfe",
            [],
            {},
            [b"a", [b"b", [b"c", []]], {b"k": -3}],
            {b"announce": b"http://tracker", b"info": {b"length": 1024, b"name": b"f"}},
        ]
        for value in values:
            with self.subTest(value=value):
                self.assertEqual(decode(encode(value)), value)

    def test_canonical_input_reencodes_identically(self) -> None:
        data = b"d1:ad1:bli1e2:xyee1:c0:e"
        self.assertEqual(encode(decode(data)), data)

    def assert_rejected(self, data: bytes, message: str) -> BencodeDecodeError:
        with self.assertRaisesRegex(BencodeDecodeError, message) as ctx:
            decode(data)
        return ctx.exception

    def test_rejects_non_canonical_integers(self) -> None:
        cases = {
            b"i03e": "leading zero",
            b"i-03e": "leading zero",
            b"i00e": "leading zero",
            b"i-0e": "negative zero",
            b"ie": "no digits",
            b"i-e": "no digits",
            b"i+1e": "invalid character",
            b"i1.5e": "invalid character",
            b"i 1e": "invalid character",
            b"i--1e": "invalid character",
        }
        for data, message in cases.items():
            with self.subTest(data=data):
                self.assert_rejected(data, message)

    def test_rejects_unterminated_integers(self) -> None:
        for data in (b"i", b"i12", b"i-"):
            with self.subTest(data=data):
                self.assert_rejected(data, "unterminated integer")

    def test_rejects_non_canonical_string_lengths(self) -> None:
        self.assert_rejected(b"01:a", "leading zero")
        self.assert_rejected(b"00:", "leading zero")
        self.assert_rejected(b"-1:a", "unexpected byte")
        self.assert_rejected(b"1a:a", "invalid character in string length")
        self.assert_rejected(b"12", "unterminated string length")

    def test_rejects_truncated_strings(self) -> None:
        error = self.assert_rejected(b"5:abc", "exceeds input")
        self.assertEqual(error.position, 2)
        self.assert_rejected(b"1:", "exceeds input")

    def test_rejects_unterminated_containers(self) -> None:
        self.assert_rejected(b"l", "unterminated list")
        self.assert_rejected(b"li1e", "unterminated list")
        self.assert_rejected(b"d", "unterminated dict")
        self.assert_rejected(b"d1:ai1e", "unterminated dict")
        self.assert_rejected(b"d1:a", "missing value")

    def test_rejects_unsorted_dict_keys(self) -> None:
        error = self.assert_rejected(b"d1:bi1e1:ai2ee", "out of order")
        self.assertEqual(error.position, 7)
        self.assert_rejected(b"d2:abi1e1:ai2ee", "out of order")
        self.assert_rejected(b"d1:ai1e1:Bi2ee", "out of order")

    def test_rejects_duplicate_dict_keys(self) -> None:
        self.assert_rejected(b"d1:ai1e1:ai2ee", "duplicate dict key")

    def test_rejects_non_bytes_dict_keys(self) -> None:
        self.assert_rejected(b"di1ei2ee", "dict key must be a byte string")
        self.assert_rejected(b"dle1:ae", "dict key must be a byte string")

    def test_rejects_unknown_markers(self) -> None:
        for data in (b"x", b"e", b" i1e", b"li1exe"):
            with self.subTest(data=data):
                self.assert_rejected(data, "unexpected byte")

    def test_rejects_trailing_data(self) -> None:
        error = self.assert_rejected(b"i1ei2e", "trailing data")
        self.assertEqual(error.position, 3)
        self.assert_rejected(b"lee", "trailing data")
        self.assert_rejected(b"0:\n", "trailing data")

    def test_rejects_empty_input(self) -> None:
        error = self.assert_rejected(b"", "empty input")
        self.assertEqual(error.position, 0)

    def test_rejects_oversized_numbers(self) -> None:
        self.assert_rejected(b"i" + b"9" * 5000 + b"e", "unparseable number")

    def test_max_depth(self) -> None:
        self.assertEqual(decode(b"llee", max_depth=2), [[]])
        with self.assertRaisesRegex(BencodeDecodeError, "max_depth 1"):
            decode(b"llee", max_depth=1)
        with self.assertRaises(BencodeDecodeError):
            decode(b"lllleeee", max_depth=3)
        self.assertEqual(decode(b"i1e", max_depth=0), 1)

    def test_deep_nesting_beyond_default_limit(self) -> None:
        depth = DEFAULT_MAX_DEPTH + 1
        with self.assertRaises(BencodeDecodeError):
            decode(b"l" * depth + b"e" * depth)

    def test_rejects_non_bytes_input(self) -> None:
        for data in ("i1e", None, 1, memoryview(b"i1e")):
            with self.subTest(data=data), self.assertRaises(TypeError):
                decode(data)  # type: ignore[arg-type]

    def test_invalid_max_depth(self) -> None:
        with self.assertRaises(ValueError):
            decode(b"i1e", max_depth=-1)

    def test_error_hierarchy(self) -> None:
        self.assertTrue(issubclass(BencodeDecodeError, BencodeError))
        self.assertTrue(issubclass(BencodeEncodeError, BencodeError))
        self.assertTrue(issubclass(BencodeError, ValueError))
        error = self.assert_rejected(b"i01e", "at byte 1")
        self.assertEqual(error.position, 1)


if __name__ == "__main__":
    unittest.main()
