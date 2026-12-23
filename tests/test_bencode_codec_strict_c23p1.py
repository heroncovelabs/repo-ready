import unittest

from repo_ready.bencode_codec_strict_c23p1 import BencodeError, decode, encode

CANONICAL = (
    (0, b"i0e"),
    (7, b"i7e"),
    (-42, b"i-42e"),
    (10, b"i10e"),
    (2**64, b"i18446744073709551616e"),
    (b"", b"0:"),
    (b"spam", b"4:spam"),
    (b"0123456789", b"10:0123456789"),
    (b"i1e:\x00\xff", b"6:i1e:\x00\xff"),
    ([], b"le"),
    ([b"spam", 3], b"l4:spami3ee"),
    ([[], [[]]], b"llelleee"),
    ({}, b"de"),
    ({b"cow": b"moo", b"spam": b"eggs"}, b"d3:cow3:moo4:spam4:eggse"),
    ({b"": 0}, b"d0:i0ee"),
    ({b"a": {b"z": []}, b"b": [{}]}, b"d1:ad1:zlee1:bldeee"),
)


class TestRoundTrip(unittest.TestCase):
    def test_encode(self) -> None:
        for value, encoded in CANONICAL:
            with self.subTest(encoded=encoded):
                self.assertEqual(encode(value), encoded)

    def test_decode(self) -> None:
        for value, encoded in CANONICAL:
            with self.subTest(encoded=encoded):
                self.assertEqual(decode(encoded), value)

    def test_keys_are_sorted_as_raw_bytes(self) -> None:
        value = {b"\xff": 4, b"b": 3, b"aa": 2, b"a": 1, b"Z": 0}
        encoded = b"d1:Zi0e1:ai1e2:aai2e1:bi3e1:\xffi4ee"
        self.assertEqual(encode(value), encoded)
        self.assertEqual(
            list(decode(encoded)), [b"Z", b"a", b"aa", b"b", b"\xff"]
        )

    def test_shared_container_is_not_a_cycle(self) -> None:
        shared = [1]
        self.assertEqual(encode([shared, shared]), b"lli1eeli1eee")

    def test_very_large_integers(self) -> None:
        number = 10**5000 - 1
        for value, encoded in (
            (number, b"i" + b"9" * 5000 + b"e"),
            (-number, b"i-" + b"9" * 5000 + b"e"),
        ):
            with self.subTest(sign=encoded[1:2]):
                self.assertTrue(encode(value) == encoded)
                self.assertTrue(decode(encoded) == value)

    def test_nesting_beyond_recursion_limit(self) -> None:
        depth = 10_000
        encoded = b"l" * depth + b"e" * depth
        self.assertEqual(encode(decode(encoded)), encoded)


class TestDecodeErrors(unittest.TestCase):
    def assert_rejected(self, message: str, *inputs: bytes) -> None:
        for data in inputs:
            with self.subTest(data=data):
                with self.assertRaisesRegex(BencodeError, message):
                    decode(data)

    def test_error_is_a_value_error(self) -> None:
        self.assertTrue(issubclass(BencodeError, ValueError))

    def test_unexpected_end(self) -> None:
        self.assert_rejected(
            "unexpected end", b"", b"l", b"d", b"li1e", b"d1:a", b"d1:ai1e"
        )

    def test_invalid_token(self) -> None:
        self.assert_rejected(
            "invalid token", b"e", b"x", b" i1e", b"-1:a", b"lxe"
        )

    def test_unterminated_integer(self) -> None:
        self.assert_rejected("unterminated integer", b"i", b"i1", b"i-")

    def test_invalid_integer(self) -> None:
        self.assert_rejected(
            "invalid integer",
            b"ie",
            b"i-e",
            b"i+1e",
            b"i--1e",
            b"i 1e",
            b"i1 e",
            b"i1.5e",
            b"i1_000e",
        )

    def test_non_canonical_integer(self) -> None:
        self.assert_rejected(
            "non-canonical integer",
            b"i-0e",
            b"i00e",
            b"i03e",
            b"i-03e",
            b"li01ee",
        )

    def test_invalid_string_length(self) -> None:
        self.assert_rejected(
            "invalid string length", b"1", b"4spam", b"1a:x", b"1 :x"
        )

    def test_non_canonical_string_length(self) -> None:
        self.assert_rejected(
            "non-canonical string length",
            b"00:",
            b"04:spam",
            b"d01:ai1ee",
        )

    def test_truncated_string(self) -> None:
        self.assert_rejected(
            "truncated string",
            b"1:",
            b"5:spam",
            b"l4:abe",
            b"9" * 5000 + b":a",
        )

    def test_non_bytes_dictionary_key(self) -> None:
        self.assert_rejected(
            "key must be a byte string",
            b"di1ei2ee",
            b"dlei1ee",
            b"ddei1ee",
        )

    def test_missing_dictionary_value(self) -> None:
        self.assert_rejected("missing dictionary value", b"d1:ae")

    def test_unsorted_keys(self) -> None:
        self.assert_rejected(
            "unsorted dictionary key",
            b"d1:bi1e1:ai2ee",
            b"d2:aai1e1:ai2ee",
            b"ld1:bi1e1:ai2eee",
        )

    def test_duplicate_keys(self) -> None:
        self.assert_rejected("duplicate dictionary key", b"d1:ai1e1:ai2ee")

    def test_trailing_data(self) -> None:
        self.assert_rejected(
            "trailing data", b"i1ei2e", b"lee", b"dee", b"1:ab", b"0:\n"
        )

    def test_message_reports_offset(self) -> None:
        self.assert_rejected("offset 4$", b"i10ex")

    def test_non_bytes_input(self) -> None:
        for data in ("i1e", bytearray(b"i1e"), memoryview(b"i1e"), None):
            with self.subTest(kind=type(data).__name__):
                with self.assertRaisesRegex(TypeError, "data must be bytes"):
                    decode(data)


class TestEncodeErrors(unittest.TestCase):
    def test_unsupported_types(self) -> None:
        values = (True, False, None, 1.0, "a", (1,), {1}, bytearray(b"a"))
        for value in values:
            for wrapped in (value, [value], {b"k": value}):
                with self.subTest(value=wrapped):
                    with self.assertRaisesRegex(TypeError, "cannot bencode"):
                        encode(wrapped)

    def test_non_bytes_keys(self) -> None:
        for value in ({"a": 1}, {1: 1}, {b"a": 1, "b": 2}):
            with self.subTest(value=value):
                with self.assertRaisesRegex(TypeError, "keys must be bytes"):
                    encode(value)

    def test_cyclic_containers(self) -> None:
        looped_list: list = []
        looped_list.append(looped_list)
        looped_dict: dict = {}
        looped_dict[b"self"] = [looped_dict]
        for value in (looped_list, looped_dict):
            with self.subTest(kind=type(value).__name__):
                with self.assertRaisesRegex(BencodeError, "cyclic"):
                    encode(value)


if __name__ == "__main__":
    unittest.main()
